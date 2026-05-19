import logging
from functools import partial,reduce
import os
from matplotlib import pyplot as plt

import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig

import jax
from jax import numpy as jnp


from scipy.stats import ortho_group,gaussian_kde
from datasets.rejection_sampling import full_pdf,max_pdf,proposal_general,prob_accept_general,rejection_sample_general,sample_general


jax.config.update("jax_enable_x64", True)
log = logging.getLogger(__name__)


@hydra.main(
    version_base=None, config_path="experiments/config", config_name="zx_sample"
)
def sample_ZX(cfg:DictConfig) -> None:

    log.info("Building the summary writer")
    try:
        writer = instantiate(cfg.logging.writer)
    except Exception as e:
        log.warning(f"Failed to build writer due to : {e}")
        writer = None

    d = cfg.d 
    nz_values = jnp.arange(1,d+1)
    nx_values = jnp.arange(1,d+1)
    mu_functions = [lambda z ,k=n:  jnp.sin(z*nz_values[k]) for n in jnp.arange(0,d)]#functions of Z
    phi_functions = [lambda x, k=n : jnp.sin(x*nx_values[k]) for n in jnp.arange(0,d)]#functions of X

    UZ_rs = cfg.UZ_random_state
    UX_rs = cfg.UX_random_state

    UZ = ortho_group.rvs(d,random_state=UZ_rs)
    UX = ortho_group.rvs(d,random_state=UX_rs)
    try:
        sv_rate = cfg.sv_rate
    except Exception as e:
        log.info("Did not read sv_rate with : ",e)
        sv_rate = 'geometric'
    singular_values =  cfg.svs
    if sv_rate =='geometric' and isinstance(singular_values,float):
        singular_values = jnp.array([i**(singular_values) for i in range(1,d+1)])
    elif sv_rate =='linear' and isinstance(singular_values,float):
        sv0 = cfg.sv0
        #then singular_values tells us the ration of sigma_min to sigma_max
        singular_values =jnp.array([sv0 * (d-1-i)/(d-1) + singular_values*sv0 * i/(d-1) for i in range(0,d)])
    else:
        log.info(f"The loaded singular values are {singular_values}")
        assert min(singular_values)>=0.0
        assert max(singular_values)<=1.0
        singular_values = jnp.array(singular_values)
        assert len(singular_values)==cfg.d

    
    joint_pdf = partial(full_pdf,mu_functions=mu_functions,phi_functions=phi_functions,UZ=UZ,UX=UX,singular_values=singular_values)
    grid_z,grid_x = jnp.meshgrid(jnp.arange(0,2*jnp.pi,0.05),jnp.arange(0,2*jnp.pi,0.05))
    grid_points = jnp.vstack([grid_z.ravel(), grid_x.ravel()]) # makes array of matching zx pairs
    density_values = jax.jit(jax.vmap(joint_pdf))(grid_points.T).reshape(grid_z.shape)
    
    centred_values = density_values-1
    max_feature_sum = jnp.max(jnp.abs(centred_values))
    
    sv_factor = 0.9 / max_feature_sum
    if sv_factor>1:
        log.warning("Adaptive normalisation factor > 1!. Setting to 1")
        sv_factor = 1.0
    sv_normaliser = cfg.sv_l1_normaliser

    if sv_rate == 'geometric':
        if sv_normaliser=='adaptive':
            log.info("Adaptive normalisation of svs to make the pdf just above 0")
            singular_values = sv_factor * singular_values
            log.info(f"Normalising the singular values by : {sv_factor}")
        else:
            log.info("Fixed ratio normalisation")
            assert isinstance(sv_normaliser,float)
            sv_normaliser_weighted = sv_normaliser * singular_values.sum()
            assert 1/sv_normaliser_weighted < max_feature_sum
            log.info(f"Normalising the singular values by : {1/(sv_normaliser * singular_values.sum())}")
            singular_values = singular_values /(sv_normaliser * singular_values.sum())
    elif sv_rate == 'linear':
        if sv_normaliser =='none':
            log.info(f"Not touching the singular values for linear decay. min = {float(density_values.min())}, max = {float(density_values.max())} ")
            assert sv0<=1
            assert density_values.min()>0
        elif sv_normaliser =='adaptive':
            log.info("Adaptive normalisation of svs to make the pdf just above 0")
            singular_values = sv_factor * singular_values
            log.info(f"Normalising the singular values by : {sv_factor}")
        else:
            raise ValueError("Not told how to normalise singular values")

    else:
        log.info("Not using any decay rule.")
        if sv_normaliser=='adaptive':
            log.info("Adaptive normalisation of svs to make the pdf just above 0")
            singular_values = sv_factor * singular_values
            log.info(f"Normalising the singular values by : {sv_factor}")

    joint_pdf = partial(full_pdf,mu_functions=mu_functions,phi_functions=phi_functions,UZ=UZ,UX=UX,singular_values=singular_values)
    grid_z,grid_x = jnp.meshgrid(jnp.arange(0,2*jnp.pi,0.05),jnp.arange(0,2*jnp.pi,0.05))
    grid_points = jnp.vstack([grid_z.ravel(), grid_x.ravel()]) # makes array of matching zx pairs
    density_values = jax.jit(jax.vmap(joint_pdf))(grid_points.T).reshape(grid_z.shape)
    

    writer.add_scalar("min HS norm",float(-(singular_values**2).sum()/4))
    log.info(f"min HS norm : {float(-(singular_values**2).sum()/4)}")

    log.info(f"Min density : {float(density_values.min())}" )
    if density_values.min()<0:
        log.error(f"Density min values is too small")
        raise ValueError()
    assert density_values.min()>0

    
    sample_key = jax.random.key(cfg.jax_seed)
    sample_size = cfg.sample_size

    final_samples = sample_general(sample_key,(sample_size,),mu_functions,phi_functions,UZ,UX,singular_values)
    kde = gaussian_kde(final_samples.T,bw_method=0.02)
    kde_values = kde(grid_points).reshape(grid_z.shape)

    fig,ax = plt.subplots()
    contour_kde = ax.contourf(grid_z, grid_x, kde_values, cmap='viridis', levels=20)
    ax.set_xlabel('z')
    ax.set_ylabel('x')
    fig.colorbar(contour_kde, ax=ax, label='Density')

    writer.add_figure("Dataset/SampleKDE",fig)

    fig,ax = plt.subplots()
    contour_density = ax.contourf(grid_z, grid_x, density_values, cmap='viridis', levels=20)
    ax.set_xlabel('z')
    ax.set_ylabel('x')
    fig.colorbar(contour_density, ax=ax, label='Density')

    writer.add_figure("Dataset/TruePDF",fig)

    out_dir = cfg.ZX_save_dir
    os.makedirs(out_dir, exist_ok=True)
    output_file = os.path.join(out_dir, "ZX_sample.npy")
    jnp.save(output_file, final_samples)
    log.info(f"Final samples saved to {output_file}")

    output_file = os.path.join(out_dir, "UZ.npy")
    jnp.save(output_file, UZ)
    log.info(f"UZ saved to {output_file}")

    output_file = os.path.join(out_dir, "UX.npy")
    jnp.save(output_file, UX)
    log.info(f"UX saved to {output_file}")

    output_file = os.path.join(out_dir, "svs.npy")
    jnp.save(output_file, jnp.array(singular_values))
    log.info(f"Singular values saved to {output_file}")


if __name__=='__main__':
    sample_ZX()

