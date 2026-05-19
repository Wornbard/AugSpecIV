from datasets.additive_confounding import AdditiveConfoundingData,ZXAdditiveConfData
from networks.features import ConditionalMeanSVD
from datasets.moving_laplace import LaplaceData
from speciv_dataset.dsprites_dataset import DSprites_Dataset

from jax import numpy as jnp
from torch.utils.data import Dataset
import numpy as np
from evaluation.iv import make_h0,sample_normal_noise
def signed_log(x):
    #1d inputs only
    #from https://onlinelibrary.wiley.com/doi/epdf/10.1111/1468-0262.00459
    return jnp.ln(jnp.abs(x-1)+1)*jnp.sign(x-1)


#the square and identity function make it easier to instantiate the data generators
def square(z):
    return z**2

def identity(z):
    return z

# def build_dataset_zx(config):
#     if config.name=="Laplace":
#         if 'dim_z' in config.keys():
#             assert config.dim_z == 1
#         if 'dim_x' in config.keys():
#             assert config.dim_x == 1
#         dataset = LaplaceData()

#     elif config.name == "AdditiveZX": 
#         dim_z = config.dim_z
#         dim_x = config.dim_x
#         if 'kwargs' in config.keys():
#             dataset_kwargs = config.kwargs
#         else:
#             dataset_kwargs = {}
#         dataset = ZXAdditiveConfData(dim_z,dim_x,**dataset_kwargs)

#     return dataset
    
class ZXDataset(Dataset):
    def __init__(self,Z,X):
        assert X.shape[0]==Z.shape[0]
        self.Z=Z
        self.X=X
        
    def __len__(self):
        return self.Z.shape[0]
    
    def __getitem__(self,idx):
        z=self.Z[idx]
        x=self.X[idx]
        return z,x

def zx_collate(zxbatch):
    z,x = [*zip(*zxbatch)]
    return jnp.array(z),jnp.array(x)

def zx_collate2(zxbatch):
    z_list, x_list = [*zip(*zxbatch)]
    return z_list,x_list

class IndexDataset(Dataset):
    """
    Dataset that only returns the index.
    The actual data fetching happens in the collate function.
    """
    def __init__(self, *datasets):
        set_size = datasets[0].shape[0]
        for s in datasets:
            assert s.shape[0]==set_size
        self.num_samples = set_size
        # Store references to the original data.
        # Ensure they are in a format supporting batch indexing (NumPy is good)


    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # Just return the index itself
        return idx

def create_batch_collate_fn(*datasets):
    """
    Factory function to create the collate_fn.
    This captures Z and X in a closure.
    """
    def batch_collate_fn(batch_indices):
        """
        Receives a list of indices, performs batch indexing.
        """
        # batch_indices is a list of indices, e.g., [10, 54, 2, ...]
        # Perform batch indexing directly on the full arrays
        batch_indices = np.array(batch_indices)
        arrays = [jnp.asarray(d[batch_indices]) for d in datasets]
        
        return arrays
        
    return batch_collate_fn


def load_saved_ZX(path,idx_min=0,idx_max=-1):
    file = jnp.load(path)
    return file[idx_min:idx_max]

def load_dsprites(dsprite_config,data_path,use_sprite="heart",inference_mode="IV_NO_OBS_CONFOUNDING",structural_func=None,return_signal=False):
    dataset = DSprites_Dataset(dsprite_config,data_path,use_sprite,inference_mode,structural_func)
    Z=jnp.array(dataset.Z,dtype=jnp.float64)
    X=jnp.array(dataset.X,dtype=jnp.float64)
    Y=jnp.array(dataset.Y,dtype=jnp.float64)
    
    if not return_signal:
        return Z,X,Y

    signal = jnp.array(dataset.f_structure,dtype=jnp.float64)
    eps = Y-signal
    return Z,X,Y,signal,eps

def linear_coeffs(cmin_to_max,d):
    coeffs = jnp.array([1.0 * (d-1-i)/(d-1) + cmin_to_max * (i)/(d-1) for i in range(0,d)])
    coeffs = coeffs/ ((coeffs **2).sum()**.5)
    return coeffs

def load_sin_basis_cm(UX_path,UZ_path,svs_path):
    UX = jnp.load(UX_path)
    UZ = jnp.load(UZ_path)
    svs = jnp.load(svs_path).reshape((-1,))
    dx = UX.shape[0]
    dz = UZ.shape[0]
    mu_functions = [lambda z ,k=n:  jnp.sin(z*(k+1)) for n in jnp.arange(0,dz)]#functions of Z
    phi_functions = [lambda x, k=n : jnp.sin(x*(k+1)) for n in jnp.arange(0,dx)]#functions of X
    true_cm = ConditionalMeanSVD(mu_functions,phi_functions,UZ,UX,svs)
    return true_cm


def augment_ZX1d(key,zx,h0_phi_coeffs,var,true_cm,return_signal=False):
    Z=zx[:,0].reshape((-1,1))
    X=zx[:,1].reshape((-1,1))
    h0_coeffs = jnp.concat([jnp.ones(1,)*0.0,h0_phi_coeffs],axis=0)
    true_cm.compute_averages(Z,X)
    Y,eps,signal = sample_normal_noise(key,Z,X,h0_coeffs,var,true_cm)
    if not return_signal:
        return Z,X,Y
    else:
        return Z,X,Y,signal,eps
