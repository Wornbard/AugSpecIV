import jax
import jax.numpy as jnp
from networks.utils import sqrtmh,filter_reduced_rank_svals,sort_svals
from networks.features import whiten_perturbed_operator

def direct_spectral_alignment(h0,fitted_features,X):
    FV = fitted_features(X)
    h0v = h0(X)
    b= X.shape[0]
    products = jnp.einsum("bi,b->i",FV,h0v)/b
    return products

def bootstrap_singular_values(key,mu,phi,Z,X,subsample_fraction=0.1,num_resamples=100):
    #first we want to whiten on the whole big sample
    FX = phi(X)
    FZ = mu(Z)
    
    b = FZ.shape[0]
    assert FX.shape[0]==b
    cov_X = jnp.einsum("bi,bj->ij",FX,FX)/b
    cov_Z = jnp.einsum("bi,bj->ij",FZ,FZ)/b
    cov_ZX = jnp.einsum("bi,bj->ij",FZ,FX)/b

    sqrt_X_cov_inv= jnp.linalg.pinv(sqrtmh(cov_X))
    sqrt_Z_cov_inv = jnp.linalg.pinv(sqrtmh(cov_Z))

    M = sqrt_Z_cov_inv @ cov_ZX @ sqrt_X_cov_inv
    e_val, sing_vec_l = jnp.linalg.eigh(M @ M.T)
    #e_val, U = filter_reduced_rank_svals(e_val, sing_vec_l)
    e_val, U = sort_svals(e_val, sing_vec_l)
    singular_values = jnp.sqrt(e_val)
    V = (M.T @ U) / singular_values

    FZ_white = jnp.einsum("bd,de,ef->bf",FZ ,sqrt_Z_cov_inv,U)
    FX_white = jnp.einsum("bd,de,ef->bf",FX ,sqrt_X_cov_inv,V)

    @jax.jit
    def refit_diagonal(FZw,FXw):
        assert FZw.shape[0]==FXw.shape[0]
        cov = jnp.einsum("bi,bj->ij",FZw,FXw)/FZw.shape[0]
        return jnp.diagonal(cov)
    
    choices = jax.random.choice(key,jnp.arange(b),shape=(num_resamples,int(subsample_fraction*b)),replace=True)

    covs = jax.jit(jax.vmap(lambda row : refit_diagonal(FZ_white[row],FX_white[row]),in_axes=0))(choices)
    return singular_values,covs

def mu_Y_cov(mu,Z,Y):
    b=Z.shape[0]
    assert Y.shape[0]==b
    FZ = mu(Z)
    products = (1/b) * jnp.einsum("bi,bj->i",FZ,Y)
    return products


def perturbed_whitening_alignment(
    model,
    delta,
    Z_whiten,
    X_whiten,
    Y_whiten,
    Z_eval,
    Y_eval,
    X_eval=None,
    signal_eval=None,
    max_idx=None,
    sv_eps=1e-12,
    filter_svals=True,
):
    """Estimate projected h0 length from perturbed-whitened learned features."""
    mu_w, phi_w, linear_w, a_w = whiten_perturbed_operator(
        model,
        delta,
        Z=Z_whiten,
        X=X_whiten,
        Y=Y_whiten,
        filter_svals=filter_svals,
    )
    svs = jnp.diag(linear_w.l())
    if max_idx is not None:
        keep_n = min(int(max_idx), int(svs.shape[0]))
        svs = svs[:keep_n]
        a_w = a_w[:keep_n]

    finite_svs = jnp.isfinite(svs) & (jnp.abs(svs) > float(sv_eps))
    if not bool(jnp.any(finite_svs)):
        nan = float("nan")
        return {
            "alignment_rank": 0,
            "alignment_est_component_sq_sum": nan,
            "alignment_est_proj_length": nan,
            "alignment_true_component_sq_sum": nan,
            "alignment_true_proj_length": nan,
            "alignment_min_singular_value": nan,
            "alignment_max_abs_a": nan,
        }

    svs = svs[finite_svs]
    a_w = a_w[finite_svs]
    mu_eval = mu_w(Z_eval)[:, : finite_svs.shape[0]][:, finite_svs]
    adj_align = jnp.einsum("bi,b...->i", mu_eval, Y_eval) / Y_eval.shape[0]
    h_est = adj_align / svs

    cov_x = jnp.eye(a_w.shape[0]) - jnp.einsum("i,j->ij", a_w, a_w)
    inv_cov_x = jnp.linalg.pinv(cov_x)
    est_proj_length = h_est.T @ inv_cov_x @ h_est

    true_component_sq_sum = jnp.nan
    true_proj_length = jnp.nan
    if X_eval is not None and signal_eval is not None:
        phi_eval = phi_w(X_eval)[:, : finite_svs.shape[0]][:, finite_svs]
        true_align = jnp.einsum("bi,b...->i", phi_eval, signal_eval) / signal_eval.shape[0]
        true_component_sq_sum = jnp.sum(true_align**2)
        true_proj_length = true_align.T @ inv_cov_x @ true_align

    return {
        "alignment_rank": int(svs.shape[0]),
        "alignment_est_component_sq_sum": float(jnp.sum(h_est**2)),
        "alignment_est_proj_length": float(est_proj_length),
        "alignment_true_component_sq_sum": float(true_component_sq_sum),
        "alignment_true_proj_length": float(true_proj_length),
        "alignment_min_singular_value": float(jnp.min(jnp.abs(svs))),
        "alignment_max_abs_a": float(jnp.max(jnp.abs(a_w))) if a_w.shape[0] else float("nan"),
    }
