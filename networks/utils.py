from flax import nnx
import orbax.checkpoint as ocp
import jax
import jax.numpy as jnp
import warnings


def load_from_checkpoint(model: nnx.Module, path: str) -> nnx.Module:
    # assumes that the checkpoint stores the module's pytree state
    checkpointer = ocp.StandardCheckpointer()
    graphdef, state = nnx.split(model)
    checkpoint_state = checkpointer.restore(path, state)
    model = nnx.merge(graphdef, checkpoint_state)
    return model


@jax.jit
def sqrtmh(A: jax.typing.ArrayLike) -> jnp.ndarray:
    """Computes the matrix square root of a Hermitian positive definite matrix (JIT compiled)."""
    A = jnp.asarray(A)
    # Eigendecomposition
    L, Q = jnp.linalg.eigh(A)

    # Threshold eigenvalues near zero for numerical stability
    threshold = (
        jnp.max(L, axis=-1, keepdims=True) * L.shape[-1] * jnp.finfo(L.dtype).eps
    )
    L_clipped = jnp.where(L > threshold, L, 0.0)  # Use 0.0 directly

    # Compute sqrt using decomposition: Q * sqrt(Lambda_clipped) * Q^H
    L_sqrt = jnp.sqrt(L_clipped)
    Q_scaled = Q * L_sqrt[..., None, :]  # Scale columns of Q
    Q_H = jnp.swapaxes(Q.conj(), -2, -1)  # Conjugate transpose

    return Q_scaled @ Q_H


def sort_svals(
    values,vectors
):
    sort_perm = jnp.argsort(jnp.real(values))[::-1]
    values_sorted = values[sort_perm]
    vectors_sorted = vectors[:,sort_perm]
    return jnp.real(values_sorted),jnp.real(vectors_sorted)
    

def filter_reduced_rank_svals(
    values: jax.typing.ArrayLike, vectors: jax.typing.ArrayLike
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """
    Filters invalid eigenvalues/vectors, sorts remaining (descending), returns real parts.
    Invalid values: real<=eps or imag!=0. Concise version using original filtering logic.
    """
    values = jnp.asarray(values)
    vectors = jnp.asarray(vectors)

    # Determine epsilon based on input dtype, default float32 if int
    value_dtype = values.dtype
    if not jnp.issubdtype(value_dtype, jnp.floating):
        value_dtype = jnp.float32
    eps = 2 * jnp.finfo(value_dtype).eps

    # --- Identify Invalid Entries ---
    real_part_invalid = jnp.real(values) <= eps
    imag_part_invalid = jnp.zeros_like(values, dtype=bool)
    if jnp.iscomplexobj(values):
        # Use tolerance for imag part check
        imag_part_invalid = ~jnp.isclose(jnp.imag(values), 0.0, atol=eps * 10)

    is_invalid = jnp.logical_or(real_part_invalid, imag_part_invalid)
    is_valid = ~is_invalid

    # --- Filtering (Original Logic - Dynamic Shape) ---
    values_filtered = values[is_valid]
    vectors_filtered = vectors[:, is_valid]

    # --- Sorting ---
    # Sort the *filtered* values in descending order based on their real part
    if values_filtered.size > 0:
        # jnp.argsort sorts ascending, reverse indices with [::-1]
        sort_perm = jnp.argsort(jnp.real(values_filtered))[::-1]
        values_sorted = values_filtered[sort_perm]
        vectors_sorted = vectors_filtered[:, sort_perm]
    else:
        # Handle empty array case
        values_sorted = values_filtered  # empty
        vectors_sorted = vectors_filtered  # shape (N, 0)

    # Return real parts of the filtered and sorted arrays
    return jnp.real(values_sorted), jnp.real(vectors_sorted)


class SpectralNorm(
    nnx.Module
):  # Normalise a linear layer by dividing it by an estimate of its spectral norm
    @staticmethod
    def compute_spectral_norm(
        layer, key=jax.random.key(0), num_iterations=10
    ):  # approximates the spectral norm by approximating the top singular value.
        assert num_iterations > 0
        L = layer.kernel.value
        u = jax.random.normal(key, shape=(L.shape[0])) / (L.shape[0] ** 0.5)
        for _ in range(num_iterations):
            v = (L.T) @ u
            v = v / ((v**2).sum() ** 0.5)
            u = L @ v
            u = u / ((u**2).sum() ** 0.5)
        sigma_hat = u @ L @ v
        return sigma_hat

    def __init__(self, linear_layer: nnx.Linear):
        self.linear = linear_layer
        self.memorised_norm = nnx.Variable(1.0)
        
    def __call__(
        self, X, key=jax.random.key(0), num_iterations=10, train_mode=True, **kwargs
    ):
        if train_mode:
            sigma_hat = SpectralNorm.compute_spectral_norm(
                self.linear, key=key, num_iterations=num_iterations
            )
            self.memorised_norm.value = sigma_hat
        if self.linear.bias is not None:
            return jnp.dot(X,self.linear.kernel.value) / (self.memorised_norm.value)  + self.linear.bias.value
        else : 
            return jnp.dot(X,self.linear.kernel.value) / (self.memorised_norm.value)



class BatchNorm(nnx.Module):
    @staticmethod
    def update_averages(data, old_mean, old_var, momentum):
        in_batch_mean = jnp.mean(data, axis=(0,), keepdims=True)
        in_batch_var = jnp.var(data, axis=(0,), keepdims=True)
        new_mean = momentum * old_mean + (1 - momentum) * in_batch_mean
        new_var = momentum * old_var + (1 - momentum) * in_batch_var
        return new_mean, new_var

    def __init__(self, n_features: int, eps: float = 1e-5, momentum: float = 0.9):
        self.normalization_shape = (1, n_features)

        # The scale parameter and the shift parameter (model parameters) are
        # initialized to 1 and 0, respectively. So by default we return 1*scaled_data + 0
        self.gamma = nnx.Param(jnp.ones(self.normalization_shape))
        self.beta = nnx.Param(jnp.zeros(self.normalization_shape))

        # Init the moving mean to be one and variance to be zero
        self.moving_mean = nnx.Variable(jnp.zeros(self.normalization_shape))
        self.moving_var = nnx.Variable(jnp.ones(self.normalization_shape))

        self.eps = eps
        self.momentum = momentum

    def __call__(self, data: jax.Array, train_mode=True, **kwargs) -> jax.Array:
        if train_mode:
            self.moving_mean.value, self.moving_var.value = BatchNorm.update_averages(
                data, self.moving_mean.value, self.moving_var.value, self.momentum
            )

        data_scaled = (data - self.moving_mean.value) / jnp.sqrt(self.moving_var.value+self.eps)

        return self.gamma * data_scaled + self.beta


def moment_perturbations(rank):
    f = lambda x : jnp.concatenate([x**k for k in range(1,rank+1)],axis=-1)
    return f