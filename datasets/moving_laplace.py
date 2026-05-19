import jax
from jax import jit
from jax import numpy as jnp
from functools import partial

#example taken straight fom the NCP paper
class LaplaceData:
    pz = jax.jit(lambda z : 0.2 * (z>=0) * (z<=5))
    laplace = lambda loc,scale : (lambda x: 1/(2*scale)*jnp.exp(-jnp.abs(x-loc)/scale)) 
    pxz = jax.jit (lambda x,z : LaplaceData.pz(z) * LaplaceData.laplace(z**2,z)(x))
    px =jax.jit(lambda x : jax.scipy.integrate.trapezoid(jax.vmap(partial(LaplaceData.pxz,x))(jnp.arange(1/100000,5+1/100000,1/100000)),jnp.arange(1/100000,5+1/100000,1/100000)))
    
    def __init__(self):
        pass
    
    def sample(self,key,batch_size):
        k1,k2 = jax.random.split(key,2)
        Z = jax.random.uniform(k1,shape=(batch_size,)) * 5.0
        X = (jax.random.laplace(k2,shape=(batch_size,)) * Z )+Z**2
        return jnp.expand_dims(Z,axis=-1),jnp.expand_dims(X,axis=-1)