import jax
import jax.numpy as jnp
from jax import vmap
from functools import partial

class AdditiveConfoundingData:
    def __init__(self,dim_z,dim_x,dim_y,f_xy,f_zx=None,cov_uv=None,dist_z=None):
        if cov_uv is None:
            self.cov_uv = jnp.block([[jnp.eye(dim_x)/(dim_x**.5),jnp.eye(dim_x,dim_y)/(dim_x**.5)],
                                [jnp.eye(dim_y,dim_x)/(dim_x**.5),jnp.eye(dim_y)/(dim_y**.5)]])
        else :
            assert cov_uv.shape[0]==cov_uv.shape[1] and cov_uv.shape[0]==dim_x+dim_y
            self.cov_uv = cov_uv
        self.dim_z=dim_z
        self.dim_x=dim_x
        self.dim_y=dim_y
        if f_zx is None:
            self.f_zx = lambda z : z
        else:
            self.f_zx=f_zx

        self.f_xy=f_xy

        if dist_z is None:
            self.dist_z = lambda key, batch : jax.random.normal(key,shape=(batch,dim_z))
        else:
            self.dist_z = dist_z

        
    #TODO: jit the whole thing by fixing the indexing
    def sample(self, key, batch_size):
        k1, k2 = jax.random.split(key, 2)

        Z = self.dist_z(k1, batch_size)
        UV = jax.random.multivariate_normal(k2, mean=jnp.zeros(self.dim_x + self.dim_y), cov=self.cov_uv, shape=(batch_size,))
        U = UV[:, :self.dim_x]
        V = UV[:, self.dim_x:]
        
        # JIT-compile only the deterministic parts
        @jax.jit
        def compute_x_y(Z, U, V):
            X = vmap(lambda z, u: self.f_zx(z) + u, in_axes=(0, 0), out_axes=0)(Z, U)
            Y = vmap(lambda x, v: self.f_xy(x) + v, in_axes=(0, 0), out_axes=0)(X, V)
            return X, Y

        X, Y = compute_x_y(Z, U, V)
        return Z, X, Y, U, V

#modification of the class to return only Z and X (useful for basic ncp training)
#this is just a setup of x= f_zx(z)+noise
class ZXAdditiveConfData(AdditiveConfoundingData):
    def __init__(self,dim_z,dim_x,**kwargs): # the important thing to specify for this is the f_zx function
        f_xy = lambda x : x
        dim_y = dim_x 
        super(ZXAdditiveConfData,self).__init__(dim_z,dim_x,dim_y,f_xy,**kwargs)
        

    def sample(self,key,batch):
        return super(ZXAdditiveConfData,self).sample(key,batch)[:2]
    


