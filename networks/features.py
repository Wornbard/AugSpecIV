from flax import nnx
import jax
import jax.numpy as jnp
from networks.utils import sqrtmh,filter_reduced_rank_svals,BatchNorm,SpectralNorm

class Mu(nnx.Module):#instrument feature
    def __init__(self,
                 dim_z,
                 rngs,
                 dims = [100,100,100],
                 stds = None,
                 bias = False
                 ):
        
        self.dim_z=dim_z
        self.dims = [dim_z]+dims
        if stds is not None:
            assert len(stds) == len(self.dims)-1
        
            self.layers = [nnx.Linear(d,self.dims[i+1],rngs=rngs,use_bias=bias,kernel_init=nnx.initializers.normal(stddev=stds[i])) for i,d in enumerate(self.dims[:-1])]
        else:
            self.layers = [nnx.Linear(d,self.dims[i+1],rngs=rngs,use_bias=bias,kernel_init=nnx.initializers.kaiming_normal()) for i,d in enumerate(self.dims[:-1])]

    def __call__(self,z,**kwargs):
        for l in self.layers[:-1]:
            z=nnx.gelu(l(z))
        z=self.layers[-1](z)
        return z


class MuDSprites(nnx.Module):
    def __init__(self,rngs, bias):
        self.dim_z = 3
        self.dims = [3,256,128,128,32]
        self.layers = [(nnx.Linear(s,self.dims[i+1],rngs=rngs,use_bias=bias,kernel_init=nnx.initializers.kaiming_normal())) for i,s in enumerate(self.dims[:-1])]
        self.batch_norms = [BatchNorm(self.dims[1],momentum=0.1),BatchNorm(self.dims[2],momentum=0.1),BatchNorm(self.dims[3],momentum=0.1)]
    
    def __call__(self,z,**kwargs):
        for i,l in enumerate(self.layers[:-1]):
            z=self.batch_norms[i](nnx.relu(l(z,**kwargs)),**kwargs)
        z= nnx.relu(self.layers[-1](z))
        return z

        # z = nnx.relu(self.layers[0](z,**kwargs))
        # z = self.batch_norms[0](nnx.relu(self.layers[1](z,**kwargs)),**kwargs)
        # z = self.batch_norms[1](nnx.relu(self.layers[2](z,**kwargs)),**kwargs)
        # z = (self.batch_norms[2](self.layers[3](z,**kwargs),**kwargs))

        return z


class MuBN(Mu):
    def __init__(self,dim_z,rngs,dims,stds,bias,bn_momentum=0.1):
        super().__init__(dim_z,rngs,dims,stds,bias)
        self.bns = [BatchNorm(d,momentum=bn_momentum) for d in self.dims[1:-1]]
    def __call__(self,z,**kwargs):
        for i,l in enumerate(self.layers[:-1]):
            z = nnx.gelu(self.bns[i](l(z,**kwargs),**kwargs))
        z = self.layers[-1](z,**kwargs)
        return z

class MuSinBasis(Mu):
    def __init__(self,dim_z,rngs,dims,stds,bias,nmax):#the original dim_z is completely ignored
        dim_z = nmax
        super().__init__(dim_z,rngs,dims,stds,bias)
        self.basis = [lambda x,k=n : jnp.sin(x*k) for n in jnp.arange(1,nmax+1)]
    def __call__(self,z,**kwargs):
        z= jnp.array([jax.vmap(f)(z) for f in self.basis]).squeeze().T
        for l in self.layers[:-1]:
            z = nnx.gelu(l(z,**kwargs))
        z = self.layers[-1](z,**kwargs)
        return z

class MuSin(Mu):
    def activation(z):
        return jnp.sin(z)
    
    def __init__(self,dim_z,rngs,dims,stds,bias):
        super().__init__(dim_z,rngs,dims,stds,bias)

    def __call__(self,z,**kwargs):
        for l in self.layers[:-1]:
            z=MuSin.activation(l(z,**kwargs))
        z= self.layers[-1](z,**kwargs)
        return z

class MuOscillatory(Mu):
    def activation(z):
        return jnp.sin(z)**2 + z
    
    def __init__(self,dim_z,rngs,dims,stds,bias,activations,last_activation=None):
        super().__init__(dim_z,rngs,dims,stds,bias)
        assert len(activations)==len(self.layers)-1
        self.activations=[]
        for act in activations:
            if act=='osc':
                self.activations.append(MuOscillatory.activation)
            elif act =='gelu':
                self.activations.append(nnx.gelu)
            else:
                raise ValueError
        if last_activation is None:
            self.out_act = lambda x : x
        elif last_activation=='tanh':
            self.out_act = nnx.tanh
        elif last_activation=='relu':
            self.out_act = nnx.relu
        else:
            raise ValueError

    def __call__(self,z,**kwargs):
        for i,l in enumerate(self.layers[:-1]):
            z=self.activations[i](l(z,**kwargs))
        z= self.layers[-1](z,**kwargs)
        return self.out_act(z)

class Phi(nnx.Module):# x (cause) feature
    def __init__(self,  
                 dim_x,
                 rngs,
                 dims=[100,100,100],
                 stds= None,
                 bias=False
                 ):
        self.dim_x=dim_x
        self.dims = [dim_x]+dims
        if stds is not None:
            assert len(stds) == len(self.dims)-1
            self.layers = [nnx.Linear(d,self.dims[i+1],rngs=rngs,use_bias=bias,kernel_init=nnx.initializers.normal(stddev=stds[i])) for i,d in enumerate(self.dims[:-1])]
        else:
            self.layers = [nnx.Linear(d,self.dims[i+1],rngs=rngs,use_bias=bias,kernel_init=nnx.initializers.kaiming_normal()) for i,d in enumerate(self.dims[:-1])]

    def __call__(self,x,**kwargs):
        for l in self.layers[:-1]:
            x=nnx.gelu(l(x,**kwargs))
        x=self.layers[-1](x,**kwargs)
        return x

class PhiDSprites(nnx.Module):
    def __init__(self,rngs, bias):
        self.dim_x = 4096
        self.dims = [4096,1024,512,128,32]
        self.layers = [(nnx.Linear(s,self.dims[i+1],rngs=rngs,use_bias=bias,kernel_init=nnx.initializers.kaiming_normal())) for i,s in enumerate(self.dims[:-1])]
        self.batch_norms = [BatchNorm(self.dims[1],momentum=0.1),BatchNorm(self.dims[2],momentum=0.1),BatchNorm(self.dims[3],momentum=0.1)]
    
    def __call__(self,x,**kwargs):
        # x = nnx.relu(self.layers[0](x,**kwargs))
        # x = self.batch_norms[0](nnx.relu(self.layers[1](x,**kwargs)),**kwargs)
        # x = nnx.relu(self.layers[2](x,**kwargs))
        # x = nnx.tanh(self.batch_norms[1](self.layers[3](x,**kwargs),**kwargs))
        for i,l in enumerate(self.layers[:-1]):
            x=self.batch_norms[i](nnx.relu(l(x)))
        x= nnx.tanh(self.layers[-1](x))
        return x
    
class PhiBN(Phi):
    def __init__(self,dim_x,rngs,dims,stds,bias,bn_momentum=0.1):
        super().__init__(dim_x,rngs,dims,stds,bias)
        self.bns = [BatchNorm(d,momentum=bn_momentum) for d in self.dims[1:-1]]
    def __call__(self,x,**kwargs):
        for i,l in enumerate(self.layers[:-1]):
            x = nnx.gelu(self.bns[i](l(x,**kwargs),**kwargs))
        x = self.layers[-1](x,**kwargs)
        return x

class PhiSinBasis(Phi):
    def __init__(self,dim_x,rngs,dims,stds,bias,nmax):#the original dim_x is completely ignored
        dim_x = nmax
        super().__init__(dim_x,rngs,dims,stds,bias)
        self.basis = [lambda x,k=n : jnp.sin(x*k) for n in jnp.arange(1,nmax+1)]
    def __call__(self,x,**kwargs):
        x = jnp.array([jax.vmap(f)(x) for f in self.basis]).squeeze().T
        for l in self.layers[:-1]:
            x = nnx.gelu(l(x,**kwargs))
        x = self.layers[-1](x,**kwargs)
        return x
    
class PhiSin(Phi):
    def activation(x):
        return jnp.sin(x)
    
    def __init__(self,dim_x,rngs,dims,stds,bias):
        super().__init__(dim_x,rngs,dims,stds,bias)
    def __call__(self,x,**kwargs):
        for l in self.layers[:-1]:
            x=PhiSin.activation(l(x,**kwargs))
        x= self.layers[-1](x,**kwargs)
        return x

class PhiOscillatory(Phi):
    def activation(z):
        return jnp.sin(z)**2 + z
    
    def __init__(self,dim_x,rngs,dims,stds,bias,activations,last_activation=None):
        super().__init__(dim_x,rngs,dims,stds,bias)
        assert len(activations)==len(self.layers)-1
        self.activations=[]
        for act in activations:
            if act=='osc':
                self.activations.append(PhiOscillatory.activation)
            elif act =='gelu':
                self.activations.append(nnx.gelu)
            else:
                raise ValueError
        if last_activation is None:
            self.out_act = lambda x : x
        elif last_activation=='tanh':
            self.out_act = nnx.tanh
        elif last_activation=='relu':
            self.out_act = nnx.relu
        else:
            raise ValueError

    def __call__(self,x,**kwargs):
        for i,l in enumerate(self.layers[:-1]):
            x=self.activations[i](l(x,**kwargs))
        x= self.layers[-1](x,**kwargs)
        return self.out_act(x)



class PhiDspriteSpecIV(Phi):
    def __init__(self,rngs,dims=[1024,512,128,32],stds=None,bias=False,bn_momentum=0.1,use_sn=True):
        assert len(dims)==4
        super().__init__(4096,rngs,dims=dims,stds=stds,bias=bias)
        self.bns = [BatchNorm(d,momentum=bn_momentum) for d in [self.dims[2],self.dims[4]]]
        self.use_sn = use_sn
        if self.use_sn:
            self.sns = [SpectralNorm(l) for l in self.layers]
        else:
            self.sns = self.layers
    def __call__(self,x):
        x = nnx.relu(self.sns[0](x))
        x = self.bns[0](nnx.relu(self.sns[1](x)))
        x = nnx.relu(self.sns[2](x))
        x= self.bns[1](self.sns[3](x))
        return x
    

class MuDspriteSpecIV(Mu):
    def __init__(self,rngs,dims=[256,128,128,32],stds=None,bias=False,bn_momentum=0.1,use_sn=True):
        assert len(dims)==4
        super().__init__(3,rngs,dims=dims,stds=stds,bias=bias)
        self.bns = [BatchNorm(d,momentum=bn_momentum) for d in [self.dims[2],self.dims[3],self.dims[4]]]
        self.use_sn=use_sn
        if self.use_sn:
            self.sns = [SpectralNorm(l) for l in self.layers]
        else:
            self.sns = self.layers
    def __call__(self,z):
        z = nnx.relu(self.sns[0](z))
        z = self.bns[0](nnx.relu(self.sns[1](z)))
        z = self.bns[1](nnx.relu(self.sns[2](z)))
        z = self.bns[2](self.sns[3](z))
        return z

class DiagLayer(nnx.Module): # diagonal layer for SVD approx
    def _invert_diagonal_entries(diag):
        """Compute weights that lead to a given set of diagonal entries"""
        return jnp.sqrt(-jnp.log(diag))
    def _compute_diagonal(weights):
        """Helper method to compute the diagonal matrix from weights"""
        return jnp.diag(jnp.exp(-weights**2))
    def __init__(self, dim: int, rngs: nnx.Rngs, diagonal = None, weights = None):
        self.dim = dim
        if weights is None and diagonal is None:
            self.weights = nnx.Param(jax.random.normal(rngs.default(), shape=(dim,)) * jnp.sqrt(2.0 / dim))
        elif diagonal is not None:
            assert weights is None
            assert isinstance(diagonal,jax.Array) and diagonal.shape==(dim,)
            self.weights = nnx.Param(DiagLayer._invert_diagonal_entries(diagonal))
        else:
            assert diagonal is None
            assert isinstance(weights,jax.Array) and weights.shape==(dim,)
            self.weights = nnx.Param(weights)
     
    def l(self):
        return DiagLayer._compute_diagonal(self.weights.value)

    def __call__(self, z_features, x_features):
        l = self.l()
        return jnp.einsum("bz,bx,zx->bzx", z_features, x_features, l)

class GeneralLayer(nnx.Module): #general linear weights of x-feature and z-feature components
    def __init__(self,
                dim_x,
                dim_z,
                rngs,
                weights = None
                ):
        self.dim_x=dim_x
        self.dim_z=dim_z
        if weights is None:
            self.l_ = nnx.Param(jax.random.normal(rngs.default(), shape=(dim_z,dim_x)) * jnp.sqrt(2.0 / (dim_z+dim_x)))
        else:
            assert isinstance(weights,jax.Array) and weights.shape==(dim_z,dim_x)
            self.l_ = nnx.Param(weights)

    
    def l(self):
        return self.l_.value
    
    def __call__(self, z_features, x_features):
        l = self.l()
        return jnp.einsum("bz,bx,zx->bzx",z_features,x_features,l)


class FixedIdentityDiagonalLayer(nnx.Module):
    """Constant identity diagonal layer with no trainable parameters."""
    def __init__(self, dim: int, rngs=None):
        del rngs
        self.dim_x = dim
        self.dim_z = dim
        self.l_ = nnx.Variable(jnp.eye(dim))

    def l(self):
        return self.l_.value

    def __call__(self, z_features, x_features):
        return jnp.einsum("bz,bx,zx->bzx", z_features, x_features, self.l())
        

class CMOperator(nnx.Module):
    def __init__(self,phi,mu,linear):
        self.phi = phi
        self.mu = mu
        self.linear = linear
        
        self._Z_avg = nnx.Variable(None)
        self._X_avg = nnx.Variable(None)
        self._sqrt_Z_cov_inv = nnx.Variable(None)
        self._sqrt_X_cov_inv = nnx.Variable(None)
        self._singular_values = nnx.Variable(None)

        self._U = nnx.Variable(None)
        self._V = nnx.Variable(None)

    def __call__(self,Z,X,processing = None,**kwargs): #for inputs of shape (b,dim_x),(b,dim_z) the output should be of shape (b,dim_z,dim_x).
        FX = self.phi(X,**kwargs)
        FZ = self.mu(Z,**kwargs)
        if processing is None:
            maps = self.linear(FZ,FX)
        elif processing == 'center':
            FZ_centred,FX_centred = self.center(FZ,FX)
            maps = self.linear(FZ_centred,FX_centred)
        elif processing == 'whiten':
            FZ_white,FX_white,linear_white = self.whiten(FZ,FX)
            maps = linear_white(FZ_white,FX_white)
        else : 
            raise ValueError(f"processing = {processing} is not a recognised argument value.")
        return maps


    def center(self,FZ,FX):
        assert self._Z_avg is not None and self._X_avg is not None
        FX_centred = FX - jnp.outer(jnp.ones(FX.shape[0]),self._X_avg.value)
        FZ_centred = FZ - jnp.outer(jnp.ones(FZ.shape[0]),self._Z_avg.value)
        return FZ_centred,FX_centred
    
    def z_white_weights(self):
        return jnp.einsum("ij,jk->ik",self._sqrt_Z_cov_inv.value,self._U.value)
    
    def x_white_weights(self):
        return jnp.einsum("ij,jk->ik",self._sqrt_X_cov_inv.value,self._V.value)

    def linear_white_weights(self):
        return GeneralLayer(self._singular_values.value.shape[0],self._singular_values.value.shape[0],rngs=None,weights = jnp.diag(self._singular_values.value))
    
    def z_avg(self):
        return self._Z_avg
    def x_avg(self):
        return self._X_avg
    
    def whiten(self,FZ,FX):
        assert self._sqrt_Z_cov_inv.value is not None
        assert self._sqrt_X_cov_inv.value is not None
        assert self._singular_values.value is not None
        assert self._U.value is not None
        assert self._V.value is not None

        FZ_white = jnp.einsum("bd,de,ef->bf",FZ - jnp.outer(jnp.ones(FZ.shape[0]),self._Z_avg.value),self._sqrt_Z_cov_inv.value,self._U.value)
        FX_white = jnp.einsum("bd,de,ef->bf",FX - jnp.outer(jnp.ones(FX.shape[0]),self._X_avg.value),self._sqrt_X_cov_inv.value,self._V.value)
        linear_white = GeneralLayer(FZ_white.shape[1],FZ_white.shape[1],rngs=None,weights = jnp.diag(self._singular_values.value))
        return FZ_white,FX_white,linear_white

    def compute_data_statistics(self,Z,X,center=True,filter_svals = True,**kwargs):
        FX = self.phi(X,**kwargs)
        FZ = self.mu(Z,**kwargs)
        self._X_avg.value = jnp.average(FX,axis=0)
        self._Z_avg.value = jnp.average(FZ,axis=0)
        if center:
            FZ = FZ-self._Z_avg
            FX = FX-self._X_avg
        # if isinstance(self.linear,DiagLayer):
        #     l_sqrt  = jnp.sqrt(self.linear.l()) # this is an entry-wise sqrt
        #     FX = jnp.einsum("ij,bj->bi",l_sqrt,(FX-self._X_avg))
        #     FZ = jnp.einsum("ij,bj->bi",l_sqrt.T,(FZ-self._Z_avg))
        # else:
        #     FX = jnp.einsum("ij,bj->bi",self.linear.l(),(FX-self._X_avg))
        #     #and leave FZ as it was

        cov_X = jnp.einsum("bi,bj->ij",FX,FX)/FX.shape[0]
        cov_Z = jnp.einsum("bi,bj->ij",FZ,FZ)/FZ.shape[0]
        cov_ZX = jnp.einsum("bi,bj->ij",FZ,FX)/FZ.shape[0]

        self._sqrt_X_cov_inv.value = jnp.linalg.pinv(sqrtmh(cov_X))
        self._sqrt_Z_cov_inv.value = jnp.linalg.pinv(sqrtmh(cov_Z))
        
        M = self._sqrt_Z_cov_inv.value @ cov_ZX @ self._sqrt_X_cov_inv.value
        e_val, sing_vec_l = jnp.linalg.eigh(M @ M.T)
        if filter_svals:
            e_val, self._U.value = filter_reduced_rank_svals(e_val, sing_vec_l)
        else:
            self._U.value=sing_vec_l
        
        self._singular_values.value = jnp.sqrt(e_val)
        self._V.value = (M.T @ self._U.value) / self._singular_values.value

    def pdf(self,Z,X,processing = None):
        return 1 + jnp.einsum("bzx->b",self.__call__(Z,X,processing))
        
class PerturbedCM(CMOperator):
    def __init__(self,phi,mu,linear,a):
        assert isinstance(a,jax.Array)
        super().__init__(phi,mu,linear)
        self.a = nnx.Param(a)

class PerturbedFeatureCM(CMOperator): #same as above but allowign for features other than fY=(y)
    def __init__(self,phi,mu,linear,fY,a):
        assert isinstance(a,jax.Array)
        super().__init__(phi,mu,linear)
        self.a = nnx.Param(a)
        self.fY=fY

class FeatureProcessed(nnx.Module):
    def __init__(self,feature,**kwargs):
        self.feature=feature
        for k,v in kwargs.items():
            self.__setattr__(k,v)
    def __call__(self,*args,**kwargs):
        raise NotImplementedError

class CentredFeature(FeatureProcessed):
    def __init__(self, feature, feature_mean,add_mean=True, **kwargs):
        super().__init__(feature=feature, **kwargs)
        # Store the mean directly if needed, or rely on it being passed via super()
        self.feature_mean = nnx.Variable(feature_mean)
        self.add_mean = add_mean
    def __call__(self,arg,**kwargs):
        centred_prediction = self.feature(arg,**kwargs) - jnp.outer(jnp.ones(arg.shape[0]), self.feature_mean.value)
        if self.add_mean:
            expanded_prediction = jnp.concatenate([jnp.ones(shape=(arg.shape[0], 1)),centred_prediction], axis=1)
            return expanded_prediction
        else:
            return centred_prediction

class WhitenedFeature(FeatureProcessed):
    def __init__(self, feature, feature_mean, linear_weights,add_mean = True, **kwargs):
        super().__init__(feature=feature,**kwargs)
        self.feature_mean = nnx.Variable(feature_mean)
        self.linear_weights = nnx.Variable(linear_weights)
        self.add_mean = add_mean
    def __call__(self,arg,**kwargs):
        centred_prediction = self.feature(arg,**kwargs) - jnp.outer(jnp.ones(arg.shape[0]), self.feature_mean.value)
        transformed_prediction = jnp.einsum("bd,df->bf",centred_prediction,self.linear_weights.value) 
        if self.add_mean:
            expanded_prediction = jnp.concatenate([jnp.ones(shape=(arg.shape[0], 1)),transformed_prediction], axis=1)
            return expanded_prediction
        else:
            return transformed_prediction

def center_operator(cm_model,Z,X,add_mean=True,**kwargs):
    cm_model.compute_data_statistics(Z,X,**kwargs)
    phi_centred = CentredFeature(cm_model.phi,feature_mean = cm_model._X_avg,add_mean=add_mean)
    mu_centred = CentredFeature(cm_model.mu,feature_mean = cm_model._Z_avg,add_mean=add_mean)
    if isinstance(cm_model.linear,DiagLayer):
        if add_mean:
            new_diagonal = jnp.concatenate([jnp.ones(shape=(1,)),jnp.diagonal(cm_model.linear.l())],axis=0)
        else:
            new_diagonal = jnp.diagonal(cm_model.linear.l())
        linear_centred = DiagLayer(dim=cm_model.linear.dim+int(add_mean),rngs=None,diagonal = new_diagonal)
    else:
        assert isinstance(cm_model.linear,GeneralLayer)
        if add_mean:
            new_weights = jnp.block([[jnp.ones(shape=(1,1)),jnp.zeros(shape=(1,cm_model.linear.dim_x))],[jnp.zeros(shape=(cm_model.linear.dim_z,1)),cm_model.linear.l()]])
        else:
            new_weights = cm_model.linear.l()
        linear_centred = GeneralLayer(dim_x=cm_model.linear.dim_x+int(add_mean),dim_z=cm_model.linear.dim_z+int(add_mean),rngs=None,weights = new_weights)

    return mu_centred,phi_centred,linear_centred

def whiten_operator(cm_model,Z,X,center=True,add_mean=True,filter_svals = True,**kwargs):
    cm_model.compute_data_statistics(Z,X,center=center,filter_svals=filter_svals,**kwargs)
    Z_avg = cm_model.z_avg()
    X_avg = cm_model.x_avg()
    if not center:
        Z_avg = jnp.zeros_like(Z_avg)
        X_avg = jnp.zeros_like(X_avg)
    Z_linear_weight = cm_model.z_white_weights()
    X_linear_weight = cm_model.x_white_weights()
    linear_layer = cm_model.linear_white_weights()
    
    phi_white = WhitenedFeature(cm_model.phi,X_avg,X_linear_weight,add_mean=add_mean)
    mu_white = WhitenedFeature(cm_model.mu,Z_avg,Z_linear_weight,add_mean=add_mean)
    if add_mean:
        new_diagonal = jnp.concatenate([jnp.ones(shape=(1,)),jnp.diagonal(linear_layer.l())],axis=0)
    else:
        new_diagonal = jnp.diagonal(linear_layer.l())
    linear_white = GeneralLayer(dim_z=linear_layer.dim_z+int(add_mean),dim_x=linear_layer.dim_x+int(add_mean),rngs=None,weights = jnp.diag(new_diagonal))
    return mu_white,phi_white,linear_white


def whiten_perturbed_operator(cm_model,delta,Z,X,Y,filter_svals=True,**kwargs):
    # FX = cm_model.phi(X,**kwargs)
    # FZ = cm_model.mu(Z,**kwargs)
   
    # cov_X = jnp.einsum("bi,bj->ij",FX,FX)/FX.shape[0]
    # cov_Z = jnp.einsum("bi,bj->ij",FZ,FZ)/FZ.shape[0]
    # cov_ZX = jnp.einsum("bi,bj->ij",FZ,FX)/FZ.shape[0]
    # cov_Z_inv = jnp.linalg.pinv(cov_Z)
    # cov_ZY = jnp.einsum("bi,b->i",FZ,Y.flatten()) / FZ.shape[0]
    # Ahat = jnp.einsum("ij,jk->ik",cov_Z_inv,cov_ZX)
    
    # a = delta * jnp.einsum("ij,j->i",cov_Z_inv,cov_ZY)

    # FX_refitted = jnp.einsum("ij,bj->bi",Ahat,FX)
    
    # cov_X_new = (1/FX_refitted.shape[0]) * jnp.einsum("bi,bj->ij",FX_refitted,FX_refitted) + jnp.einsum("i,j->ij",a,a)
    
    # M = jnp.einsum("ij,jk->ik",sqrtmh(cov_Z),sqrtmh(cov_X_new))
    # e_val, sing_vec_l = jnp.linalg.eigh(M @ M.T)
    # if filter_svals:
    #     e_val, U = filter_reduced_rank_svals(e_val, sing_vec_l)
    # else:
    #   U = sing_vec_l
    # singular_values = jnp.sqrt(e_val)
    # V = (M.T @ U) / singular_values
    
    # sqrt_X_cov_inv = jnp.linalg.pinv(sqrtmh(cov_X_new))
    # sqrt_Z_cov_inv = jnp.linalg.pinv(sqrtmh(cov_Z))

    # z_white_weights = jnp.einsum("ij,jk->ik",sqrt_Z_cov_inv,U)
    # fx_white_weights = jnp.einsum("ij,jk,kl->il",Ahat.T,sqrt_X_cov_inv,V)
    # ax_white_weights =  jnp.einsum("ij,jk->ik",sqrt_X_cov_inv,V)
    
    FX = cm_model.phi(X,**kwargs)
    FZ = cm_model.mu(Z,**kwargs)
    cov_Z = jnp.einsum("bi,bj->ij",FZ,FZ)/FZ.shape[0]
    cov_ZY = jnp.einsum("bi,b->i",FZ,Y.flatten()) / FZ.shape[0]
    cov_Z_inv = jnp.linalg.pinv(cov_Z)
    # a = cm_model.a.value
    a = delta * jnp.einsum("ij,j->i",cov_Z_inv,cov_ZY)
    # print(a)
    cov_X = jnp.einsum("bi,bj->ij",FX,FX)/FX.shape[0]    
    cov_X_new = cov_X + jnp.einsum("i,j->ij",a,a)
    
    M = jnp.einsum("ij,jk->ik",sqrtmh(cov_Z),sqrtmh(cov_X_new))
    e_val, sing_vec_l = jnp.linalg.eigh(M @ M.T)
    if filter_svals:
        e_val, U = filter_reduced_rank_svals(e_val, sing_vec_l)
    else:
      U = sing_vec_l
    singular_values = jnp.sqrt(e_val)
    V = (M.T @ U) / singular_values
    
    sqrt_X_cov_inv = jnp.linalg.pinv(sqrtmh(cov_X_new))
    sqrt_Z_cov_inv = jnp.linalg.pinv(sqrtmh(cov_Z))

    z_white_weights = jnp.einsum("ij,jk->ik",sqrt_Z_cov_inv,U)
    fx_white_weights = jnp.einsum("ij,jk->ik",sqrt_X_cov_inv,V)
    ax_white_weights =  jnp.einsum("ij,jk->ik",sqrt_X_cov_inv,V)



    # tmp_white_X = jnp.einsum("ij,bj->bi",x_white_weights.T,FX_refitted)
    # tmp_white_a = jnp.einsum("ij,j->i",x_white_weights.T,a)
    # print(tmp_white_a**2)
    # print(jnp.average(tmp_white_X**2,axis=0))
    # print(tmp_white_a**2+jnp.average(tmp_white_X**2,axis=0)) # works like a dream up to this point
    # print("-------------------------------------------")

    
    linear_white = GeneralLayer(singular_values.shape[0],singular_values.shape[0],rngs=None,weights = jnp.diag(singular_values))
    a_white = jnp.einsum("i,ij->j",a,ax_white_weights)
    phi_white = WhitenedFeature(cm_model.phi,jnp.zeros(cov_X.shape[0]),fx_white_weights,add_mean=False)
    mu_white = WhitenedFeature(cm_model.mu,jnp.zeros(cov_Z.shape[0]),z_white_weights,add_mean=False)
    return mu_white,phi_white,linear_white,a_white



class ConditionalMeanSVD:
    def __init__(self,fz,fx,UZ,UX,singular_values): #assume we're not including 1\otimes 1 in the decomp
        self.fz = fz
        self.fx = fx
        self.UZ = UZ
        self.UX = UX
        self.singular_values = singular_values
        self.FZ2_avg=None
        self.FX2_avg=None
        
    
    def mu(self,Z):
        z_values = jnp.array([jax.vmap(f)(Z) for f in self.fz]).T.reshape(Z.shape[0],len(self.fz))
        z_values = jnp.einsum("ij,bj->bi",self.UZ,z_values)
        return z_values
    
    def phi(self,X):
        x_values = jnp.array([jax.vmap(f)(X) for f in self.fx]).T.reshape(X.shape[0],len(self.fx))
        x_values = jnp.einsum("ij,bj->bi",self.UX,x_values)
        return x_values
    
    def pdf(self,Z,X):
        FZ = self.mu(Z)
        FX = self.phi(X)
        pdf = jnp.einsum("bi,bi,i->b",FZ,FX,self.singular_values) + 1
        return pdf
    
    def compute_averages(self,Z=None,X=None):
        if Z is not None:
            self.FZ2_avg = jnp.average(self.mu(Z)**2,axis=0)
        if X is not None:
            self.FX2_avg = jnp.average(self.phi(X)**2,axis=0)


    def __call__(self,x_fun,Z,X_sample,known_mean=None,known_products=None):
        x_vals = jax.vmap(x_fun)(X_sample).squeeze()
        phi_vals = self.phi(X_sample)
        b = X_sample.shape[0]
        if known_products is None:
            products = (1/b) * jnp.einsum("b,bi->i",x_vals,phi_vals)
        else:
            assert isinstance(known_products,jax.Array)
            products = known_products
        if known_mean is None:
            x_avg = jnp.average(x_vals)
        else:
            assert isinstance(known_mean,float)
            x_avg = known_mean
        mu_vals = self.mu(Z)
        cond_mean = jnp.einsum("bi,i,i->b",mu_vals,self.singular_values,products) + x_avg
        return cond_mean



class PhiDspriteDFIV(Phi):
    def __init__(self,rngs,dims=[1024,512,128,32],stds=None,bias=False,bn_momentum=0.1):
        assert len(dims)==4
        super().__init__(4096,rngs,dims=dims,stds=stds,bias=bias)
        self.bns = [BatchNorm(d,momentum=bn_momentum) for d in [self.dims[2],self.dims[4]]]
        self.sns = [SpectralNorm(l) for l in self.layers]
    def __call__(self,x):
        x = nnx.relu(self.sns[0](x))
        x = self.bns[0](nnx.relu(self.sns[1](x)))
        x = nnx.relu(self.sns[2](x))
        x= nnx.tanh(self.bns[1](self.sns[3](x)))
        return x
    

class MuDspriteDFIV(Mu):
    def __init__(self,rngs,dims=[256,128,128,32],stds=None,bias=False,bn_momentum=0.1):
        assert len(dims)==4
        super().__init__(3,rngs,dims=dims,stds=stds,bias=bias)
        self.bns = [BatchNorm(d,momentum=bn_momentum) for d in [self.dims[2],self.dims[3],self.dims[4]]]
        self.sns = [SpectralNorm(l) for l in self.layers]
    def __call__(self,z):
        z = nnx.relu(self.sns[0](z))
        z = self.bns[0](nnx.relu(self.sns[1](z)))
        z = self.bns[1](nnx.relu(self.sns[2](z)))
        z = nnx.relu(self.bns[2](self.sns[3](z)))
        return z


class DFIV(nnx.Module):
    def __init__(self,phi,mu):
        self.phi = phi
        self.mu = mu

        self.V = nnx.Variable(None)
        self.u = nnx.Variable(None)

    def __call__(self,X):
        FX=self.phi(X)
        forecast = jnp.einsum("i,bi->b",FX,self.u.value)
        return forecast
