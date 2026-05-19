from flax import nnx
import jax
import jax.numpy as jnp
from tqdm import tqdm 

def gaussian_kernel(x1,x2,sigma):
    assert x1.shape==x2.shape and x1.shape==sigma.shape 
    return jnp.exp(-jnp.einsum("i->",((x1-x2)/sigma)**2))

def laplace_kernel(x1,x2,sigma):
    assert x1.shape==x2.shape and x1.shape==sigma.shape 
    return jnp.exp(-jnp.einsum("i->",jnp.abs((x1-x2)/sigma)))

def select_robust_min(arr,improvement_fraction):
    argmin=0
    local_min=arr[0]
    for i in range(1,len(arr)):
        if arr[i]/local_min < improvement_fraction:
            argmin=i
            local_min=arr[i]
    return argmin,local_min

v_gaussian_ker = jax.jit(jax.vmap(jax.vmap(gaussian_kernel,in_axes=(None,0,None)),in_axes=(0,None,None)))
v_laplace_ker = jax.jit(jax.vmap(jax.vmap(laplace_kernel,in_axes=(None,0,None)),in_axes=(0,None,None)))

class KIV(nnx.Module):
    def __init__(self,kx=v_gaussian_ker,kz=v_gaussian_ker):
        self.lambda1= nnx.Variable(None)
        self.lambda2= nnx.Variable(None)
        self.KXX = nnx.Variable(None)
        self.KZZ = nnx.Variable(None)
        self.KZz = nnx.Variable(None)
        self.KXx = nnx.Variable(None)
        self.ker_x=kx
        self.ker_z=kz
        self.sigma_x = nnx.Variable(1.0)
        self.sigma_z = nnx.Variable(1.0)
        self.W = nnx.Variable(None)
        self.X1 = nnx.Variable(None)
        self.alpha = nnx.Variable(None)
        self.lam1=nnx.Variable(None)
        self.lam2=nnx.Variable(None)

    def stage_1_tuning(self,KX1X1,KX1X2,KZ1Z1,KZ1Z2,lambda_arr,improvement_fraction=1.0,save_mem=False):
        N = KX1X1.shape[0]
       
        if not save_mem:
            gamma_array = jax.vmap(lambda lam : jnp.linalg.solve(KZ1Z1 + N * lam * jnp.eye(N), KZ1Z2))(lambda_arr)
        else:
            gamma_array = jnp.array([jnp.linalg.solve(KZ1Z1 + N * lam * jnp.eye(N), KZ1Z2) for lam in lambda_arr])
        scores = jnp.nan_to_num(jax.vmap(lambda gamma : jnp.trace(gamma.T.dot(KX1X1.dot(gamma)) - 2 * KX1X2.T.dot(gamma)))(gamma_array),nan=jnp.inf)
        min_idx,_ = select_robust_min(scores,improvement_fraction=improvement_fraction)
        
        return lambda_arr[min_idx],gamma_array[min_idx]
    
    def stage_2_tuning(self,W,KX1X1,Y1,Y2,lambda_arr,improvement_fraction=1.0,save_mem=False):
        M = W.shape[1]
        b = W.dot(Y2)
        A = W.dot(W.T)
        if not save_mem:
            alpha_array = jax.vmap(lambda lam : jnp.linalg.solve(A+M*lam*KX1X1,b))(lambda_arr)
            scores = jnp.nan_to_num(jax.vmap(lambda alpha : jnp.linalg.norm(Y1-KX1X1.dot(alpha)))(alpha_array),nan=jnp.inf)
        else:
            alpha_array = jnp.array([jnp.linalg.solve(A+M*lam*KX1X1,b) for lam in lambda_arr])
            scores = jnp.nan_to_num(jnp.array([jnp.linalg.norm(Y1-KX1X1.dot(alpha)) for alpha in alpha_array]),nan=jnp.inf)
        min_idx,_ = select_robust_min(scores,improvement_fraction=improvement_fraction)
        return lambda_arr[min_idx],alpha_array[min_idx]
        
    def compute_median(self,sample):
        s0=jnp.expand_dims(sample,0)
        s1=jnp.expand_dims(sample,1)
        medians=[]
        for i in tqdm(range(s0.shape[-1])):
            median=jnp.median(jnp.abs(s0[:,:,i]-s1[:,:,i]))
            medians.append(median)
        medians= jnp.array(medians)
        return medians
        
    
    def tsls(self,Z1,X1,Y1,Z2,X2,Y2,lam1=0.0,lam2=0.0,improvement_s1=1.0,improvement_s2=1.0,save_mem=False):
        assert X1.shape[0]==Z1.shape[0]
        assert X2.shape[0]==Z2.shape[0]
        self.X1=X1
        n=X1.shape[0]
        m=X2.shape[0]
        assert self.sigma_x.shape == X1.shape[1:]
        assert self.sigma_z.shape == Z1.shape[1:]
        assert X1.shape[1:]==X2.shape[1:] and Z1.shape[1:]==Z2.shape[1:]
        self.KXX.value = self.ker_x(X1,X1,self.sigma_x)
        self.KZZ.value = self.ker_z(Z1,Z1,self.sigma_z)
        self.KXx.value = self.ker_x(X1,X2,self.sigma_x)
        self.KZz.value = self.ker_z(Z1,Z2,self.sigma_z)
        if not isinstance(lam1,float):
            # print("tuning lam1")
            lam1, gamma = self.stage_1_tuning(self.KXX.value,self.KXx.value,self.KZZ.value,self.KZz.value,lam1,improvement_fraction=improvement_s1,save_mem=save_mem)
        else:
            gamma = jnp.linalg.solve(self.KZZ.value+lam1*n*jnp.eye(n),self.KZz.value)
        self.W.value = self.KXX.value.dot(gamma)
        self.lam1.value=lam1
        if not isinstance(lam2,float):
            # print("tuning lam2")
            lam2, self.alpha.value = self.stage_2_tuning(self.W.value,self.KXX.value,Y1,Y2,lam2,improvement_fraction=improvement_s2,save_mem=save_mem)
            
            self.alpha.value=jnp.squeeze(self.alpha.value)
        else:
            self.alpha.value = jnp.squeeze(jnp.linalg.solve(self.W.value.dot(self.W.value.T)+m*lam2*self.KXX,self.W.value.dot(Y2)))
        self.lam2.value=lam2
   
    def __call__(self,x):
        KXx=self.ker_x(self.X1,x,self.sigma_x)
        
        return jnp.einsum("i,ib->b",self.alpha.value,KXx)
    
    
