import jax
from jax import numpy as jnp
from functools import reduce,partial

def full_pdf(zx,mu_functions,phi_functions,UZ,UX,singular_values): #missing a tractable normalisation term
    mz = jnp.array([f(zx[0]) for f in mu_functions])
    px = jnp.array([f(zx[1]) for f in phi_functions])
    umz = jnp.einsum("ij,j->i",UZ,mz)
    vpx = jnp.einsum("ij,j->i",UX,px)
    value = jnp.einsum("i,i,i->",singular_values,umz,vpx)+1
    return value
    
def max_pdf(UZ,UX,singular_values):
    return 1 +jnp.einsum("i->", singular_values * jnp.einsum("ij->i",jnp.abs(UZ)) * jnp.einsum("ij->i",jnp.abs(UX)))
    #assume mu,phi functions are <=1

def proposal_general(key):
    return jax.random.uniform(key,shape=(2,),minval=0,maxval=2*jnp.pi)

def prob_accept_general(zx,mu_functions,phi_functions,UZ,UX,singular_values):
    prob = full_pdf(zx,mu_functions,phi_functions,UZ,UX,singular_values)/(max_pdf(UZ,UX,singular_values))
    return prob

def rejection_sample_general(key,count,mu_functions,phi_functions,UZ,UX,singular_values):
    keys = jax.random.split(key,count+1)
    k1= keys[:count]
    k2= keys[-1]    
    proposals = jax.vmap(proposal_general)(k1)
    
    probabilities = jax.vmap(partial(prob_accept_general,mu_functions=mu_functions,phi_functions=phi_functions,UZ=UZ,UX=UX,singular_values=singular_values))(proposals)
    decisions = jax.random.bernoulli(k2,probabilities)
    return proposals,decisions

def sample_general(key,size,mu_functions,phi_functions,UZ,UX,singular_values):
    length = reduce(lambda x,y : x*y,size)
    accepted_len = 0
    accepted_samples=[]
    while accepted_len<length:
        key,_ = jax.random.split(key,2)
        p,d = rejection_sample_general(key,length,mu_functions,phi_functions,UZ,UX,singular_values)
        accepted_samples.append(p[d])
        accepted_len+=sum(d)
    return jnp.concatenate(accepted_samples)[:length].reshape((*size,2))
