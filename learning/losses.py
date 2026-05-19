from flax import nnx
import jax
import jax.numpy as jnp
from networks.features import Mu, Phi
from functools import partial
from optax.losses import softmax_cross_entropy


@partial(nnx.jit, static_argnames=["center"])
def cross_entropy_loss(Z,X,mu,phi,l,gamma = 1.0, center=False):
    FZ = mu(Z)
    FX = phi(X)
    if center:
        FZ = FZ - jnp.outer(jnp.ones(FZ.shape[0]), jnp.average(FZ, axis=0))
        FX = FX - jnp.outer(jnp.ones(FX.shape[0]), jnp.average(FX, axis=0))

    FZproducts = jnp.einsum("bz,zx->bx", FZ, l)
    products = jnp.einsum("ax,bx->ab", FZproducts, FX)
    products = products / gamma
    labels = jnp.eye(FZ.shape[0])
    loss = jnp.average(softmax_cross_entropy(products,labels))
    return loss

@nnx.jit    
def log_prob_loss(Z,X,mu,phi,l):
    FZ = mu(Z)
    FX = phi(X)
    FZproducts = jnp.einsum("bz,zx->bx", FZ, l)
    mean_prob = jnp.clip(jnp.average(jnp.einsum("bi,bi->b",FZproducts,FX)),min=1e-6)
    loss = jnp.log(mean_prob)**2
    return loss

@partial(nnx.jit, static_argnames=["center"])
def hs_loss(Z: jax.Array, X: jax.Array, mu: Mu, phi: Phi, l: jax.Array, center=False):
    assert Z.shape[0] == X.shape[0]
    FZ = mu(Z)
    FX = phi(X)
    if center:
        FZ = FZ - jnp.outer(jnp.ones(FZ.shape[0]), jnp.average(FZ, axis=0))
        FX = FX - jnp.outer(jnp.ones(FX.shape[0]), jnp.average(FX, axis=0))

    FZproducts = jnp.einsum("bz,zx->bx", FZ, l)

    products = jnp.einsum("ax,bx->ab", FZproducts, FX)

    b = Z.shape[0]
    loss = (
        1
        / (b * (b - 1))
        * (
            jnp.einsum("ab->", products**2)
            - jnp.einsum("aa->", products**2)
            - 2 * (b - 1) * jnp.einsum("aa->", products)
        )
    )
    return loss


def hs_model_loss(Z, X, model, center):
    return hs_loss(Z, X, model.mu.model.phi, model.linear.l(), center)

@nnx.jit
def regression_cov_loss(Z,Y,mu,a,delta=1.0):
    assert Y.shape[0] == Z.shape[0]
    b=Z.shape[0]
    FZ = mu(Z)
    ZY_cov = jnp.einsum("bi,bj->i",FZ,Y)/b
    Z_cov= jnp.einsum("bi,bj->ij",FZ,FZ)/b
    cov_term = -2 * jnp.einsum("i,i->",a,ZY_cov)
    norm_term = jnp.einsum("i,ij,j->",a,Z_cov,a)
    return delta * cov_term + norm_term

def regression_cov_model_loss(Z,Y,model,delta=1.0):
    return regression_cov_loss(Z,Y,model.mu,model.a,delta)

@partial(nnx.jit,static_argnames=['fY'])
def regression_cov_feature_loss(Z,Y,mu,a,fY,delta):
    FY = fY(Y)
    FZ = mu(Z)
    delta = delta.flatten()
    assert delta.shape[0]==FY.shape[1]
    assert FY.shape[0]== FZ.shape[0]
    assert a.shape[0]==FZ.shape[1]
    assert a.shape[1]==FY.shape[1]
    b=Z.shape[0]
    k=FY.shape[0]
   
    ZY_cov = jnp.einsum("bi,bj->ij",FZ,FY)/b
    Z_cov = jnp.einsum("bi,bj->ij",FZ,FZ)/b
    cov_terms = -2 * jnp.einsum("ij,ij,j->j",a,ZY_cov,delta)
    norm_terms = jnp.einsum("ik,ij,jk->k",a,Z_cov,a)
    return jnp.einsum("j->",cov_terms)+jnp.einsum("j->",norm_terms)

def regression_cov_feature_model_loss(Z,Y,model,delta):#this requires the model to store a dim-k a and the feature map
    return regression_cov_feature_loss(Z,Y,model.mu,model.a,model.fY,delta)


@partial(nnx.jit, static_argnames=["center"])
def onb_loss(
    Z: jax.Array, X: jax.Array, mu: Mu, phi: Phi, center=False
):  # "orthonormalising regulariser"
    assert Z.shape[0] == X.shape[0]
    b = Z.shape[0]

    FZ = mu(Z)
    FX = phi(X)
    if center:
        FZ = FZ - jnp.outer(jnp.ones(FZ.shape[0]), jnp.average(FZ, axis=0))
        FX = FX - jnp.outer(jnp.ones(FX.shape[0]), jnp.average(FX, axis=0))
    FXcov = (1 / phi.dims[-1]) * jnp.einsum(
        "ij->", ((1 / b) * jnp.einsum("bi,bj->ij", FX, FX) - jnp.eye(FX.shape[1])) ** 2
    )
    FZcov = (1 / mu.dims[-1]) * jnp.einsum(
        "ij->", ((1 / b) * jnp.einsum("bi,bj->ij", FZ, FZ) - jnp.eye(FZ.shape[1])) ** 2
    )
    FXnorm = (1 / phi.dims[-1]) * jnp.einsum("bi->", FX**2) * (1 / b)
    FZnorm = (1 / mu.dims[-1]) * jnp.einsum("bi->", FZ**2) * (1 / b)
    #Compared to the NCP paper, we divide the terms above by the corresponding feature dimensions.
    #The hope is that it makes it easier to decouple tuning gamma and the feature shapes
    return FXcov + FZcov + 2 * FXnorm + 2 * FZnorm


def onb_model_loss(Z, X, model, center):
    return onb_loss(Z, X, model.mu, model.phi, center)

def feature_l2(feature):
    losses=[]
    for l in feature.layers:
        losses.append(jnp.average(l.kernel**2))
    return jnp.array(losses)

@partial(nnx.jit, static_argnames=["center"])
def ncp_loss(
    Z: jax.Array,
    X: jax.Array,
    mu: Mu,
    phi: Mu,
    l: jax.Array,
    gamma: float,
    center=False,
    mu_l2_weights: list = None,
    phi_l2_weights: list = None
):  # loss used in the NCP paper
    hs = hs_loss(Z, X, mu, phi, l, center)
    on = gamma * onb_loss(Z, X, mu, phi, center)
    
    if mu_l2_weights is not None:
        mu_l2 = jnp.sum(feature_l2(mu)*jnp.array(mu_l2_weights))
    else:
        mu_l2 = 0
    if phi_l2_weights is not None:
        phi_l2 = jnp.sum(feature_l2(phi)*jnp.array(phi_l2_weights))
    else:
        phi_l2 = 0
    return hs + on + mu_l2 + phi_l2


def ncp_model_loss(Z, X, cm_model, gamma, center=False,mu_l2_weights=None,phi_l2_weights=None):
    return ncp_loss(Z, X, cm_model.mu, cm_model.phi, cm_model.linear.l(), gamma, center,mu_l2_weights,phi_l2_weights)

@partial(nnx.jit,static_argnames=['center'])
def regression_loss(
    Z : jax.Array,
    X : jax.Array,
    Y : jax.Array,
    mu : Mu,
    phi : Phi,
    l : jax.Array,
    a : jax.Array,
    onb_weight : float = 0.0,
    reg_weight : float = 1.0,
    reg_delta : float = 0.0,
    center : bool = False
):
    hs = hs_loss(Z, X, mu, phi, l, center)
    on = onb_weight * onb_loss(Z, X, mu, phi, center)
    reg = reg_weight * regression_cov_loss(Z,Y,mu,a,reg_delta)
    return hs + on + reg

def regression_model_loss(Z,X,Y,perturbed_model,onb_weight=0.0,reg_weight=1.0,reg_delta=0.0,center=False):
    return regression_loss(Z,X,Y,perturbed_model.mu,perturbed_model.phi,perturbed_model.linear.l(),perturbed_model.a.value,onb_weight,reg_weight,reg_delta,center)

@partial(nnx.jit,static_argnames=['center','fY'])
def regression_feature_loss(
    Z : jax.Array,
    X : jax.Array,
    Y : jax.Array,
    mu : Mu,
    phi : Phi,
    fY : callable,
    l : jax.Array,
    a : jax.Array,
    reg_delta : jax.Array,
    onb_weight : float = 0.0,
    reg_weight : float = 1.0,
    center : bool = False
):
    hs = hs_loss(Z, X, mu, phi, l, center)
    on = onb_weight * onb_loss(Z, X, mu, phi, center)
    reg = reg_weight * regression_cov_feature_loss(Z,Y,mu,a,fY,reg_delta)
    return hs + on + reg

def regression_feature_model_loss(Z,X,Y,perturbed_feature_model,reg_delta,onb_weight=0.0,reg_weight=1.0,center=False):
    return regression_feature_loss(Z,X,Y,perturbed_feature_model.mu,perturbed_feature_model.phi,perturbed_feature_model.fY,perturbed_feature_model.linear.l(),perturbed_feature_model.a.value,reg_delta,onb_weight,reg_weight,center)


#functions related to DFIV below

def Vhat(Z,X,mu,phi,lam_1):
    b=Z.shape[0]
    assert X.shape[0]==b
    FZ=mu(Z)
    FX=phi(X)
    cov_XZ = (1/b)*jnp.einsum("bi,bj->ij",FX,FZ)
    cov_Z = 1/b * jnp.einsum("bi,bj->ij",FZ,FZ)
    V = cov_XZ@jnp.linalg.inv(cov_Z+b*lam_1*jnp.eye(cov_Z.shape[0]))
    return V

def uhat(Z,Y,V,mu,lam_2):
    b=Z.shape[0]
    assert Y.shape[0]==b
    FZ = mu(Z)
    FhatX = jnp.einsum("ij,bj->bi",V,FZ)
    cov_FXY = (1/b)*jnp.einsum("bi,bj->ij",FhatX,Y)
    cov_FX = (1/b) *jnp.einsum("bi,bj->ij",FhatX,FhatX)
    u = jnp.linalg.inv(cov_FX+b*lam_2*jnp.eye(cov_FX.shape[0]))@cov_FXY
    return u.flatten()

@nnx.jit
def stage_one_loss(Z,X,model,lam_1):
    mu = model.mu
    phi = model.phi
    b=Z.shape[0]
    assert X.shape[0]==b
    FZ=mu(Z)
    FX=phi(X)
    V = Vhat(Z,X,mu,phi,lam_1)
    loss = (1/b) * jnp.einsum("ij->", (FX-jnp.einsum("ij,bj->bi",V,FZ))**2) + lam_1*jnp.einsum("ij->",V**2)
    return loss

@nnx.jit
def stage_two_loss(Z1,X1,Z2,Y2,model,lam_1,lam_2):
    mu = model.mu
    phi = model.phi
    V = Vhat(Z1,X1,mu,phi,lam_1)
    b=Z2.shape[0]
    assert Y2.shape[0]==b
    FZ=mu(Z2)
    FhatX = jnp.einsum("ij,bj->bi",V,FZ)
    cov_FXY = (1/b)*jnp.einsum("bi,bj->ij",FhatX,Y2)
    cov_FX = (1/b) *jnp.einsum("bi,bj->ij",FhatX,FhatX)
    u = jnp.linalg.inv(cov_FX+b*lam_2*jnp.eye(cov_FX.shape[0]))@cov_FXY
    u = u.flatten()
    loss = (1/b) * jnp.einsum("b->",(Y2.flatten()-jnp.einsum("i,bi->b",u,FhatX))**2) + lam_2*jnp.einsum("i->",u**2)
    return loss

@nnx.jit
def model_stage_one_loss(Z,X,model,lam_1):
    b=Z.shape[0]
    assert X.shape[0]==b
    FZ=model.mu(Z)
    FX=model.phi(X)
    V=model.V.value
    loss = (1/b) * jnp.einsum("ij->", (FX-jnp.einsum("ij,bj->bi",V,FZ))**2) + lam_1*jnp.einsum("ij->",V**2)
    return loss

@nnx.jit
def model_stage_two_loss(Z,Y,model,lam_2):
    b=Z.shape[0]
    assert Y.shape[0]==b
    u=model.u.value
    V=model.V.value
    FZ = model.mu(Z)
    FhatX = jnp.einsum("ij,bj->bi",V,FZ)
    loss = (1/b) * jnp.einsum("b->",(Y.flatten()-jnp.einsum("i,bi->b",u,FhatX))**2) + lam_2*jnp.einsum("i->",u**2)
    return loss