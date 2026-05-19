from flax import nnx
from learning.losses import hs_loss, cross_entropy_loss, onb_loss, regression_cov_feature_loss,regression_cov_loss,model_stage_one_loss,model_stage_two_loss
from learning.utils import state_map_dict,module_map_dict
import jax.numpy as jnp

class CE_metric(nnx.metrics.Metric):
    def __init__(self,gamma = 1.0, center=True):
        self.Z = nnx.Variable(None)
        self.X = nnx.Variable(None)
        self.cm_model = None
        self.gamma = gamma
        self.center=center
        
    def compute(self):
        return cross_entropy_loss(
            self.Z,
            self.X,
            self.cm_model.mu,
            self.cm_model.phi,
            self.cm_model.linear.l(),
            self.gamma,
            self.center
        )
    
    def update(self, Z, X, model,**kwargs):
       
        self.Z.value = Z
        self.X.value = X
        self.cm_model = model

    def reset(self):
        self.Z.value = None
        self.X.value = None
        self.cm_model = None

class HS_metric(nnx.metrics.Metric):
    def __init__(self,center=True):
        self.Z = nnx.Variable(None)
        self.X = nnx.Variable(None)
        self.cm_model = None
        self.center=center
    
    def compute(self):
        return hs_loss(
            self.Z,
            self.X,
            self.cm_model.mu,
            self.cm_model.phi,
            self.cm_model.linear.l(),
            self.center
        )

    def update(self, Z, X, model,**kwargs):
        self.Z.value = Z
        self.X.value = X
        self.cm_model = model

    def reset(self):
        self.Z.value = None
        self.X.value = None
        self.cm_model = None


class ONB_metric(nnx.metrics.Metric):
    def __init__(self,center=True):
        self.Z = nnx.Variable(None)
        self.X = nnx.Variable(None)
        self.cm_model = None
        self.center=center
        
    def compute(self):
        return onb_loss(self.Z, self.X, self.cm_model.mu, self.cm_model.phi, self.center)

    def update(self, Z, X , model, **kwargs):
        self.Z.value = Z
        self.X.value = X
        self.cm_model = model

    def reset(self):
        self.Z.value = None
        self.X.value = None
        self.cm_model = None

class Reg_metric(nnx.metrics.Metric):
    def __init__(self):
        self.Z = nnx.Variable(None)
        self.Y = nnx.Variable(None)
        self.cm_model = None

    def compute(self):
        return regression_cov_loss(self.Z,self.Y,self.cm_model.mu,self.cm_model.a)
    
    def update(self, Z, Y, model, **kwargs):
        self.Z.value = Z
        self.Y.value = Y
        self.cm_model = model

    def reset(self):
        self.Z.value=None
        self.Y.value=None
        self.cm_model=None

class Reg_feature_metric(nnx.metrics.Metric):
    def __init__(self):
        self.Z = nnx.Variable(None)
        self.Y = nnx.Variable(None)
        self.cm_model = None

    def compute(self):
        return regression_cov_feature_loss(self.Z,self.Y,self.cm_model.mu,self.cm_model.a,self.cm_model.fY,delta=jnp.full(self.cm_model.a.shape[1],fill_value=1.0))
    
    def update(self, Z, Y, model, **kwargs):
        self.Z.value = Z
        self.Y.value = Y
        self.cm_model = model

    def reset(self):
        self.Z.value=None
        self.Y.value=None
        self.cm_model=None


class LinearLayerExtractor(nnx.metrics.Metric):
    def __init__(self):
        self.cm_model = None

    def compute(self):
        return self.cm_model.linear.l()

    def update(self,model,**kwargs):
        self.cm_model = model

    def reset(self):
        self.cm_model = None


class GradSquaredNorms(nnx.metrics.Metric):
    def __init__(self):
        self.grad = None

    def compute(self):
        return state_map_dict(self.grad,lambda x : jnp.average(x**2))

    def reset(self):
        self.grad = None

    def update(self,grad,**kwargs):
        self.grad = grad


class ModelSquaredNorms(nnx.metrics.Metric):
    def __init__(self):
        self.cm_model = None

    def compute(self):
        return module_map_dict(self.cm_model,lambda x : jnp.average(x**2))

    def update(self,model,**kwargs):
        self.cm_model = model

    def reset(self):
        self.cm_model = None

class StageOneLoss(nnx.metrics.Metric):
    def __init__(self,lam_1):
        self.dfiv_model = None
        self.Z = nnx.Variable(None)
        self.X = nnx.Variable(None)
        self.lam_1 = lam_1
    def compute(self):
        return model_stage_one_loss(self.Z.value,self.X.value,self.dfiv_model,self.lam_1)
    
    def update(self, Z, X, dfiv_model, **kwargs):
        self.Z.value = Z
        self.X.value = X
        self.dfiv_model = dfiv_model

    def reset(self):
        self.dfiv_model = None
        self.Z.value = None
        self.X.value = None


class StageTwoLoss(nnx.metrics.Metric):
    def __init__(self,lam_2):
        self.dfiv_model = None
        self.Z = nnx.Variable(None)
        self.X = nnx.Variable(None)
        self.Y = nnx.Variable(None)
        self.lam_2 = lam_2

    def compute(self):
        return model_stage_two_loss(self.Z.value,self.Y.value,self.dfiv_model,self.lam_2)

    def update(self, Z, Y, dfiv_model, **kwargs):
        self.Z.value = Z
        self.Y.value = Y
        self.dfiv_model = dfiv_model
    def reset(self):
        self.cm_model = None
        self.Z.value = None
        self.Y.value = None

