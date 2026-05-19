import jax
from flax import nnx
import optax
from jax import numpy as jnp

is_param = lambda x: isinstance(x, nnx.Param)

def submodule_optimizers(model, optimizer_dict):
    # takes a dict of entries that look like "param name" : optimizer, and a model which contains these parameters (an no others)
    # returns a model-shaped pytree which specifies where each optimizer should be applied
    _, params,_ = nnx.split(model, nnx.Param,...)
    param_label_values = [
        k[0].key for k, _ in jax.tree.flatten_with_path(params, is_leaf=is_param)[0]
    ]
    assert set(param_label_values)==(set(optimizer_dict.keys()))
    param_labels = jax.tree.unflatten(
        jax.tree.structure(params, is_leaf=is_param), param_label_values
    )
    joint_optimizer = optax.multi_transform(optimizer_dict, param_labels=param_labels)
    return joint_optimizer


def on_off_scheduler(scheduler : callable, on_lr : callable, off_lr : callable) -> callable :
    return lambda step : jnp.where(scheduler(step),on_lr(step),off_lr(step))

def constant_function(c):
    return lambda x : c

def periodic_scheduler(period_count, period_residue, period_len, on_lr, off_lr=0.0) :
    assert period_residue>=0 and period_residue<period_count
    if not callable(on_lr):
        on_lr = constant_function(on_lr)
    if not callable(off_lr):
        off_lr = constant_function(off_lr)
    return on_off_scheduler(lambda step : (step//period_len)%period_count==period_residue,on_lr,off_lr)


