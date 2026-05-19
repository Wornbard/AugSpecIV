from flax import nnx
import jax
from jax import numpy as jnp

is_param = lambda x: isinstance(x, nnx.Param)

def state_map_dict(state : nnx.State, fun : callable):
    fun_values = jax.tree.map(fun,state,is_leaf=is_param)
    leaf_names_values = jax.tree.flatten_with_path(fun_values,is_leaf=is_param)[0]
    
    make_name = lambda tree_dirs : ".".join([str(l).strip("'[],.") for l in tree_dirs[:-1]])
    names = [make_name(val[0]) for val in leaf_names_values]
    values = [(val[1]) for val in leaf_names_values]
    return  dict(zip(names,values))

def module_map_dict(model : nnx.Module, fun : callable):
    _,state=nnx.split(model)
    return state_map_dict(state, fun)

def nan_in_module(model:nnx.Module):
    return module_map_dict(model, lambda x: jnp.isnan(x).any())