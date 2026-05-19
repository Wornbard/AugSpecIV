import logging
from functools import partial
from itertools import cycle
import os

import hydra
from hydra.utils import instantiate
from experiments.hydra_resolvers import register_custom_resolvers
from omegaconf import DictConfig
import jax
import numpy as np
from flax import nnx
import orbax.checkpoint as ocp
from torch.utils.data import DataLoader

from datasets.utils import IndexDataset, create_batch_collate_fn
from learning.utils import nan_in_module

jax.config.update("jax_enable_x64", True)
log = logging.getLogger(__name__)
checkpointer = None

def get_checkpointer():
    # create/checkpoint object inside the worker (not at import time)
    global checkpointer
    if checkpointer is None:
        checkpointer = ocp.StandardCheckpointer()
    return checkpointer

@partial(nnx.jit, static_argnames="loss")
def training_step(model, optimizer, loss, Z, X, Y):
    grad_fn = nnx.value_and_grad(loss, argnums=3)
    _, grad = grad_fn(Z, X, Y, model)
    optimizer.update(grad)
    return grad


def log_single_metric(step, metric, name, writer):
    if np.array(metric).size == 1:
        writer.add_scalar(name, np.array(metric), step)
        log.info(f"Step {step} : {name} : {np.array(metric,copy=False)} ")
    elif len(np.squeeze(np.array(metric)).shape) <= 2:  # then suppose it's an image
        writer.add_image(name, np.squeeze(np.array(metric)), step, dataformats="HW")
    else:
        log.warning(
            f"Metric writer got input of shape : {np.squeeze(np.array(metric)).shape}. Don't know how to process it."
        )


def process_metric_class(
    step, class_name, metric_arg_dict, metric_class, writer
):  # processes one metric class, say only the train ones
    metric_class.reset()
    metric_class.update(**metric_arg_dict)
    metric_vals = metric_class.compute()
    for key, value in metric_vals.items():
        if isinstance(value, dict):
            for k, v in value.items():
                name = f"{class_name}/{key}/{k}"
                log_single_metric(step, v, name, writer)
        else:  # assume it's a single thing to log then
            name = f"{class_name}/{key}"
            log_single_metric(step, value, name, writer)


def log_metrics(step, metric_arg_dict, data_dict, metrics, writer):
    log.info(f"Step {step} : logging metrics")
    for key, metric_class in metrics.items():
        if key in data_dict.keys():
            metric_arg_dict_local = {k: v for k, v in metric_arg_dict.items()}
            Z,X,Y = data_dict[key]
            metric_arg_dict_local["Z"] = Z
            metric_arg_dict_local["X"] = X
            metric_arg_dict_local["Y"] = Y
            process_metric_class(step, key, metric_arg_dict_local, metric_class, writer)
        else:
            log.warning(f"No data corresponding to metric key : {key}")


def checkpoint(step, model, checkpoint_dir):
    log.info(f"Step {step} : checkpointing")
    _, state = nnx.split(model)
    checkpointer.save(os.path.join(checkpoint_dir, f"step_{step}"), state)


def evaluation_step(
    step,
    model,
    data_dict,
    metrics,
    metric_arg_dict,
    writer,
    log_config,
    force_write=False,
):
    if force_write or (
        step > 0
        and metrics
        and writer
        and log_config.metric_freq
        and step % log_config.metric_freq == 0
    ):
        log_metrics(step, metric_arg_dict, data_dict, metrics, writer)
    if force_write or (
        step > 0
        and log_config.checkpoint_freq
        and step % log_config.checkpoint_freq == 0
    ):
        checkpoint(step, model, log_config.checkpoint_dir)


def training_loop(
    model, Z,X,Y, optimizer, loss, metrics, writer, log_config, train_config
):
    log.info("Beginning the training loop")
   
    Z_train_full,X_train_full,Y_train_full = Z[train_config.train_start_idx:train_config.train_stop_idx],X[train_config.train_start_idx:train_config.train_stop_idx],Y[train_config.train_start_idx:train_config.train_stop_idx]
    
    Z_test,X_test,Y_test = Z[train_config.test_start_idx:train_config.test_stop_idx],X[train_config.test_start_idx:train_config.test_stop_idx],Y[train_config.test_start_idx:train_config.test_stop_idx]

    zxy_train =IndexDataset(
       Z_train_full,X_train_full,Y_train_full
    )
    train_loader = DataLoader(
        zxy_train, batch_size=train_config.train_batch, collate_fn=create_batch_collate_fn(Z_train_full,X_train_full,Y_train_full)
    )
    
    step = 0
    for Z_train, X_train, Y_train in cycle(train_loader):
        
        grad = training_step(model, optimizer, loss, Z_train, X_train, Y_train)
        nan_counts = nan_in_module(model)
        data_dict = {
            "train_metrics": (Z_train, X_train, Y_train),
            "test_metrics": (Z_test, X_test, Y_test),
        }
        metric_arg_dict = {'model' : model, 'grad' : grad}
        
        if sum(nan_counts.values()) > 0:
            log.error(f"NaN counts in module : {nan_counts}")
            evaluation_step(step,model,data_dict,metrics,metric_arg_dict,writer,log_config,force_write=True)
            log.info("Stopping training early")
            break
        
        evaluation_step(step, model, data_dict, metrics,metric_arg_dict, writer, log_config)
        step += 1
        if step > train_config.train_steps:
            log.info("done")
            break
    
    checkpointer.wait_until_finished()


@hydra.main(
    version_base=None, config_path="experiments/config", config_name="dsprites_feature_perturbed"
)
def fit_ncp(cfg: DictConfig) -> None:
    
    log.info("Loading datasets")
    Z,X,Y= instantiate(cfg.dataset_zxy.data)
    log.info("Building the conditional mean model")
    cm_model = instantiate(cfg.cm_model.model)
    log.info("Building the training loss")
    loss = instantiate(cfg.loss)
    log.info("Building the optimizer")
    tx = instantiate(cfg.optimization.optimizer)
    optimizer = nnx.Optimizer(cm_model, tx)

    log.info("Building the metrics")
    try:
        metrics = instantiate(cfg.metrics)
    except Exception as e:
        log.warning(f"Failed to build metrics due to : {e}")
        metrics = None
        cfg.logging.metric_freq = None
    log.info("Building the summary writer")
    try:
        writer = instantiate(cfg.logging.writer)
    except Exception as e:
        log.warning(f"Failed to build writer due to : {e}")
        writer = None
    log.info("Creating the checkpointing location")
    try:
        ocp.test_utils.erase_and_create_empty(cfg.logging.checkpoint_dir)
    except Exception as e:
        log.warning(f"Failed to make checkpointing dir due to : {e}")
        cfg.logging.checkpoint_freq = None
        cfg.logging.checkpoint_dir = None
    cp = get_checkpointer()
    training_loop(
        cm_model,
        Z,
        X,
        Y,
        optimizer,
        loss,
        metrics,
        writer,
        cfg.logging,
        cfg.optimization.training,
    )

register_custom_resolvers()
if __name__ == "__main__":
    fit_ncp()
