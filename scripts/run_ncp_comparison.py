import argparse
import copy
import csv
import itertools
import json
import math
import shutil
import sys
from functools import partial
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import optax
import pandas as pd
import yaml
from flax import nnx
from tqdm.auto import trange

from datasets.utils import load_saved_ZX
from evaluation.alignment import perturbed_whitening_alignment
from evaluation.iv import make_h0, sample_normal_noise, validated_tsls, validated_tsls_grid
from networks.features import (
    ConditionalMeanSVD,
    FixedIdentityDiagonalLayer,
    GeneralLayer,
    MuOscillatory,
    PerturbedCM,
    PhiOscillatory,
)

try:
    import orbax.checkpoint as ocp
except Exception:
    ocp = None


class NullWriter:
    def add_scalar(self, *args, **kwargs):
        pass

    def flush(self):
        pass

    def close(self):
        pass


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path) as f:
        return yaml.safe_load(f)


def repo_root() -> Path:
    return REPO_ROOT


def resolve_repo_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else repo_root() / path


def sanitize(value: Any) -> str:
    return str(value).replace(".", "p").replace("-", "m")


def tsls_improvement_fractions(cfg: dict[str, Any]) -> list[float]:
    tsls_cfg = cfg["tsls"]
    fractions = tsls_cfg.get("improvement_fractions")
    if fractions is None:
        fractions = [tsls_cfg.get("improvement_fraction", 1.0)]
    fractions = [float(fraction) for fraction in fractions]
    if not fractions:
        raise ValueError("tsls.improvement_fractions must contain at least one value.")
    return fractions


def tsls_selectors(cfg: dict[str, Any]) -> list[str]:
    tsls_cfg = cfg["tsls"]
    selectors = tsls_cfg.get("selectors")
    if selectors is None:
        selector = tsls_cfg.get("selector")
        selectors = ["stagewise_robust"] if selector is None else [selector]
    selector_aliases = {
        "stagewise": "stagewise_robust",
        "stagewise_robust": "stagewise_robust",
        "robust_stagewise": "stagewise_robust",
        "validated_stagewise": "stagewise_robust",
        "joint_grid": "joint_grid",
        "joint_grid_cv": "joint_grid",
        "joint_cv_grid": "joint_grid",
        "grid": "joint_grid",
    }
    normalized = []
    for selector in selectors:
        key = str(selector).lower()
        if key not in selector_aliases:
            raise ValueError(
                "tsls.selectors may contain only stagewise_robust or joint_grid "
                f"(got {selector!r})."
            )
        normalized.append(selector_aliases[key])
    if not normalized:
        raise ValueError("tsls.selectors must contain at least one selector.")
    return list(dict.fromkeys(normalized))


def prediction_key(model_name: str, improvement_fraction: float | None, tsls_selector: str = "stagewise_robust") -> str:
    if tsls_selector == "stagewise_robust":
        if improvement_fraction is None:
            raise ValueError("stagewise_robust predictions require an improvement_fraction.")
        return f"{model_name}_ifrac_{sanitize(improvement_fraction)}"
    return f"{model_name}_selector_{sanitize(tsls_selector)}"


def linear_layer_kind(cfg: dict[str, Any]) -> str:
    return str(cfg.get("model", {}).get("linear_layer", "general")).lower()


def uses_fixed_identity_linear(cfg: dict[str, Any]) -> bool:
    return linear_layer_kind(cfg) in {"fixed_identity", "fixed_identity_diagonal", "identity_diagonal"}


def alignment_enabled(cfg: dict[str, Any]) -> bool:
    acfg = cfg.get("alignment", {})
    enabled = acfg.get("enabled")
    if enabled is None:
        return uses_fixed_identity_linear(cfg)
    return bool(enabled)


def setting_tag(setting: dict[str, Any]) -> str:
    parts = [f"svs_{sanitize(setting['svs'])}", f"cminmax_{sanitize(setting['cmin_max'])}"]
    if "joint_reg_delta" in setting:
        parts.append(f"jdelta_{sanitize(setting['joint_reg_delta'])}")
    if "seed" in setting:
        parts.append(f"seed_{sanitize(setting['seed'])}")
    return "_".join(parts)


def settings_from_config(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    axes = [
        ("svs", [float(x) for x in cfg["sweep"]["svs"]]),
        ("cmin_max", [float(x) for x in cfg["sweep"]["cmin_max"]]),
    ]
    for key, cast in (("joint_reg_delta", float), ("seed", int)):
        value = cfg["training"].get(key)
        if isinstance(value, list):
            if not value:
                raise ValueError(f"training.{key} must not be an empty list.")
            axes.append((key, [cast(x) for x in value]))

    keys = [key for key, _ in axes]
    value_lists = [values for _, values in axes]
    return [dict(zip(keys, values)) for values in itertools.product(*value_lists)]


def config_for_setting(cfg: dict[str, Any], setting: dict[str, Any]) -> dict[str, Any]:
    setting_cfg = copy.deepcopy(cfg)
    for key in ("joint_reg_delta", "seed"):
        if key in setting:
            setting_cfg["training"][key] = setting[key]
    return setting_cfg


def prepare_run_dir(cfg: dict[str, Any]) -> Path:
    run_dir = resolve_repo_path(cfg["run"]["run_dir"])
    (run_dir / "settings").mkdir(parents=True, exist_ok=True)
    settings = settings_from_config(cfg)
    setting_keys = ["svs", "cmin_max"] + [
        key for key in ("joint_reg_delta", "seed") if any(key in setting for setting in settings)
    ]
    with open(run_dir / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    with open(run_dir / "settings.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["task_id", *setting_keys, "tag"])
        writer.writeheader()
        for task_id, setting in enumerate(settings):
            row = {"task_id": task_id, **{key: setting.get(key) for key in setting_keys}, "tag": setting_tag(setting)}
            writer.writerow(row)
    return run_dir


def make_writer(enabled: bool, log_dir: Path):
    if not enabled:
        return NullWriter()
    try:
        from torch.utils.tensorboard import SummaryWriter
    except Exception as exc:
        print(f"TensorBoard logging disabled because SummaryWriter failed to import: {exc}")
        return NullWriter()
    log_dir.mkdir(parents=True, exist_ok=True)
    return SummaryWriter(str(log_dir))


def mse(y, yhat):
    return float(jnp.mean((y.reshape(-1) - yhat.reshape(-1)) ** 2))


def r2(y, yhat):
    y = y.reshape(-1)
    yhat = yhat.reshape(-1)
    denom = jnp.maximum(jnp.sum((y - y.mean()) ** 2), 1e-12)
    return float(1.0 - jnp.sum((y - yhat) ** 2) / denom)


def make_model(cfg: dict[str, Any], seed: int):
    feature_num = int(cfg["model"]["feature_num"])
    dims = list(cfg["model"]["dims"]) + [feature_num]
    stds = list(cfg["model"]["stds"])
    mu = MuOscillatory(
        1,
        rngs=nnx.Rngs(seed),
        dims=dims,
        stds=stds,
        bias=False,
        activations=["osc", "gelu"],
    )
    phi = PhiOscillatory(
        1,
        rngs=nnx.Rngs(seed + 1),
        dims=dims,
        stds=stds,
        bias=False,
        activations=["osc", "gelu"],
    )
    linear_kind = linear_layer_kind(cfg)
    if linear_kind in {"general", "learned_general"}:
        linear = GeneralLayer(feature_num, feature_num, rngs=nnx.Rngs(seed + 2), weights=jnp.eye(feature_num))
    elif linear_kind in {"fixed_identity", "fixed_identity_diagonal", "identity_diagonal"}:
        linear = FixedIdentityDiagonalLayer(feature_num)
    else:
        raise ValueError(
            "model.linear_layer must be one of general, learned_general, "
            "fixed_identity, fixed_identity_diagonal, or identity_diagonal."
        )
    return PerturbedCM(phi, mu, linear, jnp.zeros((feature_num,)))


def make_optimizer(model, mu_lr, phi_lr, linear_lr, a_lr, grad_clip_norm=None):
    _, params, _ = nnx.split(model, nnx.Param, ...)
    is_param = lambda x: isinstance(x, nnx.Param)
    labels = [p[0].key for p, _ in jax.tree.flatten_with_path(params, is_leaf=is_param)[0]]
    labels = jax.tree.unflatten(jax.tree.structure(params, is_leaf=is_param), labels)
    tx = optax.multi_transform(
        {
            "mu": optax.adam(mu_lr),
            "phi": optax.adam(phi_lr),
            "linear": optax.adam(linear_lr),
            "a": optax.adam(a_lr),
        },
        labels,
    )
    if grad_clip_norm is not None and float(grad_clip_norm) > 0:
        tx = optax.chain(optax.clip_by_global_norm(float(grad_clip_norm)), tx)
    return nnx.Optimizer(model, tx)


def hs_loss(FZ, FX, L):
    FZL = jnp.einsum("bz,zx->bx", FZ, L)
    products = jnp.einsum("ax,bx->ab", FZL, FX)
    b = FZ.shape[0]
    return (
        jnp.sum(products**2)
        - jnp.sum(jnp.diag(products) ** 2)
        - 2 * (b - 1) * jnp.trace(products)
    ) / (b * (b - 1))


def regression_loss(FZ, Y, a, delta):
    cov_zy = jnp.einsum("bi,bj->i", FZ, Y) / FZ.shape[0]
    cov_z = jnp.einsum("bi,bj->ij", FZ, FZ) / FZ.shape[0]
    return delta * (-2 * jnp.dot(a, cov_zy)) + a @ cov_z @ a


def ortho_loss(F):
    cov = F.T @ F / F.shape[0]
    return jnp.mean((cov - jnp.eye(F.shape[1])) ** 2)


def make_joint_loss(cfg):
    tcfg = cfg["training"]
    reg_delta = float(tcfg["joint_reg_delta"])
    reg_weight = float(tcfg["joint_reg_weight"])
    ortho_weight = float(tcfg["ortho_weight"])

    def loss(model, Z, X, Y):
        FZ, FX = model.mu(Z), model.phi(X)
        return (
            hs_loss(FZ, FX, model.linear.l())
            + reg_weight * regression_loss(FZ, Y, model.a.value, reg_delta)
            + ortho_weight * (ortho_loss(FZ) + ortho_loss(FX))
        )

    return loss


def make_speciv_loss(cfg):
    ortho_weight = float(cfg["training"]["ortho_weight"])

    def loss(model, Z, X, Y):
        del Y
        FZ, FX = model.mu(Z), model.phi(X)
        return hs_loss(FZ, FX, model.linear.l()) + ortho_weight * (ortho_loss(FZ) + ortho_loss(FX))

    return loss


def make_z_loss(cfg):
    delta = float(cfg["training"]["stage1_reg_delta"])
    ortho_weight = float(cfg["training"]["ortho_weight"])

    def loss(model, Z, X, Y):
        del X
        FZ = model.mu(Z)
        return regression_loss(FZ, Y, model.a.value, delta) + ortho_weight * ortho_loss(FZ)

    return loss


def make_x_match_loss(cfg):
    ortho_weight = float(cfg["training"]["ortho_weight"])

    def loss(model, FZ_target, X):
        FX = model.phi(X)
        return jnp.mean((FX - FZ_target) ** 2) + ortho_weight * ortho_loss(FX)

    return loss


@partial(nnx.jit, static_argnames=("loss_fn",))
def train_step_zxy(model, optimizer, loss_fn, Z, X, Y):
    value, grad = nnx.value_and_grad(loss_fn)(model, Z, X, Y)
    optimizer.update(grad)
    return value


@partial(nnx.jit, static_argnames=("loss_fn",))
def train_step_fzx(model, optimizer, loss_fn, FZ, X):
    value, grad = nnx.value_and_grad(loss_fn)(model, FZ, X)
    optimizer.update(grad)
    return value


def loss_jump(prev_loss: float, current_loss: float, tcfg: dict[str, Any]) -> bool:
    if not math.isfinite(current_loss):
        return True
    allowed = max(float(tcfg["loss_jump_abs"]), float(tcfg["loss_jump_rel"]) * max(abs(prev_loss), 1e-8))
    return current_loss - prev_loss > allowed


def should_stop(history: list[dict[str, Any]], current_step: int, current_loss: float, tcfg: dict[str, Any]) -> bool:
    old_rows = [row for row in history if row["step"] <= current_step - int(tcfg["early_stop_tol"])]
    if not old_rows:
        return False
    past_loss = float(old_rows[-1]["train_loss"])
    improvement = (past_loss - current_loss) / max(abs(past_loss), 1e-8)
    return improvement < float(tcfg["early_stop_min_drop"])


def add_history_row(history, label, phase, step, train_loss, jumped, best_step, best_loss):
    history.append(
        {
            "model": label,
            "phase": phase,
            "step": int(step),
            "train_loss": float(train_loss),
            "loss_jump": bool(jumped),
            "best_step": None if best_step is None else int(best_step),
            "best_train_loss": None if best_loss == float("inf") else float(best_loss),
        }
    )


def fit_zxy(model, loss_fn, lrs, Z, X, Y, steps, label, phase, cfg, writer, seed, global_step_offset=0):
    tcfg = cfg["training"]
    optimizer = make_optimizer(model, **lrs)
    rng = np.random.default_rng(seed)
    history = []
    best_state = None
    best_step = None
    best_loss = float("inf")
    stopped_reason = None

    for step in trange(1, int(steps) + 1, desc=f"{label}/{phase}"):
        idx = rng.choice(Z.shape[0], size=min(int(tcfg["batch_size"]), Z.shape[0]), replace=False)
        train_step_zxy(model, optimizer, loss_fn, Z[idx], X[idx], Y[idx])
        if step == 1 or step % int(tcfg["log_every"]) == 0 or step == int(steps):
            train_loss = float(loss_fn(model, Z, X, Y))
            prev_loss = history[-1]["train_loss"] if history else train_loss
            jumped = bool(history) and loss_jump(prev_loss, train_loss, tcfg)

            if train_loss < best_loss:
                best_loss = train_loss
                best_step = step
                best_state = copy.deepcopy(nnx.state(model))

            add_history_row(history, label, phase, step, train_loss, jumped, best_step, best_loss)
            writer.add_scalar(f"{label}/{phase}/train_loss", train_loss, global_step_offset + step)
            writer.add_scalar(f"{label}/{phase}/best_train_loss", best_loss, global_step_offset + step)

            if jumped and bool(tcfg["stop_on_loss_jump"]):
                stopped_reason = "loss_jump"
                break
            if should_stop(history[:-1], step, train_loss, tcfg):
                stopped_reason = "no_progress"
                break

    if best_state is not None and stopped_reason is not None:
        nnx.update(model, best_state)
    for row in history:
        row["stopped_reason"] = stopped_reason
    return history, best_loss, best_step, stopped_reason


def fit_fzx(model, loss_fn, lrs, FZ, X, steps, label, phase, cfg, writer, seed, global_step_offset=0):
    tcfg = cfg["training"]
    optimizer = make_optimizer(model, **lrs)
    rng = np.random.default_rng(seed)
    history = []
    best_state = None
    best_step = None
    best_loss = float("inf")
    stopped_reason = None

    for step in trange(1, int(steps) + 1, desc=f"{label}/{phase}"):
        idx = rng.choice(X.shape[0], size=min(int(tcfg["batch_size"]), X.shape[0]), replace=False)
        train_step_fzx(model, optimizer, loss_fn, FZ[idx], X[idx])
        if step == 1 or step % int(tcfg["log_every"]) == 0 or step == int(steps):
            train_loss = float(loss_fn(model, FZ, X))
            prev_loss = history[-1]["train_loss"] if history else train_loss
            jumped = bool(history) and loss_jump(prev_loss, train_loss, tcfg)

            if train_loss < best_loss:
                best_loss = train_loss
                best_step = step
                best_state = copy.deepcopy(nnx.state(model))

            add_history_row(history, label, phase, step, train_loss, jumped, best_step, best_loss)
            writer.add_scalar(f"{label}/{phase}/train_loss", train_loss, global_step_offset + step)
            writer.add_scalar(f"{label}/{phase}/best_train_loss", best_loss, global_step_offset + step)

            if jumped and bool(tcfg["stop_on_loss_jump"]):
                stopped_reason = "loss_jump"
                break
            if should_stop(history[:-1], step, train_loss, tcfg):
                stopped_reason = "no_progress"
                break

    if best_state is not None and stopped_reason is not None:
        nnx.update(model, best_state)
    for row in history:
        row["stopped_reason"] = stopped_reason
    return history, best_loss, best_step, stopped_reason


def data_for_setting(cfg: dict[str, Any], setting: dict[str, float]):
    dcfg = cfg["data"]
    d = int(dcfg["d"])
    data_dir = repo_root() / (
        f"experiments/datasets/d_{d}/sv_rate_{dcfg['sv_rate']}/svs_{setting['svs']}/"
        f"svnorm_{dcfg['svnorm']}/sz{dcfg['sz']}sx{dcfg['sx']}"
    )
    n_total = int(dcfg["train_n"]) + int(dcfg["val_n"]) + int(dcfg["holdout_n"])
    ZX = load_saved_ZX(data_dir / "ZX_sample.npy", 0, n_total)
    Z, X = ZX[:, 0:1], ZX[:, 1:2]
    Z_train, X_train = Z[: int(dcfg["train_n"])], X[: int(dcfg["train_n"])]
    Z_val = Z[int(dcfg["train_n"]) : int(dcfg["train_n"]) + int(dcfg["val_n"])]
    X_val = X[int(dcfg["train_n"]) : int(dcfg["train_n"]) + int(dcfg["val_n"])]
    Z_hold, X_hold = Z[-int(dcfg["holdout_n"]) :], X[-int(dcfg["holdout_n"]) :]

    UZ = jnp.load(data_dir / "UZ.npy")
    UX = jnp.load(data_dir / "UX.npy")
    sv = jnp.load(data_dir / "svs.npy")
    basis = [lambda t, k=k: jnp.sin(k * t) for k in jnp.arange(1, d + 1)]
    true_cm = ConditionalMeanSVD(basis, basis, UZ, UX, sv)
    true_cm.compute_averages(Z_train, X_train)

    h0_body = jnp.linspace(1.0, float(setting["cmin_max"]), d)
    h0_body = h0_body / jnp.linalg.norm(h0_body)
    h0_coeffs = jnp.concatenate([jnp.array([0.0]), h0_body])
    h0 = make_h0(h0_coeffs, true_cm.phi)

    Y_train, _, _ = sample_normal_noise(
        jax.random.key(int(cfg["training"]["seed"]) + 1),
        Z_train,
        X_train,
        h0_coeffs,
        float(dcfg["noise_var"]),
        true_cm,
    )
    Y_val, _, signal_val = sample_normal_noise(
        jax.random.key(int(cfg["training"]["seed"]) + 2),
        Z_val,
        X_val,
        h0_coeffs,
        float(dcfg["noise_var"]),
        true_cm,
    )
    signal_hold = h0(X_hold).reshape(-1)

    return {
        "data_dir": str(data_dir),
        "h0_coeffs": np.asarray(h0_coeffs),
        "Z_train": Z_train,
        "X_train": X_train,
        "Y_train": Y_train,
        "Z_val": Z_val,
        "X_val": X_val,
        "Y_val": Y_val,
        "signal_val": signal_val.reshape(-1),
        "Z_hold": Z_hold,
        "X_hold": X_hold,
        "signal_hold": signal_hold,
    }


def save_final_model(model, path: Path):
    if ocp is None:
        return
    if path.exists():
        shutil.rmtree(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpointer = ocp.StandardCheckpointer()
    checkpointer.save(str(path), nnx.state(model))
    checkpointer.wait_until_finished()


def alignment_delta_for_model(name: str, cfg: dict[str, Any]) -> float:
    if name == "joint":
        return float(cfg["training"]["joint_reg_delta"])
    if name == "two_stage":
        return float(cfg["training"]["stage1_reg_delta"])
    return float(cfg.get("alignment", {}).get("speciv_delta", 0.0))


def evaluate_alignment(model, name, data, cfg):
    if not alignment_enabled(cfg):
        return {}

    acfg = cfg.get("alignment", {})
    delta = alignment_delta_for_model(name, cfg)
    metrics = perturbed_whitening_alignment(
        model,
        delta,
        data["Z_train"],
        data["X_train"],
        data["Y_train"],
        data["Z_val"],
        data["Y_val"],
        X_eval=data["X_val"],
        signal_eval=data["signal_val"],
        max_idx=acfg.get("max_idx", cfg["model"]["feature_num"]),
        sv_eps=float(acfg.get("sv_eps", 1e-12)),
        filter_svals=bool(acfg.get("filter_svals", True)),
    )
    return {
        "alignment_enabled": True,
        "alignment_delta": delta,
        **metrics,
    }


def evaluate_model(model, name, setting, data, cfg, seed, improvement_fraction=None, tsls_selector="stagewise_robust"):
    eta_grid = jnp.array(cfg["tsls"]["eta_grid"])
    if tsls_selector == "stagewise_robust":
        if improvement_fraction is None:
            raise ValueError("stagewise_robust TSLS selection requires improvement_fraction.")
        bhat, eta1, eta2 = validated_tsls(
            data["Z_val"],
            data["X_val"],
            data["Z_val"],
            data["Y_val"],
            model.mu,
            model.phi,
            eta1_range=eta_grid,
            eta2_range=eta_grid,
            n_splits=int(cfg["tsls"]["n_splits"]),
            key=jax.random.key(seed),
            improvement_fraction=float(improvement_fraction),
            return_eta=True,
        )
        improvement_fraction_value = float(improvement_fraction)
    elif tsls_selector == "joint_grid":
        bhat, eta1, eta2 = validated_tsls_grid(
            data["Z_val"],
            data["X_val"],
            data["Y_val"],
            model.mu,
            model.phi,
            eta1_range=eta_grid,
            eta2_range=eta_grid,
            n_splits=int(cfg["tsls"]["n_splits"]),
            key=jax.random.key(seed),
            return_eta=True,
        )
        improvement_fraction_value = np.nan
    else:
        raise ValueError(f"Unknown TSLS selector {tsls_selector!r}.")
    pred = model.phi(data["X_hold"]) @ bhat
    return np.asarray(pred), {
        "model": name,
        "svs": setting["svs"],
        "cmin_max": setting["cmin_max"],
        "joint_reg_delta": float(cfg["training"]["joint_reg_delta"]),
        "training_seed": int(cfg["training"]["seed"]),
        "linear_layer": linear_layer_kind(cfg),
        "tsls_selector": tsls_selector,
        "improvement_fraction": improvement_fraction_value,
        "eta1": float(eta1),
        "eta2": float(eta2),
        "signal_mse": mse(data["signal_hold"], pred),
        "signal_r2": r2(data["signal_hold"], pred),
        "pred_std": float(jnp.std(pred)),
        "signal_std": float(jnp.std(data["signal_hold"])),
        "observed_y_std": float(jnp.std(data["Y_val"])),
        "observed_y_mean_abs": float(jnp.mean(jnp.abs(data["Y_val"]))),
    }


def add_model_evaluations(
    model,
    name,
    setting,
    data,
    cfg,
    seed,
    improvement_fractions,
    reference_fraction,
    alignment_metrics,
    rows,
    predictions,
):
    for selector in tsls_selectors(cfg):
        if selector == "stagewise_robust":
            for improvement_fraction in improvement_fractions:
                pred, row = evaluate_model(
                    model,
                    name,
                    setting,
                    data,
                    cfg,
                    seed,
                    improvement_fraction=improvement_fraction,
                    tsls_selector=selector,
                )
                row.update(alignment_metrics)
                rows.append(row)
                predictions[prediction_key(name, improvement_fraction, selector)] = pred.reshape(-1)
                if math.isclose(improvement_fraction, reference_fraction):
                    predictions[name] = pred.reshape(-1)
        elif selector == "joint_grid":
            pred, row = evaluate_model(
                model,
                name,
                setting,
                data,
                cfg,
                seed + 7919,
                improvement_fraction=None,
                tsls_selector=selector,
            )
            row.update(alignment_metrics)
            rows.append(row)
            predictions[prediction_key(name, None, selector)] = pred.reshape(-1)
            predictions[f"{name}_{selector}"] = pred.reshape(-1)
        else:
            raise ValueError(f"Unknown TSLS selector {selector!r}.")


def run_setting(cfg: dict[str, Any], task_id: int):
    run_dir = resolve_repo_path(cfg["run"]["run_dir"])
    (run_dir / "settings").mkdir(parents=True, exist_ok=True)
    settings = settings_from_config(cfg)
    if task_id < 0 or task_id >= len(settings):
        raise ValueError(f"task_id must be in [0, {len(settings) - 1}], got {task_id}")
    setting = settings[task_id]
    setting_cfg = config_for_setting(cfg, setting)
    tag = setting_tag(setting)
    setting_dir = run_dir / "settings" / tag
    setting_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = setting_dir / "metrics.csv"
    if metrics_path.exists() and not bool(cfg["run"].get("force", False)):
        print(f"Skipping existing setting {tag}: {metrics_path}")
        return

    data = data_for_setting(setting_cfg, setting)
    seed = int(setting_cfg["training"]["seed"]) + 1000 * task_id
    all_history = []
    predictions = {"x_hold": np.asarray(data["X_hold"]).reshape(-1), "signal_hold": np.asarray(data["signal_hold"]).reshape(-1)}
    rows = []
    improvement_fractions = tsls_improvement_fractions(setting_cfg)
    reference_fraction = 1.0 if any(math.isclose(f, 1.0) for f in improvement_fractions) else improvement_fractions[0]

    model_specs = [
        (
            "joint",
            make_joint_loss(setting_cfg),
            setting_cfg["learning_rates"]["joint"],
            int(setting_cfg["training"]["joint_steps"]),
        ),
        (
            "speciv_reg_delta_0",
            make_speciv_loss(setting_cfg),
            setting_cfg["learning_rates"]["speciv"],
            int(setting_cfg["training"]["speciv_steps"]),
        ),
    ]
    for offset, (name, loss_fn, lrs, steps) in enumerate(model_specs):
        model = make_model(cfg, seed + 10 * offset)
        writer = make_writer(bool(cfg["run"]["tensorboard"]), setting_dir / "tensorboard" / name)
        history, _, _, _ = fit_zxy(
            model,
            loss_fn,
            lrs,
            data["Z_train"],
            data["X_train"],
            data["Y_train"],
            steps,
            name,
            "fit",
            setting_cfg,
            writer,
            seed + offset,
        )
        writer.flush()
        writer.close()
        all_history.extend(history)
        alignment_metrics = evaluate_alignment(model, name, data, setting_cfg)
        add_model_evaluations(
            model,
            name,
            setting,
            data,
            setting_cfg,
            seed + 100 + offset,
            improvement_fractions,
            reference_fraction,
            alignment_metrics,
            rows,
            predictions,
        )
        if bool(cfg["run"]["save_final_models"]):
            save_final_model(model, setting_dir / "final_models" / name)

    model = make_model(cfg, seed + 100)
    writer = make_writer(bool(cfg["run"]["tensorboard"]), setting_dir / "tensorboard" / "two_stage")
    stage1_history, _, _, _ = fit_zxy(
        model,
        make_z_loss(setting_cfg),
        setting_cfg["learning_rates"]["stage1"],
        data["Z_train"],
        data["X_train"],
        data["Y_train"],
        int(setting_cfg["training"]["stage1_steps"]),
        "two_stage",
        "stage1_z",
        setting_cfg,
        writer,
        seed + 200,
    )
    FZ_train = jax.lax.stop_gradient(model.mu(data["Z_train"]))
    stage2_history, _, _, _ = fit_fzx(
        model,
        make_x_match_loss(setting_cfg),
        setting_cfg["learning_rates"]["stage2"],
        FZ_train,
        data["X_train"],
        int(setting_cfg["training"]["stage2_steps"]),
        "two_stage",
        "stage2_x",
        setting_cfg,
        writer,
        seed + 201,
        global_step_offset=int(setting_cfg["training"]["stage1_steps"]),
    )
    writer.flush()
    writer.close()
    all_history.extend(stage1_history)
    all_history.extend(stage2_history)
    alignment_metrics = evaluate_alignment(model, "two_stage", data, setting_cfg)
    add_model_evaluations(
        model,
        "two_stage",
        setting,
        data,
        setting_cfg,
        seed + 300,
        improvement_fractions,
        reference_fraction,
        alignment_metrics,
        rows,
        predictions,
    )
    if bool(cfg["run"]["save_final_models"]):
        save_final_model(model, setting_dir / "final_models" / "two_stage")

    pd.DataFrame(rows).to_csv(metrics_path, index=False)
    pd.DataFrame(all_history).to_csv(setting_dir / "history.csv", index=False)
    if bool(cfg["run"].get("save_predictions", True)):
        np.savez_compressed(setting_dir / "predictions.npz", **predictions)
    with open(setting_dir / "setting.json", "w") as f:
        json.dump({"task_id": task_id, "tag": tag, "setting": setting, "data_dir": data["data_dir"], "h0_coeffs": data["h0_coeffs"].tolist()}, f, indent=2)
    print(pd.DataFrame(rows))


def main():
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("--config", default="experiments/config/ncp_comparison.yaml")
    run_parser.add_argument("--task-id", type=int, required=True)
    prepare_parser = subparsers.add_parser("prepare")
    prepare_parser.add_argument("--config", default="experiments/config/ncp_comparison.yaml")
    args = parser.parse_args()

    config_path = resolve_repo_path(args.config)
    cfg = load_config(config_path)
    if args.command == "run":
        run_setting(cfg, int(args.task_id))
    elif args.command == "prepare":
        run_dir = prepare_run_dir(cfg)
        print(f"Prepared {len(settings_from_config(cfg))} settings in {run_dir}")


if __name__ == "__main__":
    main()
