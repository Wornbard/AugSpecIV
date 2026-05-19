import argparse
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from matplotlib import pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


FULL_GRID_ALIGNMENT_METRIC = "alignment_est_proj_length"
FULL_GRID_ALIGNMENT_MIN_REL_IMPROVEMENT = 0.05
FULL_GRID_ALIGNMENT_SELECTION_BOOTSTRAPS = 10_000
FULL_GRID_ALIGNMENT_BOOTSTRAP_SEED = 313
FULL_GRID_ALIGNMENT_GROUP_COLS = ["svs", "cmin_max"]

EXCLUDE_BAD_MODEL_FITS_FROM_EVAL = True
MODEL_GATE_REJECT_LOSS_JUMP = True
MODEL_GATE_REQUIRE_IMPROVEMENT = True
MODEL_REQUIRED_PHASES = {
    "joint": {"fit"},
    "speciv_reg_delta_0": {"fit"},
    "two_stage": {"stage1_z", "stage2_x"},
}

EXCLUDE_PRACTITIONER_ADMISSIBILITY_FROM_EVAL = True
PRACTITIONER_MIN_TSLS_REG = 1.0e-9
PRACTITIONER_MAX_PRED_STD_TO_Y_STD = 5.0
PRACTITIONER_EPS = 1.0e-12

ORACLE_DIAGNOSTIC_MAX_MSE_TO_SIGNAL_VAR = 10.0
ORACLE_DIAGNOSTIC_MAX_PRED_STD_TO_SIGNAL_STD = 5.0


def repo_path(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else REPO_ROOT / path


def load_config(path: str | Path) -> dict[str, Any]:
    with open(repo_path(path)) as f:
        return yaml.safe_load(f)


def load_metrics(run_dir: Path, cfg: dict[str, Any]) -> pd.DataFrame:
    metric_files = sorted(run_dir.glob("settings/*/metrics.csv"))
    if not metric_files:
        raise FileNotFoundError(f"No metrics.csv files found under {run_dir / 'settings'}")

    frames = []
    for path in metric_files:
        df = pd.read_csv(path)
        df["tag"] = path.parent.name
        if "improvement_fraction" not in df.columns:
            df["improvement_fraction"] = float(cfg["tsls"].get("improvement_fraction", 1.0))
        if "tsls_selector" not in df.columns:
            df["tsls_selector"] = "stagewise_robust"
        df["tsls_selector"] = df["tsls_selector"].fillna("stagewise_robust")
        frames.append(df)

    metrics = pd.concat(frames, ignore_index=True)
    required_setting_cols = ["joint_reg_delta", "training_seed"]
    if all(col in metrics.columns for col in required_setting_cols):
        metrics = metrics.loc[~metrics[required_setting_cols].isna().any(axis=1)].copy()
    return metrics


def build_observed_outcome_scale_table(metrics: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    key_cols = ["svs", "cmin_max", "training_seed"]
    if not all(col in metrics.columns for col in key_cols):
        return pd.DataFrame(columns=key_cols + ["observed_y_std", "observed_y_mean_abs"])

    from scripts.run_ncp_comparison import config_for_setting, data_for_setting

    rows = []
    settings = metrics[key_cols].drop_duplicates().sort_values(key_cols)
    for row in settings.itertuples(index=False):
        setting = {
            "svs": float(row.svs),
            "cmin_max": float(row.cmin_max),
            "seed": int(row.training_seed),
        }
        data = data_for_setting(config_for_setting(cfg, setting), setting)
        y_val = np.asarray(data["Y_val"], dtype=float).reshape(-1)
        rows.append(
            {
                "svs": setting["svs"],
                "cmin_max": setting["cmin_max"],
                "training_seed": setting["seed"],
                "observed_y_std": float(np.std(y_val)),
                "observed_y_mean_abs": float(np.mean(np.abs(y_val))),
            }
        )
    return pd.DataFrame(rows)


def ensure_observed_outcome_scales(metrics: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    if {"observed_y_std", "observed_y_mean_abs"}.issubset(metrics.columns):
        return metrics

    scales = build_observed_outcome_scale_table(metrics, cfg)
    return metrics.merge(scales, on=["svs", "cmin_max", "training_seed"], how="left")


def add_prediction_quality_flags(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    pred_std = out.get("pred_std", pd.Series(np.nan, index=out.index)).astype(float)
    observed_y_std = out.get("observed_y_std", pd.Series(np.nan, index=out.index)).astype(float)
    observed_y_scale = np.maximum(observed_y_std.to_numpy(), PRACTITIONER_EPS)
    out["pred_std_to_observed_y_std"] = pred_std.to_numpy() / observed_y_scale

    signal_std = out.get("signal_std", pd.Series(np.nan, index=out.index)).astype(float)
    signal_var = np.maximum(signal_std.to_numpy() ** 2, PRACTITIONER_EPS)
    signal_scale = np.maximum(signal_std.to_numpy(), PRACTITIONER_EPS)
    signal_mse = out.get("signal_mse", pd.Series(np.nan, index=out.index)).astype(float)
    out["mse_to_signal_var"] = signal_mse.to_numpy() / signal_var
    out["pred_std_to_signal_std"] = pred_std.to_numpy() / signal_scale

    finite_cols = [col for col in ["pred_std", "observed_y_std", "eta1", "eta2"] if col in out.columns]
    if finite_cols:
        finite_mask = np.logical_and.reduce([np.isfinite(out[col].astype(float).to_numpy()) for col in finite_cols])
    else:
        finite_mask = np.ones(len(out), dtype=bool)

    eta1 = out.get("eta1", pd.Series(np.nan, index=out.index)).astype(float)
    eta2 = out.get("eta2", pd.Series(np.nan, index=out.index)).astype(float)
    out["exclude_nonfinite"] = ~finite_mask
    out["exclude_tiny_eta1"] = eta1.to_numpy() <= PRACTITIONER_MIN_TSLS_REG
    out["exclude_tiny_eta2"] = eta2.to_numpy() <= PRACTITIONER_MIN_TSLS_REG
    out["exclude_tiny_tsls_reg"] = out["exclude_tiny_eta1"] | out["exclude_tiny_eta2"]
    out["exclude_pred_scale_observed"] = out["pred_std_to_observed_y_std"] > PRACTITIONER_MAX_PRED_STD_TO_Y_STD

    out["oracle_exclude_loss_scale"] = out["mse_to_signal_var"] > ORACLE_DIAGNOSTIC_MAX_MSE_TO_SIGNAL_VAR
    out["oracle_exclude_pred_scale"] = out["pred_std_to_signal_std"] > ORACLE_DIAGNOSTIC_MAX_PRED_STD_TO_SIGNAL_STD
    out["exclude_nonsensical"] = (
        out["exclude_nonfinite"] | out["exclude_tiny_tsls_reg"] | out["exclude_pred_scale_observed"]
    )
    return out


def filter_evaluation_rows(df: pd.DataFrame) -> pd.DataFrame:
    work = df if "exclude_nonsensical" in df.columns else add_prediction_quality_flags(df)
    if not EXCLUDE_PRACTITIONER_ADMISSIBILITY_FROM_EVAL:
        return work.copy()
    return work.loc[~work["exclude_nonsensical"]].copy()


def load_history_table(run_dir: Path) -> pd.DataFrame:
    history_files = sorted(run_dir.glob("settings/*/history.csv"))
    if not history_files:
        return pd.DataFrame()
    frames = []
    for path in history_files:
        df = pd.read_csv(path)
        df["tag"] = path.parent.name
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def build_model_fit_quality(history: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if history.empty:
        columns = ["tag", "model", "model_fit_pass", "model_fit_exclusion_reason"]
        return pd.DataFrame(columns=columns), pd.DataFrame()

    work = history.copy()
    work["loss_jump"] = work["loss_jump"].fillna(False).astype(bool)
    work["train_loss"] = work["train_loss"].astype(float)
    work["best_train_loss"] = work["best_train_loss"].astype(float)

    phase_quality = (
        work.groupby(["tag", "model", "phase"], as_index=False)
        .agg(
            n_logs=("train_loss", "size"),
            max_step=("step", "max"),
            init_loss=("train_loss", "first"),
            final_loss=("train_loss", "last"),
            best_step=("best_step", "max"),
            best_train_loss=("best_train_loss", "min"),
            any_loss_jump=("loss_jump", "max"),
            stopped_loss_jump=("stopped_reason", lambda s: bool((s == "loss_jump").any())),
            nonfinite_loss=("train_loss", lambda s: int((~np.isfinite(s)).sum())),
        )
    )
    phase_quality["improved_from_init"] = phase_quality["best_train_loss"] < phase_quality["init_loss"] - 1.0e-8
    phase_quality["phase_fit_pass"] = (
        phase_quality["nonfinite_loss"].eq(0)
        & (~phase_quality["any_loss_jump"] | (not MODEL_GATE_REJECT_LOSS_JUMP))
        & (~phase_quality["stopped_loss_jump"] | (not MODEL_GATE_REJECT_LOSS_JUMP))
        & (phase_quality["improved_from_init"] | (not MODEL_GATE_REQUIRE_IMPROVEMENT))
    )

    rows = []
    for (tag, model), group in phase_quality.groupby(["tag", "model"], dropna=False):
        required = MODEL_REQUIRED_PHASES.get(model, set(group["phase"]))
        required_group = group[group["phase"].isin(required)]
        missing = sorted(required - set(group["phase"]))
        failed = required_group.loc[~required_group["phase_fit_pass"], "phase"].tolist()
        reasons = []
        if missing:
            reasons.append("missing_phase:" + ",".join(missing))
        if MODEL_GATE_REJECT_LOSS_JUMP and bool(required_group["any_loss_jump"].any() | required_group["stopped_loss_jump"].any()):
            reasons.append("loss_jump")
        if bool((required_group["nonfinite_loss"] > 0).any()):
            reasons.append("nonfinite_loss")
        if MODEL_GATE_REQUIRE_IMPROVEMENT and bool((~required_group["improved_from_init"]).any()):
            reasons.append("no_improvement")
        if failed and not reasons:
            reasons.append("failed_phase:" + ",".join(failed))
        model_fit_pass = (not missing) and bool(required_group["phase_fit_pass"].all())
        rows.append(
            {
                "tag": tag,
                "model": model,
                "model_fit_pass": model_fit_pass,
                "model_fit_exclusion_reason": "kept" if model_fit_pass else ";".join(reasons),
            }
        )
    return pd.DataFrame(rows), phase_quality


def filter_model_fit_rows(df: pd.DataFrame) -> pd.DataFrame:
    if not EXCLUDE_BAD_MODEL_FITS_FROM_EVAL or "model_fit_pass" not in df.columns:
        return df.copy()
    return df.loc[df["model_fit_pass"].fillna(False)].copy()


def choose_delta_from_alignment_sample(sampled_by_delta: dict[float, dict[str, float]], min_rel_improvement: float) -> float:
    deltas = sorted(sampled_by_delta)
    chosen_delta = deltas[0]
    chosen_alignment = sampled_by_delta[chosen_delta]["alignment"]

    for candidate_delta in deltas[1:]:
        candidate_alignment = sampled_by_delta[candidate_delta]["alignment"]
        if not np.isfinite(candidate_alignment):
            continue
        if not np.isfinite(chosen_alignment):
            chosen_delta = candidate_delta
            chosen_alignment = candidate_alignment
        elif chosen_alignment <= 0:
            if candidate_alignment > chosen_alignment:
                chosen_delta = candidate_delta
                chosen_alignment = candidate_alignment
        elif candidate_alignment >= chosen_alignment * (1.0 + min_rel_improvement):
            chosen_delta = candidate_delta
            chosen_alignment = candidate_alignment
    return chosen_delta


def bootstrap_alignment_delta_selection(
    joint_rows: pd.DataFrame,
    n_boot: int,
    min_rel_improvement: float,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    selected_records = []
    keep_cols = [
        "training_seed",
        "joint_reg_delta",
        FULL_GRID_ALIGNMENT_METRIC,
        "signal_mse",
        "signal_r2",
        "eta1",
        "eta2",
        "signal_std",
        "observed_y_std",
        "pred_std",
    ]

    for group_key, group in joint_rows.groupby(FULL_GRID_ALIGNMENT_GROUP_COLS, dropna=False):
        group_key = group_key if isinstance(group_key, tuple) else (group_key,)
        group_values = dict(zip(FULL_GRID_ALIGNMENT_GROUP_COLS, group_key))
        delta_tables = {}
        for delta, delta_group in group.groupby("joint_reg_delta", dropna=False):
            delta_group = delta_group.dropna(subset=[FULL_GRID_ALIGNMENT_METRIC, "signal_mse"])
            delta_group = delta_group[np.isfinite(delta_group[FULL_GRID_ALIGNMENT_METRIC])]
            delta_group = delta_group[np.isfinite(delta_group["signal_mse"])]
            if not delta_group.empty:
                delta_tables[float(delta)] = delta_group[keep_cols].reset_index(drop=True)
        if not delta_tables:
            continue

        delta_arrays = {delta: {col: table[col].to_numpy() for col in keep_cols} for delta, table in delta_tables.items()}
        delta_sizes = {delta: len(table["signal_mse"]) for delta, table in delta_arrays.items()}

        for draw in range(int(n_boot)):
            sampled_by_delta = {}
            sampled_indices = {}
            for delta, arrays in delta_arrays.items():
                idx = int(rng.integers(delta_sizes[delta]))
                sampled_indices[delta] = idx
                sampled_by_delta[delta] = {"alignment": float(arrays[FULL_GRID_ALIGNMENT_METRIC][idx])}

            selected_delta = choose_delta_from_alignment_sample(sampled_by_delta, min_rel_improvement)
            arrays = delta_arrays[selected_delta]
            idx = sampled_indices[selected_delta]
            selected_records.append(
                {
                    **group_values,
                    "bootstrap_draw": draw,
                    "selection": "AugSpecIV",
                    "selected_delta": float(selected_delta),
                    "joint_reg_delta": float(selected_delta),
                    "training_seed": int(arrays["training_seed"][idx]),
                    FULL_GRID_ALIGNMENT_METRIC: float(arrays[FULL_GRID_ALIGNMENT_METRIC][idx]),
                    "signal_mse": float(arrays["signal_mse"][idx]),
                    "signal_r2": float(arrays["signal_r2"][idx]),
                    "eta1": float(arrays["eta1"][idx]),
                    "eta2": float(arrays["eta2"][idx]),
                    "signal_std": float(arrays["signal_std"][idx]),
                    "observed_y_std": float(arrays["observed_y_std"][idx]),
                    "pred_std": float(arrays["pred_std"][idx]),
                }
            )
    return pd.DataFrame(selected_records)


def plot_quantile_mse_grid(panel_specs, figsize_per_panel=5.4, save_path: str | Path | None = None, show=True):
    from matplotlib.colors import LogNorm

    stat_specs = [
        ("q05", "5% quantile", "Blues"),
        ("median", "median MSE", "viridis"),
        ("q95", "95% quantile", "magma"),
    ]
    stats_by_panel = []
    for _, panel_df in panel_specs:
        grouped = (
            panel_df.groupby(["cmin_max", "svs"])["signal_mse"]
            .agg(q05=lambda s: s.quantile(0.05), median="median", q95=lambda s: s.quantile(0.95))
            .reset_index()
        )
        stats_by_panel.append(
            {stat: grouped.pivot(index="cmin_max", columns="svs", values=stat) for stat, _, _ in stat_specs}
        )

    fig, axes = plt.subplots(
        len(stat_specs),
        len(panel_specs),
        figsize=(figsize_per_panel * len(panel_specs), 3.35 * len(stat_specs)),
        sharex=True,
        sharey=True,
        squeeze=False,
    )

    for row, (stat, stat_label, cmap) in enumerate(stat_specs):
        row_values = []
        for grids in stats_by_panel:
            grid = grids[stat]
            if not grid.empty:
                row_values.append(grid.values.ravel())
        row_values = np.concatenate(row_values) if row_values else np.array([])
        row_values = row_values[np.isfinite(row_values) & (row_values > 0)]
        if row_values.size:
            row_vmin = float(np.nanmin(row_values))
            row_vmax = float(np.nanmax(row_values))
            if math.isclose(row_vmin, row_vmax):
                row_vmin *= 0.9
                row_vmax *= 1.1
            row_norm = LogNorm(vmin=row_vmin, vmax=row_vmax)
        else:
            row_norm = None

        row_cmap = plt.get_cmap(cmap)
        row_im = None
        for col, ((panel_title, _), grids) in enumerate(zip(panel_specs, stats_by_panel)):
            ax = axes[row, col]
            grid = grids[stat]
            if grid.empty:
                ax.axis("off")
                continue

            imshow_kwargs = {"cmap": row_cmap}
            if row_norm is not None:
                imshow_kwargs["norm"] = row_norm
            row_im = ax.imshow(grid.values, aspect="auto", origin="lower", **imshow_kwargs)
            if col == 0:
                ax.set_ylabel("$c_\\alpha$", fontsize=17, labelpad=8)
            if row == len(stat_specs) - 1:
                ax.set_xlabel("$c_\\sigma$", fontsize=17, labelpad=8)
            if row == 0:
                ax.set_title(panel_title, fontsize=15, pad=5)

            ax.set_xticks(range(len(grid.columns)), [f"{x:g}" for x in grid.columns])
            ax.set_yticks(range(len(grid.index)), [f"{x:g}" for x in grid.index])
            ax.tick_params(axis="both", labelsize=11)
            for i in range(grid.shape[0]):
                for j in range(grid.shape[1]):
                    value = grid.values[i, j]
                    if not np.isfinite(value):
                        continue
                    if row_norm is not None and value > 0:
                        rgba = row_cmap(row_norm(value))
                        luminance = 0.299 * rgba[0] + 0.587 * rgba[1] + 0.114 * rgba[2]
                        text_color = "black" if luminance > 0.58 else "white"
                    else:
                        text_color = "white"
                    ax.text(j, i, f"{value:.3g}", ha="center", va="center", color=text_color, fontsize=10)

        if row_im is not None:
            cbar = fig.colorbar(row_im, ax=axes[row, :], shrink=0.76, pad=0.025)
            if row_values.size:
                ticks = np.geomspace(row_vmin, row_vmax, num=min(4, max(2, row_values.size)))
                cbar.set_ticks(ticks)
                cbar.set_ticklabels([f"{tick:.2g}" for tick in ticks])
            cbar.ax.minorticks_off()
            cbar.ax.tick_params(labelsize=10)
            cbar.set_label(stat_label, rotation=90, labelpad=13, fontsize=13)

    if save_path is not None:
        fig.savefig(repo_path(save_path), dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def paper_comparison_rows(cfg: dict[str, Any]) -> pd.DataFrame:
    run_dir = repo_path(cfg["run"]["run_dir"])
    metrics = load_metrics(run_dir, cfg)
    metrics = ensure_observed_outcome_scales(metrics, cfg)
    metrics = add_prediction_quality_flags(metrics)

    history = load_history_table(run_dir)
    if history.empty:
        model_fit_quality = metrics[["tag", "model"]].drop_duplicates().copy()
        model_fit_quality["model_fit_pass"] = True
        model_fit_quality["model_fit_exclusion_reason"] = "history_unavailable"
    else:
        model_fit_quality, _ = build_model_fit_quality(history)

    metrics = metrics.merge(model_fit_quality, on=["tag", "model"], how="left")
    metrics["model_fit_pass"] = metrics["model_fit_pass"].fillna(False)
    metrics["model_fit_exclusion_reason"] = metrics["model_fit_exclusion_reason"].fillna("missing_history")

    metrics_model_fit = filter_model_fit_rows(metrics)
    joint = metrics_model_fit[
        metrics_model_fit["tsls_selector"].eq("joint_grid") & metrics_model_fit["model"].eq("joint")
    ].copy()
    joint = filter_evaluation_rows(joint).dropna(subset=[FULL_GRID_ALIGNMENT_METRIC, "joint_reg_delta"])

    two_stage = metrics_model_fit[
        metrics_model_fit["tsls_selector"].eq("joint_grid") & metrics_model_fit["model"].eq("two_stage")
    ].copy()
    two_stage = filter_evaluation_rows(two_stage)

    if joint.empty:
        raise ValueError("No joint full-grid CV rows with alignment metrics are available after filtering.")
    if two_stage.empty:
        raise ValueError("No two_stage full-grid CV rows are available after filtering.")

    selected_joint = bootstrap_alignment_delta_selection(
        joint,
        n_boot=FULL_GRID_ALIGNMENT_SELECTION_BOOTSTRAPS,
        min_rel_improvement=FULL_GRID_ALIGNMENT_MIN_REL_IMPROVEMENT,
        seed=FULL_GRID_ALIGNMENT_BOOTSTRAP_SEED,
    )
    if selected_joint.empty:
        raise ValueError("Alignment bootstrap did not select any joint rows.")

    two_stage = two_stage.copy()
    two_stage["selection"] = "new baseline"
    two_stage["selected_delta"] = np.nan
    two_stage["joint_reg_delta"] = np.nan
    two_stage[FULL_GRID_ALIGNMENT_METRIC] = np.nan

    compare = pd.concat(
        [
            selected_joint[
                FULL_GRID_ALIGNMENT_GROUP_COLS
                + [
                    "bootstrap_draw",
                    "selection",
                    "selected_delta",
                    "joint_reg_delta",
                    "training_seed",
                    FULL_GRID_ALIGNMENT_METRIC,
                    "signal_mse",
                    "signal_r2",
                    "eta1",
                    "eta2",
                    "signal_std",
                    "observed_y_std",
                    "pred_std",
                ]
            ],
            two_stage[
                FULL_GRID_ALIGNMENT_GROUP_COLS
                + [
                    "selection",
                    "selected_delta",
                    "joint_reg_delta",
                    "training_seed",
                    FULL_GRID_ALIGNMENT_METRIC,
                    "signal_mse",
                    "signal_r2",
                    "eta1",
                    "eta2",
                    "signal_std",
                    "observed_y_std",
                    "pred_std",
                ]
            ],
        ],
        ignore_index=True,
    )
    return filter_evaluation_rows(compare)


def make_paper_figure(
    config_path: str | Path = "experiments/config/ncp_comparison.yaml",
    output_path: str | Path = "iclr_plots/new_baseline/mse_grid.png",
    show: bool = True,
) -> pd.DataFrame:
    cfg = load_config(config_path)
    compare = paper_comparison_rows(cfg)
    panel_specs = [
        ("AugSpecIV", compare[compare["selection"].eq("AugSpecIV")]),
        ("new baseline", compare[compare["selection"].eq("new baseline")]),
    ]
    repo_path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plot_quantile_mse_grid(panel_specs, save_path=output_path, show=show)
    return compare


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="experiments/config/ncp_comparison.yaml")
    parser.add_argument("--output", default="iclr_plots/new_baseline/mse_grid.png")
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args()
    compare = make_paper_figure(args.config, args.output, show=not args.no_show)
    summary = (
        compare.groupby("selection", as_index=False)
        .agg(
            n=("signal_mse", "size"),
            q05_signal_mse=("signal_mse", lambda s: s.quantile(0.05)),
            median_signal_mse=("signal_mse", "median"),
            q95_signal_mse=("signal_mse", lambda s: s.quantile(0.95)),
        )
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
