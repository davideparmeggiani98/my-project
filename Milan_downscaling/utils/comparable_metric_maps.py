"""
utils/comparable_metric_maps.py
─────────────────────────────────────────────────────────────────────────────
Metric maps of several test predictions (SRDRN deterministic, MC-Dropout mean,
bilinear benchmark, quantile-mapped SRDRN) drawn on SHARED colour scales, so
the same colour means the same value in every prediction's maps.

Files per prediction <name> (same names and folders as before):
    plots/metrics/<name>/spatial_*.png                   all test timesteps
    plots/metrics/p98/<name>/spatial_*.png               obs ≥ per-pixel P98
    plots/metrics/p98/<name>/residual_exceedance_p98.png
    plots/metrics/p98/<name>/residual_exceedance_p98_hot_p98.png

Shared colour limits, one set per figure type:
  • Mean bias / bias std / RMSE: the largest of the predictions' own default
    limits (each = 98th percentile over its pixels). The worst prediction
    keeps its usual top-2 % saturation; every other one fits in the scale.
    R² already has the fixed [−0.5, 1] scale.
    The all-timestep maps and the P98-subset maps get separate limits: the
    subset errors are several times larger and would wash out the others.
  • Residual exceedance: the largest pixel count over all predictions (one
    limit for the "all" panels, one for the over/under panels).
    The |residual| threshold is still each prediction's own domain-wide P98,
    so every prediction has ~2 % exceedances in total by construction.

The μ / max values written inside each map are computed from the unclipped
fields and are unaffected by the colour limits.

Usage (from the project root, so the utils.* imports resolve)
-------------------------------------------------------------
    python -m utils.comparable_metric_maps
    python -m utils.comparable_metric_maps --names deterministic mc_mean bilinear
    # P99 maps only, in plots/metrics/p99/<name>/ (all-timestep maps untouched)
    python -m utils.comparable_metric_maps --names deterministic mc_mean bilinear \
        --percentile 99 --percentile_only
    # P98 maps from the 22–05 UTC timesteps only, in plots/metrics/p98_h22-05/<name>/
    python -m utils.comparable_metric_maps --names deterministic mc_mean bilinear \
        --percentile 98 --percentile_only --hours 22 5
─────────────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import argparse
import os
import tempfile

import numpy as np
import pandas as pd

from utils.spatial_metric_maps import (
    _load_field, auto_colour_limits, compute_pixel_metrics, plot_spatial_metric_maps,
)
from utils.residual_exceedance_map import (
    compute_residual_exceedance, plot_residual_exceedance_map,
)
from utils.bilinear_benchmark import LABEL as _BILINEAR_LABEL
from utils.quantile_mapping import LABELS as _QM_LABELS

_PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

TEST_FILES = {
    "deterministic":    "predictions_test_temporal.nc",
    "mc_mean":          "predictions_test_mc_mean.nc",
    "bilinear":         "predictions_test_bilinear.nc",
    "qm_deterministic": "predictions_test_qm_deterministic.nc",
    "qm_mc_mean":       "predictions_test_qm_mc_mean.nc",
}
LABELS = {
    "deterministic":    "SRDRN deterministic",
    "mc_mean":          "SRDRN MC-Dropout mean",
    "bilinear":         _BILINEAR_LABEL,
    "qm_deterministic": _QM_LABELS["deterministic"],
    "qm_mc_mean":       _QM_LABELS["mc_mean"],
}
OBS_FILE = "X_high_test_temporal.nc"


def find_predictions(data_dir: str, names=None) -> dict[str, tuple[str, str]]:
    """{name: (path, label)} for the test predictions in *names* (default: all
    of TEST_FILES) whose NetCDF exists in *data_dir*."""
    found = {}
    for name in (TEST_FILES if names is None else names):
        path = os.path.join(data_dir, TEST_FILES[name])
        if os.path.isfile(path):
            found[name] = (path, LABELS[name])
        elif names is not None:
            print(f"  [WARN] {name}: {path} not found — skipped.")
    return found


def shared_metric_limits(preds: dict[str, tuple[str, str]], obs_path: str,
                         var: str = "t2m", percentile: float | None = None) -> dict[str, float]:
    """Per metric, the largest of the predictions' own auto colour limits."""
    obs = _load_field(obs_path, var)
    limits: dict[str, float] = {}
    for path, _ in preds.values():
        _, _, metrics = compute_pixel_metrics(_load_field(path, var), obs, percentile=percentile)
        for key, value in auto_colour_limits(metrics).items():
            limits[key] = max(limits.get(key, 0.0), value)
    return limits


def shared_exceedance_limits(preds: dict[str, tuple[str, str]], obs_path: str,
                             percentile: float = 98.0, hot_percentile: float | None = None,
                             var: str = "t2m", threshold: float | None = None) -> dict[str, int]:
    """Largest exceedance count over all predictions, for the "all" panels and
    for the over/under panels. *threshold*: one fixed |residual| threshold for
    all of them instead of each prediction's own P<percentile>."""
    vmax_all = vmax_sign = 1
    for path, _ in preds.values():
        ex = compute_residual_exceedance(path, obs_path, percentile, var, hot_percentile, threshold)
        vmax_all  = max(vmax_all,  int(ex["all"].max()))
        vmax_sign = max(vmax_sign, int(ex["over"].max()), int(ex["under"].max()))
    return {"vmax_all": vmax_all, "vmax_sign": vmax_sign}


def plot_comparable_metric_maps(
    preds:       dict[str, tuple[str, str]],
    obs_path:    str,
    metrics_dir: str,
    percentile:  float = 98.0,
    var:         str   = "t2m",
    unit:        str   = "K",
    all_timesteps: bool = True,
    p_dir:       str | None = None,
) -> dict[str, dict]:
    """
    Draw the metric maps (all timesteps and obs ≥ per-pixel *percentile*) and
    the residual-exceedance maps (any temperature and hottest timesteps) of
    every prediction in *preds* = {name: (NetCDF path, label)}, with colour
    limits shared by all of them. Predictions whose file is missing are left
    out. Returns the limits used, per figure type.
    all_timesteps=False skips the all-timestep maps (metrics_dir/<name>/), so
    only metrics_dir/p<percentile>/<name>/ is written.
    p_dir: sub-folder of metrics_dir for the percentile maps (default p<percentile>).
    """
    for name, (path, _) in preds.items():
        if not os.path.isfile(path):
            print(f"  [WARN] {name}: {path} not found — left out of the shared scale.")
    preds = {n: v for n, v in preds.items() if os.path.isfile(v[0])}
    if not preds:
        raise FileNotFoundError("none of the prediction NetCDFs exist")
    p_dir = p_dir or f"p{percentile:g}"
    print(f"\n[COMPARABLE METRIC MAPS]  {', '.join(preds)}")

    used = {}
    for subset in ((None, percentile) if all_timesteps else (percentile,)):
        tag    = "all timesteps" if subset is None else f"obs ≥ P{subset:g}"
        limits = shared_metric_limits(preds, obs_path, var, subset)
        used[f"metrics ({tag})"] = limits
        print(f"\n  Shared colour limits ({tag}) → bias±{limits['vmax_bias']:.3f}  "
              f"std_max={limits['vmax_std']:.3f}  rmse_max={limits['vmax_rmse']:.3f} {unit}")
        for name, (path, label) in preds.items():
            out_dir = (os.path.join(metrics_dir, name) if subset is None
                       else os.path.join(metrics_dir, p_dir, name))
            plot_spatial_metric_maps(path, obs_path, out_dir=out_dir, var=var, unit=unit,
                                     percentile=subset, model_name=label, **limits)

    for hot in (None, percentile):
        tag    = f"|residual| > P{percentile:g}" + ("" if hot is None else f", obs ≥ P{hot:g}")
        limits = shared_exceedance_limits(preds, obs_path, percentile, hot, var)
        used[f"exceedance ({tag})"] = limits
        print(f"\n  Shared exceedance colour limits ({tag}) → "
              f"all_max={limits['vmax_all']}  over/under_max={limits['vmax_sign']}")
        for name, (path, label) in preds.items():
            plot_residual_exceedance_map(path, obs_path, out_dir=os.path.join(metrics_dir, p_dir, name),
                                         percentile=percentile, hot_percentile=hot, label=label,
                                         var=var, unit=unit, **limits)
    return used


# ─────────────────────────────────────────────────────────────────────────────
# UTC-hour subset
# ─────────────────────────────────────────────────────────────────────────────
def hour_window(start: int, end: int) -> list[int]:
    """UTC hours from *start* to *end* inclusive, wrapping past midnight
    (22, 5 → 22, 23, 0, …, 5)."""
    return [(start + i) % 24 for i in range((end - start) % 24 + 1)]


def subset_hours(preds: dict[str, tuple[str, str]], obs_path: str, hours: list[int],
                 out_dir: str, var: str = "t2m") -> tuple[dict[str, tuple[str, str]], str]:
    """
    Copy every prediction NetCDF and the observations into *out_dir*, keeping
    only the timesteps whose UTC hour is in *hours*. Returns the new *preds*
    (labels tagged with the hour window) and the new obs path, so the maps
    are computed from those timesteps alone — per-pixel percentiles and the
    domain-wide |residual| threshold included.
    """
    tag = f"{hours[0]:02d}–{hours[-1]:02d} UTC"

    def _subset(path: str, dst: str) -> str:
        da   = _load_field(path, var)
        tdim = da.dims[0]                                   # valid_time
        keep = np.isin(pd.DatetimeIndex(da[tdim].values).hour, hours)
        da.isel({tdim: keep}).load().to_dataset(name=var).to_netcdf(dst)
        print(f"  {os.path.basename(path)}: kept {int(keep.sum())} of {keep.size} timesteps ({tag})")
        return dst

    obs_sub   = _subset(obs_path, os.path.join(out_dir, "obs.nc"))
    preds_sub = {name: (_subset(path, os.path.join(out_dir, f"{name}.nc")), f"{label}, {tag}")
                 for name, (path, label) in preds.items() if os.path.isfile(path)}
    return preds_sub, obs_sub


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
def _parse_args():
    p = argparse.ArgumentParser(
        description="Redraw the metric and residual-exceedance maps of the test "
                    "predictions on shared colour scales."
    )
    p.add_argument("--data_dir",   default=_PROJECT_DIR, help="Folder with the test NetCDFs")
    p.add_argument("--plot_dir",   default=None,         help="Default: <data_dir>/plots")
    p.add_argument("--names",      nargs="+", choices=list(TEST_FILES), default=None,
                   help="Predictions to include (default: every one found in --data_dir)")
    p.add_argument("--percentile", type=float, default=98.0)
    p.add_argument("--percentile_only", action="store_true",
                   help="Skip the all-timestep maps; write only metrics/p<percentile>/")
    p.add_argument("--hours",      nargs=2, type=int, metavar=("START", "END"), default=None,
                   help="Only UTC hours START..END inclusive, wrapping midnight (e.g. 22 5); "
                        "output goes to metrics/p<percentile>_h<START>-<END>/")
    p.add_argument("--var",        default="t2m")
    p.add_argument("--unit",       default="K")
    return p.parse_args()


def _register_cluster_fonts() -> None:
    """Same fix as the top of main.py, needed when this runs on its own: the
    conda env's matplotlib cannot find DejaVu Sans on the cluster nodes, so
    register the system copy (bold too, when present)."""
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for ttf in ("/usr/share/fonts/dejavu/DejaVuSans.ttf",
                "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf"):
        if os.path.exists(ttf):
            font_manager.fontManager.addfont(ttf)
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Helvetica', 'Arial', 'Liberation Sans']
    plt.rcParams['font.size'] = 10
    plt.rcParams['axes.unicode_minus'] = False


if __name__ == "__main__":
    _register_cluster_fonts()
    args = _parse_args()
    preds    = find_predictions(args.data_dir, args.names)
    obs_path = os.path.join(args.data_dir, OBS_FILE)
    p_dir    = None
    with tempfile.TemporaryDirectory() as tmp:
        if args.hours is not None:
            if not args.percentile_only:
                raise SystemExit("--hours needs --percentile_only (it would overwrite metrics/<name>/)")
            start, end = args.hours
            p_dir = f"p{args.percentile:g}_h{start:02d}-{end:02d}"
            print(f"\n[HOUR SUBSET]  UTC hours {hour_window(start, end)} → metrics/{p_dir}/")
            preds, obs_path = subset_hours(preds, obs_path, hour_window(start, end), tmp, args.var)
        plot_comparable_metric_maps(
            preds       = preds,
            obs_path    = obs_path,
            metrics_dir = os.path.join(args.plot_dir or os.path.join(args.data_dir, "plots"), "metrics"),
            percentile  = args.percentile,
            var         = args.var,
            unit        = args.unit,
            all_timesteps = not args.percentile_only,
            p_dir       = p_dir,
        )
