"""
utils/bias_correction_plots.py
─────────────────────────────────────────────────────────────────────────────
Before / after figures for a bias correction of the SRDRN test predictions
(drawn by utils.quantile_mapping for each quantile-mapped prediction):

  bias_change_map_<tag>.png   one map of the per-pixel change in |mean bias|,
                              |bias_corrected| − |bias_uncorrected|
                              (blue = correction reduced the bias, red = increased it)
  exceedance_<tag>.png        exceedance curve P(T > x), pooled over all valid
                              pixels and timesteps: observed vs uncorrected vs
                              corrected, log-scaled so the warm tail is visible
  exceedance_<tag>.csv        the curves at the observed P90/P98/P99/P99.9

All three fields are compared on the same samples: a (time, pixel) value is
used only if the observation, the uncorrected and the corrected prediction
are all finite there.
─────────────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import functools
import os
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

from utils.spatial_metric_maps import (
    _CARTOPY_AVAILABLE, _add_map_features, _inset_stats, _render_map,
)
if _CARTOPY_AVAILABLE:
    import cartopy.crs as ccrs

_COLOURS = {"obs": "black", "raw": "tab:orange", "corrected": "tab:blue"}


def _light_style(fn):
    """Draw under matplotlib's default style: utils.scatter_plot switches the
    global style to dark_background, which would otherwise leak in here."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with plt.style.context("default"):
            return fn(*args, **kwargs)
    return wrapper


def _common_valid(raw, corrected, obs):
    raw, corrected, obs = (np.asarray(a, dtype=np.float64) for a in (raw, corrected, obs))
    if not raw.shape == corrected.shape == obs.shape or raw.ndim != 3:
        raise ValueError(f"raw {raw.shape}, corrected {corrected.shape} and obs {obs.shape} "
                         f"must be matching (N, H, W) arrays")
    ok = np.isfinite(raw) & np.isfinite(corrected) & np.isfinite(obs)
    if not ok.any():
        raise ValueError("No sample where obs, uncorrected and corrected are all valid.")
    return raw, corrected, obs, ok


@_light_style
def plot_bias_change_map(raw, corrected, obs, lats, lons, out_dir, tag,
                         label="SRDRN", correction="QM", unit="K",
                         vmax=None, dpi=150, draw_milan=True):
    """
    One map of |mean bias after| − |mean bias before| per pixel, over the
    test period. Returns (bias_raw, bias_corrected) as (H, W) arrays,
    north-up.
    """
    if not _CARTOPY_AVAILABLE:
        raise RuntimeError("plot_bias_change_map requires cartopy, which is not installed.")
    raw, corrected, obs, ok = _common_valid(raw, corrected, obs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # pixels never valid
        b_raw = np.nanmean(np.where(ok, raw - obs, np.nan), axis=0)
        b_cor = np.nanmean(np.where(ok, corrected - obs, np.nan), axis=0)
    change = np.abs(b_cor) - np.abs(b_raw)

    lats, lons = np.asarray(lats), np.asarray(lons)
    if lats[0] < lats[-1]:   # imshow(origin="upper") needs row 0 = north
        lats, b_raw, b_cor, change = lats[::-1], b_raw[::-1], b_cor[::-1], change[::-1]
    extent = [float(lons.min()), float(lons.max()), float(lats.min()), float(lats.max())]

    if vmax is None:
        vmax = float(np.nanpercentile(np.abs(change), 98)) or 1e-3
    norm = mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)

    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_axes([0.05, 0.12, 0.88, 0.80], projection=ccrs.PlateCarree())
    ax.set_title(f"Change in |mean bias| after {correction}  ({unit})",
                 fontsize=13, fontweight="bold", pad=8)
    _add_map_features(ax, extent, draw_milan)
    _render_map(fig, ax, change, extent, "RdBu_r", norm,
                f"|bias after {correction}| − |bias before|  ({unit})   "
                f"blue = bias reduced, red = bias increased")
    valid = np.isfinite(change)
    _inset_stats(ax, [
        f"mean |bias| before = {np.nanmean(np.abs(b_raw)):.3f} {unit}",
        f"mean |bias| after  = {np.nanmean(np.abs(b_cor)):.3f} {unit}",
        f"pixels improved    = {np.mean(change[valid] < 0):.1%}",
    ])
    fig.suptitle(f"Bias before vs after {correction} — {label}",
                 fontsize=14, fontweight="bold", y=0.97)

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"bias_change_map_{tag}.png")
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {path}")
    print(f"    mean |bias| {np.nanmean(np.abs(b_raw)):.4f} → {np.nanmean(np.abs(b_cor)):.4f} {unit}, "
          f"{np.mean(change[valid] < 0):.1%} of pixels improved")
    return b_raw, b_cor


@_light_style
def plot_exceedance_curves(raw, corrected, obs, out_dir, tag,
                           label="SRDRN", correction="QM", unit="K",
                           n_thresholds=400, dpi=150):
    """
    Exceedance curve P(T > x), pooled over every valid pixel and timestep, for
    the observations, the uncorrected and the corrected prediction. Returns
    the table of exceedance probabilities at the observed P90/P98/P99/P99.9.
    """
    raw, corrected, obs, ok = _common_valid(raw, corrected, obs)
    series = {"obs": np.sort(obs[ok]), "raw": np.sort(raw[ok]), "corrected": np.sort(corrected[ok])}
    n = series["obs"].size
    names = {"obs": "Observed (MERIDA)", "raw": f"{label} (uncorrected)",
             "corrected": f"{label} + {correction}"}

    def exceed(sorted_vals, x):
        return 1.0 - np.searchsorted(sorted_vals, x, side="right") / sorted_vals.size

    lo = min(s[0] for s in series.values())
    hi = max(s[-1] for s in series.values())
    x = np.linspace(lo, hi, n_thresholds)

    fig, ax = plt.subplots(figsize=(8, 5.5))
    for key, s in series.items():
        p = exceed(s, x)
        p = np.where(p > 0, p, np.nan)   # log axis: stop at the sample maximum
        ax.plot(x, p, color=_COLOURS[key], lw=2.2 if key == "obs" else 1.6,
                ls="-" if key != "raw" else "--", label=names[key])

    levels = (90, 98, 99, 99.9)
    thr = np.percentile(series["obs"], levels)
    for lvl, t in zip(levels, thr):
        ax.axvline(t, color="grey", lw=0.6, ls=":", zorder=0)
        ax.text(t, 1.0, f" obs P{lvl:g}", rotation=90, va="top", ha="right",
                fontsize=7, color="grey", transform=ax.get_xaxis_transform())

    ax.set_yscale("log")
    ax.set_ylim(0.5 / n, 1.05)
    ax.set_xlabel(f"2 m temperature threshold x  ({unit})")
    ax.set_ylabel("Exceedance probability  P(T > x)")
    ax.set_title(f"Exceedance curve — observed vs uncorrected vs {correction}\n"
                 f"{label}, test set, pooled over {n:,} pixel-timesteps", fontsize=11)
    ax.grid(True, which="both", lw=0.3, alpha=0.5)
    ax.legend(loc="lower left", fontsize=9)

    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"exceedance_{tag}.png")
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ {path}")

    table = pd.DataFrame(
        {"threshold": thr,
         "expected": 1.0 - np.asarray(levels) / 100.0,
         **{key: exceed(series[key], thr) for key in series}},
        index=[f"obs_P{lvl:g}" for lvl in levels],
    )
    table.to_csv(os.path.join(out_dir, f"exceedance_{tag}.csv"))
    print(f"    P(T > x) at observed percentiles ({tag}):")
    print(table.to_string(float_format=lambda v: f"{v:.5f}"))
    return table
