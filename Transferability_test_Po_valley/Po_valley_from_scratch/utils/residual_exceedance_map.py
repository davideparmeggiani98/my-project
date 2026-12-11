"""
utils/residual_exceedance_map.py
─────────────────────────────────────────────────────────────────────────────
Pixel-wise count of extreme residuals  —  where do the big errors cluster?

One threshold for the whole domain: the P-th percentile of |pred − obs| pooled
over every valid pixel and timestep of the test set. Each pixel then gets the
number of timesteps whose |residual| is above that threshold, also split into
over-estimation (pred > obs) and under-estimation (pred < obs).

A per-pixel threshold is deliberately NOT used: it would give every pixel the
same ~(100 − P) % of its timesteps, so the map could not show where extreme
residuals concentrate (e.g. Milan core vs surroundings).

Hot-timestep mode  (hot_percentile=H  /  --hot_percentile H)
-----------------------------------------------------------
Only the timesteps where the observation is ≥ that pixel's own H-th percentile
(its hottest observed timesteps) are counted. The |residual| threshold is still
the one from ALL timesteps, so a "large" error means large by the standard of
the whole test set; each pixel shows how many of its ~(100 − H) % hottest
timesteps had such an error.

Fixed threshold  (threshold=T  /  --threshold T)
------------------------------------------------
T (in the field's unit) replaces the prediction's own P-th percentile, so
several predictions are measured against the same error level (e.g. 2.41 K,
the P98 of the SRDRN MC-Dropout mean). File names are unchanged: write these
maps to a separate folder so the percentile-threshold maps are kept.

Usage (from the project root, so the utils.* imports resolve)
-------------------------------------------------------------
    python -m utils.residual_exceedance_map --pred predictions_test_mc_mean.nc
        --obs X_high_test_temporal.nc --outdir plots/metrics/p98/mc_mean
        --percentile 98 --hot_percentile 98 --label "MC-Dropout mean"
─────────────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import argparse
import os
import warnings

import numpy as np
import xarray as xr
import matplotlib
matplotlib.use('Agg')  # Use non-GUI backend for headless environments
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from utils.spatial_metric_maps import (
    _CARTOPY_AVAILABLE, _add_map_features, _inset_stats, _load_field,
)

if _CARTOPY_AVAILABLE:
    import cartopy.crs as ccrs

try:
    from utils.milan_boundaries import milan_pixel_masks
except ImportError:
    milan_pixel_masks = None


def _region_lines(count: np.ndarray, n_valid: np.ndarray,
                  muni: np.ndarray, prov: np.ndarray) -> list[str]:
    """Mean exceedance count (and mean share of valid timesteps) per region."""
    has_data = n_valid > 0
    lines = []
    for name, region in (("Municipality",     muni & has_data),
                         ("Rest of province", prov & ~muni & has_data),
                         ("Outside province", ~prov & has_data)):
        n_px = int(region.sum())
        if n_px == 0:
            lines.append(f"{name}: no pixels")
            continue
        share = 100.0 * float(np.mean(count[region] / n_valid[region]))
        lines.append(f"{name}: $\\bar{{x}}$ = {np.mean(count[region]):.1f}  "
                     f"({share:.2f} %, {n_px} px)")
    return lines


def compute_residual_exceedance(
    pred_path:  str,
    obs_path:   str,
    percentile: float = 98.0,
    var:        str   = "t2m",
    hot_percentile: float | None = None,
    threshold:  float | None = None,
) -> dict:
    """
    Count, per pixel, the timesteps with |pred − obs| above the domain-wide
    `percentile`-th percentile of |pred − obs| (all timesteps), split into
    over- and under-estimation. If *hot_percentile* is given, only timesteps
    with obs ≥ that pixel's hot_percentile-th percentile are counted (the
    |residual| threshold is unchanged). A given *threshold* replaces the
    percentile threshold. Needs no cartopy.

    Returns dict with 'threshold' (unit), 'lats', 'lons', 'n_t', 'n_valid' and
    the (lat, lon) count arrays 'all', 'over', 'under' (row 0 = north).
    """
    pred, obs = xr.align(_load_field(pred_path, var), _load_field(obs_path, var), join="inner")
    o   = obs.values.astype(np.float64)
    res = pred.values.astype(np.float64) - o                                # (T, H, W)
    n_t = res.shape[0]

    valid = np.isfinite(res)
    thr   = (float(threshold) if threshold is not None
             else float(np.percentile(np.abs(res[valid]), percentile)))

    if hot_percentile is not None:
        # Per pixel, keep only the hottest observed timesteps. `thr` above is
        # deliberately left as the all-timestep threshold.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN (masked) pixels
            hot_thr = np.nanpercentile(np.where(valid, o, np.nan), hot_percentile,
                                       axis=0, keepdims=True)
            valid &= o >= hot_thr                              # NaN obs / thr → False

    big = np.zeros(res.shape, dtype=bool)
    pos = np.zeros(res.shape, dtype=bool)
    big[valid] = np.abs(res[valid]) > thr
    pos[valid] = res[valid] > 0

    n_valid = valid.sum(axis=0)
    counts = {
        "all":   big.sum(axis=0),
        "over":  (big & pos).sum(axis=0),
        "under": (big & ~pos).sum(axis=0),
    }

    lats = pred["latitude"].values
    lons = pred["longitude"].values
    # imshow(origin="upper") in the plot → row 0 must be north
    if lats[0] < lats[-1]:
        lats    = lats[::-1]
        n_valid = n_valid[::-1, :]
        counts  = {k: v[::-1, :] for k, v in counts.items()}

    return {"threshold": thr, "lats": lats, "lons": lons, "n_t": n_t,
            "n_valid": n_valid, **counts}


def plot_residual_exceedance_map(
    pred_path:  str,
    obs_path:   str,
    out_dir:    str,
    percentile: float = 98.0,
    label:      str   = "",
    var:        str   = "t2m",
    unit:       str   = "K",
    dpi:        int   = 150,
    draw_milan: bool  = True,
    hot_percentile: float | None = None,
    vmax_all:   int | None = None,
    vmax_sign:  int | None = None,
    threshold:  float | None = None,
    threshold_note: str  = "",
) -> dict:
    """
    Map, per pixel, how many timesteps have |pred − obs| above the domain-wide
    `percentile`-th percentile of |pred − obs|. Saved as
    residual_exceedance_p<percentile>.png in *out_dir* (3 panels: all, over-,
    under-estimation), with mean counts for Milan municipality / rest of the
    province / outside the province when the shapefiles are available.
    If *hot_percentile* is given, only timesteps with obs ≥ that pixel's
    hot_percentile-th percentile are counted (the |residual| threshold is
    unchanged).
    vmax_all / vmax_sign: colour-bar maximum of the "all" panel / of the
    over- and under-estimation panels (auto = this prediction's largest count;
    pass them to put several predictions on one scale).
    threshold: fixed |residual| threshold replacing the percentile one;
    threshold_note: its origin, shown in the title (e.g. "P98 of SRDRN
    MC-Dropout mean").

    Returns the compute_residual_exceedance() dict.
    """
    if not _CARTOPY_AVAILABLE:
        raise RuntimeError("plot_residual_exceedance_map requires cartopy, which is not installed.")

    os.makedirs(out_dir, exist_ok=True)

    ex = compute_residual_exceedance(pred_path, obs_path, percentile, var, hot_percentile,
                                     threshold)
    thr, lats, lons, n_t, n_valid = ex["threshold"], ex["lats"], ex["lons"], ex["n_t"], ex["n_valid"]
    counts = {k: ex[k] for k in ("all", "over", "under")}

    muni = prov = None
    if milan_pixel_masks is not None:
        try:
            muni, prov = milan_pixel_masks(lats, lons)
        except Exception as e:
            print(f"  [WARN] Milan pixel masks unavailable ({e}) — region stats skipped.")

    n_considered = int(n_valid.sum())
    note = f" ({threshold_note})" if threshold_note else ""
    if threshold is not None:
        thr_txt = f"the fixed threshold {thr:.2f} {unit}{note}"
        print(f"\n  |residual| fixed threshold{note}: {thr:.3f} {unit}")
    else:
        thr_txt = f"the domain-wide P{percentile:g} ({thr:.2f} {unit})"
        print(f"\n  |residual| P{percentile:g} threshold (domain, all timesteps): {thr:.3f} {unit}")
    if hot_percentile is not None:
        print(f"  Obs ≥ P{hot_percentile:g} (per pixel): {n_considered:,} samples, "
              f"median {int(np.median(n_valid[n_valid > 0]))} timesteps per pixel")
    print(f"  Exceedances: {int(counts['all'].sum()):,} of {n_considered:,} samples considered "
          f"({int(counts['over'].sum()):,} over, {int(counts['under'].sum()):,} under)")
    if muni is not None:
        for key in ("all", "over", "under"):
            print(f"  [{key:>5}] " + "  |  ".join(_region_lines(counts[key], n_valid, muni, prov)))

    # ── figure ────────────────────────────────────────────────────────────────
    extent = [float(lons.min()), float(lons.max()), float(lats.min()), float(lats.max())]
    if vmax_all is None:
        vmax_all  = max(int(counts["all"].max()), 1)
    if vmax_sign is None:
        vmax_sign = max(int(counts["over"].max()), int(counts["under"].max()), 1)  # shared → comparable

    panels = [
        ("all",   "YlOrRd", vmax_all,  f"|residual| > {thr:.2f} {unit}"),
        ("over",  "Reds",   vmax_sign, f"Over-estimation  (residual > +{thr:.2f} {unit})"),
        ("under", "Blues",  vmax_sign, f"Under-estimation  (residual < −{thr:.2f} {unit})"),
    ]

    if hot_percentile is not None:
        med_hot    = int(np.median(n_valid[n_valid > 0]))
        cbar_label = f"Timesteps  (of ~{med_hot} hottest per pixel)"
        subset_txt = (f"hottest observed timesteps (obs ≥ per-pixel P{hot_percentile:g}, "
                      f"~{med_hot} per pixel) with |pred − obs| above "
                      + (thr_txt if threshold is not None else f"the all-timestep {thr_txt[4:]}"))
        fname = f"residual_exceedance_p{percentile:g}_hot_p{hot_percentile:g}.png"
    else:
        cbar_label = f"Timesteps  (of {n_t})"
        subset_txt = f"timesteps with |pred − obs| above {thr_txt},  {n_t} test timesteps"
        fname = f"residual_exceedance_p{percentile:g}.png"

    fig, axes = plt.subplots(1, 3, figsize=(22, 6.5),
                             subplot_kw={"projection": ccrs.PlateCarree()})

    for ax, (key, cmap, vmax, title) in zip(axes, panels):
        data = np.where(n_valid > 0, counts[key], np.nan)   # never-valid pixels left blank
        ax.set_title(title, fontsize=11, fontweight="bold", pad=5)
        _add_map_features(ax, extent, draw_milan)
        im = ax.imshow(
            data, origin="upper", extent=extent,
            transform=ccrs.PlateCarree(),
            cmap=cmap, vmin=0, vmax=vmax, zorder=3, interpolation="nearest",
        )
        cb = fig.colorbar(im, ax=ax, orientation="horizontal",
                          pad=0.05, fraction=0.04, aspect=35)
        cb.ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        cb.set_label(cbar_label, fontsize=8)
        cb.ax.tick_params(labelsize=7)
        if muni is not None:
            _inset_stats(ax, _region_lines(counts[key], n_valid, muni, prov))

    who = f" — {label}" if label else ""
    fig.suptitle(
        f"Extreme residuals per pixel{who}\n{subset_txt}",
        fontsize=14, fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    path = os.path.join(out_dir, fname)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    print(f"  ✓ {path}")
    plt.close(fig)

    return ex


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
def _parse_args():
    p = argparse.ArgumentParser(
        description="Map the per-pixel number of extreme residuals "
                    "(|pred − obs| above a domain-wide percentile)."
    )
    p.add_argument("--pred",       required=True, help="Predictions NetCDF path")
    p.add_argument("--obs",        required=True, help="Ground-truth NetCDF path")
    p.add_argument("--outdir",     default="plots/metrics/p98")
    p.add_argument("--percentile", type=float, default=98.0)
    p.add_argument("--label",      default="", help="Prediction name for the figure title")
    p.add_argument("--hot_percentile", type=float, default=None,
                   help="Only count timesteps where obs ≥ this per-pixel percentile (e.g. 98)")
    p.add_argument("--threshold",  type=float, default=None,
                   help="Fixed |residual| threshold in --unit, replacing the percentile one (e.g. 2.41)")
    p.add_argument("--var",        default="t2m")
    p.add_argument("--unit",       default="K")
    p.add_argument("--dpi",        type=int, default=150)
    p.add_argument("--no_milan",   action="store_true",
                   help="Disable Milan municipality/province boundary overlay")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    plot_residual_exceedance_map(
        pred_path  = args.pred,
        obs_path   = args.obs,
        out_dir    = args.outdir,
        percentile = args.percentile,
        label      = args.label,
        var        = args.var,
        unit       = args.unit,
        dpi        = args.dpi,
        draw_milan = not args.no_milan,
        hot_percentile = args.hot_percentile,
        threshold  = args.threshold,
    )
