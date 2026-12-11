"""
spatial_metric_maps.py
======================
Produces pixel-wise statistical metric maps from SRDRNN downscaling output.

Metrics implemented (all computed over the full temporal axis, every pixel)
---------------------------------------------------------------------------
  • Mean Bias  — mean(pred − obs)                       diverging RdBu_r
  • Std  Bias  — std (pred − obs)                       sequential YlOrRd
  • RMSE       — sqrt(mean((pred − obs)²))              sequential plasma
  • R²         — 1 − SS_res / SS_tot                    sequential RdYlGn

Each metric gets its own individual figure + a 2×2 combined panel figure.

Optional extreme subset  (percentile=P  /  --percentile P)
---------------------------------------------------------
  For every pixel, only the timesteps where the observation is ≥ that pixel's
  own P-th percentile over the test period are kept, together with the
  prediction at the same timesteps; the four metrics are computed on that
  subset.  R² there is relative to the subset's own mean, so it is much lower
  than on the full series.

Usage (CLI)
-----------
    python spatial_metric_maps.py \
        --pred   outputs/predictions.nc \
        --obs    outputs/y_test.nc      \
        --outdir outputs/plots/metrics

Usage (import)
--------------
    from utils.spatial_metric_maps import plot_spatial_metric_maps
    results = plot_spatial_metric_maps(pred_path, obs_path, out_dir, unit="K")
    # results is a dict: {"mean_bias", "std_bias", "rmse", "r2"}
"""

import argparse
import os
import warnings

import numpy as np
import xarray as xr
import matplotlib
matplotlib.use('Agg')  # Use non-GUI backend for headless environments
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

# cartopy is required for the projected maps. Guard the import so a machine
# without it doesn't kill the whole pipeline at import time (main.py imports
# this module unconditionally); plot_spatial_metric_maps() then raises a clear
# error only if it is actually called.
try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
    _CARTOPY_AVAILABLE = True
except ImportError:
    _CARTOPY_AVAILABLE = False
    print("  [INFO] cartopy not found — spatial_metric_maps will be unavailable.")

# Milan boundaries overlay (optional — gracefully skipped if shapefiles missing)
try:
    from utils.milan_boundaries import add_milan_boundaries as _add_milan_boundaries
    _MILAN_AVAILABLE = True
except ImportError:
    try:
        from milan_boundaries import add_milan_boundaries as _add_milan_boundaries
        _MILAN_AVAILABLE = True
    except ImportError:
        _MILAN_AVAILABLE = False
        print("  [INFO] milan_boundaries module not found — "
              "Milan overlays will be skipped.")


# ── Colour palettes ───────────────────────────────────────────────────────────
_BIAS_CMAP = "RdBu_r"    # diverging  — cold bias blue, warm bias red
_STD_CMAP  = "YlOrRd"    # sequential — low → high error spread
_RMSE_CMAP = "plasma"    # sequential — low → high error magnitude
_R2_CMAP   = "RdYlGn"    # diverging  — poor (red) → perfect (green)


# ─────────────────────────────────────────────────────────────────────────────
# Milan boundary overlay helper
# ─────────────────────────────────────────────────────────────────────────────
def _maybe_add_milan(ax, draw_milan: bool) -> None:
    """Draw Milan municipality + province boundaries if available and requested."""
    if draw_milan and _MILAN_AVAILABLE:
        _add_milan_boundaries(ax)
    elif draw_milan and not _MILAN_AVAILABLE:
        print("  [WARN] Milan boundaries requested but module not available — skipping.")


# ─────────────────────────────────────────────────────────────────────────────
# I/O helpers
# ─────────────────────────────────────────────────────────────────────────────
def _load_field(path: str, var: str = "t2m") -> xr.DataArray:
    """Load a DataArray from a NetCDF file, selecting *var* if present."""
    ds = xr.open_dataset(path)
    if var in ds:
        return ds[var]
    first = list(ds.data_vars)[0]
    print(f"  [WARN] Variable '{var}' not found in {path}; using '{first}'.")
    return ds[first]


# ─────────────────────────────────────────────────────────────────────────────
# Metric computation  (all timesteps, or the obs ≥ P-th percentile subset)
# ─────────────────────────────────────────────────────────────────────────────
def compute_pixel_metrics(
    pred: xr.DataArray,
    obs:  xr.DataArray,
    time_dim: str = "valid_time",
    percentile: float | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """
    Compute four pixel-wise metrics over the full temporal axis.

    Parameters
    ----------
    pred, obs  : xr.DataArray  (time, lat, lon)
    time_dim   : name of the time coordinate
    percentile : if given, per pixel keep only the timesteps where obs ≥ that
                 pixel's own `percentile`-th percentile (and the prediction at
                 the same timesteps) before computing the metrics

    Returns
    -------
    lats       : 1-D array
    lons       : 1-D array
    metrics    : dict with keys
                   'mean_bias'  (lat × lon)
                   'std_bias'   (lat × lon)
                   'rmse'       (lat × lon)
                   'r2'         (lat × lon)  — can contain values < 0 for very
                                               poor pixels; clipped to [-0.5, 1]
                                               only for display, not here
    """
    # Align on the shared time axis (handles minor coordinate mismatches)
    pred, obs = xr.align(pred, obs, join="inner")

    p = pred.values.astype(np.float64)   # (T, H, W)
    o = obs.values.astype(np.float64)

    if percentile is not None:
        # Threshold from the observations only; predictions are taken at the
        # same timesteps, so the metrics describe skill on observed extremes.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)   # all-NaN (masked) pixels
            thr  = np.nanpercentile(o, percentile, axis=0, keepdims=True)
            keep = (o >= thr) & np.isfinite(p)                # NaN obs / thr → False
        p = np.where(keep, p, np.nan)
        o = np.where(keep, o, np.nan)

        n_kept = keep.sum(axis=0)
        n_kept = n_kept[n_kept > 0]
        if n_kept.size:
            print(f"  Obs ≥ P{percentile:g} subset: median {int(np.median(n_kept))} "
                  f"timesteps per pixel (min {int(n_kept.min())}, "
                  f"max {int(n_kept.max())}) of {o.shape[0]}")

    bias = p - o                                         # (T, H, W)

    mean_bias = np.nanmean(bias,        axis=0)          # (H, W)
    std_bias  = np.nanstd (bias,        axis=0)
    rmse      = np.sqrt(np.nanmean(bias ** 2, axis=0))

    # R²  =  1  −  SS_res / SS_tot   (computed per pixel over time)
    ss_res = np.nansum((p - o) ** 2,               axis=0)
    ss_tot = np.nansum((o - np.nanmean(o, axis=0, keepdims=True)) ** 2, axis=0)
    # Avoid division by zero for pixels with zero variance in observations
    with np.errstate(invalid="ignore", divide="ignore"):
        r2 = np.where(ss_tot > 0, 1.0 - ss_res / ss_tot, np.nan)

    lats = pred["latitude"].values
    lons = pred["longitude"].values

    # _render_map() below calls imshow(origin="upper"), i.e. row 0 = north.
    # If the NetCDF stores latitude ascending (row 0 = south), flip the metric
    # arrays (and lats) so the maps aren't upside-down — instead of asserting.
    if lats[0] < lats[-1]:
        lats      = lats[::-1]
        mean_bias = mean_bias[::-1, :]
        std_bias  = std_bias[::-1, :]
        rmse      = rmse[::-1, :]
        r2        = r2[::-1, :]

    return lats, lons, {
        "mean_bias": mean_bias,
        "std_bias":  std_bias,
        "rmse":      rmse,
        "r2":        r2,
    }


def auto_colour_limits(metrics: dict[str, np.ndarray]) -> dict[str, float]:
    """
    Default colour limits for one set of metric maps: the 98th percentile over
    the pixels of |mean bias|, bias std and RMSE (the top 2 % saturate).
    Keys match the vmax_* arguments of plot_spatial_metric_maps().
    """
    return {
        "vmax_bias": float(np.nanpercentile(np.abs(metrics["mean_bias"]), 98)),
        "vmax_std":  float(np.nanpercentile(metrics["std_bias"], 98)),
        "vmax_rmse": float(np.nanpercentile(metrics["rmse"], 98)),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Map rendering helpers
# ─────────────────────────────────────────────────────────────────────────────
def _add_map_features(ax, extent, draw_milan: bool = True):
    """Add coastlines, borders, land/ocean fill, gridlines and optionally Milan boundaries."""
    ax.set_extent(extent, crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.6, zorder=5)
    ax.add_feature(cfeature.BORDERS.with_scale("50m"),   linewidth=0.4,
                   linestyle="--", zorder=5)
    ax.add_feature(cfeature.LAND.with_scale("50m"),  facecolor="whitesmoke", zorder=0)
    ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="lightcyan",  zorder=0)
    # NOTE: no ax.legend() here — COASTLINE/BORDERS/LAND/OCEAN are added
    # without label=, so a legend() call at this point has no artists to
    # show and only emits a "no artists with labels" warning. The real
    # legend (with labeled artists) is created later in add_milan_boundaries().

    gl = ax.gridlines(draw_labels=True, linewidth=0.35, color="grey",
                      alpha=0.5, linestyle=":")
    gl.top_labels   = False
    gl.right_labels = False
    gl.xformatter   = LONGITUDE_FORMATTER
    gl.yformatter   = LATITUDE_FORMATTER
    gl.xlabel_style = {"size": 7}
    gl.ylabel_style = {"size": 7}

    _maybe_add_milan(ax, draw_milan)
    return ax


def _inset_stats(ax, lines: list[str]):
    """Add a small white text box in the lower-left corner of *ax*."""
    ax.text(
        0.02, 0.04, "\n".join(lines),
        transform=ax.transAxes, fontsize=8.5,
        verticalalignment="bottom",
        color="black",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white",
                  alpha=0.80, edgecolor="grey"),
        zorder=10,
    )


def _render_map(
    fig, ax, data: np.ndarray, extent: list,
    cmap, norm_or_kwargs: dict | mcolors.Normalize,
    cbar_label: str,
) -> None:
    """Render one metric field onto *ax*, add colourbar."""
    kw = ({"norm": norm_or_kwargs}
          if isinstance(norm_or_kwargs, mcolors.Normalize)
          else norm_or_kwargs)
    im = ax.imshow(
        data, origin="upper", extent=extent,
        transform=ccrs.PlateCarree(),
        cmap=cmap, zorder=3, interpolation="nearest", **kw
    )
    cb = fig.colorbar(im, ax=ax, orientation="horizontal",
                      pad=0.04, fraction=0.035, aspect=40)
    cb.set_label(cbar_label, fontsize=9)
    cb.ax.tick_params(labelsize=8)
    return im


# ─────────────────────────────────────────────────────────────────────────────
# Individual figure builders
# ─────────────────────────────────────────────────────────────────────────────
def _fig_mean_bias(mean_bias, extent, lats, lons, unit, vmax, dpi, out_dir, show,
                   draw_milan=True, title_suffix="SRDRNN Downscaling"):
    norm = mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    fig  = plt.figure(figsize=(10, 7))
    ax   = fig.add_axes([0.05, 0.12, 0.88, 0.80],
                        projection=ccrs.PlateCarree())
    ax.set_title(f"Mean Bias  ({unit})", fontsize=13, fontweight="bold", pad=8)
    _add_map_features(ax, extent, draw_milan)
    _render_map(fig, ax, mean_bias, extent, _BIAS_CMAP, norm,
                f"Bias  [prediction − observation]  ({unit})")
    _inset_stats(ax, [
        f"$\\bar{{x}}$  = {np.nanmean(mean_bias):.3f} {unit}",
        f"σ  = {np.nanstd(mean_bias):.3f} {unit}",
        f"MAE = {np.nanmean(np.abs(mean_bias)):.3f} {unit}",
    ])
    fig.suptitle(f"Pixel-wise Mean Bias — {title_suffix}",
                 fontsize=14, fontweight="bold", y=0.97)
    path = os.path.join(out_dir, "spatial_mean_bias.png")
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    print(f"  ✓ {path}")
    if show: plt.show()
    plt.close(fig)


def _fig_std_bias(std_bias, extent, lats, lons, unit, vmax, dpi, out_dir, show,
                  draw_milan=True, title_suffix="SRDRNN Downscaling"):
    fig = plt.figure(figsize=(10, 7))
    ax  = fig.add_axes([0.05, 0.12, 0.88, 0.80],
                       projection=ccrs.PlateCarree())
    ax.set_title(f"Std of Bias  ({unit})", fontsize=13, fontweight="bold", pad=8)
    _add_map_features(ax, extent, draw_milan)
    _render_map(fig, ax, std_bias, extent, _STD_CMAP,
                {"vmin": 0.0, "vmax": vmax},
                f"Std of Bias  ({unit})")
    _inset_stats(ax, [
        f"$\\bar{{x}}$   = {np.nanmean(std_bias):.3f} {unit}",
        f"max = {np.nanmax(std_bias):.3f} {unit}",
    ])
    fig.suptitle(f"Pixel-wise Bias Std — {title_suffix}",
                 fontsize=14, fontweight="bold", y=0.97)
    path = os.path.join(out_dir, "spatial_std_bias.png")
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    print(f"  ✓ {path}")
    if show: plt.show()
    plt.close(fig)


def _fig_rmse(rmse, extent, lats, lons, unit, vmax, dpi, out_dir, show,
              draw_milan=True, title_suffix="SRDRNN Downscaling"):
    fig = plt.figure(figsize=(10, 7))
    ax  = fig.add_axes([0.05, 0.12, 0.88, 0.80],
                       projection=ccrs.PlateCarree())
    ax.set_title(f"RMSE  ({unit})", fontsize=13, fontweight="bold", pad=8)
    _add_map_features(ax, extent, draw_milan)
    _render_map(fig, ax, rmse, extent, _RMSE_CMAP,
                {"vmin": 0.0, "vmax": vmax},
                f"RMSE  ({unit})")
    _inset_stats(ax, [
        f"$\\bar{{x}}$   = {np.nanmean(rmse):.3f} {unit}",
        f"med = {np.nanmedian(rmse):.3f} {unit}",
        f"max = {np.nanmax(rmse):.3f} {unit}",
    ])
    fig.suptitle(f"Pixel-wise RMSE — {title_suffix}",
                 fontsize=14, fontweight="bold", y=0.97)
    path = os.path.join(out_dir, "spatial_rmse.png")
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    print(f"  ✓ {path}")
    if show: plt.show()
    plt.close(fig)


def _fig_r2(r2, extent, lats, lons, dpi, out_dir, show, draw_milan=True,
            title_suffix="SRDRNN Downscaling"):
    # Clip display range to [-0.5, 1.0]; values below −0.5 are effectively
    # "model is useless" and distort the colour scale
    r2_disp = np.clip(r2, -0.5, 1.0)
    norm = mcolors.TwoSlopeNorm(vmin=-0.5, vcenter=0.0, vmax=1.0)

    fig = plt.figure(figsize=(10, 7))
    ax  = fig.add_axes([0.05, 0.12, 0.88, 0.80],
                       projection=ccrs.PlateCarree())
    ax.set_title("R²  (coefficient of determination)", fontsize=13,
                 fontweight="bold", pad=8)
    _add_map_features(ax, extent, draw_milan)
    _render_map(fig, ax, r2_disp, extent, _R2_CMAP, norm,
                "R²  (1 = perfect,  0 = climatological baseline,  <0 = worse than baseline)")
    _inset_stats(ax, [
        f"$\\bar{{x}}$   = {np.nanmean(r2):.3f}",
        f"med = {np.nanmedian(r2):.3f}",
        f"min = {np.nanmin(r2):.3f}",
    ])
    fig.suptitle(f"Pixel-wise R² — {title_suffix}",
                 fontsize=14, fontweight="bold", y=0.97)
    path = os.path.join(out_dir, "spatial_r2.png")
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    print(f"  ✓ {path}")
    if show: plt.show()
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# 2×2 combined panel
# ─────────────────────────────────────────────────────────────────────────────
def _fig_combined(metrics, extent, unit, vmaxes, dpi, out_dir, show, draw_milan=True,
                  title_suffix="SRDRNN Downscaling"):
    """2-row × 2-col panel: Mean Bias | Std Bias | RMSE | R²"""
    mean_bias = metrics["mean_bias"]
    std_bias  = metrics["std_bias"]
    rmse      = metrics["rmse"]
    r2        = np.clip(metrics["r2"], -0.5, 1.0)

    vmax_bias, vmax_std, vmax_rmse = vmaxes

    panels = [
        # (data, cmap, norm/kwargs, title, cbar_label)
        (mean_bias, _BIAS_CMAP,
         mcolors.TwoSlopeNorm(vmin=-vmax_bias, vcenter=0.0, vmax=vmax_bias),
         f"Mean Bias  ({unit})",
         f"Bias  [pred − obs]  ({unit})"),

        (std_bias, _STD_CMAP,
         {"vmin": 0.0, "vmax": vmax_std},
         f"Std of Bias  ({unit})",
         f"Std of Bias  ({unit})"),

        (rmse, _RMSE_CMAP,
         {"vmin": 0.0, "vmax": vmax_rmse},
         f"RMSE  ({unit})",
         f"RMSE  ({unit})"),

        (r2, _R2_CMAP,
         mcolors.TwoSlopeNorm(vmin=-0.5, vcenter=0.0, vmax=1.0),
         "R²",
         "R²  (−0.5 → 0 → 1)"),
    ]

    fig, axes = plt.subplots(
        2, 2, figsize=(18, 12),
        subplot_kw={"projection": ccrs.PlateCarree()},
    )
    fig.suptitle(f"Pixel-wise Metrics — {title_suffix}",
                 fontsize=16, fontweight="bold", y=1.01)

    for ax, (data, cmap, norm_or_kw, title, cbar_label) in zip(axes.flat, panels):
        ax.set_title(title, fontsize=11, fontweight="bold", pad=5)
        _add_map_features(ax, extent, draw_milan)
        kw = ({"norm": norm_or_kw}
              if isinstance(norm_or_kw, mcolors.Normalize) else norm_or_kw)
        im = ax.imshow(
            data, origin="upper", extent=extent,
            transform=ccrs.PlateCarree(),
            cmap=cmap, zorder=3, interpolation="nearest", **kw
        )
        cb = fig.colorbar(im, ax=ax, orientation="horizontal",
                          pad=0.05, fraction=0.04, aspect=35)
        cb.set_label(cbar_label, fontsize=8)
        cb.ax.tick_params(labelsize=7)

    fig.tight_layout()
    path = os.path.join(out_dir, "spatial_metrics_combined.png")
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    print(f"  ✓ {path}")
    if show: plt.show()
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Public entry point
# ─────────────────────────────────────────────────────────────────────────────
def plot_spatial_metric_maps(
    pred_path:  str,
    obs_path:   str,
    out_dir:    str         = "outputs/plots/metrics",
    var:        str         = "t2m",
    unit:       str         = "K",
    vmax_bias:  float|None  = None,
    vmax_std:   float|None  = None,
    vmax_rmse:  float|None  = None,
    dpi:        int         = 150,
    show:       bool        = False,
    draw_milan: bool        = True,
    percentile: float|None  = None,
    model_name: str         = "SRDRNN Downscaling",
) -> dict[str, np.ndarray]:
    """
    Compute and save pixel-wise metric maps: Mean Bias, Std Bias, RMSE, R².

    Parameters
    ----------
    pred_path   : path to predictions NetCDF
    obs_path    : path to ground-truth NetCDF
    out_dir     : output directory for PNG files
    var         : NetCDF variable name              (default 't2m')
    unit        : unit string for colour-bar labels (default 'K')
    vmax_bias   : symmetric colour limit for mean-bias map  (auto = 98th pct)
    vmax_std    : upper colour limit for std-bias map       (auto = 98th pct)
    vmax_rmse   : upper colour limit for RMSE map           (auto = 98th pct)
    dpi         : figure resolution
    show        : call plt.show() interactively
    draw_milan  : overlay Milan municipality + province boundaries (default True)
    percentile  : if given (e.g. 98), metrics use only the timesteps where obs ≥
                  that pixel's percentile, plus the predictions at those timesteps
    model_name  : name shown in the figure titles (default 'SRDRNN Downscaling')

    Returns
    -------
    dict with numpy arrays: 'mean_bias', 'std_bias', 'rmse', 'r2'
    """
    if not _CARTOPY_AVAILABLE:
        raise RuntimeError("plot_spatial_metric_maps requires cartopy, which is not installed.")

    os.makedirs(out_dir, exist_ok=True)

    # ── Load ──────────────────────────────────────────────────────────────────
    print(f"\n  Loading predictions : {pred_path}")
    pred = _load_field(pred_path, var)
    print(f"  Loading observations: {obs_path}")
    obs  = _load_field(obs_path,  var)

    # ── Compute all metrics (full data, or the obs ≥ P-th percentile subset) ──
    lats, lons, metrics = compute_pixel_metrics(pred, obs, percentile=percentile)
    title_suffix = model_name + (f"  (obs ≥ P{percentile:g}, per pixel)"
                                 if percentile is not None else "")

    mean_bias = metrics["mean_bias"]
    std_bias  = metrics["std_bias"]
    rmse      = metrics["rmse"]
    r2        = metrics["r2"]

    n_valid = int(np.sum(~np.isnan(mean_bias)))
    print(f"\n  Domain : lat [{lats.min():.2f}, {lats.max():.2f}]  "
          f"lon [{lons.min():.2f}, {lons.max():.2f}]")
    print(f"  Shape  : {mean_bias.shape}   ({n_valid} valid pixels)\n")
    print(f"  Mean Bias : μ={np.nanmean(mean_bias):.4f}  "
          f"range=[{np.nanmin(mean_bias):.4f}, {np.nanmax(mean_bias):.4f}] {unit}")
    print(f"  Std  Bias : μ={np.nanmean(std_bias):.4f}   "
          f"max={np.nanmax(std_bias):.4f} {unit}")
    print(f"  RMSE      : μ={np.nanmean(rmse):.4f}   "
          f"max={np.nanmax(rmse):.4f} {unit}")
    print(f"  R²        : μ={np.nanmean(r2):.4f}   "
          f"med={np.nanmedian(r2):.4f}   min={np.nanmin(r2):.4f}")

    # ── Colour limits (auto = 98th percentile to avoid outlier saturation) ────
    # utils/comparable_metric_maps.py passes all three to share one scale
    # across predictions.
    auto = auto_colour_limits(metrics)
    if vmax_bias is None:
        vmax_bias = auto["vmax_bias"]
    if vmax_std is None:
        vmax_std  = auto["vmax_std"]
    if vmax_rmse is None:
        vmax_rmse = auto["vmax_rmse"]

    extent = [float(lons.min()), float(lons.max()),
              float(lats.min()), float(lats.max())]

    print(f"\n  Colour limits → bias±{vmax_bias:.3f}  "
          f"std_max={vmax_std:.3f}  rmse_max={vmax_rmse:.3f}\n")

    # ── Individual figures ────────────────────────────────────────────────────
    _fig_mean_bias(mean_bias, extent, lats, lons, unit, vmax_bias, dpi, out_dir, show, draw_milan, title_suffix)
    _fig_std_bias (std_bias,  extent, lats, lons, unit, vmax_std,  dpi, out_dir, show, draw_milan, title_suffix)
    _fig_rmse     (rmse,      extent, lats, lons, unit, vmax_rmse, dpi, out_dir, show, draw_milan, title_suffix)
    _fig_r2       (r2,        extent, lats, lons,        dpi, out_dir, show, draw_milan, title_suffix)

    # ── Combined 2×2 panel ────────────────────────────────────────────────────
    _fig_combined(metrics, extent, unit,
                  (vmax_bias, vmax_std, vmax_rmse),
                  dpi, out_dir, show, draw_milan, title_suffix)

    print("\n  All metric maps saved successfully.")
    return metrics


# ── Backward-compatible alias ─────────────────────────────────────────────────
plot_spatial_bias_maps = plot_spatial_metric_maps


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
def _parse_args():
    p = argparse.ArgumentParser(
        description="Generate pixel-wise metric maps (Bias, Std, RMSE, R²) "
                    "from SRDRNN NetCDF output."
    )
    p.add_argument("--pred",      required=True,  help="Predictions NetCDF path")
    p.add_argument("--obs",       required=True,  help="Ground-truth NetCDF path")
    p.add_argument("--outdir",    default="outputs/plots/metrics")
    p.add_argument("--var",       default="t2m")
    p.add_argument("--unit",      default="K")
    p.add_argument("--vmax_bias", type=float, default=None,
                   help="Symmetric colour limit for bias map (auto if omitted)")
    p.add_argument("--vmax_std",  type=float, default=None,
                   help="Upper colour limit for std map      (auto if omitted)")
    p.add_argument("--vmax_rmse", type=float, default=None,
                   help="Upper colour limit for RMSE map     (auto if omitted)")
    p.add_argument("--dpi",       type=int, default=150)
    p.add_argument("--show",      action="store_true")
    p.add_argument("--no_milan",  action="store_true",
                   help="Disable Milan municipality/province boundary overlay")
    p.add_argument("--percentile", type=float, default=None,
                   help="Only use timesteps where obs ≥ this per-pixel percentile (e.g. 98)")
    p.add_argument("--model_name", default="SRDRNN Downscaling",
                   help="Name shown in the figure titles")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    plot_spatial_metric_maps(
        pred_path   = args.pred,
        obs_path    = args.obs,
        out_dir     = args.outdir,
        var         = args.var,
        unit        = args.unit,
        vmax_bias   = args.vmax_bias,
        vmax_std    = args.vmax_std,
        vmax_rmse   = args.vmax_rmse,
        dpi         = args.dpi,
        show        = args.show,
        draw_milan  = not args.no_milan,
        percentile  = args.percentile,
        model_name  = args.model_name,
    )