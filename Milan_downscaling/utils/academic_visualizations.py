"""
academic_visualizations.py
===========================
Two publication-ready figures for a downscaling paper:

  1. plot_median_absolute_error()  –  pixel-wise median |pred − obs| map
  2. plot_heatwave_snapshot()      –  obs | pred | error triplet for the
                                      warmest JJA timestep in the test period
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')  # Use non-GUI backend for headless environments
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.colors import TwoSlopeNorm

# cartopy + milan_boundaries are optional. Guard both so a machine without them
# doesn't kill the whole pipeline at import time (main.py imports this module
# unconditionally); plot_academic_figures() bails out cleanly if cartopy is gone.
try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    _CARTOPY_AVAILABLE = True
except ImportError:
    ccrs = cfeature = None
    _CARTOPY_AVAILABLE = False
    print("  [INFO] cartopy not found — academic visualizations will be skipped.")

try:
    from utils.milan_boundaries import add_milan_boundaries
except ImportError:
    def add_milan_boundaries(ax, **kwargs):  # no-op fallback
        return

# ── Shared aesthetic constants ────────────────────────────────────────────────
_PROJ   = ccrs.PlateCarree() if _CARTOPY_AVAILABLE else None
_FONT   = "DejaVu Sans"
_DPI    = 600
# Boundary legend under the map: the tight extent leaves no empty corner, so
# the default lower-right legend would sit on top of data
_LEGEND_BELOW = dict(loc="upper center", bbox_to_anchor=(0.5, -0.14),
                     ncol=2, frameon=False)
_LAND   = (cfeature.NaturalEarthFeature(
              "physical", "land", "50m",
              edgecolor="k", facecolor="none", linewidth=0.4
          ) if _CARTOPY_AVAILABLE else None)
_BORDER = (cfeature.NaturalEarthFeature(
              "cultural", "admin_0_countries", "50m",
              edgecolor="#444444", facecolor="none", linewidth=0.35
          ) if _CARTOPY_AVAILABLE else None)


# ── helpers ───────────────────────────────────────────────────────────────────

def _add_map_features(ax: plt.Axes) -> None:
    """Attach coastlines, borders and gridlines to a GeoAxes."""
    ax.add_feature(_LAND)
    ax.add_feature(_BORDER)
    gl = ax.gridlines(
        draw_labels=True, linewidth=0.3,
        color="grey", alpha=0.5, linestyle="--",
    )
    gl.top_labels    = False
    gl.right_labels  = False
    gl.xlabel_style  = {"size": 7}
    gl.ylabel_style  = {"size": 7}
    gl.xlocator = mticker.MaxNLocator(4)
    gl.ylocator = mticker.MaxNLocator(4)

def _extent(da: xr.DataArray) -> list[float]:
    """
    [lon_min, lon_max, lat_min, lat_max] padded by one grid spacing.

    pcolormesh (shading="auto") draws the outermost cells half a spacing beyond
    their centres, so one spacing shows those cells whole plus a thin margin.
    A fixed 0.3° pad left the ~1.25° x 0.65° Milan domain filling only about
    half of each panel.
    """
    def _step(coord: xr.DataArray) -> float:
        v = np.asarray(coord.values, dtype=float)
        return float(np.nanmedian(np.abs(np.diff(v)))) if v.size > 1 else 0.05

    dlon, dlat = _step(da.longitude), _step(da.latitude)
    return [
        float(da.longitude.min()) - dlon, float(da.longitude.max()) + dlon,
        float(da.latitude.min())  - dlat, float(da.latitude.max())  + dlat,
    ]


def _colorbar(fig, im, ax, label: str, orientation: str = "vertical",
              extend: str = "neither") -> None:
    """
    Attach a labelled colorbar as long as the drawn map.

    GeoAxes shrink to the data aspect at draw time, so fig.colorbar(ax=...)
    sized from the original axes box ends up far taller than a wide, flat
    domain. An inset in axes coordinates follows the drawn map instead.
    """
    bounds = ([1.03, 0.0, 0.035, 1.0] if orientation == "vertical"
              else [0.0, -0.25, 1.0, 0.05])
    cax = ax.inset_axes(bounds)
    cb = fig.colorbar(im, cax=cax, orientation=orientation, extend=extend)
    cb.set_label(label, fontsize=9)
    cb.ax.tick_params(labelsize=8)


def _extend_for(data: np.ndarray, vmin: float, vmax: float) -> str:
    """Colorbar `extend` value flagging exactly the ends where `data` is clipped."""
    below = bool(np.nanmin(data) < vmin)
    above = bool(np.nanmax(data) > vmax)
    return {(False, False): "neither", (True, False): "min",
            (False, True): "max", (True, True): "both"}[(below, above)]


def pixel_median_absolute_error(preds_da: xr.DataArray, obs_da: xr.DataArray) -> np.ndarray:
    """Pixel-wise median |pred − obs| over the shared timesteps, (H, W)."""
    preds_da, obs_da = xr.align(preds_da, obs_da, join="inner")
    return np.abs(preds_da - obs_da).median(dim="valid_time").values


def medae_colour_limit(medae_np: np.ndarray) -> float:
    """Default MedAE colour maximum: 98th percentile over the pixels (the top
    2 % saturate), floored at 0.01."""
    return max(float(np.nanpercentile(medae_np, 98)), 0.01)


# ─────────────────────────────────────────────────────────────────────────────
# Figure 1: Pixel-wise Median Absolute Error map
# ─────────────────────────────────────────────────────────────────────────────

def plot_median_absolute_error(
    preds_da: xr.DataArray,
    obs_da:   xr.DataArray,
    plot_dir: str | Path,
    unit:     str = "K",
    fname:    str = "fig_median_absolute_error.pdf",
    vmax:     float | None = None,
) -> None:
    """
    Compute and plot the pixel-wise median absolute error (MedAE) between
    downscaled predictions and high-resolution observations over the full
    test period.

    The MedAE is preferred over RMSE for spatial maps because:
      - it is robust to outlier timesteps (e.g. a single bad storm day
        does not dominate the colour scale);
      - its interpretation is straightforward: "half of the time the error
        at this pixel is smaller than this value".
    """
    plot_dir = Path(plot_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)

    # ── align on time to be safe ──────────────────────────────────────────────
    preds_da, obs_da = xr.align(preds_da, obs_da, join="inner")

    # ── pixel-wise median |error| over time ───────────────────────────────────
    medae_np = pixel_median_absolute_error(preds_da, obs_da)   # (H, W)

    # ── summary statistics for the subtitle ───────────────────────────────────
    domain_medae = float(np.nanmedian(medae_np))
    domain_max   = float(np.nanmax(medae_np))

    # clip top 2 % for colour range unless a fixed maximum is given
    if vmax is None:
        vmax = medae_colour_limit(medae_np)

    # ── figure layout ─────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(7, 5.5), dpi=_DPI)
    ax  = fig.add_subplot(1, 1, 1, projection=_PROJ)

    im = ax.pcolormesh(
        obs_da.longitude.values, obs_da.latitude.values, medae_np,
        cmap="YlOrRd", vmin=0.0, vmax=vmax,
        transform=_PROJ, shading="auto",
    )
    _add_map_features(ax)
    add_milan_boundaries(ax, legend_kwargs=_LEGEND_BELOW)
    ax.set_extent(_extent(obs_da), crs=_PROJ)

    # ── annotations ───────────────────────────────────────────────────────────
    ax.set_title(
        "Pixel-wise Median Absolute Error — test period",
        fontsize=11, fontweight="bold", pad=18,
    )
    # stats line as plain text between title and map: a second loc="right"
    # title shares the title baseline and printed over the main title
    ax.text(
        0.5, 1.02,
        f"Domain median MedAE = {domain_medae:.3f} {unit}   "
        f"|   Domain max MedAE = {domain_max:.3f} {unit}",
        transform=ax.transAxes, ha="center", va="bottom",
        fontsize=8, color="#555555",
    )

    # vmin=0 floor; vmax is percentile-clipped (top 2%) — flag the ends that
    # actually clip
    _colorbar(fig, im, ax, f"MedAE  [{unit}]",
              extend=_extend_for(medae_np, 0.0, vmax))

    fig.tight_layout()
    out = plot_dir / fname
    fig.savefig(out, dpi=_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Median absolute error map saved → {out}")


# ─────────────────────────────────────────────────────────────────────────────
# Figure 2: Heatwave snapshot  (obs | pred | signed error)
# ─────────────────────────────────────────────────────────────────────────────

def _detect_heatwave_day(
    obs_da:      xr.DataArray,
    jja_only:    bool = True,
    top_k_steps: int  = 5,
) -> tuple[pd.Timestamp, xr.DataArray, list[int]]:
    """
    Identify the JJA timestep in the test period with the highest domain-mean
    observed temperature (observation-based, not a model-dependent criterion).

    The time axis is sub-daily here (12 steps per JJA day), so this ranks
    TIMESTEPS, not days — hence the full timestamp is returned rather than a
    date string, and the caller must match on it exactly.

    The ranking can only pick among the hours present in the data. The Milan
    files hold night-time hours only (00–06 and 19–23 UTC), so the result is
    the warmest AVAILABLE timestep (in practice 19 UTC), not the daytime heat
    peak. The available hours are returned so the caller can say so.
    """
    da = obs_da.copy()

    # ── restrict to JJA (June–July–August) ───────────────────────────────────
    if jja_only:
        times    = pd.DatetimeIndex(da.valid_time.values)
        jja_mask = times.month.isin([6, 7, 8])
        if jja_mask.sum() == 0:
            warnings.warn(
                "No JJA timesteps found in test period — "
                "falling back to full period.", stacklevel=2
            )
            jja_mask = np.ones(len(times), dtype=bool)
        da = da.isel(valid_time=np.where(jja_mask)[0])

    # ── hours of day the ranking can choose from ─────────────────────────────
    hours = sorted({int(h) for h in pd.DatetimeIndex(da.valid_time.values).hour})
    if len(hours) < 24:
        print(f"  [Heatwave detection]  Only UTC hours {hours} are present — the "
              f"pick is the warmest available timestep, not the daily peak.")

    # ── domain-mean temperature per timestep ──────────────────────────────────
    # Fully-masked timesteps (every pixel invalid) yield an all-NaN slice; the
    # nanmean warning it raises is expected and handled explicitly below.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        domain_mean = da.mean(dim=["latitude", "longitude"])

    # np.argsort sorts NaN to the END of ascending order, so a bare [::-1]
    # would hoist those fully-masked timesteps to the FRONT of the "hottest"
    # ranking — and disagree with .argmax(), which skips NaN. Rank on values
    # with the invalid steps pushed to -inf so both agree.
    dm_vals  = domain_mean.values
    dm_valid = np.isfinite(dm_vals)
    if not dm_valid.any():
        raise ValueError(
            "Every candidate timestep has an all-NaN domain mean — no valid "
            "observation field to pick a heatwave snapshot from."
        )
    n_invalid = int((~dm_valid).sum())
    if n_invalid:
        print(f"  [Heatwave detection]  {n_invalid} fully-masked timestep(s) "
              f"excluded from the ranking.")

    order     = np.argsort(np.where(dm_valid, dm_vals, -np.inf))[::-1]
    peak_idx  = int(order[0])
    peak_time = pd.Timestamp(da.valid_time.values[peak_idx])

    print(f"  [Heatwave detection]  Warmest JJA domain-mean timestep → "
          f"{peak_time:%Y-%m-%d %H:%M} UTC"
          f"  ({float(dm_vals[peak_idx]):.2f} K)")

    # ── report top-k hottest timesteps for transparency in methods section ────
    top_k_idx    = order[:min(top_k_steps, int(dm_valid.sum()))]
    top_k_stamps = [
        f"{pd.Timestamp(da.valid_time.values[i]):%Y-%m-%d %H:%M}"
        for i in top_k_idx
    ]
    print(f"  Top-{len(top_k_stamps)} hottest JJA timesteps: {top_k_stamps}")

    return peak_time, da.isel(valid_time=peak_idx), hours


def _heatwave_fields(
    preds_da: xr.DataArray,
    obs_da:   xr.DataArray,
    jja_only: bool = True,
) -> tuple[pd.Timestamp, xr.DataArray, xr.DataArray, list[int]]:
    """Observed and predicted field at the warmest JJA timestep of *obs_da*
    (see _detect_heatwave_day): (peak_time, obs_slice, pred_slice, hours)."""
    preds_da, obs_da = xr.align(preds_da, obs_da, join="inner")

    # observation-based selection → no information leakage
    peak_time, obs_slice, hours = _detect_heatwave_day(obs_da, jja_only=jja_only)

    # Match the SAME timestep in the predictions. Matching on the date string
    # alone picks the first of that day's 12 hourly steps, so panel (a) and
    # panels (b)/(c) would show different hours and the snapshot RMSE/bias
    # would be contaminated by the diurnal cycle.
    pred_times = np.asarray(preds_da.valid_time.values)
    match_idx  = np.where(pred_times == peak_time.to_datetime64())[0]
    if match_idx.size == 0:
        raise ValueError(
            f"Peak heatwave timestep {peak_time:%Y-%m-%d %H:%M} UTC not found in preds_da. "
            "Check that preds_da and obs_da share the same time axis."
        )
    return peak_time, obs_slice, preds_da.isel(valid_time=int(match_idx[0])), hours


def _snapshot_colour_limits(obs_np: np.ndarray, pred_np: np.ndarray) -> dict[str, float]:
    """Default colour limits of the heatwave snapshot.

    Temperature: 2nd–98th percentile over BOTH fields, shared by the obs and
    prediction panels (obs-only limits left ~18% of the warm-biased prediction
    pixels saturated above the top of the scale). Error: 97th percentile of
    |pred − obs|, floored at 0.01, symmetric about 0."""
    both = np.concatenate([obs_np.ravel(), pred_np.ravel()])
    return {
        "t_vmin":     float(np.nanpercentile(both, 2)),
        "t_vmax":     float(np.nanpercentile(both, 98)),
        "error_vabs": max(float(np.nanpercentile(np.abs(pred_np - obs_np), 97)), 0.01),
    }


def heatwave_colour_limits(
    preds_da: xr.DataArray,
    obs_da:   xr.DataArray,
    jja_only: bool = True,
) -> dict[str, float]:
    """The colour limits plot_heatwave_snapshot() picks by default for this
    prediction (keys t_vmin, t_vmax, error_vabs); pass them to another call to
    draw it on the same scales."""
    _, obs_slice, pred_slice, _ = _heatwave_fields(preds_da, obs_da, jja_only)
    return _snapshot_colour_limits(obs_slice.values, pred_slice.values)


def plot_heatwave_snapshot(
    preds_da:   xr.DataArray,
    obs_da:     xr.DataArray,
    plot_dir:   str | Path,
    unit:       str   = "K",
    jja_only:   bool  = True,
    error_vabs: float | None = None,
    fname:      str   = "fig_heatwave_snapshot.pdf",
    pred_label: str   = "SRDRN",
    t_vmin:     float | None = None,
    t_vmax:     float | None = None,
) -> None:
    """
    Three-panel figure for the warmest JJA timestep in the test period:
        Panel A  –  High-resolution observation
        Panel B  –  Downscaled prediction
        Panel C  –  Signed error  (pred − obs),  diverging colourmap

    The timestep is selected objectively (highest domain-mean JJA temperature
    over the observations), which is fully defensible in a methods section.

    Parameters
    ----------
    preds_da    : xr.DataArray  (valid_time, latitude, longitude)
    obs_da      : xr.DataArray  (valid_time, latitude, longitude)
    plot_dir    : output directory
    unit        : physical unit label
    jja_only    : restrict peak search to JJA months (recommended)
    error_vabs  : symmetric colour limit for error panel; auto-computed if None
    fname       : output file name
    pred_label  : which prediction preds_da is (e.g. "SRDRN, MC-Dropout mean"),
                  shown in the panel (b) title
    t_vmin, t_vmax : temperature colour limits of panels (a) and (b);
                  auto-computed if None (see _snapshot_colour_limits)
    """
    plot_dir = Path(plot_dir)
    plot_dir.mkdir(parents=True, exist_ok=True)

    # ── heatwave timestep, observed and predicted ─────────────────────────────
    peak_time, obs_slice, pred_slice, hours = _heatwave_fields(preds_da, obs_da, jja_only)
    peak_label = f"{peak_time:%Y-%m-%d %H:%M} UTC"

    obs_np  = obs_slice.values
    pred_np = pred_slice.values
    err_np  = pred_np - obs_np        # signed error: + = warm bias, − = cold bias

    lons   = obs_da.longitude.values
    lats   = obs_da.latitude.values
    extent = _extent(obs_da)

    # ── colour scales ─────────────────────────────────────────────────────────
    # Shared temperature scale for obs & pred and a diverging error scale
    # centred at 0 (see _snapshot_colour_limits); explicit t_vmin / t_vmax /
    # error_vabs override them.
    auto       = _snapshot_colour_limits(obs_np, pred_np)
    t_vmin     = auto["t_vmin"]     if t_vmin     is None else t_vmin
    t_vmax     = auto["t_vmax"]     if t_vmax     is None else t_vmax
    error_vabs = auto["error_vabs"] if error_vabs is None else error_vabs
    err_norm = TwoSlopeNorm(vmin=-error_vabs, vcenter=0.0, vmax=error_vabs)

    # ── figure ────────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(
        1, 3,
        figsize=(13, 4.5),
        subplot_kw={"projection": _PROJ},
        dpi=_DPI,
    )

    panel_data   = [obs_np, pred_np, err_np]
    panel_norms  = [
        mpl.colors.Normalize(vmin=t_vmin, vmax=t_vmax),
        mpl.colors.Normalize(vmin=t_vmin, vmax=t_vmax),
        err_norm,
    ]
    panel_cmaps  = ["RdYlBu_r", "RdYlBu_r", "RdBu_r"]
    panel_titles = [
        "(a)  Observation  (MERIDA high-res)",
        f"(b)  Prediction  ({pred_label})",
        "(c)  Signed error  (pred − obs)",
    ]
    panel_labels = [
        f"T2m  [{unit}]",
        f"T2m  [{unit}]",
        f"Error  [{unit}]",
    ]
    # All three scales are percentile-clipped, so flag whichever ends actually
    # clip (the error panel used to say "neither" while ~3% of it saturated)
    panel_extends = [
        _extend_for(obs_np,  t_vmin, t_vmax),
        _extend_for(pred_np, t_vmin, t_vmax),
        _extend_for(err_np,  -error_vabs, error_vabs),
    ]

    for i, (ax, data, norm, cmap, title, label, extend) in enumerate(zip(
        axes, panel_data, panel_norms, panel_cmaps, panel_titles, panel_labels, panel_extends
    )):
        im = ax.pcolormesh(
            lons, lats, data,
            norm=norm, cmap=cmap,
            transform=_PROJ, shading="auto",
        )
        _add_map_features(ax)
        # one legend for the figure, under the middle panel
        add_milan_boundaries(ax, add_legend=(i == 1), legend_kwargs=_LEGEND_BELOW)
        ax.set_extent(extent, crs=_PROJ)
        ax.set_title(title, fontsize=9, fontweight="bold", pad=5)
        _colorbar(fig, im, ax, label, extend=extend)

    # ── global title with snapshot metrics ───────────────────────────────────
    rmse_snap = float(np.sqrt(np.nanmean(err_np ** 2)))
    bias_snap = float(np.nanmean(err_np))
    # Without daytime hours the pick is an evening/night step, not the heat peak
    night_only = not any(9 <= h <= 17 for h in hours)
    when = peak_label + ("  (night-time data only)" if night_only else "")
    fig.tight_layout()
    # Put the suptitle just above the drawn maps: GeoAxes shrink to the flat
    # domain's aspect, so a fixed y left a wide empty band under the title.
    for ax in axes:
        ax.apply_aspect()
    top = max(ax.get_position().y1 for ax in axes)
    fig.suptitle(
        f"Warmest JJA timestep  —  {when}  "
        f"|  Snapshot RMSE = {rmse_snap:.3f} {unit}   "
        f"Mean bias = {bias_snap:+.3f} {unit}",
        fontsize=10, fontweight="bold", va="bottom",
        y=top + 0.35 / fig.get_figheight(),
    )
    out = plot_dir / fname
    fig.savefig(out, dpi=_DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✓ Heatwave snapshot saved → {out}")


# ─────────────────────────────────────────────────────────────────────────────
# Convenience wrapper: run both figures in one call
# ─────────────────────────────────────────────────────────────────────────────

def plot_academic_figures(
    preds_da:   xr.DataArray,
    obs_da:     xr.DataArray,
    plot_dir:   str | Path,
    unit:       str = "K",
    pred_label: str = "SRDRN",
    medae_vmax: float | None = None,
    heatwave_limits: dict | None = None,
) -> None:
    """Generate both publication figures. Drop-in call from main.py.
    medae_vmax and heatwave_limits (keys t_vmin, t_vmax, error_vabs, as from
    heatwave_colour_limits()) fix the colour scales; default: from the data."""
    print("\n[ACADEMIC VISUALIZATIONS]\n")
    if not _CARTOPY_AVAILABLE:
        print("  [WARN] cartopy not installed — skipping academic figures.")
        return
    plot_median_absolute_error(preds_da, obs_da, plot_dir, unit=unit, vmax=medae_vmax)
    plot_heatwave_snapshot(preds_da, obs_da, plot_dir, unit=unit, pred_label=pred_label,
                           **(heatwave_limits or {}))
    print("\n  Both figures written to:", plot_dir)
