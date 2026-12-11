import numpy as np
import warnings
import matplotlib
matplotlib.use('Agg')  # Use non-GUI backend for headless environments
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import os

# cartopy is only needed for the projected map + coastlines/borders. Guard the
# import so a cluster without it doesn't kill the whole pipeline at import time
# (main.py imports this module unconditionally); fall back to a plain plot.
try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    from cartopy.mpl.gridliner import LONGITUDE_FORMATTER, LATITUDE_FORMATTER
    _CARTOPY_AVAILABLE = True
except ImportError:
    _CARTOPY_AVAILABLE = False
    print("  [INFO] cartopy not found — spatial_bias.py will save a plain "
          "(non-projected) bias map.")

# Milan boundaries overlay (optional — gracefully skipped if shapefiles missing),
# same guarded-import pattern used in utils/spatial_metric_maps.py.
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
              "Milan overlays will be skipped in spatial_bias.py.")


def compute_spatial_bias_map(preds_denorm, ytest_denorm, lats, lons, output_dir,
                              label="model", vmax=None, mask=None, draw_milan=True,
                              period=None):
    """
    Compute and plot per-pixel mean bias (prediction - observation).

    preds_denorm : np.ndarray, shape (N, H, W) — model predictions in °C
    ytest_denorm : np.ndarray, shape (N, H, W) — ground truth in °C
    lats, lons   : 1D arrays of coordinates
    output_dir   : path to save the figure
    label        : string label for the filename and title
    vmax         : symmetric colorbar limit (auto if None)
    mask         : optional boolean (or 1/0) array, shape (N, H, W) or (H, W),
                   marking valid pixels (True/1 = valid). Invalid pixels in
                   this pipeline are 0-filled (not NaN) in the data channel,
                   so they must be excluded explicitly via this mask (same
                   convention as elsewhere in the codebase, e.g.
                   `y_test_target[..., 1] == 1.0`) — otherwise they'd
                   silently contaminate the bias map and stats below.
    draw_milan   : overlay Milan municipality + province boundaries (default True)
    """
    if mask is not None:
        valid_mask = np.asarray(mask).astype(bool)
        preds_valid = np.where(valid_mask, preds_denorm, np.nan)
        ytest_valid = np.where(valid_mask, ytest_denorm, np.nan)
    else:
        print("  [WARNING] compute_spatial_bias_map: no `mask` provided — "
              "0-filled invalid pixels will NOT be excluded from the bias map.")
        preds_valid = preds_denorm
        ytest_valid = ytest_denorm

    # Per-pixel mean bias over valid samples only: shape (H, W). Pixels that are
    # invalid across every timestep give an all-NaN column -> silence the
    # "Mean of empty slice" RuntimeWarning spam.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        bias_map = np.nanmean(preds_valid - ytest_valid, axis=0)

    # Symmetric colorbar
    if vmax is None:
        vmax = np.nanpercentile(np.abs(bias_map), 95)

    norm = mcolors.TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)

    if _CARTOPY_AVAILABLE:
        proj = ccrs.PlateCarree()
        fig, ax = plt.subplots(figsize=(7, 5), subplot_kw={"projection": proj})
        extent = [float(np.min(lons)), float(np.max(lons)),
                  float(np.min(lats)), float(np.max(lats))]
        ax.set_extent(extent, crs=proj)
        ax.add_feature(cfeature.COASTLINE.with_scale("50m"), linewidth=0.6, zorder=5)
        ax.add_feature(cfeature.BORDERS.with_scale("50m"), linewidth=0.4,
                       linestyle="--", zorder=5)
        im = ax.pcolormesh(lons, lats, bias_map, cmap="RdBu_r", norm=norm,
                           transform=proj, zorder=3)
        gl = ax.gridlines(draw_labels=True, linewidth=0.35, color="grey",
                          alpha=0.5, linestyle=":")
        gl.top_labels = False
        gl.right_labels = False
        gl.xformatter = LONGITUDE_FORMATTER
        gl.yformatter = LATITUDE_FORMATTER
        ax.contour(lons, lats, bias_map, levels=[0], colors='k', linewidths=0.8,
                   linestyles='--', transform=proj, zorder=4)
        if draw_milan and _MILAN_AVAILABLE:
            _add_milan_boundaries(ax)
        elif draw_milan and not _MILAN_AVAILABLE:
            print("  [WARN] Milan boundaries requested but module not available — skipping.")
    else:
        fig, ax = plt.subplots(figsize=(7, 5))
        im = ax.pcolormesh(lons, lats, bias_map, cmap="RdBu_r", norm=norm)
        ax.contour(lons, lats, bias_map, levels=[0], colors='k', linewidths=0.8,
                   linestyles='--')
        ax.set_xlabel("Longitude")
        ax.set_ylabel("Latitude")

    cbar = fig.colorbar(im, ax=ax, label="Mean Bias (°C)  [pred − obs]",
                        fraction=0.046, pad=0.04, extend='both')

    title = f"Spatial Bias Map — {label}"
    if period:
        title += f"\n({period})"
    ax.set_title(title, fontsize=12)

    plt.subplots_adjust(hspace=0.3, wspace=0.3, left=0.1, right=0.95, top=0.93, bottom=0.1)
    
    save_path = os.path.join(output_dir, f"spatial_bias_{label}.png")
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    
    print(f"  Bias map saved → {save_path}")
    print(f"  Domain-mean bias : {np.nanmean(bias_map):.4f} °C")
    print(f"  Bias std (spatial): {np.nanstd(bias_map):.4f} °C")
    print(f"  Max warm bias     : {np.nanmax(bias_map):.4f} °C")
    print(f"  Max cold bias     : {np.nanmin(bias_map):.4f} °C")
    
    return bias_map