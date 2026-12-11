"""
utils/bilinear_benchmark.py
─────────────────────────────────────────────────────────────────────────────
Bilinear-interpolation benchmark for the SRDRN downscaling.

ERA5 t2m (0.1°, the model's coarse input) is bilinearly interpolated onto the
0.05° MERIDA test grid at exactly the test timesteps, and masked with the
observations' NaNs. It is saved in the same layout as
predictions_test_temporal.nc, so the SRDRN evaluation figures are drawn for it
unchanged:

    plots/scatter_t2m_bilinear.png                           scatter + residuals
    plots/metrics/bilinear/spatial_*.png                     pixel-wise metrics
    plots/metrics/p98/bilinear/spatial_*.png                 obs ≥ per-pixel P98
    plots/metrics/p98/bilinear/residual_exceedance_p98*.png  extreme residuals

Edge cells: the outermost 0.05° cell centres lie 0.025° (a quarter of the ERA5
spacing) outside the outermost ERA5 centres, so there the bilinear surface is
extrapolated linearly from the two nearest ERA5 rows / columns.

Usage (from the project root, so the utils.* imports resolve)
-------------------------------------------------------------
    python -m utils.bilinear_benchmark
    python -m utils.bilinear_benchmark --era5 /path/to/ERA5_1986_2020y_LST_regridded.nc
─────────────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import xarray as xr

from utils.spatial_metric_maps import _load_field, plot_spatial_metric_maps
from utils.residual_exceedance_map import plot_residual_exceedance_map
from utils.scatter_plot import plot_scatter_obs_vs_pred

_PROJECT_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Same file as config.ERA5_PATH (config is not imported: it pulls in TensorFlow)
_DEFAULT_ERA5  = os.path.join(os.path.dirname(_PROJECT_DIR), "ERA5_LST_1986_2020_clipped_Po_valley.nc")
_DEFAULT_OBS   = os.path.join(_PROJECT_DIR, "X_high_test_temporal.nc")
_DEFAULT_OUT   = os.path.join(_PROJECT_DIR, "predictions_test_bilinear.nc")
_DEFAULT_PLOTS = os.path.join(_PROJECT_DIR, "plots")

LABEL = "Bilinear (ERA5)"


def _linear_weights(src: np.ndarray, dst: np.ndarray):
    """Indices (i0, i1) and weight w with f(dst) = (1 − w)·f[i0] + w·f[i1]:
    linear between the two bracketing source points, extrapolated linearly
    beyond the first / last one. *src* must be strictly ascending."""
    i1 = np.clip(np.searchsorted(src, dst), 1, src.size - 1)
    i0 = i1 - 1
    w  = (dst - src[i0]) / (src[i1] - src[i0])
    return i0, i1, w


def build_bilinear_benchmark(
    era5_path: str,
    obs_path:  str,
    out_path:  str,
    var:       str = "t2m",
) -> xr.DataArray:
    """
    Bilinearly interpolate ERA5 *var* onto the observation grid at the
    observation timesteps, mask it with the observations' NaNs and save it to
    *out_path* (same variable name, dims and coords as the observation file).
    """
    obs  = _load_field(obs_path, var).transpose("valid_time", "latitude", "longitude")
    era5 = _load_field(era5_path, var)

    missing = np.setdiff1d(obs["valid_time"].values, era5["valid_time"].values)
    if missing.size:
        raise ValueError(f"{missing.size} test timesteps are missing from {era5_path} "
                         f"(first: {missing[0]}).")

    # _linear_weights needs ascending source coords; the output keeps obs' order
    era5 = (era5.sel(valid_time=obs["valid_time"].values)
                .sortby(["latitude", "longitude"])
                .transpose("valid_time", "latitude", "longitude"))
    e = era5.values.astype(np.float64)

    i0, i1, wy = _linear_weights(era5["latitude"].values,  obs["latitude"].values)
    j0, j1, wx = _linear_weights(era5["longitude"].values, obs["longitude"].values)
    rows = e[:, i0, :] * (1.0 - wy)[None, :, None] + e[:, i1, :] * wy[None, :, None]
    bil  = rows[:, :, j0] * (1.0 - wx)[None, None, :] + rows[:, :, j1] * wx[None, None, :]

    o      = obs.values.astype(np.float64)
    obs_ok = np.isfinite(o)
    n_lost = int((obs_ok & ~np.isfinite(bil)).sum())
    bil    = np.where(obs_ok, bil, np.nan)

    da = xr.DataArray(
        bil.astype(np.float32),
        coords={"valid_time": obs["valid_time"].values,
                "latitude":   obs["latitude"].values,
                "longitude":  obs["longitude"].values},
        dims=("valid_time", "latitude", "longitude"),
        name=var,
        attrs={
            "units": obs.attrs.get("units", "K"),
            "long_name": "Bilinear interpolation of ERA5 2m temperature (benchmark)",
            "description": "ERA5 bilinearly interpolated onto the test grid (edge cells "
                           "linearly extrapolated), masked like the observations",
        },
    )
    da.to_netcdf(out_path)

    d  = bil - o
    ok = np.isfinite(d)
    print(f"\n  ✓ Bilinear benchmark saved → {out_path}")
    print(f"  shape {bil.shape} | samples {int(ok.sum()):,} | "
          f"RMSE {np.sqrt(np.mean(d[ok] ** 2)):.4f} K | bias {np.mean(d[ok]):+.4f} K")
    if n_lost:
        print(f"  [WARN] {n_lost:,} valid observations have no bilinear value "
              f"(NaN among the ERA5 neighbours).")
    return da


def plot_bilinear_benchmark_figures(
    bilinear_path: str,
    obs_path:      str,
    plot_dir:      str,
    label:         str = LABEL,
    var:           str = "t2m",
    metric_maps:   bool = True,
) -> None:
    """Draw the SRDRN evaluation figures for the bilinear benchmark. Each figure
    is non-fatal, so e.g. a missing cartopy only skips the maps.
    metric_maps=False draws only the scatter: main.py draws the metric and
    residual-exceedance maps with utils.comparable_metric_maps instead, on the
    same colour scales as the SRDRN predictions."""
    metrics_dir = os.path.join(plot_dir, "metrics")

    def _try(name, fn):
        try:
            fn()
        except Exception as e:
            print(f"  ⚠️  bilinear {name} skipped (non-fatal): {e}")

    bil, obs = xr.align(_load_field(bilinear_path, var), _load_field(obs_path, var), join="inner")
    b, o = bil.values, obs.values

    _try("scatter", lambda: plot_scatter_obs_vs_pred(
        y_pred=b, y_obs=o, output_dir=plot_dir, tag="bilinear",
        valid_mask=np.isfinite(o), label=label))
    if not metric_maps:
        return
    _try("metric maps", lambda: plot_spatial_metric_maps(
        bilinear_path, obs_path, out_dir=os.path.join(metrics_dir, "bilinear"),
        var=var, model_name=label))
    _try("metric maps (P98)", lambda: plot_spatial_metric_maps(
        bilinear_path, obs_path, out_dir=os.path.join(metrics_dir, "p98", "bilinear"),
        var=var, model_name=label, percentile=98))
    for hot in (None, 98):
        _try(f"residual exceedance (hot_percentile={hot})",
             lambda hot=hot: plot_residual_exceedance_map(
                 bilinear_path, obs_path, out_dir=os.path.join(metrics_dir, "p98", "bilinear"),
                 percentile=98, hot_percentile=hot, label=label, var=var))


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
def _parse_args():
    p = argparse.ArgumentParser(
        description="Build the ERA5 bilinear benchmark and draw its evaluation figures."
    )
    p.add_argument("--era5",       default=_DEFAULT_ERA5,  help="ERA5 NetCDF with the coarse t2m")
    p.add_argument("--obs",        default=_DEFAULT_OBS,   help="Observation (test target) NetCDF")
    p.add_argument("--out",        default=_DEFAULT_OUT,   help="Where to save the bilinear NetCDF")
    p.add_argument("--plot_dir",   default=_DEFAULT_PLOTS)
    p.add_argument("--skip_build", action="store_true",   help="Reuse an existing --out file")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    if not args.skip_build:
        build_bilinear_benchmark(args.era5, args.obs, args.out)
    plot_bilinear_benchmark_figures(args.out, args.obs, args.plot_dir)
