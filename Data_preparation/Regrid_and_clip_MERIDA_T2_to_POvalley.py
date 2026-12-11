"""
Rebuilds the MERIDA-HRES t2m product from scratch, starting from the ONE
file in this whole chain that's confirmed clean for every year 1986-2024
(diagnose_merida_gap.py showed ~99% valid t2m, every year, matching grid) --
MERIDA_HRES_T2_1986_2024.nc, the direct output of Merging_MERIDA_Data_II.py.

Every downstream file after that point (MER_HRES_1986_2020_clipped_PO_valley.nc
onward) turned out to have 1987-1988 and 1991-2018 completely zeroed out for
t2m, and the actual script that introduced that gap couldn't be found (lost,
cluster-only, or never saved). Rather than keep hunting for it, this rebuilds
the same transformations as a single, clean, from-scratch script:

  0. Trim to the final MER-HRES year range: the source file runs through
     2024, but the final product stops at LAST_YEAR_KEPT (2020).
  1. Regrid directly onto a 0.05 deg grid that nests EXACTLY 2:1 around the
     coarse-resolution reference file's (ERA5_LST_1986_2020_clipped_Po_valley.nc)
     own grid CELLS -- not just its center-point bounding box.

     A strict upscale_factor=2 architecture requires the high-res grid to be
     an exact 2x multiple of the low-res grid in both dimensions (the
     reference ERA5 has n_lat x n_lon points, so the target has 2*n_lat x
     2*n_lon), or the model errors on the shape mismatch. A plain "clip
     MERIDA to ERA5's exact lat/lon min/max" discards a half-cell margin on
     every edge and lands 2 short in each dimension. Building the target
     grid from ERA5's CELL EDGES (center +- half the ERA5 resolution) rather
     than its center-point bounding box fixes this by construction: every
     ERA5 cell maps to exactly one 2x2 block of MERIDA cells.

     The fine axes run in the SAME direction as the ERA5 axes (ERA5 latitude
     is descending): data/loading_dataset.py refuses to pair arrays whose
     latitude directions differ.
  2. Keep only nighttime hours 19:00-06:59 (12 h/day) and drop day-31
     (so every kept month has exactly 30 days). This is done BEFORE the
     regrid, together with a crop of the source to the target box (+ margin),
     so only the data that is kept gets read and regridded.

The time axis of the result must equal the ERA5 reference's (checked before the
regrid starts), and the output is checked for NaN AND for impossible values
(a regridder / source file can write 0 instead of NaN, which a NaN-only check
reports as 100% valid).

Run this wherever MERIDA_HRES_T2_1986_2024.nc actually lives (the cluster,
per every other script in this chain) -- adjust the paths below if needed.
The local copy of that file is empty (0 bytes).
"""

import os

import numpy as np
import pandas as pd
import xarray as xr
import xesmf as xe

from paths import DATA_DIR
MERIDA_T2_PATH = f"{DATA_DIR}/MERIDA/MERIDA_HRES_T2_1986_2024.nc"
ERA5_REF_PATH = f"{DATA_DIR}/ERA5_data/Clipped_Dataset/ERA5_LST_1986_2020_clipped_Po_valley.nc"
OUTPUT_PATH = f"{DATA_DIR}/MERIDA/Po_valley/MER_HRES_1986_2020_clipped_Po_valley.nc"
os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

LAST_YEAR_KEPT = 2020    # source file runs through 2024; final MER-HRES stops at 2020
UPSCALE_FACTOR = 2       # matches the SRDRNN model's upscale_factor
NIGHT_START_HOUR = 19    # inclusive
NIGHT_END_HOUR = 7       # exclusive -> keeps 19,20,...,23,0,1,...,6 = 12 hours
CROP_MARGIN = 0.25       # deg kept around the target box when cropping the source (> 2 native cells)
TIME_CHUNK = 500         # dask chunk along time, so the source is never fully in memory
STRICT_TIME_MATCH = True # True: stop if the MERIDA time axis differs from the ERA5 reference's
MIN_PLAUSIBLE_T2M = 200.0  # K; any t2m below this in Jun-Aug is a fill value, not weather


def find_coord(ds, candidates):
    for c in candidates:
        if c in ds.coords or c in ds.dims:
            return c
    raise KeyError(f"None of {candidates} found in dataset coords/dims: "
                   f"{list(ds.coords)} / {list(ds.dims)}")


def per_year_validity(da, time_name, label):
    """Per year: share of non-NaN values AND share of impossible values (< MIN_PLAUSIBLE_T2M).
    Returns the total number of impossible values."""
    times = pd.DatetimeIndex(da[time_name].values)
    print(f"\n[{label}] per-year t2m validity:")
    print(f"  {'Year':6s} {'N_t':>7s} {'valid%':>10s} {'<'+str(int(MIN_PLAUSIBLE_T2M))+'K %':>10s} {'min':>8s} {'mean':>8s} {'max':>8s}")
    n_bad_total = 0
    for y in sorted(times.year.unique()):
        idx = np.where(times.year == y)[0]
        chunk = da.isel({time_name: idx}).values
        finite = np.isfinite(chunk)
        pct = 100.0 * finite.sum() / chunk.size if chunk.size else float("nan")
        n_bad = int((chunk[finite] < MIN_PLAUSIBLE_T2M).sum())
        n_bad_total += n_bad
        pct_bad = 100.0 * n_bad / chunk.size if chunk.size else float("nan")
        mn, me, mx = (np.nanmin(chunk), np.nanmean(chunk), np.nanmax(chunk)) if finite.any() else (np.nan,) * 3
        print(f"  {y:6d} {len(idx):7d} {pct:10.4f} {pct_bad:10.4f} {mn:8.2f} {me:8.2f} {mx:8.2f}")
    return n_bad_total


def edge_aligned_target_axis(coarse_values, upscale_factor):
    """
    Build a fine-resolution 1D coordinate axis that nests EXACTLY
    `upscale_factor`:1 around a coarse axis's own CELLS (not just its
    center-point min/max), assuming the coarse axis holds regularly-spaced
    cell CENTERS (the standard ERA5/reanalysis convention).

    The result runs in the same direction as `coarse_values` (descending
    ERA5 latitude -> descending fine latitude).

    Returns exactly `len(coarse_values) * upscale_factor` points, the coarse
    and the fine resolution (for a sanity-check print).
    """
    coarse = np.asarray(coarse_values, dtype=float)
    descending = coarse[0] > coarse[-1]
    coarse_sorted = np.sort(coarse)
    coarse_res = float(np.round(np.median(np.diff(coarse_sorted)), 10))
    n_coarse = len(coarse_sorted)

    edge_min = coarse_sorted[0] - coarse_res / 2

    fine_res = coarse_res / upscale_factor
    n_fine = n_coarse * upscale_factor
    fine_axis = edge_min + fine_res / 2 + np.arange(n_fine) * fine_res
    if descending:
        fine_axis = fine_axis[::-1]

    return fine_axis, coarse_res, fine_res


def crop_to_box(ds, lat_name, lon_name, south, north, west, east):
    """Crop to a lat/lon box. Works for 1D (regular) and 2D (curvilinear) lat/lon."""
    lat, lon = ds[lat_name], ds[lon_name]
    if lat.ndim == 1 and lon.ndim == 1:
        rows = np.where((lat.values >= south) & (lat.values <= north))[0]
        cols = np.where((lon.values >= west) & (lon.values <= east))[0]
        if rows.size == 0 or cols.size == 0:
            raise ValueError("The target box does not overlap the MERIDA domain.")
        return ds.isel({lat.dims[0]: rows, lon.dims[0]: cols})
    inside = ((lat >= south) & (lat <= north) & (lon >= west) & (lon <= east)).values
    if not inside.any():
        raise ValueError("The target box does not overlap the MERIDA domain.")
    rows, cols = np.where(inside.any(axis=1))[0], np.where(inside.any(axis=0))[0]
    return ds.isel({lat.dims[0]: slice(rows.min(), rows.max() + 1),
                    lat.dims[1]: slice(cols.min(), cols.max() + 1)})


# ── Load ─────────────────────────────────────────────────────────────────
if not os.path.exists(MERIDA_T2_PATH) or os.path.getsize(MERIDA_T2_PATH) == 0:
    raise FileNotFoundError(f"{MERIDA_T2_PATH} is missing or empty (0 bytes). "
                            f"This file only exists, complete, on the cluster.")

print(f"Loading {MERIDA_T2_PATH} ...")
merida = xr.open_dataset(MERIDA_T2_PATH)
print(merida)
if "spatial_ref" in merida.variables:
    merida = merida.drop_vars("spatial_ref")

lat_name = find_coord(merida, ["latitude", "lat"])
lon_name = find_coord(merida, ["longitude", "lon"])
time_name = find_coord(merida, ["valid_time", "XTIME", "time"])
print(f"Detected MERIDA coords -> lat: '{lat_name}', lon: '{lon_name}', time: '{time_name}'")

print(f"\nLoading ERA5 reference {ERA5_REF_PATH} ...")
era5 = xr.open_dataset(ERA5_REF_PATH)
era5_lat_name = find_coord(era5, ["latitude", "lat"])
era5_lon_name = find_coord(era5, ["longitude", "lon"])
era5_time_name = find_coord(era5, ["valid_time", "time"])
print(f"Detected ERA5 coords -> lat: '{era5_lat_name}', lon: '{era5_lon_name}' "
      f"({era5.sizes[era5_lat_name]} x {era5.sizes[era5_lon_name]} points)")

# ── STEP 1a: target grid, nested UPSCALE_FACTOR:1 around ERA5's own cells ──
n_lat_out = era5.sizes[era5_lat_name] * UPSCALE_FACTOR
n_lon_out = era5.sizes[era5_lon_name] * UPSCALE_FACTOR
print(f"\n[STEP 1] Building a target grid nested {UPSCALE_FACTOR}:1 around "
      f"ERA5's {era5.sizes[era5_lat_name]}x{era5.sizes[era5_lon_name]} cells...")

target_lat, era5_lat_res, fine_lat_res = edge_aligned_target_axis(
    era5[era5_lat_name].values, UPSCALE_FACTOR)
target_lon, era5_lon_res, fine_lon_res = edge_aligned_target_axis(
    era5[era5_lon_name].values, UPSCALE_FACTOR)

print(f"  ERA5 resolution: lat={era5_lat_res:.4f} deg, lon={era5_lon_res:.4f} deg")
print(f"  Target MERIDA resolution: lat={fine_lat_res:.4f} deg, lon={fine_lon_res:.4f} deg")
print(f"  Target grid: {len(target_lat)} x {len(target_lon)} (expected {n_lat_out} x {n_lon_out})")
print(f"  Target extent: lat [{target_lat.min():.4f}, {target_lat.max():.4f}], "
      f"lon [{target_lon.min():.4f}, {target_lon.max():.4f}]")
print(f"  Direction: lat {'descending' if target_lat[0] > target_lat[-1] else 'ascending'} "
      f"(ERA5: {'descending' if era5[era5_lat_name].values[0] > era5[era5_lat_name].values[-1] else 'ascending'})")

assert len(target_lat) == n_lat_out
assert len(target_lon) == n_lon_out
assert (target_lat[0] > target_lat[-1]) == (era5[era5_lat_name].values[0] > era5[era5_lat_name].values[-1]), \
    "fine latitude direction differs from ERA5"

target_grid = xr.Dataset(coords={lat_name: target_lat, lon_name: target_lon})

# ── STEP 0 + 2: crop the source to the target box, keep only the wanted times ──
# Done BEFORE the regrid: only the kept data is read and regridded.
merida = crop_to_box(merida, lat_name, lon_name,
                     target_lat.min() - CROP_MARGIN, target_lat.max() + CROP_MARGIN,
                     target_lon.min() - CROP_MARGIN, target_lon.max() + CROP_MARGIN)
print(f"\nSource cropped to the target box + {CROP_MARGIN} deg: "
      f"{ {d: merida.sizes[d] for d in merida['t2m'].dims} }")

print(f"\n[STEP 2] Keeping years <= {LAST_YEAR_KEPT}, hours [{NIGHT_START_HOUR}:00-{NIGHT_END_HOUR}:00) "
      f"and dropping day-31...")
times = pd.DatetimeIndex(merida[time_name].values)
keep = ((times.year <= LAST_YEAR_KEPT)
        & ((times.hour >= NIGHT_START_HOUR) | (times.hour < NIGHT_END_HOUR))
        & (times.day <= 30))
print(f"  Timesteps: {len(times)} -> {int(keep.sum())} ({int((~keep).sum())} dropped: "
      f"after {LAST_YEAR_KEPT}, day-31 and/or outside night hours)")
merida = merida.isel({time_name: np.where(keep)[0]}).sortby(time_name)
merida = merida.chunk({time_name: TIME_CHUNK})

# ── time axis must equal the ERA5 reference's ───────────────────────────
t_mer = pd.DatetimeIndex(merida[time_name].values)
t_era = pd.DatetimeIndex(era5[era5_time_name].values)
missing, extra = t_era.difference(t_mer), t_mer.difference(t_era)
print(f"  MERIDA steps: {len(t_mer)} | ERA5 reference steps: {len(t_era)} | "
      f"in ERA5 but not MERIDA: {len(missing)} | in MERIDA but not ERA5: {len(extra)}")
if len(missing) or len(extra):
    msg = (f"MERIDA and ERA5 time axes differ (missing {len(missing)}, extra {len(extra)}); "
           f"first missing: {list(missing[:3])}, first extra: {list(extra[:3])}")
    if STRICT_TIME_MATCH:
        raise ValueError(msg)
    print(f"  WARNING: {msg}")

n_bad_in = per_year_validity(merida["t2m"], time_name, "INPUT (native ~0.04 deg, cropped, night-only)")

# Fill values (e.g. 0) in the source are not NaN, so the regridder would copy them
# into the output. Turn them into NaN BEFORE regridding, and say where they are.
if n_bad_in:
    bad = (merida["t2m"] < MIN_PLAUSIBLE_T2M)
    per_step = bad.sum(dim=[d for d in bad.dims if d != time_name]).compute()
    bad_steps = per_step.where(per_step > 0, drop=True)
    print(f"\n  {n_bad_in} fill values in the INPUT, in {bad_steps.sizes[time_name]} time steps "
          f"(of {merida.sizes[time_name]}); cells per affected step: "
          f"min {int(bad_steps.min())}, max {int(bad_steps.max())}")
    print(f"  First affected steps: {pd.DatetimeIndex(bad_steps[time_name].values[:5]).tolist()}")
    merida["t2m"] = merida["t2m"].where(merida["t2m"] >= MIN_PLAUSIBLE_T2M)

# ── STEP 1b: regrid ──────────────────────────────────────────────────────
# nearest_s2d (matches the method used elsewhere in this repo, e.g.
# Merging_gridded_data_with_auxiliary_features.py), for reproducibility with
# prior work: each output cell takes the value of its single nearest input
# cell, no interpolation/blending across neighbors. unmapped_to_nan=True: a
# target cell without a source match becomes NaN, never a silent 0.
regridder = xe.Regridder(merida, target_grid, method="nearest_s2d", unmapped_to_nan=True)
merida_final = regridder(merida)
print(f"  Regridded. New shape: "
      f"{ {d: merida_final.sizes[d] for d in merida_final.dims} }")

# ── Coverage check: confirm the gap wasn't reintroduced (NaN AND fill values) ──
n_bad = per_year_validity(merida_final["t2m"], time_name,
                          f"OUTPUT (0.05 deg, night-only, {n_lat_out}x{n_lon_out})")
if n_bad:
    raise ValueError(f"{n_bad} t2m values below {MIN_PLAUSIBLE_T2M} K in the output "
                     f"(fill values, e.g. 0): not saving.")
n_nan = int(merida_final["t2m"].isnull().sum())
print(f"  NaN in output: {n_nan} ({100.0 * n_nan / merida_final['t2m'].size:.4f}%)")

# ── Save ─────────────────────────────────────────────────────────────────
os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
print(f"\nSaving to {OUTPUT_PATH} ...")
merida_final.to_netcdf(OUTPUT_PATH)
print("Done!")
