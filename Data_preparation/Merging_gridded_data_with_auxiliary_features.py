"""
Merges the fine-resolution MERIDA-HRES t2m with the fine-resolution LST of the
Po Valley into the single high-resolution target file of the SRDRN model.

Inputs (both already on the SAME 48 x 132, 0.05 deg grid and on the ERA5 time axis):
  MER_PATH : MER_HRES_1986_2020_clipped_Po_valley.nc   (Regrid_and_clip_MERIDA_T2_to_POvalley.py)
  LST_PATH : lst_1986_2020_clipped_Po_valley.nc        (LST_subset_to_Po_valley_grid.py)

Nothing is regridded or interpolated here any more. The previous version regridded
the LST (nearest_s2d), dropped day 31 and then interpolated MERIDA onto the LST time
axis with interp(method='nearest'): a time axis that differs between the two files
silently shifted or borrowed values. Now both files must already have identical
coordinates and the merge is exact: xr.merge(join="exact") raises on any mismatch.
(The former "drop the latitude row at 44.02" step is gone on purpose: on the
new grid 44.025 is a valid row, and removing it breaks the 2:1 nesting with ERA5.)
"""

import os

import numpy as np
import pandas as pd
import xarray as xr

from paths import DATA_DIR
BASE = DATA_DIR
MER_PATH = f"{BASE}/MERIDA/Po_valley/MER_HRES_1986_2020_clipped_Po_valley.nc"
LST_PATH = f"{BASE}/LST_PO_valley/Po_valley/lst_1986_2020_clipped_Po_valley.nc"
ERA5_REF_PATH = f"{BASE}/ERA5_data/Clipped_Dataset/ERA5_LST_1986_2020_clipped_Po_valley.nc"
OUTPUT_PATH = f"{BASE}/MERIDA/Po_valley/MER_HRES_t2m_lst_1986_2020_clipped_Po_valley.nc"

MIN_PLAUSIBLE_T2M = 200.0   # K


def standardise(ds):
    """Same names for every file: valid_time / latitude / longitude, no spatial_ref."""
    ds = ds.rename({k: v for k, v in (("XTIME", "valid_time"), ("time", "valid_time"),
                                      ("lat", "latitude"), ("lon", "longitude")) if k in ds.dims})
    return ds.drop_vars([v for v in ("spatial_ref", "grid_mapping") if v in ds.variables])


mer = standardise(xr.open_dataset(MER_PATH))
lst = standardise(xr.open_dataset(LST_PATH))
era5 = xr.open_dataset(ERA5_REF_PATH)
print(f"MERIDA : {dict(mer.sizes)}, variables {list(mer.data_vars)}")
print(f"LST    : {dict(lst.sizes)}, variables {list(lst.data_vars)}")

# ── Both files must share grid and time axis, and the time axis must be ERA5's ──
for name in ("latitude", "longitude"):
    a, b = mer[name].values, lst[name].values
    if a.shape != b.shape or not np.allclose(a, b, atol=1e-6, rtol=0):
        raise ValueError(f"{name} differs between MERIDA and LST (shapes {a.shape} vs {b.shape}).")
t_mer, t_lst = pd.DatetimeIndex(mer.valid_time.values), pd.DatetimeIndex(lst.valid_time.values)
t_era = pd.DatetimeIndex(era5[[n for n in ("valid_time", "time") if n in era5.dims][0]].values)
if not (t_mer.equals(t_lst) and t_mer.equals(t_era)):
    raise ValueError(f"Time axes differ: MERIDA {len(t_mer)}, LST {len(t_lst)}, ERA5 {len(t_era)} steps.")
if (mer.latitude.values[0] > mer.latitude.values[-1]) != (era5.latitude.values[0] > era5.latitude.values[-1]):
    raise ValueError("Latitude direction differs from ERA5.")
print(f"Grid {mer.sizes['latitude']} x {mer.sizes['longitude']}, {len(t_mer)} steps: identical in MERIDA, LST and ERA5")

# The coordinates are equal to 1e-6 deg, not necessarily bit-identical: use MERIDA's for both,
# so that the exact merge below cannot fail because of float noise.
lst = lst.assign_coords(latitude=mer.latitude, longitude=mer.longitude)

merged = xr.merge([mer[["t2m"]], lst[["LST"]]], join="exact")
merged["t2m"].attrs.update({"units": "K", "long_name": "2 metre temperature, MERIDA-HRES"})
merged["LST"].attrs.update({"units": "K", "long_name": "Land Surface Temperature (PMW), CM SAF"})

# ── Checks ───────────────────────────────────────────────────────────────
hours = sorted(set(t_mer.hour))
print(f"Hours: {hours} | day 31: {int((t_mer.day == 31).sum())} | "
      f"18 UTC steps: {int((t_mer.hour == 18).sum())}")
assert 18 not in hours and not (t_mer.day == 31).any()

print(f"\n{'Year':6s} {'t2m valid%':>11s} {'t2m <200K':>10s} {'LST valid%':>11s}")
n_bad = 0
for y in sorted(set(t_mer.year)):
    idx = np.where(t_mer.year == y)[0]
    sl = slice(idx[0], idx[-1] + 1)
    t2 = merged["t2m"].isel(valid_time=sl).values
    ls = merged["LST"].isel(valid_time=sl).values
    f = np.isfinite(t2)
    bad = int((t2[f] < MIN_PLAUSIBLE_T2M).sum())
    n_bad += bad
    print(f"{y:6d} {100*f.mean():11.2f} {bad:10d} {100*np.isfinite(ls).mean():11.2f}")
if n_bad:
    raise ValueError(f"{n_bad} t2m values below {MIN_PLAUSIBLE_T2M} K (fill values): not saving.")

# ── Save ─────────────────────────────────────────────────────────────────
os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
print(f"\nSaving to {OUTPUT_PATH} ...")
merged.to_netcdf(OUTPUT_PATH, encoding={v: {"zlib": True, "complevel": 4, "dtype": "float32"} for v in ("t2m", "LST")})
print("Done!")
