"""
Clips the Po Valley datasets to the Milan domain of the SRDRN model:

  coarse ERA5 (t2m, LST)        : 7 x 13  at 0.1  deg  (45.1-45.7 N,   8.5-9.7 E)
  fine MERIDA t2m + CM SAF LST  : 14 x 26 at 0.05 deg  (45.075-45.725 N, 8.475-9.725 E)

Both are exact SUBSETS of the Po Valley files (the Milan box is made of cells of the
0.1 / 0.05 deg grids), so nothing is regridded or interpolated: every value is a copy.
Latitude stays descending, the time axis stays the Po Valley one (night hours 19-06 UTC,
no day 31). The polygon mask of the old Po Valley ERA5 is not present in the new box
clip, so the Milan window has no masked cells (checked below).

Inputs :  ERA5_LST_1986_2020_clipped_Po_valley.nc                (ERA5_clipped.py)
          MER_HRES_t2m_lst_1986_2020_clipped_Po_valley.nc        (Merging_gridded_data_with_auxiliary_features.py)
Outputs:  Milan_clip/ERA5_LST_1986_2020_Milan.nc                 -> ERA5_PATH   in config.py
          Milan_clip/MER_HRES_t2m_lst_1986_2020_Milan.nc         -> MERIDA_PATH in config.py

If the existing Milan files are found, the coordinates of the clip are compared with
theirs (grid identical; the VALUES are expected to differ, see the printed comparison).
"""

import os

import numpy as np
import pandas as pd
import xarray as xr

from paths import DATA_DIR
BASE = DATA_DIR
ERA5_PO = f"{BASE}/ERA5_data/Clipped_Dataset/ERA5_LST_1986_2020_clipped_Po_valley.nc"
MER_PO = f"{BASE}/MERIDA/Po_valley/MER_HRES_t2m_lst_1986_2020_clipped_Po_valley.nc"
OUT_DIR = f"{BASE}/Milan_clip"
ERA5_OUT = f"{OUT_DIR}/ERA5_LST_1986_2020_Milan.nc"
MER_OUT = f"{OUT_DIR}/MER_HRES_t2m_lst_1986_2020_Milan.nc"

# existing Milan files (optional coordinate cross-check)
# (skipped when the files do not exist)
ERA5_MILAN_OLD = f"{BASE}/Milan_reference/ERA5_1986_2020y_LST_regridded.nc"
MER_MILAN_OLD = f"{BASE}/Milan_reference/EUMET_MER_merged_1986_2020_regridded.nc"

# Milan box, as CELL CENTRES (degrees)
COARSE_LAT, COARSE_LON = (45.1, 45.7), (8.5, 9.7)
FINE_LAT, FINE_LON = (45.075, 45.725), (8.475, 9.725)
COARSE_SHAPE, FINE_SHAPE = (7, 13), (14, 26)
TOL = 1e-3


def box_indices(values, lo, hi):
    v = np.asarray(values, dtype=float)
    return np.where((v >= lo - TOL) & (v <= hi + TOL))[0]


def clip(ds, lat_box, lon_box, expected_shape, label):
    lat_i = box_indices(ds.latitude.values, *lat_box)
    lon_i = box_indices(ds.longitude.values, *lon_box)
    out = ds.isel(latitude=lat_i, longitude=lon_i)
    shape = (out.sizes["latitude"], out.sizes["longitude"])
    print(f"{label}: {shape[0]} x {shape[1]} cells, lat [{out.latitude.min():.3f}, {out.latitude.max():.3f}], "
          f"lon [{out.longitude.min():.3f}, {out.longitude.max():.3f}]")
    assert shape == expected_shape, f"{label}: expected {expected_shape}, got {shape}"
    return out


def standardise(ds):
    ds = ds.rename({k: v for k, v in (("XTIME", "valid_time"), ("time", "valid_time"),
                                      ("lat", "latitude"), ("lon", "longitude"),
                                      ("y", "latitude"), ("x", "longitude")) if k in ds.dims})
    return ds.drop_vars([v for v in ("spatial_ref", "number", "expver") if v in ds.variables])


era5 = standardise(xr.open_dataset(ERA5_PO))
mer = standardise(xr.open_dataset(MER_PO))
if not pd.DatetimeIndex(era5.valid_time.values).equals(pd.DatetimeIndex(mer.valid_time.values)):
    raise ValueError("ERA5 and MERIDA time axes differ.")

era5_m = clip(era5, COARSE_LAT, COARSE_LON, COARSE_SHAPE, "ERA5 (coarse)")
mer_m = clip(mer, FINE_LAT, FINE_LON, FINE_SHAPE, "MERIDA + LST (fine)")

# ── exact 2:1 nesting: every fine row/column belongs to one coarse cell, 2 each ──
for name, f, c in (("latitude", mer_m.latitude.values, era5_m.latitude.values),
                   ("longitude", mer_m.longitude.values, era5_m.longitude.values)):
    parent = np.abs(f[:, None] - c[None, :]).argmin(axis=1)
    assert (np.bincount(parent, minlength=len(c)) == 2).all(), f"{name}: the fine grid does not nest 2:1 in the coarse one"
    assert np.abs(f - c[parent]).max() <= 0.025 + TOL, f"{name}: fine centres are not inside their coarse cell"
print("2:1 nesting OK (each coarse cell = 2 x 2 fine cells)")
assert (era5_m.latitude.values[0] > era5_m.latitude.values[-1]) and (mer_m.latitude.values[0] > mer_m.latitude.values[-1]), \
    "latitude must be descending"

# ── cross-check the grid with the existing Milan files ─────────────────────
for label, path, ds_new in (("ERA5", ERA5_MILAN_OLD, era5_m), ("MERIDA", MER_MILAN_OLD, mer_m)):
    if os.path.exists(path):
        old = standardise(xr.open_dataset(path))
        same = (old.latitude.size == ds_new.latitude.size and old.longitude.size == ds_new.longitude.size
                and np.allclose(old.latitude.values, ds_new.latitude.values, atol=1e-6)
                and np.allclose(old.longitude.values, ds_new.longitude.values, atol=1e-6))
        print(f"Grid identical to the existing Milan {label} file: {same}")
        if not same:
            raise ValueError(f"The clip is not on the grid of the existing Milan {label} file.")

# ── NaN checks: the Milan window must have no masked coarse cell ───────────
def nan_share(da):
    return float(np.mean([np.isnan(da.isel(valid_time=slice(i, i + 4000)).values).mean()
                          for i in range(0, da.sizes["valid_time"], 4000)]))

print("\nNaN share (mean over time and cells):")
for ds, label in ((era5_m, "ERA5"), (mer_m, "MERIDA/LST")):
    for v in ds.data_vars:
        print(f"  {label:11s} {v:4s}: {100 * nan_share(ds[v]):6.2f}%")
t2m_coarse_always_nan = np.isnan(era5_m["t2m"].values).all(axis=0)
assert not t2m_coarse_always_nan.any(), f"{int(t2m_coarse_always_nan.sum())} coarse cell(s) NaN at every step in the Milan box"

t = pd.DatetimeIndex(era5_m.valid_time.values)
print(f"\nTime axis: {len(t)} steps {t.min()} -> {t.max()}, hours {sorted(set(t.hour))}, day 31: {int((t.day == 31).sum())}")
print("Steps per split (train 1986-2010 / val 2011-2013 / test 2014-2020):",
      int((t.year <= 2010).sum()), "/", int(((t.year >= 2011) & (t.year <= 2013)).sum()), "/", int((t.year >= 2014).sum()))

# ── Save ─────────────────────────────────────────────────────────────────
os.makedirs(OUT_DIR, exist_ok=True)
enc = lambda ds: {v: {"zlib": True, "complevel": 4, "dtype": "float32"} for v in ds.data_vars}
era5_m.to_netcdf(ERA5_OUT, encoding=enc(era5_m))
mer_m.to_netcdf(MER_OUT, encoding=enc(mer_m))
print(f"\nSaved {ERA5_OUT}\nSaved {MER_OUT}")
