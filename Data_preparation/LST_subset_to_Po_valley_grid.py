"""
Builds the fine-resolution LST on the new Po Valley grid (48 x 132 at 0.05 deg,
12 night hours, no day 31) from LST_PO_valley_1986_2020_corrected.nc
(CM SAF / EUMETSAT hourly LST, 0.05 deg, 64 x 156 cells, 42.925-46.075 N,
5.925-13.675 E).

Why no regridding: the native 0.05 deg LST grid coincides with the target fine
grid (e.g. 43.675 = 42.925 + 15 * 0.05), so the new LST is a pure SUBSET of the
corrected file -- every output value is a copy of one input value, nothing is
interpolated. The script checks that the grids really coincide (TOL) and stops
otherwise.

Grid and time axis come from a template: the MERIDA file built by
Regrid_and_clip_MERIDA_T2_to_POvalley.py. Its coordinates are copied EXACTLY onto
the LST (the corrected file stores float32 coordinates such as 43.67499923), so
Merging_gridded_data_with_auxiliary_features.py can merge with join="exact".

What is done:
  1. spatial subset to the template grid (latitude descending, like ERA5/MERIDA);
  2. time axis = the template's (checked equal to the ERA5 reference's): the
     night hours 19-06 UTC, no day 31. Steps that do not exist in the LST file
     (2001: 1 missing hour, 2003 and 2009: 1 missing day) become NaN -- they are
     NOT dropped and nothing is interpolated or borrowed from a neighbour step;
  3. checks: shape, NaN share per year, physically plausible range.
The cloud gaps of the satellite LST stay NaN (about 60% of the high-res pixels).
"""

import os

import numpy as np
import pandas as pd
import xarray as xr

from paths import DATA_DIR
BASE = DATA_DIR
LST_PATH = f"{BASE}/LST_PO_valley/LST_PO_valley_1986_2020_corrected.nc"
TEMPLATE_PATH = f"{BASE}/MERIDA/Po_valley/MER_HRES_1986_2020_clipped_Po_valley.nc"   # grid + time axis
ERA5_REF_PATH = f"{BASE}/ERA5_data/Clipped_Dataset/ERA5_LST_1986_2020_clipped_Po_valley.nc"
OUTPUT_PATH = f"{BASE}/LST_PO_valley/Po_valley/lst_1986_2020_clipped_Po_valley.nc"

TOL = 1e-3                 # deg: max offset between the LST cell centres and the target grid
MIN_PLAUSIBLE_LST = 200.0  # K
MAX_PLAUSIBLE_LST = 350.0  # K


def find_coord(ds, candidates):
    for c in candidates:
        if c in ds.coords or c in ds.dims:
            return c
    raise KeyError(f"None of {candidates} found in {list(ds.coords)} / {list(ds.dims)}")


# ── Load ─────────────────────────────────────────────────────────────────
lst = xr.open_dataset(LST_PATH)
tmpl = xr.open_dataset(TEMPLATE_PATH)
era5 = xr.open_dataset(ERA5_REF_PATH)

l_lat, l_lon, l_time = (find_coord(lst, ["latitude", "lat"]), find_coord(lst, ["longitude", "lon"]),
                        find_coord(lst, ["valid_time", "time"]))
t_lat, t_lon, t_time = (find_coord(tmpl, ["latitude", "lat"]), find_coord(tmpl, ["longitude", "lon"]),
                        find_coord(tmpl, ["valid_time", "XTIME", "time"]))
e_time = find_coord(era5, ["valid_time", "time"])

target_lat, target_lon = tmpl[t_lat].values.astype(float), tmpl[t_lon].values.astype(float)
target_time = pd.DatetimeIndex(tmpl[t_time].values)
print(f"LST input   : {dict(lst.sizes)}, variables {list(lst.data_vars)}")
print(f"Template    : {len(target_lat)} lat x {len(target_lon)} lon x {len(target_time)} steps, "
      f"lat {'descending' if target_lat[0] > target_lat[-1] else 'ascending'}")

# ── The time axis must be the ERA5 reference's ───────────────────────────
era5_time = pd.DatetimeIndex(era5[e_time].values)
if not target_time.equals(era5_time):
    raise ValueError(f"Template time axis differs from the ERA5 reference's "
                     f"(missing {len(era5_time.difference(target_time))}, "
                     f"extra {len(target_time.difference(era5_time))}).")
assert target_lat.size == 2 * era5.sizes[find_coord(era5, ['latitude', 'lat'])]
assert target_lon.size == 2 * era5.sizes[find_coord(era5, ['longitude', 'lon'])]

# ── 1. spatial subset (no interpolation) ─────────────────────────────────
src_lat, src_lon = lst[l_lat].values.astype(float), lst[l_lon].values.astype(float)
lat_idx = np.abs(src_lat[:, None] - target_lat[None, :]).argmin(axis=0)
lon_idx = np.abs(src_lon[:, None] - target_lon[None, :]).argmin(axis=0)
off_lat, off_lon = np.abs(src_lat[lat_idx] - target_lat).max(), np.abs(src_lon[lon_idx] - target_lon).max()
print(f"Largest offset LST cell centre -> target cell centre: lat {off_lat:.2e} deg, lon {off_lon:.2e} deg")
if off_lat > TOL or off_lon > TOL:
    raise ValueError("The LST grid does not coincide with the target grid: this is not a pure subset, "
                     "the script would silently move values by a fraction of a cell.")
if len(set(lat_idx)) != len(lat_idx) or len(set(lon_idx)) != len(lon_idx):
    raise ValueError("Two target cells map to the same LST cell: the target box is outside the LST domain.")

var = "LST" if "LST" in lst else list(lst.data_vars)[0]
da = lst[var].isel({l_lat: lat_idx, l_lon: lon_idx})

# ── 2. time axis: year by year (contiguous reads), reindex to the target steps ──
src_time = pd.DatetimeIndex(lst[l_time].values)
if src_time.duplicated().any():
    raise ValueError("Duplicated timestamps in the LST file.")

blocks, report = [], []
for y in sorted(set(target_time.year)):
    tt = target_time[target_time.year == y]
    idx = np.where(src_time.year == y)[0]
    if idx.size == 0:
        block = xr.DataArray(np.full((len(tt), len(target_lat), len(target_lon)), np.nan, dtype="float32"),
                             dims=(l_time, l_lat, l_lon), coords={l_time: tt})
    else:
        block = da.isel({l_time: slice(idx[0], idx[-1] + 1)}).load()
        block = block.reindex({l_time: tt})
    n_missing = int((~tt.isin(src_time)).sum())
    report.append((y, len(tt), n_missing))
    blocks.append(block)
    print(f"  {y}: {len(tt)} target steps, {n_missing} not present in the LST file -> NaN")

out = xr.concat(blocks, dim=l_time).astype("float32")

# ── exact coordinates of the template ────────────────────────────────────
out = out.rename({l_time: "valid_time", l_lat: "latitude", l_lon: "longitude"})
out = out.assign_coords(valid_time=target_time.values, latitude=target_lat, longitude=target_lon)
out = out.transpose("valid_time", "latitude", "longitude")
out.name = "LST"
out.attrs = {"units": "K", "long_name": "Land Surface Temperature (PMW), CM SAF",
             "source": "LST_PO_valley_1986_2020_corrected.nc, spatial subset (no interpolation)"}

# ── 3. checks ────────────────────────────────────────────────────────────
assert out.shape == (len(target_time), len(target_lat), len(target_lon)), out.shape
print(f"\nOutput: {dict(out.sizes)}")
print(f"{'Year':6s} {'N_t':>6s} {'valid%':>8s} {'min':>8s} {'mean':>8s} {'max':>8s}")
n_bad = 0
for y in sorted(set(target_time.year)):
    v = out.isel(valid_time=np.where(target_time.year == y)[0]).values
    f = np.isfinite(v)
    bad = int(((v[f] < MIN_PLAUSIBLE_LST) | (v[f] > MAX_PLAUSIBLE_LST)).sum())
    n_bad += bad
    print(f"{y:6d} {v.shape[0]:6d} {100*f.mean():8.2f} {np.nanmin(v):8.2f} {np.nanmean(v):8.2f} {np.nanmax(v):8.2f}")
if n_bad:
    raise ValueError(f"{n_bad} LST values outside [{MIN_PLAUSIBLE_LST}, {MAX_PLAUSIBLE_LST}] K: not saving.")

# ── Save ─────────────────────────────────────────────────────────────────
os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
print(f"\nSaving to {OUTPUT_PATH} ...")
out.to_dataset().to_netcdf(OUTPUT_PATH, encoding={"LST": {"zlib": True, "complevel": 4, "dtype": "float32"}})
print("Done!")
