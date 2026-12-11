"""
Keep only the LST field of the merged EUMETSAT CM SAF file.

Input : LST_PO_valley/LST_PO_valley_1986_2020.nc  (output of LST_merged_EUMETSAT.py)
Output: LST_PO_valley/LST_PO_valley_1986_2020_corrected.nc

The merged file also stores the LST error (LSTERROR_PMW), the number of
observations (LST_PMW_NUMO), the satellite id (SATID), record_status and
grid_mapping. None of them is used downstream, so they are dropped.
LST_PMW is renamed to LST, and time/lat/lon to valid_time/latitude/longitude,
the names used by ERA5-Land and MERIDA. Values are copied unchanged.
"""
import os

import xarray as xr

from paths import DATA_DIR

IN_PATH = f"{DATA_DIR}/LST_PO_valley/LST_PO_valley_1986_2020.nc"
OUT_PATH = f"{DATA_DIR}/LST_PO_valley/LST_PO_valley_1986_2020_corrected.nc"

ds = xr.open_dataset(IN_PATH)
out = (ds[["LST_PMW"]]
       .rename({"LST_PMW": "LST", "time": "valid_time", "lat": "latitude", "lon": "longitude"}))
out.attrs = ds.attrs

# Keep the original int16 packing (scale_factor / add_offset / _FillValue).
enc = {k: v for k, v in ds["LST_PMW"].encoding.items()
       if k in ("dtype", "scale_factor", "add_offset", "_FillValue", "zlib", "complevel")}
out["LST"].attrs.pop("grid_mapping", None)
out["LST"].encoding = {}

os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
out.to_netcdf(OUT_PATH, encoding={"LST": enc})
print(f"Saved {OUT_PATH}")
