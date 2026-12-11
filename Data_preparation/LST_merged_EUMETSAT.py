import xarray as xr
import os
from glob import glob

from paths import DATA_DIR
folder_path = os.path.join(DATA_DIR, "LST_PO_valley")
raw_path = os.path.join(folder_path, "raw")   # CM SAF LST_METEOSAT files from the EUMETSAT portal
year_s, year_e = 1986, 2020

file_paths = sorted(glob(os.path.join(raw_path, "*.nc")))
#file_paths = file_paths[:3] # limit to first 3 files for testing
print(f"Found {len(file_paths)} files")

datasets = []
for fp in file_paths:
    print("Opening:", fp)
    ds = xr.open_dataset(fp)  # no chunks -> eager load, no dask graph overhead
    if "bnds" in ds.dims:
        ds = ds.drop_dims("bnds")
    drop_vars = [v for v in ds.data_vars if "bnds" in ds[v].dims]
    ds = ds.drop_vars(drop_vars)
    ds = ds.sel(lon=slice(5.9, 13.70), lat=slice(42.9, 46.1))  # go straight to final ROI
    datasets.append(ds)

LST_ROI = xr.concat(datasets, dim="time").sortby("time")
print(LST_ROI)

out_path = os.path.join(folder_path, f"LST_PO_valley_{year_s}_{year_e}.nc")
LST_ROI.to_netcdf(out_path, engine="netcdf4")
print("Saved:", out_path)