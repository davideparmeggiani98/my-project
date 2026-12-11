import os
import numpy as np
import pandas as pd
import xarray as xr
import geopandas as gpd
from shapely.geometry import box

from paths import DATA_DIR
BASE = f"{DATA_DIR}/ERA5_data"

# Input: ERA5-Land t2m + skin temperature (LST), Jun-Aug, 12 night hours (19-06 UTC),
# no day 31, on the 0.1 deg grid of the original download (43-46 N, 6-13.6 E).
# The merged download of ERA5.py (t2m, skt, albedo; 13 hours incl. 18 UTC): albedo is dropped,
# skt is renamed LST and 18 UTC is removed below, which gives the 12 night hours 19-06 UTC.
IN_PATH = f"{BASE}/ERA5_1986_2021_6_9.nc"
OUT_PATH = f"{BASE}/Clipped_Dataset/ERA5_LST_1986_2020_clipped_Po_valley.nc"
os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)

# Po Valley bounding box (degrees, cell CENTRES are kept if they fall inside it)
NORTH, SOUTH = 46.0, 43.7
WEST, EAST = 7.0, 13.5

TOL = 1e-3   # ERA5 coordinates are stored as float (e.g. 43.70000000000005)

ERA5 = xr.open_dataset(IN_PATH)

# Safety net: this file should already be t2m + LST only, without the 18 UTC step.
if "albedo" in ERA5:
    ERA5 = ERA5.drop_vars("albedo")
if "skt" in ERA5:
    ERA5 = ERA5.rename({"skt": "LST"})
hours = pd.DatetimeIndex(ERA5.valid_time.values).hour
if (hours == 18).any():
    ERA5 = ERA5.sel(valid_time=hours != 18)

print(f"ERA5 input {dict(ERA5.sizes)}, variables {list(ERA5.data_vars)}")

lat, lon = ERA5.latitude.values, ERA5.longitude.values
lat_mask = (lat <= NORTH + TOL) & (lat >= SOUTH - TOL)
lon_mask = (lon >= WEST - TOL) & (lon <= EAST + TOL)

ERA5_clipped = ERA5.isel(latitude=np.where(lat_mask)[0], longitude=np.where(lon_mask)[0])

# Drop leftover scalar coordinates that carry no information (kept only if present)
ERA5_clipped = ERA5_clipped.drop_vars([v for v in ("number", "expver") if v in ERA5_clipped.coords])

# ---- checks -----------------------------------------------------------------
n_lat, n_lon = ERA5_clipped.sizes["latitude"], ERA5_clipped.sizes["longitude"]
lat_c, lon_c = ERA5_clipped.latitude.values, ERA5_clipped.longitude.values
print(f"\nERA5 clipped: {n_lat} lat x {n_lon} lon, "
      f"lat [{lat_c.min():.2f}, {lat_c.max():.2f}], lon [{lon_c.min():.2f}, {lon_c.max():.2f}]")
print(f"Fine grid for the 2:1 nesting (0.05 deg): {n_lat * 2} x {n_lon * 2}")
assert np.isclose(lat_c.max(), NORTH, atol=TOL) and np.isclose(lat_c.min(), SOUTH, atol=TOL), "latitude edges differ from the box"
assert np.isclose(lon_c.min(), WEST, atol=TOL) and np.isclose(lon_c.max(), EAST, atol=TOL), "longitude edges differ from the box"
assert ERA5_clipped.sizes["valid_time"] == ERA5.sizes["valid_time"], "time axis changed by the clip"

t = pd.DatetimeIndex(ERA5_clipped.valid_time.values)
print(f"Time: {len(t)} steps {t.min()} -> {t.max()}, hours {sorted(set(t.hour))}, day 31: {(t.day == 31).sum()}")
for v in ERA5_clipped.data_vars:
    print(f"  {v}: NaN fraction (sample) = {np.isnan(ERA5_clipped[v].isel(valid_time=slice(0, 500)).values).mean():.3f}")

ERA5_clipped.to_netcdf(OUT_PATH)
ERA5_clipped_attempt = ERA5_clipped.isel(valid_time= 0)
try:
    ERA5_clipped_attempt.to_netcdf(OUT_PATH.replace(".nc", "_attempt.nc"))
except PermissionError:
    # Usually the file is open in QGIS: close the layer (or remove it) and rerun to refresh it.
    print(f"WARNING: could not overwrite {OUT_PATH.replace('.nc', '_attempt.nc')} (file locked), kept the old one")
print(f"\nSaved {OUT_PATH}")

# ---- shapefile with just the bounding box ------------------------------------
# Rectangle with the NORTH/SOUTH/WEST/EAST limits above, in the same CRS as ERA5 (WGS84).
SHP_PATH = OUT_PATH.replace(".nc", "_bbox.shp")

bbox = gpd.GeoDataFrame(
    {"name": ["Po_valley_bbox"], "north": [NORTH], "south": [SOUTH], "west": [WEST], "east": [EAST]},
    geometry=[box(WEST, SOUTH, EAST, NORTH)],
    crs="EPSG:4326",
)
bbox.to_file(SHP_PATH)
print(f"Saved bounding-box shapefile {SHP_PATH}")
