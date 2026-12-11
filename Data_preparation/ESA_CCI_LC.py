"""
Download the ESA CCI land cover map used by Build_eval_masks.py (water fraction).

Source : Copernicus Climate Data Store, dataset "satellite-land-cover", version v2.0.7cds,
         300 m, one map for 2007 (class 210 = water bodies).
Area   : 47-43 N, 6-14 E.
Output : ESA_CCI_LC/ESA_CCI_LC_Milan_1992_2012_extracted.nc
         (the file name is the one read by Build_eval_masks.py; it holds the 2007 map only).

Needs a CDS account and the cdsapi key in ~/.cdsapirc, as for ERA5.py.
"""
import os
import zipfile

import cdsapi

from paths import DATA_DIR

OUT_DIR = os.path.join(DATA_DIR, "ESA_CCI_LC")
OUT_PATH = os.path.join(OUT_DIR, "ESA_CCI_LC_Milan_1992_2012_extracted.nc")
os.makedirs(OUT_DIR, exist_ok=True)

request = {
    "variable": "all",
    "year": ["2007"],
    "version": ["v2_0_7cds"],
    "area": [47, 6, 43, 14],
}

download = OUT_PATH + ".download"
cdsapi.Client().retrieve("satellite-land-cover", request).download(download)

# The CDS often returns a zip archive: keep its first NetCDF member.
if zipfile.is_zipfile(download):
    with zipfile.ZipFile(download) as z:
        members = [n for n in z.namelist() if n.lower().endswith(".nc")]
        if not members:
            raise RuntimeError(f"{download} contains no .nc file")
        with z.open(members[0]) as src, open(OUT_PATH, "wb") as dst:
            dst.write(src.read())
    os.remove(download)
else:
    os.replace(download, OUT_PATH)
print(f"Saved {OUT_PATH}")
