import glob
import rasterio
from rasterio.merge import merge
from rasterio.plot import show

# 1. Collect all your .tif tiles
import os
from paths import DATA_DIR
DEM_DIR = os.path.join(DATA_DIR, "DEM")
tif_files = sorted(f for f in glob.glob(os.path.join(DEM_DIR, "*.tif")) if not f.endswith("dem_merged.tif"))

# 2. Open them all
src_files = [rasterio.open(f) for f in tif_files]

# 3. Merge (mosaic) — handles overlaps via 'first' strategy by default
mosaic, transform = merge(src_files)

# 4. Copy metadata from one of the source files
out_meta = src_files[0].meta.copy()
out_meta.update({
    "driver": "GTiff",
    "height": mosaic.shape[1],
    "width": mosaic.shape[2],
    "transform": transform,
    "compress": "lzw"   # optional: lossless compression
})

# 5. Write the merged DEM
with rasterio.open(os.path.join(DEM_DIR, "dem_merged.tif"), "w", **out_meta) as dest:
    dest.write(mosaic)

# 6. Close all sources
for src in src_files:
    src.close()

print(f"Merged DEM shape: {mosaic.shape}, dtype: {mosaic.dtype}")