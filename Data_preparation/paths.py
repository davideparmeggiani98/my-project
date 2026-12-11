"""
Shared paths of the data-preparation scripts.

All raw and intermediate files live under DATA_DIR, in the sub-folders below.
By default DATA_DIR is Data_preparation/work; set the environment variable
SRDRN_DATA_DIR to use another location (e.g. a scratch disk on a cluster).

DATA_DIR/
    ERA5_data/                      ERA5-Land monthly downloads + merged file
    ERA5_data/Clipped_Dataset/      ERA5-Land clipped over the Po Valley  (final coarse input)
    MERIDA/raw/                     MERIDA-HRES monthly T2 files (SFTP download)
    MERIDA/Po_valley/               MERIDA regridded/clipped + merged with LST (final fine file)
    LST_PO_valley/raw/              EUMETSAT CM SAF LST files (portal download)
    LST_PO_valley/Po_valley/        LST subset on the fine Po Valley grid
    DEM/                            TINITALY 10 m DEM tiles (.tif) and their mosaic
    ESA_CCI_LC/                     ESA CCI land cover (lakes for the evaluation masks)
    Masks/                          evaluation masks
    Milan_clip/                     Milan-box subsets of the two final files
"""
import os

DATA_DIR = os.environ.get(
    "SRDRN_DATA_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "work"),
).replace("\\", "/")
