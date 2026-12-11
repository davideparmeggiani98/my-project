# Data preparation

These scripts build the input files of both experiments from the original data sources.
You need them only to rebuild the inputs, or to prepare another region or period.
The ready-made files are on Zenodo (see the main README).

## Where the files go

Every script reads and writes under one folder, `DATA_DIR`, defined in `paths.py`.
By default it is `Data_preparation/work/`. To use another disk, set an environment variable:

```bash
export SRDRN_DATA_DIR=/scratch/my_user/srdrn_data      # Linux / cluster
set SRDRN_DATA_DIR=D:\srdrn_data                       # Windows cmd
```

The sub-folders are listed at the top of `paths.py`. The scripts create them when needed, except the
raw-data folders that you fill by hand (`LST_PO_valley/raw/`, `DEM/`).

Run every Python script from this folder, so that `from paths import DATA_DIR` works. They use their own environment,
because `xesmf` is available only from conda-forge:

```bash
cd Data_preparation
conda env create -f environment_data_prep.yml     # once
conda activate srdrn-data
python ERA5.py
```

## Data sources and access

| Data | Use | Access |
|---|---|---|
| ERA5-Land (`2m_temperature`, `skin_temperature`), 0.1°, hourly | coarse input | [Copernicus Climate Data Store](https://cds.climate.copernicus.eu); free account, API key in `~/.cdsapirc` |
| MERIDA-HRES 2 m temperature, 0.05°, hourly | target | RSE ([merida.rse-web.it](https://merida.rse-web.it)); access on request, SFTP credentials |
| CM SAF LST_METEOSAT Edition 2, 0.05°, hourly | fine auxiliary feature | [EUMETSAT CM SAF Web User Interface](https://wui.cmsaf.eu); DOI [10.5676/EUM_SAF_CM/LST_METEOSAT/V002](https://doi.org/10.5676/EUM_SAF_CM/LST_METEOSAT/V002) |
| TINITALY DEM, 10 m | elevation masks | [INGV TINITALY](https://tinitaly.pi.ingv.it); GeoTIFF tiles |
| ESA CCI land cover v2.0.7, 300 m, 2007 | lakes in the masks | Copernicus Climate Data Store, dataset `satellite-land-cover` |

Please cite the original datasets if you use the files built here.

## Order of the scripts

The final files are the two Po Valley NetCDF files and the evaluation masks.
The Milan files are subsets of the Po Valley ones.

### 1. ERA5-Land (coarse input)

| Script | Input | Output |
|---|---|---|
| `ERA5.py` | CDS request: June-August, 1986-2020, 13 hours (00-06, 18-23 UTC), 46-43 N, 6-13.6 E | `ERA5_data/ERA5_1986_2021_6_9.nc` |
| `ERA5_clipped.py` | the file above | `ERA5_data/Clipped_Dataset/ERA5_LST_1986_2020_clipped_Po_valley.nc` |

`ERA5_clipped.py` clips the box 43.7-46.0 N, 7.0-13.5 E. It renames `skt` to `LST`, drops the albedo and the 18 UTC step.

### 2. MERIDA-HRES (target)

| Script | Input | Output |
|---|---|---|
| `download_MERIDA_T2.sh` | RSE SFTP server | `MERIDA/raw/MERIDA_HRES_T2_YYYYMM.nc` |
| `Merging_MERIDA_Data_II.py` | `MERIDA/raw/` | `MERIDA/MERIDA_HRES_T2_1986_2024.nc` |
| `Regrid_and_clip_MERIDA_T2_to_POvalley.py` | the file above + the clipped ERA5-Land | `MERIDA/Po_valley/MER_HRES_1986_2020_clipped_Po_valley.nc` |

The download script reads your credentials from the environment. Never write them in the file:

```bash
export MERIDA_USER=...  MERIDA_PASSWORD=...
bash download_MERIDA_T2.sh 1986 2020
```

The regridding step needs `xesmf`. It puts MERIDA on the 0.05° grid nested in the ERA5-Land 0.1° grid, and keeps
1986-2020 and the night hours.

### 3. Land surface temperature (fine auxiliary feature)

| Script | Input | Output |
|---|---|---|
| (manual) | CM SAF portal: LST_METEOSAT, hourly, June-August | `LST_PO_valley/raw/*.nc` |
| `LST_merged_EUMETSAT.py` | `LST_PO_valley/raw/` | `LST_PO_valley/LST_PO_valley_1986_2020.nc` |
| `LST_drop_variables.py` | the file above | `LST_PO_valley/LST_PO_valley_1986_2020_corrected.nc` |
| `LST_subset_to_Po_valley_grid.py` | the file above + the clipped ERA5-Land | `LST_PO_valley/Po_valley/lst_1986_2020_clipped_Po_valley.nc` |

`LST_drop_variables.py` keeps only the LST field and renames the coordinates. The subset step only selects pixels and
time steps: every output value is a copy of an input value.

### 4. Final fine file

| Script | Input | Output |
|---|---|---|
| `Merging_gridded_data_with_auxiliary_features.py` | MERIDA and LST on the Po Valley grid | `MERIDA/Po_valley/MER_HRES_t2m_lst_1986_2020_clipped_Po_valley.nc` |

This file holds `t2m` (MERIDA) and `LST` (CM SAF) on the same 0.05° grid.

### 5. Evaluation masks

| Script | Input | Output |
|---|---|---|
| (manual) | TINITALY tiles covering the Po Valley | `DEM/*.tif` |
| `Merging_DEM.py` | `DEM/*.tif` | `DEM/dem_merged.tif` |
| `ESA_CCI_LC.py` | CDS request | `ESA_CCI_LC/ESA_CCI_LC_Milan_1992_2012_extracted.nc` (2007 map) |
| `Build_eval_masks.py` | DEM mosaic, land cover, the two final files | `Masks/eval_masks_Po_valley.nc` |

The `headline` mask keeps land pixels with mean elevation up to 300 m. Pixels without DEM data (outside Italy) and
water pixels are never scored.

### 6. Milan subsets

| Script | Input | Output |
|---|---|---|
| `Clip_to_Milan.py` | the two final Po Valley files | `Milan_clip/ERA5_LST_1986_2020_Milan.nc`, `Milan_clip/MER_HRES_t2m_lst_1986_2020_Milan.nc` |

The Milan box is 7 × 13 coarse cells (45.1-45.7 N, 8.5-9.7 E) and 14 × 26 fine cells. Nothing is regridded.

## Copy the outputs into the experiments

| File | Destination |
|---|---|
| `ERA5_LST_1986_2020_clipped_Po_valley.nc` | `Transferability_test_Po_valley/` |
| `MER_HRES_t2m_lst_1986_2020_clipped_Po_valley.nc` | `Transferability_test_Po_valley/` |
| `eval_masks_Po_valley.nc` | `Transferability_test_Po_valley/` |
| `Milan_clip/*.nc` | `Milan_downscaling/input_data/` |

## Files without a script

Two files of `Transferability_test_Po_valley/` were built interactively and are shipped as they are:

- `DEM_PO_valley_0p1deg.nc`: elevation on a 0.1° grid (20 × 56), rasterized from the Po Valley boundary polygons.
  It is read by `utils/city_uhi.py`.
- `po_valley_headline_mask_dropped_pixels.csv`: 147 lowland pixels outside the main valley (foothills, Ligurian and
  Adriatic coast, lagoon), chosen by hand. `transfer_report.py` removes them from the `headline` mask.

For another region, rebuild the first by aggregating `DEM/dem_merged.tif` to the coarse grid. List the pixels to drop
by hand, with columns `latitude, longitude, elevation_mean_m`.
