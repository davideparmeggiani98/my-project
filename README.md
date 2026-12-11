# Downscaling of 2 m air temperature (T2m) with SRDRN-RCAB-MCD and a transferability test over the Po Valley

This repository contains the code, the trained models and the bias corrected predictions of two experiments, and the
scripts that build their input data:

1. **Milan_downscaling**: statistical downscaling of nocturnal T2m over the Milan metropolitan area.
2. **Transferability_test_Po_valley**: application of the Milan model to the wider Po Valley, and the same architecture
   trained from scratch on the whole valley.
3. **Data_preparation**: download and preparation of ERA5-Land, MERIDA-HRES, EUMETSAT LST, DEM and evaluation masks.

The approach is supervised. The coarse input is ERA5-Land (0.1°) and the target is the MERIDA-HRES reanalysis (0.05°), so the
downscaling factor is 2. The model is a Super-Resolution Deep Residual Network (SRDRN) with Residual Channel Attention Blocks
(RCAB). Monte Carlo Dropout (MCD) is used at inference to obtain a mean prediction and its epistemic uncertainty.

## Features

- **Data preprocessing**: loading of ERA5-Land and MERIDA-HRES, pairing on common timestamps, quality check, temporal split by
  year, standard scaling, mask channels for missing pixels, gap filling of the fine scale LST with its training period climatology.
- **Random-crop training**: Milan-sized windows (7 × 13 coarse → 14 × 26 fine cells) are sampled around Milan. The loss is computed on
  lowland pixels only (land, elevation ≤ 300 m) and combines MSE with the MSE of local anomalies.
- **Trained model**: the SRDRN-RCAB model trained and validated on the Milan area is included. No retraining is needed.
- **MC Dropout inference**: T = 200 stochastic passes. This gives the MCD mean prediction and the epistemic uncertainty,
  i.e. the standard deviation of the passes. No uncertainty calibration is applied.
- **Evaluation**: global metrics (RMSE, MAE, bias, R², KGE, variance ratio), scatter plots, pixel-wise metric maps (all
  timesteps and above the 98th percentile), comparison with bilinear interpolation of ERA5-Land.
  Optional permutation feature importance (PFI) and SHAP.
- **Bias correction**, with empirical quantile mapping (QM):
  - against MERIDA-HRES on the whole grid, per pixel and UTC hour, fitted on the validation years and applied to the test years;
  - against ARPA Lombardia ground stations, at the station cells, per station and UTC hour, with leave-one-year-out fitting.
- **Transferability**: sliding-window inference of the Milan model over the whole Po Valley (zero shot), and the same
  pipeline retrained from scratch on the whole valley (local upper bound).

## Results

Test period 2014-2020 (summer nights), Milan box, lowland pixels. RMSE, MAE and bias in K; s² is the
sampling variance in K².

| Method | RMSE | MAE | Bias | R² | KGE | s² |
|---|---|---|---|---|---|---|
| Bilinear interpolation of ERA5-Land | 1.4 | 1.1 | +0.2 | 0.82 | 0.90 | 1.9 |
| SRDRN-RCAB-LST, deterministic | 1.2 | 1.0 | −0.2 | 0.86 | 0.77 | 1.4 |
| SRDRN-RCAB-MCD-LST, MCD mean (T = 200) | 1.1 | 0.8 | +0.1 | 0.89 | 0.92 | 1.1 |
| MCD mean + quantile mapping (MERIDA) | 1.1 | 0.8 | 0.0 | 0.89 | 0.94 | 1.1 |

- **Epistemic uncertainty**: the mean MC variance is 0.1 K², a standard deviation of 0.3 K. It covers only the model
  uncertainty, so it is smaller than the error.
- **Ground stations** (41 ARPA Lombardia stations, 2011-2020, not reported in the thesis): the RMSE of the MCD mean against weather stations drops from
  1.7 to 1.5 K after the station QM.

Po Valley, test period 2014-2020, lowland pixels outside the Milan training box. The Milan model is applied without
retraining; scores are the MCD mean (T = 50):

| Method | RMSE | MAE | Bias | R² | KGE | s² |
|---|---|---|---|---|---|---|
| Bilinear interpolation of ERA5-Land | 1.6 | 1.2 | +0.3 | 0.76 | 0.87 | 2.4 |
| Milan model, whole domain in one pass | 1.5 | 1.2 | −0.6 | 0.79 | 0.76 | 1.9 |
| Milan model, sliding windows | 1.3 | 1.0 | +0.1 | 0.83 | 0.91 | 1.7 |

Trained from scratch on a region around Bologna, the same architecture scores 1.0 K RMSE on the Bologna box
(MCD mean, T = 200; `bologna_reference/`).

Trained from scratch on the whole Po Valley (`Po_valley_from_scratch/`, local upper bound), test period 2014-2020, scored on
the 2237 lowland pixels of the main valley (Milan box included), MCD mean (T = 50):

| Method | RMSE | MAE | Bias | R² | KGE | s² |
|---|---|---|---|---|---|---|
| SRDRN-RCAB-MCD-LST, trained on the whole Po Valley | 1.1 | 0.9 | −0.2 | 0.88 | 0.93 | 1.2 |

Fine-tuning the Milan model on Bologna was also tried. It had not converged after 500 epochs, while training from scratch
stopped early at epoch 138 (best weights at epoch 98). Fine-tuning was therefore dropped and is not part of this repository.

## Repository structure

```
my_project/
├── README.md
├── CITATION.cff                          how to cite this repository and the thesis
├── environment.yml                       conda environment of the two experiments
├── requirements.txt                      package versions of the thesis runs (pip)
├── Data_preparation/                     scripts that build the input files from the original sources
│   ├── README.md                         order of the scripts, sources, outputs
│   └── paths.py, *.py, download_MERIDA_T2.sh, environment_data_prep.yml
├── Milan_downscaling/
│   ├── main.py                           full pipeline (steps 1-9)
│   ├── config.py                         input paths, training region, crops, loss, epochs
│   ├── Downscaling.slurm                 SLURM job, GPU
│   ├── Downscaling_cpu.slurm             SLURM job, CPU only (inference with the saved model)
│   ├── data/  model/  utils/             pipeline modules
│   ├── Shp_reprojected/                  Milan municipality and province boundaries (plots)
│   ├── input_data/                       ERA5-Land and MERIDA-HRES files of the Milan box
│   ├── saved_model/                      trained SRDRN-RCAB model (.keras)
│   ├── scaler_statistics.npz             normalisation statistics
│   ├── lst_climatology.npz               fine-LST climatology used for gap filling
│   ├── mc_mean.npy, mc_std.npy, mc_test_cache.json    cached MC Dropout test passes
│   ├── X_high_{val,test}_temporal.nc     MERIDA-HRES truth, validation and test years
│   ├── predictions_{val,test}_temporal.nc            deterministic predictions
│   ├── predictions_{val,test}_mc_mean.nc             MC Dropout mean predictions
│   ├── epistemic_uncertainty_test.nc     epistemic uncertainty (std of the MC passes), test years
│   ├── quantile_mapping_mc_mean.npz      fitted QM transfer function of the MC mean (MERIDA)
│   ├── predictions_test_qm_mc_mean.nc    bias-corrected MC mean test predictions (MERIDA QM)
│   └── station_data/                     ARPA station records (from Zenodo); station QM results in
│                                         station_bias_correction/ (scores, paired series)
└── Transferability_test_Po_valley/
    ├── ERA5_LST_1986_2020_clipped_Po_valley.nc          coarse input (from Zenodo)
    ├── MER_HRES_t2m_lst_1986_2020_clipped_Po_valley.nc  fine target (from Zenodo)
    ├── eval_masks_Po_valley.nc           lowland evaluation mask (land, ≤ 300 m)
    ├── DEM_PO_valley_0p1deg.nc, po_valley_headline_mask_dropped_pixels.csv
    ├── config.py                         paths and Milan training region
    ├── tile_transfer_valley.py           sliding-window inference over the Po Valley (main tool)
    ├── tile_common.py                    shared setup of the tiled inference (model, scalers, inputs)
    ├── Transfer_po_valley.py             paths, split and whole-domain inference (for comparison)
    ├── transfer_report.py                tables and figures of the Po Valley inference
    ├── tile_valley_{cpu,gpu}.slurm
    ├── data/  model/  utils/             modules
    ├── Shp_reprojected/                  ISTAT city boundaries (urban heat island analysis)
    ├── bologna_reference/                Bologna model trained from scratch, with its config and scalers
    ├── transfer_from_milan/
    │   ├── milan_scalers.joblib, lst_climatology_po_valley.npz
    │   └── valley_tiles_2014_2020/       tile layout, sanity check, predictions (from Zenodo)
    └── Po_valley_from_scratch/           pipeline retrained from scratch on the whole Po Valley (local upper bound)
        ├── main.py, config.py            full pipeline (steps 1-9), whole-valley training region, tiles, T = 50
        ├── Downscaling.slurm, Downscaling_cpu.slurm
        ├── data/  model/  utils/         pipeline modules (utils/tiled_model.py: sliding-window inference)
        ├── saved_model/                  trained model (.keras)
        ├── scaler_statistics.npz, lst_climatology.npz, mc_test_cache.json
        └── predictions, truth, MC outputs (from Zenodo)
```

## Data

| Dataset | Role | Resolution | Variables | Period |
|---|---|---|---|---|
| ERA5-Land | coarse input | 0.1°, hourly | T2m, LST | 1986-2020 |
| MERIDA-HRES (regridded) | target | 0.05°, hourly | T2m | 1986-2020 |
| EUMETSAT CM SAF LST_METEOSAT | fine predictor | 0.05°, hourly | LST | 1986-2020 |
| ARPA Lombardia stations | independent check, station bias correction | 41 stations | T2m | 2011-2020 |

Only summer (June-August) nocturnal hours are used: 00-06 and 19-23 UTC. The fine LST is stored in the MERIDA-HRES file. The years are split as follows: training 1986-2010, validation 2011-2013,
test 2014-2020. Both gridded datasets are clipped over the Po Valley. The Milan experiment cuts its training region
(44.8-46.0° N, 8.2-10.0° E) right after loading. The rest of the valley is never seen during training.

### Files on Zenodo

The largest files exceed the GitHub file-size limit. They are archived on Zenodo:
**<https://doi.org/10.5281/zenodo.25085317>**

| File | Place it in |
|---|---|
| `ERA5_LST_1986_2020_clipped_Po_valley.nc` | `Transferability_test_Po_valley/` |
| `MER_HRES_t2m_lst_1986_2020_clipped_Po_valley.nc` | `Transferability_test_Po_valley/` |
| `arpa_lombardia_station_data.zip` | unzip inside `Milan_downscaling/` |
| `valley_tiles_2014_2020.zip` | unzip inside `Transferability_test_Po_valley/transfer_from_milan/` |
| `po_valley_from_scratch_outputs.zip` | unzip inside `Transferability_test_Po_valley/` |

The two Po Valley NetCDF files are needed by both experiments. The other archives hold outputs: the station data for the
station bias correction, the zero-shot predictions for the Po Valley report, and the predictions of the model trained on the
whole valley. With them, nothing has to be rerun.

To rebuild the input files from the original sources, or to prepare another region or period, follow
[`Data_preparation/README.md`](Data_preparation/README.md).

## Installation

```bash
git clone <repository_url>
cd my_project
conda env create -f environment.yml
conda activate srdrn
```

This reproduces the environment of the thesis runs: Python 3.10 and the pip packages in `requirements.txt`, pinned from
the cluster (TensorFlow 2.17.0, Keras 3.12.4). Without conda, a Python 3.10 `venv` and `pip install -r requirements.txt`
give the same result. Keras 3 is required to load the saved models. GPU training needs Linux: install
`tensorflow[and-cuda]==2.17.0` instead of `tensorflow==2.17.0` (CUDA 12.3, cuDNN 8.9, as on the cluster).

The data preparation scripts use a separate environment, `Data_preparation/environment_data_prep.yml`, because `xesmf`
is available only from conda-forge.

Paths in the `config.py` files and in the transfer scripts are relative to the repository. No editing is needed if the
data are in the default folders.

## Usage: Milan_downscaling

The behaviour of the pipeline is controlled by four flags at the top of `main.py`:

| Flag | Default | Effect |
|---|---|---|
| `FORCE_RETRAIN` | `False` | `False`: load `saved_model/`; `True`: train from scratch (500 epochs, GPU recommended) |
| `FORCE_RECOMPUTE_MC` | `False` | `False`: reuse `mc_mean.npy`/`mc_std.npy` if model, T and test set are unchanged |
| `RUN_FEATURE_IMPORTANCE` | `False` | `True`: compute PFI and SHAP at the end of the run |
| `T` | `200` | number of MC Dropout passes |

### Option A: SLURM cluster (recommended)

The thesis runs used one 20 GB GPU partition (a `1g.20gb` MIG slice of an NVIDIA A100) and about 40 GB of system RAM.
Training needs a GPU; inference with the saved model also runs on CPU.
It is possible to do the training on CPU as well, however you will 
reach the limit of 24h. Therefore, the job needs to run again. 
First edit the `# EDIT` lines of the `.slurm` file (partition, QoS, account, e-mail, conda location). Then submit from the project folder:

```bash
cd my_project/Milan_downscaling
sbatch Downscaling.slurm        # GPU: training (if FORCE_RETRAIN = True) + full pipeline
sbatch Downscaling_cpu.slurm    # CPU only: inference with the saved model + full pipeline
```

Each script checks the environment before starting (Python ≥ 3.9, TensorFlow ≥ 2.16, keras, shap, cartopy, xarray).
Logs are written to `logs/`.

PFI and SHAP run at the end of the pipeline only when `RUN_FEATURE_IMPORTANCE = True`. They are slow and can exceed a
24 h job limit. Checkpoints are saved in `feature_importance/`, so a resubmitted job resumes where it stopped.

### Option B: local machine

With the saved model, the pipeline also runs on a workstation without a GPU, with about 40 GB of RAM:

```bash
conda activate srdrn
cd my_project/Milan_downscaling
python -u main.py
```

### Pipeline steps

1. Loading of ERA5-Land and MERIDA-HRES
2. Pairing on common timestamps, restriction to the training region
3. Quality check and temporal split (1986-2010 / 2011-2013 / 2014-2020)
4. Normalisation, mask channels, fine-LST gap filling, random crops and Milan evaluation box
5. Model training or loading
6. Deterministic test predictions
7. MC Dropout test predictions (mean and epistemic uncertainty)
8. Evaluation: global metrics, spatial bias maps
9. Figures, bilinear benchmark, quantile mapping against MERIDA (9.1), against the stations (9.2), pixel-wise metric maps

The test predictions cover 2014-2020 on the 14 × 26 Milan box at 0.05°. Scores are computed on the lowland pixels only.

### Bias correction only

Both bias corrections run without TensorFlow and without rerunning the model. They use the uncorrected predictions shipped
in `Milan_downscaling/`:

```bash
cd my_project/Milan_downscaling

# 1) Against MERIDA-HRES, on the whole grid
#    -> predictions_test_qm_mc_mean.nc (shipped), predictions_test_qm_deterministic.nc, plots/quantile_mapping/
python -m utils.quantile_mapping

# 2) Against the ARPA Lombardia stations (unzip arpa_lombardia_station_data.zip here first)
#    -> station_data/station_bias_correction/
python -m utils.station_bias_correction
```

The station correction is applied at the 39 grid cells that hold the 41 stations. Its outputs are:

- `station_pairs.csv.gz`: every paired timestep with the station value, MERIDA, and the raw and corrected predictions
- `scores_overall.csv`, `scores_by_station.csv`: RMSE, MAE, bias, standard deviation ratio and P98 bias against the stations
- `qc_report.csv`: records read, quality control drops and coverage of each station

## Usage: Transferability_test_Po_valley

### Why sliding windows

The RCAB channel attention averages each feature map over the whole input. The predictions therefore depend on the size of
the input map. The model was trained on 7 × 13 coarse windows, so it must also be applied on windows of that size.
`tile_transfer_valley.py` covers the Po Valley with 48 overlapping Milan sized tiles (stride 4 × 7 coarse cells). The
overlapping predictions are blended with weights that peak at the tile centre. On the Milan box, one tile reproduces the
Milan predictions (RMS difference < 0.001 K); a single run on the whole valley does not (0.27 K).

The transfer scripts reuse the Milan model and scalers from `../Milan_downscaling/`.

### Sliding-window inference over the Po Valley

```bash
cd my_project/Transferability_test_Po_valley
sbatch tile_valley_gpu.slurm           # or tile_valley_cpu.slurm; T = 50 MC passes, then transfer_report.py
sbatch tile_valley_gpu.slurm --no_mc   # deterministic only

# or locally (about 40 GB of RAM)
python -u tile_transfer_valley.py --T 50 --stride 4 7 --years 2014 2020
python -u transfer_report.py
```

MC progress is checkpointed every 5 passes: if a job hits the time limit, resubmitting the same command resumes it.
Outputs go to `transfer_from_milan/valley_tiles_2014_2020/`: `obs.nc`, `pred_tile_det.nc`, `pred_tile_mc.nc` (MCD mean),
`pred_tile_mc_std.nc` (epistemic uncertainty, std of the MC passes) and `pred_full_det.nc` (whole domain run, for comparison).
To produce only the report from the Zenodo predictions, unzip `valley_tiles_2014_2020.zip` and run `python -u transfer_report.py`.

The nocturnal urban heat island intensity (UHII) of Bologna and Padova, observed and predicted, is computed by
`python -m utils.city_uhi`. It reads `obs.nc` and `pred_tile_mc.nc` of the same folder and writes a dumbbell figure and a
table to `transfer_from_milan/valley_tiles_2014_2020/plots/`. Urban pixels lie inside the ISTAT municipality; rural pixels
lie 5-15 km outside it, within ±50 m of the city's mean elevation.

`python -u Transfer_po_valley.py` runs the Milan model on the whole valley in one piece. It is kept for comparison only.

### Training from scratch on the whole Po Valley

`Po_valley_from_scratch/` is the Milan pipeline with the whole valley as training region. Training windows of 7 × 13
coarse cells are drawn anywhere in the 24 × 66 valley grid; windows with less than half lowland pixels are discarded
(490 of 972 positions kept). Validation and test use the same sliding windows as the zero-shot inference (48 tiles, stride
4 × 7), so the two are comparable. The number of MC passes is T = 50, to limit the cost: one pass over the test years takes
about 10 minutes on the 20 GB GPU partition. The SLURM scripts request 100 GB of RAM: the peak use of this run was
not recorded.

```bash
cd my_project/Transferability_test_Po_valley/Po_valley_from_scratch
sbatch Downscaling.slurm        # GPU: training (if FORCE_RETRAIN = True) + full pipeline
sbatch Downscaling_cpu.slurm    # CPU only: inference with the saved model + full pipeline (~17 h on 48 cores)
```

The flags at the top of `main.py` are the same as for Milan. The input files are read from the parent folder. With the
Zenodo outputs unzipped, `mc_mean.npy` and `mc_std.npy` are reused and the MC passes are not repeated. The station bias
correction is skipped: the ARPA stations cover Lombardy only.

## Citation

If you use this code, the trained models or the predictions, please cite the thesis:

> Parmeggiani, D. (2026). *Deep Learning Downscaling of Air Temperature to Assess Urbanization in the Po Valley via the UHI*.
> PhD thesis, University of Modena and Reggio Emilia.

GitHub shows a "Cite this repository" button based on `CITATION.cff`. The data archive is
<https://doi.org/10.5281/zenodo.25085317>.

## License

MIT License, see `LICENSE`.
