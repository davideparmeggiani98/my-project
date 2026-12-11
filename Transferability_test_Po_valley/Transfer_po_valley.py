"""
transfer_po_valley.py
======================
Applies the Milan-trained SRDRNN model to the full Po Valley domain
WITHOUT retraining, then re-runs the same validation/uncertainty/analysis
pipeline as main.py (STEPS 7-10) on the new domain, plus domain-shift
diagnostics that main.py doesn't need (OOD feature check, distance-from-
Milan stratification).

PREREQUISITES
-------------
1) The trained model (MODEL_PATH). Nothing else from main.py is required.

2) Training-domain scalers. They belong to the TRAINING domain: they were
   fit on its training years. Reusing them unchanged (not refitting on Po
   Valley) is what makes this a transfer test rather than a second training
   run in disguise. No uncertainty calibration is applied: the uncertainty
   is the epistemic MC Dropout spread, sqrt(var_mc). If milan_scalers.joblib is missing, this script rebuilds it
   as run XX's main.py fit it: on config.TRAIN_REGION of the Po Valley
   files, training years only (no retraining), checked against the XX
   run's scaler_statistics.npz.

3) Fine-LST climatology (run XX, data/lst_climatology.py): XX fills the
   cloud gaps of the fine LST input with the mean valid LST of the training
   years at the same pixel, calendar month and UTC hour, so the inputs here
   must be gap-filled the same way. XX saved it only on TRAIN_REGION; it is
   rebuilt here on the whole Po Valley grid (same code, same training years,
   XX scaler: an input-only statistic, the target is never used) and must
   match the XX file inside TRAIN_REGION. Saved as LST_CLIM_PATH.

4) Po Valley source NetCDFs (ERA5-Land + MERIDA/high-res target) covering
   the wider domain, in the same variable/coordinate convention as the
   Milan files. Point PO_ERA5_PATH / PO_MERIDA_PATH at them below.
"""

import os
import json
import joblib
import matplotlib
matplotlib.use('Agg')  # Set backend BEFORE any other matplotlib imports
from matplotlib import font_manager
import matplotlib.pyplot as plt

# Explicitly register the system DejaVu Sans font used by the cluster nodes
# (same fix as main.py). Without it the headless GPU conda env raises
# "Failed to find font DejaVu Sans" at the first savefig with text.
for _ttf in ('/usr/share/fonts/dejavu/DejaVuSans.ttf',
             '/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf'):
    if os.path.exists(_ttf):
        font_manager.fontManager.addfont(_ttf)

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Helvetica', 'Arial', 'Liberation Sans']
plt.rcParams['font.size'] = 10
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42

import numpy as np
import pandas as pd
import xarray as xr
import tensorflow as tf
from tensorflow.keras.models import load_model

from model.architecture import SRDRNN_late_fusion
from data.config_reproducibility import configuration, reproducibility
import data.loading_dataset as ld_mod  # monkeypatched below, see loading step
from data.loading_dataset import loading_dataset
from data.preprocess_debug import preprocess_debug
from data.nan_masking import nan_masking
from data.preparation import fin_input_preparation
from data.preprocess_keep_all import prepare_paired_dataarrays_keep_all
from data.temporal_split import temporal_split_by_year
from data.normalization import data_normalization
from data.lst_climatology import fit_climatology, fill_gaps
from data.random_crops import region_slices
from config import TRAIN_REGION
from utils.MC_unc_est import MC_uncertainty_estimation_cached, arrays_sha256
from utils.metrics import evaluate_model_complete
from utils.test_predictions import test_predictions
from utils.spatial_bias import compute_spatial_bias_map
from utils.scatter_plot import scatter_obs_vs_pred
from utils.city_uhi import city_uhi_figure
from utils.eval_mask import load_headline, apply_headline

# ============================================================
# CONFIG -- edit these for your setup
# ============================================================
AUX_VARS = ['LST']
all_vars = ['t2m'] + AUX_VARS

# The MILAN run (fixed_XX -- random 7x13 crops of config.TRAIN_REGION around Milan,
# fine-LST gaps filled with the training-years LST climatology, MSE + local-anomaly
# loss) -- the model comes from there. The training data is
# TRAIN_REGION of the Po Valley files below (the rest of the valley is unseen);
# the model input is still 7x13 coarse.
MILAN_RUN_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Milan_downscaling")
MODEL_PATH = os.path.join(MILAN_RUN_DIR, "saved_model", "srdrnn_model_spatial_temporal.keras")
MILAN_SCALER_STATS = os.path.join(MILAN_RUN_DIR, "scaler_statistics.npz")  # t2m mean/var, cross-check only
MILAN_LST_CLIM = os.path.join(MILAN_RUN_DIR, "lst_climatology.npz")       # TRAIN_REGION only, cross-check

# This folder (Transferability_test_Po_valley): it holds the Po Valley source files below.
PO_RUN_DIR = os.path.dirname(os.path.abspath(__file__))
PO_ERA5_PATH = os.path.join(PO_RUN_DIR, "ERA5_LST_1986_2020_clipped_Po_valley.nc")        # 24 x 66, no polygon mask
# Plain merged MERIDA t2m + LST: the model runs on EVERY pixel (its inputs are never masked). Water,
# elevation > 300 m and pixels outside Italy are excluded from EVERY score: utils/eval_mask.py zeroes
# the target's mask channel there (full run, tile run and transfer_report.py all enforce it).
PO_MERIDA_PATH = os.path.join(PO_RUN_DIR, "MER_HRES_t2m_lst_1986_2020_clipped_Po_valley.nc")   # 48 x 132
EVAL_MASK_PATH = os.path.join(PO_RUN_DIR, "eval_masks_Po_valley.nc")   # REQUIRED: copy Masks/eval_masks_Po_valley.nc here

# Must match main.py: scalers are fit on train_years, quantile mapping on val_years
train_years = list(range(1986, 2011))
val_years = list(range(2011, 2014))
test_years = list(range(2014, 2021))   # keep consistent with Milan's test period

# Own subfolder: the project root holds main.py's outputs with the same file
# names (epistemic_uncertainty_test.nc, predictions_raw_unmasked.npy,
# eval_deterministic/, eval_mc/, plots/), which this script would overwrite.
PO_OUTPUT_ROOT = os.path.join(PO_RUN_DIR, "transfer_from_milan")

# Which Po Valley years to run inference on. The Milan model was never
# trained on ANY Po Valley data, so there is no leakage risk in scoring years
# labelled train/val above -- those labels only partition MILAN's own split,
# not this domain's. Default: Milan's test years 2014-2020 (the held-out
# transfer-quality check); set to the full record, e.g. for a decadal
# urbanization analysis.
PO_PREDICT_YEARS = list(range(2014, 2021))

# Every run's outputs go in their own tagged subfolder of PO_OUTPUT_ROOT so
# that re-running with a different PO_PREDICT_YEARS never overwrites another
# run's files (in particular, never the original 2014-2020 transfer check).
PO_RUN_TAG = f"full_{PO_PREDICT_YEARS[0]}_{PO_PREDICT_YEARS[-1]}"
PO_OUTPUT_DIR = os.path.join(PO_OUTPUT_ROOT, PO_RUN_TAG)
PO_PLOT_DIR = os.path.join(PO_OUTPUT_DIR, "plots")
# Milan scalers don't depend on which Po Valley years are being scored --
# shared and reused across runs at the root, not duplicated per subfolder.
SCALER_PATH = os.path.join(PO_OUTPUT_ROOT, "milan_scalers.joblib")
# Fine-LST climatology on the whole Po Valley fine grid (see PREREQUISITES 3), shared the same way
LST_CLIM_PATH = os.path.join(PO_OUTPUT_ROOT, "lst_climatology_po_valley.npz")

T = 200
FORCE_RECOMPUTE_MC = False  # True: rerun the T MC passes even if PO_OUTPUT_DIR/mc_mean.npy / mc_std.npy match the current model, T and inputs
p_keep = 0.85
weight_decay = 1e-3
feature_names = ['t2m', 'LST', 'LST_fine']

# Milan reference point for the distance-stratified diagnostic
# (approx. Milan city-centre lat/lon -- adjust to your training-domain centroid)
MILAN_LAT, MILAN_LON = 45.4642, 9.1900

# Architecture fallback if the model's .config.json sidecar is missing: the
# HP values in model/train_load_model.py. A mismatch can't go unnoticed --
# set_weights() raises if any weight shape differs from the checkpoint.
FALLBACK_ARCH = dict(num_res_blocks=16, filters=64, l2_factor=1e-3,
                     dropout_rate_input=0.15, dropout_rate_resblock=0.15)


def rebuild_training_domain_artifacts():
    """
    Recreate SCALER_PATH and LST_CLIM_PATH from the Po Valley files, as run XX's
    main.py STEPS 1-4.55 do, minus training: scalers fit on TRAIN_REGION in the
    training years, LST climatology of the training years on the WHOLE fine grid.
    Returns the upscale factor.
    """
    print("\n[1b/9] Rebuilding training-domain scalers + fine-LST climatology (no retraining)\n")
    ld_mod.ERA5_PATH = PO_ERA5_PATH          # loading_dataset reads these module globals
    ld_mod.MERIDA_PATH = PO_MERIDA_PATH
    ERA5, MER = loading_dataset(all_vars)
    X_low, X_high, metadata = prepare_paired_dataarrays_keep_all(
        ERA5, MER, duplicate_handling='average', verbose=True)
    times_all, lats, lons = preprocess_debug(X_low, X_high, all_vars, ERA5, metadata, MER)
    lat_c, lon_c = ERA5['latitude'].values, ERA5['longitude'].values
    del ERA5, MER
    uf = int(metadata['upscale_factor'])

    train_idx, val_idx, test_idx = temporal_split_by_year(
        valid_time_values=times_all, train_years=train_years,
        val_years=val_years, test_years=test_years)

    # Scalers: XX main.py cuts TRAIN_REGION right after loading, then STEP 4 -> identical scalers
    rs, cs = region_slices(lat_c, lon_c, TRAIN_REGION['lat'], TRAIN_REGION['lon'])
    rs_f, cs_f = slice(uf * rs.start, uf * rs.stop), slice(uf * cs.start, uf * cs.stop)
    X_low_r, X_high_r = X_low[:, rs, cs], X_high[:, rs_f, cs_f]
    print(f"  TRAIN_REGION: coarse rows {rs.start}-{rs.stop - 1}, cols {cs.start}-{cs.stop - 1} "
          f"-> X_low {X_low_r.shape[1:3]}, X_high {X_high_r.shape[1:3]}")
    (_, _, _, scaler_low, _, _, _, scaler_high) = data_normalization(
        X_low_r[train_idx], X_low_r[val_idx], X_high_r[train_idx], X_high_r[val_idx],
        X_low_r[test_idx], X_high_r[test_idx],
        normalize=True, scaler_type='standard', verbose=True)
    del X_low_r, X_high_r

    # Cross-check against the stats the XX run itself saved.
    ref = np.load(MILAN_SCALER_STATS)
    for name, sc in (("low", scaler_low[0]), ("high", scaler_high[0])):
        if not (np.allclose(ref[f'scaler_{name}_t2m_stat1'], sc.mean_)
                and np.allclose(ref[f'scaler_{name}_t2m_stat2'], sc.var_)):
            raise ValueError(
                f"Rebuilt {name}-res t2m scaler (mean={sc.mean_}, var={sc.var_}) != XX run's "
                f"{MILAN_SCALER_STATS} (mean={ref[f'scaler_{name}_t2m_stat1']}, "
                f"var={ref[f'scaler_{name}_t2m_stat2']}): data, region or year split differ from training.")
    ref_clim = np.load(MILAN_LST_CLIM)
    sc_lst = scaler_high[1]
    if not (np.allclose(ref_clim['scaler_mean'], sc_lst.mean_) and np.allclose(ref_clim['scaler_scale'], sc_lst.scale_)):
        raise ValueError(f"Rebuilt fine-LST scaler (mean={sc_lst.mean_}, scale={sc_lst.scale_}) != XX run's "
                         f"{MILAN_LST_CLIM} (mean={ref_clim['scaler_mean']}, scale={ref_clim['scaler_scale']})")
    print("  ✓ Rebuilt t2m and fine-LST scalers match the XX run's scaler_statistics.npz / lst_climatology.npz")

    joblib.dump({"low_t2m": scaler_low[0], "low_aux": list(scaler_low[1:]),
                 "high_t2m": scaler_high[0], "high_aux": list(scaler_high[1:])},
                SCALER_PATH)
    print(f"  Training-domain scalers saved to {SCALER_PATH}")

    # Fine-LST climatology on the whole grid: XX scaler, [value, mask] as nan_masking builds it
    lst = X_high[train_idx][..., 1]
    del X_low, X_high
    lst_n = sc_lst.transform(lst.reshape(-1, 1)).reshape(lst.shape).astype(np.float32)
    ok = np.isfinite(lst_n)
    lst_n = np.stack([np.where(ok, lst_n, 0.0), ok], axis=-1).astype(np.float32)
    del lst, ok
    clim, count = fit_climatology(lst_n, times_all[train_idx])
    del lst_n

    # Inside TRAIN_REGION it must be the climatology the XX model was trained with
    fr0 = int(np.abs(lats - ref_clim['lats'][0]).argmin())
    fc0 = int(np.abs(lons - ref_clim['lons'][0]).argmin())
    hr, wr = len(ref_clim['lats']), len(ref_clim['lons'])
    assert np.allclose(lats[fr0:fr0 + hr], ref_clim['lats'], atol=1e-3) and \
        np.allclose(lons[fc0:fc0 + wr], ref_clim['lons'], atol=1e-3), "XX climatology grid not found in the Po Valley grid"
    d = np.abs(clim[..., fr0:fr0 + hr, fc0:fc0 + wr] - ref_clim['clim'])
    n_diff = np.abs(count[..., fr0:fr0 + hr, fc0:fc0 + wr] - ref_clim['count']).sum()
    print(f"  LST climatology vs XX's inside TRAIN_REGION: max |diff| {d.max():.2e} (normalized), "
          f"count diffs {n_diff}")
    if d.max() > 1e-4 or n_diff:
        raise ValueError(f"Po Valley LST climatology != {MILAN_LST_CLIM} inside TRAIN_REGION")
    np.savez(LST_CLIM_PATH, clim=clim, count=count, lats=np.asarray(lats), lons=np.asarray(lons),
             scaler_mean=np.asarray(sc_lst.mean_), scaler_scale=np.asarray(sc_lst.scale_))
    print(f"  ✓ Po Valley fine-LST climatology {clim.shape} saved to {LST_CLIM_PATH}")

    return uf


def load_lst_climatology(lats, lons, scaler_high_lst):
    """LST_CLIM_PATH, checked against the fine grid and the fine-LST scaler in use."""
    z = np.load(LST_CLIM_PATH)
    if not (z['lats'].shape == np.shape(lats) and np.allclose(z['lats'], lats, atol=1e-3)
            and z['lons'].shape == np.shape(lons) and np.allclose(z['lons'], lons, atol=1e-3)):
        raise ValueError(f"{LST_CLIM_PATH} is not on the Po Valley fine grid; delete it to rebuild it")
    if not (np.allclose(z['scaler_mean'], scaler_high_lst.mean_) and np.allclose(z['scaler_scale'], scaler_high_lst.scale_)):
        raise ValueError(f"{LST_CLIM_PATH} was made with another fine-LST scaler; delete it and {SCALER_PATH} to rebuild")
    return z['clim']


def main():
    # Fail before any heavy work if a prerequisite is missing or a path is
    # still the "/path/to/..." placeholder.
    for label, path in [("MODEL_PATH", MODEL_PATH), ("PO_ERA5_PATH", PO_ERA5_PATH),
                        ("PO_MERIDA_PATH", PO_MERIDA_PATH), ("EVAL_MASK_PATH", EVAL_MASK_PATH),
                        ("MILAN_SCALER_STATS", MILAN_SCALER_STATS),
                        ("MILAN_LST_CLIM", MILAN_LST_CLIM)]:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"{label} not found: {path}. See PREREQUISITES in this file's docstring.")
    os.makedirs(PO_OUTPUT_DIR, exist_ok=True)
    os.makedirs(PO_PLOT_DIR, exist_ok=True)

    # Same TF setup + seeding as main.py (float32 policy, GPU memory growth,
    # seed 42) so the MC passes are comparable with the Milan run.
    configuration()
    reproducibility()

    # ------------------------------------------------------------------
    # 1) LOAD MILAN MODEL + SIDECAR CONFIG + SCALERS
    # ------------------------------------------------------------------
    print("\n[1/9] Loading Milan checkpoint, config sidecar and scalers\n")
    milan_model = load_model(MODEL_PATH, compile=False)

    train_uf = None
    if not (os.path.exists(SCALER_PATH) and os.path.exists(LST_CLIM_PATH)):
        train_uf = rebuild_training_domain_artifacts()

    config_path = os.path.splitext(MODEL_PATH)[0] + ".config.json"
    if os.path.exists(config_path):
        with open(config_path) as f:
            cfg = json.load(f)
    else:
        print(f"  ⚠️  No sidecar at {config_path}; using train_load_model.py HP defaults "
              f"(set_weights will fail loudly if they don't match the checkpoint)")
        cfg = dict(FALLBACK_ARCH, upscale_factor=train_uf)

    # No uncertainty calibration: s = 1 and tau_inv = 0, so the uncertainty is the
    # epistemic MC Dropout spread sqrt(var_mc), as in the Milan pipeline.
    s_milan, tau_inv_milan = 1.0, 0.0
    N_train_milan = -1   # provenance attr only (unknown here; NetCDF attrs can't be None)

    scalers = joblib.load(SCALER_PATH)
    scaler_low_t2m = scalers["low_t2m"]
    scaler_low_aux_list = scalers["low_aux"]
    scaler_high_t2m = scalers["high_t2m"]
    scaler_high_aux_list = scalers["high_aux"]

    # ------------------------------------------------------------------
    # 2) LOAD PO VALLEY DATA
    # ------------------------------------------------------------------
    print("\n[2/9] Loading Po Valley source data\n")
    # loading_dataset() reads from module-level ERA5_PATH/MERIDA_PATH
    # constants imported from config.py. Monkeypatch them here rather than
    # editing config.py, so the Milan run configuration stays untouched.
    ld_mod.ERA5_PATH = PO_ERA5_PATH
    ld_mod.MERIDA_PATH = PO_MERIDA_PATH
    ERA5_po, MER_po = loading_dataset(all_vars)

    X_low_po, X_high_po, metadata_po = prepare_paired_dataarrays_keep_all(
        ERA5_po, MER_po, duplicate_handling='average', verbose=True)
    times_po, lats_po, lons_po = preprocess_debug(
        X_low_po, X_high_po, all_vars, ERA5_po, metadata_po, MER_po)

    print(f"  Po Valley low-res grid ~ {X_low_po.shape}; high-res ~ {X_high_po.shape}")

    uf = int(metadata_po['upscale_factor'])
    if cfg.get("upscale_factor") is None:   # no sidecar and nothing rebuilt: trust Po Valley grid
        cfg["upscale_factor"] = uf
    assert uf == int(cfg["upscale_factor"]), (
        f"Po Valley upscale_factor={uf} != Milan's {cfg['upscale_factor']}; "
        f"transfer requires the same SR factor."
    )

    # Select the years to run inference on (PO_PREDICT_YEARS, default: the
    # full 1986-2020 record). No train/val split is needed for the Po Valley
    # domain -- the model never trained on it, so every year here is equally
    # held-out; train_years/val_years/test_years above only describe MILAN's
    # own split.
    times_pd = pd.DatetimeIndex(times_po)
    test_mask = times_pd.year.isin(PO_PREDICT_YEARS)
    test_idx = np.where(test_mask)[0]
    if len(test_idx) == 0:
        raise ValueError(
            f"No Po Valley timesteps in PO_PREDICT_YEARS "
            f"{PO_PREDICT_YEARS[0]}-{PO_PREDICT_YEARS[-1]} "
            f"(data covers {times_pd.min()} to {times_pd.max()}).")
    X_low_test_raw = X_low_po[test_idx]
    y_test_raw = X_high_po[test_idx]
    test_times = times_po[test_idx]

    # ------------------------------------------------------------------
    # 3) NORMALIZE WITH MILAN'S SCALERS (transform only -- never refit)
    # ------------------------------------------------------------------
    print("\n[3/9] Normalizing Po Valley data with MILAN'S scalers (no refit)\n")
    n_low_vars = X_low_test_raw.shape[-1]
    n_high_vars = y_test_raw.shape[-1]

    def _transform(arr, scaler):
        flat = arr.reshape(-1, arr.shape[-1])
        return scaler.transform(flat).reshape(arr.shape).astype(np.float32)

    X_low_t2m_raw = X_low_test_raw[..., 0:1]
    X_low_aux_raw = [X_low_test_raw[..., i:i+1] for i in range(1, n_low_vars)]
    y_t2m_raw = y_test_raw[..., 0:1]
    y_aux_raw = [y_test_raw[..., i:i+1] for i in range(1, n_high_vars)]

    X_low_t2m_norm = _transform(X_low_t2m_raw, scaler_low_t2m)
    X_low_aux_norm = [_transform(a, s) for a, s in zip(X_low_aux_raw, scaler_low_aux_list)]
    y_t2m_norm = _transform(y_t2m_raw, scaler_high_t2m)
    y_aux_norm = [_transform(a, s) for a, s in zip(y_aux_raw, scaler_high_aux_list)]

    X_low_test = np.concatenate([X_low_t2m_norm] + X_low_aux_norm, axis=-1)
    y_test = np.concatenate([y_t2m_norm] + y_aux_norm, axis=-1)

    # ------------------------------------------------------------------
    # 4) OOD / DOMAIN-SHIFT FEATURE RANGE CHECK (before trusting anything)
    # ------------------------------------------------------------------
    print("\n[4/9] Feature-range check: Po Valley vs Milan training envelope\n")
    # scaler.data_min_/data_max_ only exist for MinMaxScaler; StandardScaler
    # keeps mean_/scale_/var_, so report z-scores instead. A StandardScaler
    # only fixes mean 0 / std 1 on Milan's training data -- it does not bound
    # the range -- so report how much of Po Valley falls in the tails too.
    print("  z = (x - Milan train mean) / Milan train std; Milan training data has "
          "mean 0, std 1 (range not bounded).")
    for name, raw, scaler in [
        ("t2m_low", X_low_t2m_raw, scaler_low_t2m),
        ("y_t2m_high", y_t2m_raw, scaler_high_t2m),
    ]:
        z = (raw - scaler.mean_) / scaler.scale_
        z_ok = z[np.isfinite(z)]
        print(f"  {name}: Po Valley z range [{z_ok.min():.2f}, {z_ok.max():.2f}], "
              f"mean {z_ok.mean():+.2f}, std {z_ok.std():.2f}; "
              f"|z|>3: {100 * np.mean(np.abs(z_ok) > 3):.2f}%, "
              f"|z|>4: {100 * np.mean(np.abs(z_ok) > 4):.3f}%")

    # ------------------------------------------------------------------
    # 5) MASKING + INPUT PREPARATION (reuse existing nan_masking / fin_input_preparation)
    # ------------------------------------------------------------------
    print("\n[5/9] Building masked model inputs\n")
    # nan_masking's signature expects train/val/test triplets; feed the same
    # Po Valley test arrays into all three slots since only the test outputs
    # are used downstream (train/val outputs from this call are discarded).
    _, _, X_test_low_with_masks, _, _, y_test_with_masks = nan_masking(
        y_test, n_low_vars, n_high_vars, X_low_test, X_low_test, X_low_test, y_test, y_test,
        split_label="test")

    (input_shape_t2m, input_shape_aux_list, input_shape_aux_fine_list,
     _, _, _, _, X_test_low_t2m, X_test_low_aux_list,
     _, _, y_test_aux_list, _, _, y_test_target) = fin_input_preparation(
        X_test_low_with_masks, X_test_low_with_masks, X_test_low_with_masks,
        y_test_with_masks, y_test_with_masks, y_test_with_masks)

    print(f"  Po Valley input shapes: t2m={input_shape_t2m}, "
          f"aux_coarse={input_shape_aux_list}, aux_fine={input_shape_aux_fine_list}")

    # Run XX: fine-LST gaps -> training-years climatology (pixel, month, UTC hour); mask channel unchanged
    lst_clim = load_lst_climatology(lats_po, lons_po, scaler_high_aux_list[0])
    fill_gaps(y_test_aux_list[0], test_times, lst_clim, f"Po Valley {PO_PREDICT_YEARS[0]}-{PO_PREDICT_YEARS[-1]}")

    # EVALUATION MASK: only land pixels <= 300 m with DEM data are scored. The model inputs above are
    # untouched (it still runs on the whole map); the TARGET's mask channel is zeroed everywhere else, so
    # test_predictions, evaluate_model_complete, the MC step, the bias maps, scatter plots, distance
    # bands and the UHI figure below never see water, land above 300 m or pixels outside Italy.
    # The script stops if the mask file is missing.
    headline = load_headline(EVAL_MASK_PATH, lats_po, lons_po)
    y_test_target = apply_headline(y_test_target, headline, label=f"Po Valley {PO_PREDICT_YEARS[0]}-{PO_PREDICT_YEARS[-1]}")

    # ------------------------------------------------------------------
    # 6) REBUILD ARCHITECTURE AT PO VALLEY SHAPES + TRANSPLANT WEIGHTS
    # ------------------------------------------------------------------
    print("\n[6/9] Rebuilding SRDRNN at Po Valley resolution and transplanting weights\n")
    po_model = SRDRNN_late_fusion(
        input_shape_T2m=input_shape_t2m,
        input_shape_aux_list=input_shape_aux_list,
        input_shape_aux_fine_list=input_shape_aux_fine_list,
        upscale_factor=cfg["upscale_factor"],
        num_res_blocks=cfg["num_res_blocks"],
        filters=cfg["filters"],
        l2_factor=cfg["l2_factor"],
        dropout_rate_input=cfg["dropout_rate_input"],
        dropout_rate_resblock=cfg["dropout_rate_resblock"],
    )
    po_model.set_weights(milan_model.get_weights())
    assert [w.shape for w in po_model.get_weights()] == [w.shape for w in milan_model.get_weights()]
    print("  Weights transplanted; layer-by-layer shapes match")

    bn_layers = [l.name for l in po_model.layers if isinstance(l, tf.keras.layers.BatchNormalization)]
    print(f"  BatchNormalization layers: {len(bn_layers)} "
          f"({'MC/deterministic use different stats -- see main.py BN CHECK note' if bn_layers else 'none, MC-safe'})")

    # ------------------------------------------------------------------
    # 7) DETERMINISTIC PREDICTIONS + EVALUATION
    # ------------------------------------------------------------------
    print("\n[7/9] Deterministic predictions + evaluation\n")
    PRED_PATH = os.path.join(PO_OUTPUT_DIR, "predictions.nc")
    YTEST_PATH = os.path.join(PO_OUTPUT_DIR, "y.nc")

    test_inputs, preds_denorm, ytest_denorm, preds_da_sorted, ytest_da_sorted = test_predictions(
        PO_OUTPUT_DIR, X_test_low_t2m, X_test_low_aux_list, y_test_aux_list, po_model,
        scaler_high_t2m, y_test_target, PRED_PATH, test_times, lats_po, lons_po, YTEST_PATH)

    eval_det, _, _ = evaluate_model_complete(
        model=po_model, X_test_low_t2m=X_test_low_t2m, X_test_low_aux=X_test_low_aux_list,
        y_aux_fine=y_test_aux_list, y_test_high=y_test_target, s=s_milan, scaler_high=scaler_high_t2m,
        create_baseline=False, use_mc_dropout=False,
        output_dir=os.path.join(PO_OUTPUT_DIR, "eval_deterministic"), verbose=True,
        y_pred_denorm=preds_denorm, uncertainty_denorm=None)

    # ------------------------------------------------------------------
    # 8) MC DROPOUT MEAN AND EPISTEMIC UNCERTAINTY (std of the T passes,
    #    no calibration: s = 1, tau_inv = 0)
    # ------------------------------------------------------------------
    print("\n[8/9] MC Dropout mean and epistemic uncertainty (no calibration)\n")
    # (s_milan / tau_inv_milan / N_train_milan loaded in step 1)
    valid_mask = (y_test_target[..., 1] == 1.0)

    # Reuses PO_OUTPUT_DIR/mc_mean.npy + mc_std.npy when mc_test_cache.json
    # matches the Milan model (sha256), s, tau_inv, T, test period and the
    # exact Po Valley inputs + valid mask (so swapping a source NetCDF or the
    # scalers forces a rerun); otherwise runs the T passes and saves them.
    mean_test_denorm, std_test_mc = MC_uncertainty_estimation_cached(
        po_model, test_inputs, scaler_high_t2m, test_times, lats_po, lons_po,
        PO_OUTPUT_DIR, s_milan, tau_inv=tau_inv_milan, MODEL_PATH=MODEL_PATH,
        valid_mask=valid_mask, T=T, p_keep=p_keep, N_train=N_train_milan,
        weight_decay=weight_decay, force=FORCE_RECOMPUTE_MC,
        inputs_sha256=arrays_sha256(list(test_inputs) + [valid_mask]))

    # MC ensemble mean as NetCDF, same layout as predictions_test.nc (masked
    # to NaN outside valid_mask, sorted by time) and as main.py's file of the
    # same name. mc_mean.npy stays the unmasked cache copy.
    MC_PRED_PATH = os.path.join(PO_OUTPUT_DIR, "predictions_mc_mean.nc")
    xr.DataArray(
        np.where(valid_mask, mean_test_denorm, np.nan).astype(np.float32),
        coords={"valid_time": test_times, "latitude": lats_po, "longitude": lons_po},
        dims=("valid_time", "latitude", "longitude"),
        name="t2m",
        attrs={"units": "K", "long_name": "SRDRN MC-Dropout ensemble mean t2m",
               "description": (f"Milan-trained SRDRNN applied to the Po Valley (no retraining); "
                               f"mean of T={T} MC-Dropout passes. Invalid pixels set to NaN."),
               "T_mc_passes": T, "calibration_factor": s_milan, "tau_inv_phys_K2": tau_inv_milan},
    ).sortby("valid_time").to_netcdf(MC_PRED_PATH)
    print(f"  ✓ MC mean predictions saved to {MC_PRED_PATH}")

    preds_np = preds_denorm.values if hasattr(preds_denorm, 'values') else preds_denorm
    ytest_np = ytest_denorm.values if hasattr(ytest_denorm, 'values') else ytest_denorm

    eval_mc, _, _ = evaluate_model_complete(
        model=po_model, X_test_low_t2m=X_test_low_t2m, X_test_low_aux=X_test_low_aux_list,
        y_aux_fine=y_test_aux_list, y_test_high=y_test_target, s=s_milan, scaler_high=scaler_high_t2m,
        create_baseline=False, use_mc_dropout=False,
        output_dir=os.path.join(PO_OUTPUT_DIR, "eval_mc"), verbose=True,
        y_pred_denorm=mean_test_denorm, uncertainty_denorm=None)  # accuracy only, spread not calibrated

    # Spatial bias maps (deterministic + MC mean), same convention as main.py
    bias_period = f"Po Valley transfer, {PO_PREDICT_YEARS[0]}-{PO_PREDICT_YEARS[-1]}"
    compute_spatial_bias_map(preds_np, ytest_np, lats=lats_po, lons=lons_po,
                              output_dir=PO_OUTPUT_DIR, label="PoValley_deterministic",
                              period=bias_period, vmax=None, mask=valid_mask)
    compute_spatial_bias_map(mean_test_denorm, ytest_np, lats=lats_po, lons=lons_po,
                              output_dir=PO_OUTPUT_DIR, label="PoValley_mc_mean",
                              period=bias_period, vmax=None, mask=valid_mask)

    scatter_obs_vs_pred(preds_denorm=preds_denorm, ytest_denorm=ytest_denorm,
                         mean_test_denorm=mean_test_denorm, std_test_denorm=std_test_mc,
                         valid_mask=valid_mask, PLOT_DIR=PO_PLOT_DIR)

    # ------------------------------------------------------------------
    # 9) DISTANCE-FROM-MILAN STRATIFICATION -- core domain-shift diagnostic
    #    (does skill decay smoothly with distance from the training domain?)
    # ------------------------------------------------------------------
    print("\n[9/9] RMSE / bias stratified by distance from Milan\n")
    lon_grid, lat_grid = np.meshgrid(lons_po, lats_po)
    # Flat-earth approx is fine at this scale (a few hundred km, mid-latitude)
    dist_km = np.sqrt(
        ((lat_grid - MILAN_LAT) * 111.0) ** 2 +
        ((lon_grid - MILAN_LON) * 111.0 * np.cos(np.radians(MILAN_LAT))) ** 2
    )  # (H, W)

    # Error = prediction - observation, for the deterministic run and the MC mean
    err_det = preds_np - ytest_np  # (N, H, W)
    err_mc = mean_test_denorm - ytest_np
    bins = [0, 25, 50, 100, 150, 200, np.inf]
    labels = ["0-25km", "25-50km", "50-100km", "100-150km", "150-200km", ">200km"]
    bin_idx = np.digitize(dist_km, bins) - 1  # (H, W)

    print(f"  {'':<12} {'':>12} {'--- deterministic ---':>21}  {'----- MC mean -----':>21}")
    print(f"  {'Distance band':<12} {'N valid px':>12} {'RMSE (K)':>10} {'Bias (K)':>10}  "
          f"{'RMSE (K)':>10} {'Bias (K)':>10}")
    for b, label in enumerate(labels):
        band_mask = (bin_idx == b)[None, :, :] & valid_mask
        if band_mask.sum() == 0:
            continue
        cols = []
        for err in (err_det, err_mc):
            band_err = err[band_mask]
            cols += [np.sqrt(np.nanmean(band_err ** 2)), np.nanmean(band_err)]
        print(f"  {label:<12} {band_mask.sum():>12,} {cols[0]:>10.3f} {cols[1]:>10.3f}  "
              f"{cols[2]:>10.3f} {cols[3]:>10.3f}")

    # ------------------------------------------------------------------
    # 10) CITY URBAN HEAT ISLAND -- ground truth vs MC mean (utils/city_uhi.py)
    #     urban = municipality pixels, rural = 5-15 km ring at +-50 m elevation
    # ------------------------------------------------------------------
    print("\n[10] Nocturnal UHI of the Po Valley cities: ground truth vs MC mean\n")
    try:
        # Sea pixels: the fine LST (satellite, land-only) is never valid there
        lst_fine_valid = (y_test_aux_list[0][..., 1] == 1.0)       # (N, H, W)
        sea2d = ~lst_fine_valid.any(axis=0)
        city_uhi_figure(ytest_np, mean_test_denorm, test_times, lats_po, lons_po,
                        PO_PLOT_DIR, valid3d=valid_mask, water2d=sea2d,
                        pred_label="SRDRN MC-Dropout mean", tag="mc_mean")
    except Exception as e:   # a plotting/geo problem must not lose the run's results
        print(f"  ⚠️  City UHI figure skipped (non-fatal): {e}")

    print("\n" + "=" * 80)
    print("PO VALLEY TRANSFER EVALUATION COMPLETE")
    print("=" * 80)
    print("Compare eval_det / eval_mc metrics above against Milan's own test-set")
    print("metrics (same evaluate_model_complete function, same s convention) to")
    print("quantify the transferability gap directly.")

    return {
        "eval_deterministic": eval_det,
        "eval_mc": eval_mc,
        "tau_inv_milan": tau_inv_milan,
        "s_milan": s_milan,
    }


if __name__ == "__main__":
    main()