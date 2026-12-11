import os
import matplotlib
matplotlib.use('Agg')  # Set backend BEFORE any other matplotlib imports
from matplotlib import font_manager
import matplotlib.pyplot as plt
import tensorflow as tf

# Explicitly register the system DejaVu Sans font used by the cluster nodes.
# This avoids the "Failed to find font DejaVu Sans" error in headless GPU conda envs.
deja_vu_path = '/usr/share/fonts/dejavu/DejaVuSans.ttf'
if os.path.exists(deja_vu_path):
    font_manager.fontManager.addfont(deja_vu_path)

plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Helvetica', 'Arial', 'Liberation Sans']
plt.rcParams['font.size'] = 10
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42

import numpy as np
import pandas as pd
import xarray as xr
from data.loading_dataset import loading_dataset
from data.preprocess_debug import preprocess_debug
from data.temp_ev_aux import temp_ev_aux
from data.data_quality import data_quality_check 
from data.nan_masking import nan_masking
from data.preparation import fin_input_preparation
from data.normalization import data_normalization
from data.preprocess_keep_all import prepare_paired_dataarrays_keep_all
from data.config_reproducibility import configuration, reproducibility, script_configuration
from data.temporal_split import temporal_split_by_year, print_split_info, validate_data_shapes
from model.train_load_model import train_load_model
from utils.test_predictions import test_predictions
from utils.MC_unc_est import MC_uncertainty_estimation_cached
from utils.mc_variance_decomposition import decompose_mc_variance
from utils.metrics import evaluate_model_complete # Check this
from utils.creating_visualization import creating_visualization
from utils.feature_importance import feature_importance
from utils.spatial_bias import compute_spatial_bias_map
from utils.academic_visualizations import plot_academic_figures
from utils.comparable_metric_maps import plot_comparable_metric_maps, find_predictions, LABELS as MAP_LABELS
from utils.bilinear_benchmark import build_bilinear_benchmark, plot_bilinear_benchmark_figures
from utils.quantile_mapping import save_validation_predictions, quantile_map_srdrn
from utils.station_bias_correction import run_station_bias_correction
from config import (BATCH_SIZE, EVAL_MASK_PATH, MILAN_ERA5_PATH, MILAN_MERIDA_PATH, MILAN_YTEST_PATH,
                    CROP_HW, CROP_MIN_LOSS_FRAC, TRAIN_LOSS_MASK, CROP_SEED, TRAIN_REGION)
from data.lst_climatology import fit_climatology, fill_gaps
from data.random_crops import region_slices, milan_box_origin, valid_positions, crop_window, RandomCropDataset, fixed_crops
from utils.eval_mask import load_headline, apply_headline, main_region
from utils.scatter_plot import scatter_obs_vs_pred


######### INPUT DEFINITIONS ############
scale = 35
AUX_VARS = ['LST']
all_vars = ['t2m'] + AUX_VARS
train_years = list(range(1986, 2011))
val_years = list(range(2011, 2014))
test_years = list(range(2014, 2021))
# Force retrain if FORCE_RETRAIN is set
FORCE_RETRAIN = False  # Set to True to force retraining
FORCE_RECOMPUTE_MC = False  # True: rerun the T MC passes on the test set even if mc_mean.npy / mc_std.npy match the current model, T and test set
RUN_FEATURE_IMPORTANCE = False  # True: PFI & SHAP at the end of this run (slow; resumes from checkpoints)
feature_names = ['t2m', 'LST', 'LST_fine']
T = 200
p_keep=0.85       # set to 1 - dropout_rate used in your model
weight_decay=1e-3
# No uncertainty calibration: the reported std is the epistemic MC Dropout spread (s = 1, tau_inv = 0).

configuration()

if __name__ == "__main__":

    reproducibility()

    try:

        (OUTPUT_DIR, MODEL_PATH, PRED_PATH, YTEST_PATH, PLOT_DIR, LOSS_PLOT,
         SPATIAL_TRAIN_FRACTION, SPATIAL_VAL_FRACTION, SPATIAL_TEST_FRACTION, SPATIAL_STRATEGY) = script_configuration()

        print("\nSRDRNN DOWNSCALING PIPELINE\n")
        print("\n[STEP 1/9] LOADING DATASETS\n")
        
        ERA5, MER = loading_dataset(all_vars)

        print("\n[STEP 2/9] PREPARING PAIRED DATA\n")
        
        X_low, X_high, metadata = prepare_paired_dataarrays_keep_all(
            ERA5, MER, duplicate_handling = 'average', verbose = True)
        
        times_all, lats, lons  = preprocess_debug(X_low, X_high, all_vars, ERA5, metadata, MER)

        # XVIII: keep only the training region (data, scalers, crops and validation all come from it;
        # the rest of the Po Valley stays unseen for the zero-shot transfer test)
        uf = int(metadata['upscale_factor'])
        lat_c, lon_c = ERA5['latitude'].values, ERA5['longitude'].values
        assert np.allclose(lats[::uf], lat_c + (lats[0] - lat_c[0]), atol=1e-3), "coarse/fine lat grids misaligned"
        assert np.allclose(lons[::uf], lon_c + (lons[0] - lon_c[0]), atol=1e-3), "coarse/fine lon grids misaligned"
        rs, cs = region_slices(lat_c, lon_c, TRAIN_REGION['lat'], TRAIN_REGION['lon'])
        rs_f, cs_f = slice(uf * rs.start, uf * rs.stop), slice(uf * cs.start, uf * cs.stop)
        headline_full = load_headline(EVAL_MASK_PATH, lats, lons)
        X_low, X_high = X_low[:, rs, cs], X_high[:, rs_f, cs_f]
        lat_c, lon_c, lats, lons = lat_c[rs], lon_c[cs], lats[rs_f], lons[cs_f]
        headline = headline_full[rs_f, cs_f]
        print(f"\n[TRAINING REGION] coarse rows {rs.start}-{rs.stop - 1}, cols {cs.start}-{cs.stop - 1} of the Po Valley grid "
              f"-> {len(lat_c)}x{len(lon_c)} coarse, {len(lats)}x{len(lons)} fine; "
              f"lat {lats.min():.3f}-{lats.max():.3f}, lon {lons.min():.3f}-{lons.max():.3f} (fine centres)")
        print(f"  X_low {X_low.shape}, X_high {X_high.shape}")

        temp_ev_aux(times_all, AUX_VARS, X_high, OUTPUT_DIR)

        # ── STEP 3: TEMPORAL SPLIT ONLY (no spatial mask here) 
        print("\n[STEP 3/9] TEMPORAL DATA SPLIT\n")

        # temporal_split_by_year returns only indices, so we index manually
        train_idx, val_idx, test_idx = temporal_split_by_year(
            valid_time_values = times_all,
            train_years       = train_years,
            val_years         = val_years,
            test_years        = test_years,
        )

        X_low_train_raw = X_low[train_idx]   # full spatial domain, no mask
        X_low_val_raw   = X_low[val_idx]
        X_low_test_raw  = X_low[test_idx]
        y_train_raw     = X_high[train_idx]
        y_val_raw       = X_high[val_idx]
        y_test_raw      = X_high[test_idx]
        train_times     = times_all[train_idx]
        val_times       = times_all[val_idx]
        test_times      = times_all[test_idx]

        # Full paired arrays are not referenced past this point; drop them before
        # the six split copies double peak memory.
        del X_low, X_high

        # Fail loudly here on an empty/degenerate split instead of deep inside
        # Keras later (Step 2's filtering can wipe out the pre-satellite train years).
        validate_data_shapes(
            X_low_train_raw, X_low_val_raw, X_low_test_raw,
            y_train_raw, y_val_raw, y_test_raw, name="temporal split (raw)"
        )
        print_split_info(train_idx, val_idx, test_idx, times_all)

        print(f"  X_low_train : {X_low_train_raw.shape}")
        print(f"  X_low_val   : {X_low_val_raw.shape}")
        print(f"  X_low_test  : {X_low_test_raw.shape}")
        print(f"  y_train     : {y_train_raw.shape}")
        print(f"  y_val       : {y_val_raw.shape}")
        print(f"  y_test      : {y_test_raw.shape}")

        #Checking issues with heatwaves chart

        # Must be the exact timestep shown in fig_heatwave_snapshot (12 steps per
        # day): matching on the date alone picked 00:00, not the plotted 19:00.
        heatwave_time = pd.Timestamp("2019-06-27 19:00")
        heatwave_date = f"{heatwave_time:%Y-%m-%d %H:%M} UTC"
        test_times_pd = pd.DatetimeIndex(test_times)
        hw_idx = np.where(test_times_pd == heatwave_time)[0]

        def _nan_range(a):
            # LST is cloud-gapped (~60% NaN at high res): plain .min()/.max() give nan
            if not np.isfinite(a).any():
                return "min=n/a  max=n/a"
            return f"min={np.nanmin(a):.2f}  max={np.nanmax(a):.2f}"

        if len(hw_idx) > 0:
            i = hw_idx[0]
            lst_channel = X_low_test_raw[i, :, :, 1]  # adjust channel index for LST
            t2m_channel = X_low_test_raw[i, :, :, 0]

            print(f"\n--- DIAGNOSTIC: {heatwave_date} ---")
            print(f"  t2m_low  | {_nan_range(t2m_channel)}  "
                f"NaN%={np.isnan(t2m_channel).mean()*100:.1f}%")
            print(f"  LST_low  | {_nan_range(lst_channel)}  "
                f"NaN%={np.isnan(lst_channel).mean()*100:.1f}%")

            # Also check HIGH-res LST (fine auxiliary)
            lst_fine = y_test_raw[i, :, :, 1]  # adjust if needed
            print(f"  LST_fine | {_nan_range(lst_fine)}  "
                f"NaN%={np.isnan(lst_fine).mean()*100:.1f}%")
        else:
            print(f"\n--- DIAGNOSTIC: {heatwave_date} not present in the test set "
                  f"(filtered out or outside test years) — skipping heatwave checks ---")

        print("\n[STEP 4/9] DATA NORMALIZATION\n")

        print("\n--- DIAGNOSTIC 4: raw training target statistics ---")
        # y_train_raw shape: (N_train, H, W, C)
        # channel 0 = t2m
        t2m_raw = y_train_raw[..., 0]
        print(f"  y_train t2m | mean={np.nanmean(t2m_raw):.2f} K  "
            f"std={np.nanstd(t2m_raw):.2f} K  "
            f"min={np.nanmin(t2m_raw):.2f} K  "
            f"max={np.nanmax(t2m_raw):.2f} K")

        # Also check month distribution to detect if only part of the year is loaded
        train_times_pd = pd.DatetimeIndex(train_times)
        print(f"\n  Month distribution in training set:")
        print(train_times_pd.month.value_counts().sort_index().to_string())
        print(f"  Total training timesteps: {len(train_times_pd)}")

        X_low_train, X_low_val, X_low_test, scaler_low, y_train, y_val, y_test, scaler_high = data_normalization(
            X_low_train_raw, X_low_val_raw, y_train_raw, y_val_raw, X_low_test_raw, y_test_raw,
            normalize=True, scaler_type='standard', verbose=True
        )

        assert not np.allclose(np.nanmean(y_train_raw[..., 0]), 0.0, atol=0.1), \
        "y_train_raw was mutated in place by data_normalization — .copy() missing"
        print(f"  ✓ y_train_raw intact: mean={np.nanmean(y_train_raw[..., 0]):.2f} K")

        # Raw splits are not referenced past this point.
        del X_low_train_raw, X_low_val_raw, X_low_test_raw, y_train_raw, y_val_raw, y_test_raw

        # (data_normalization already returns every split as float32)

        print("\n[DATA QUALITY CHECK]\n")
        num_low_vars, num_high_vars, scaler_low_t2m, scaler_low_aux_list, scaler_high_t2m, scaler_high_aux_list = data_quality_check(X_low_train, X_low_val, X_low_test, y_train, y_val, y_test,
                                                                                                                                     scaler_low, scaler_high, OUTPUT_DIR)
        
        # Verify the scaler is physically sane for t2m over northern Italy
        print(f"\n  scaler_high_t2m.mean_ = {scaler_high_t2m.mean_}   "
            f"(expected ~285–295 K for annual mean)")
        print(f"  scaler_high_t2m.scale_ = {scaler_high_t2m.scale_}  "
            f"(expected ~8–15 K for annual std)")
        
        print(f"\n[STEP 4.5/9] CREATING MASK CHANNELS\n")
        X_train_with_masks, X_val_with_masks, X_test_low_with_masks, y_train_with_masks, y_val_with_masks, y_test_with_masks= nan_masking(y_train, num_low_vars, num_high_vars, X_low_train, X_low_val, X_low_test, y_val, y_test)

        input_shape_t2m, input_shape_aux_list, input_shape_aux_fine_list, X_train_t2m, X_train_aux_list, X_val_t2m, X_val_aux_list, X_test_low_t2m, X_test_low_aux_list, y_train_aux_list, y_val_aux_list, y_test_aux_list, y_train_target, y_val_target, y_test_target = fin_input_preparation(X_train_with_masks, 
                                                                                                                                                                                                                                                                                                          X_val_with_masks, 
                                                                                                                                                                                                                                                                                                          X_test_low_with_masks, 
                                                                                                                                                                                                                                                                                                          y_train_with_masks, 
                                                                                                                                                                                                                                                                                                          y_val_with_masks, 
                                                                                                                                                                                                                                                                                                          y_test_with_masks)

        print("\n[STEP 4.55/9] FILLING THE FINE-LST GAPS WITH ITS CLIMATOLOGY\n")
        # XIX: the fine LST is cloud-gapped and nan_masking put 0 (= an average LST) in the gaps.
        # Each gap gets the mean valid LST of the TRAINING years at the same pixel, calendar month
        # and UTC hour (data/lst_climatology.py); the mask channel still marks the gaps.
        lst_clim, lst_clim_n = fit_climatology(y_train_aux_list[0], train_times)
        _tt = pd.DatetimeIndex(train_times)                                        # only the months/hours in the data
        used = lst_clim_n[np.unique(_tt.month - 1)][:, np.unique(_tt.hour)]
        print(f"  climatology from {len(train_times)} training steps: valid values per pixel/month/hour "
              f"median {int(np.median(used))}, min {int(used.min())}; cells without data (fall-back) {int((used == 0).sum())}")
        np.savez(os.path.join(OUTPUT_DIR, "lst_climatology.npz"), clim=lst_clim, count=lst_clim_n,
                 lats=np.asarray(lats), lons=np.asarray(lons),
                 scaler_mean=np.asarray(scaler_high_aux_list[0].mean_), scaler_scale=np.asarray(scaler_high_aux_list[0].scale_))
        for _arr, _t, _lab in ((y_train_aux_list[0], train_times, "train"), (y_val_aux_list[0], val_times, "val"),
                               (y_test_aux_list[0], test_times, "test")):
            fill_gaps(_arr, _t, lst_clim, _lab)

        print("\n[STEP 4.6/9] RANDOM CROPS IN THE TRAINING REGION + MILAN BOX FOR EVALUATION\n")
        # Training: one 7x13 coarse window per time step at a random position, redrawn every
        # epoch (data/random_crops.py), so Milan is no longer at a fixed window pixel.
        # Validation for early stopping: fixed seeded random windows of the val years.
        # Test predictions and every evaluation below: the XVII Milan box,
        # on all valid MERIDA pixels as in XVII, so the scores are directly comparable.
        h, w = CROP_HW   # uf, lat_c/lon_c, lats/lons and headline: training region, set after preprocess_debug
        r0, c0 = milan_box_origin(lat_c, lon_c, lats, lons, MILAN_MERIDA_PATH, uf, h, w)
        print(f"  training region: {len(lat_c)}x{len(lon_c)} coarse, {len(lats)}x{len(lons)} fine; "
              f"Milan box coarse origin in it ({r0}, {c0})")

        if TRAIN_LOSS_MASK == 'headline':
            loss_px = headline
        elif TRAIN_LOSS_MASK == 'all':
            loss_px = (y_train_target[..., 1] == 1.0).mean(axis=0) >= 0.5
        else:
            raise ValueError(f"TRAIN_LOSS_MASK must be 'headline' or 'all', got {TRAIN_LOSS_MASK!r}")
        positions = valid_positions(loss_px, h, w, uf, CROP_MIN_LOSS_FRAC)
        n_all = (len(lat_c) - h + 1) * (len(lon_c) - w + 1)
        print(f"  loss pixels ({TRAIN_LOSS_MASK}): {int(loss_px.sum())} of {loss_px.size}; windows with >= "
              f"{CROP_MIN_LOSS_FRAC:.0%} loss pixels: {len(positions)} of {n_all}")
        if not (positions == [r0, c0]).all(axis=1).any():
            print("  ⚠️  the Milan box itself is not among the training windows")

        # Milan box val/test, cut BEFORE the loss mask is applied to the val target (copies: no views)
        flags = [False] * (1 + len(X_val_aux_list)) + [True] * (len(y_val_aux_list) + 1)
        n_aux_c, n_aux_f = len(X_val_aux_list), len(y_val_aux_list)

        def _milan(arrays):
            out = [a.copy() for a in crop_window(arrays, r0, c0, h, w, uf, flags)]
            return out[0], out[1:1 + n_aux_c], out[1 + n_aux_c:1 + n_aux_c + n_aux_f], out[-1]

        X_val_t2m_m, X_val_aux_m, y_val_aux_m, y_val_target_m = _milan(
            [X_val_t2m] + X_val_aux_list + y_val_aux_list + [y_val_target])
        X_test_t2m_m, X_test_aux_m, y_test_aux_m, y_test_target_m = _milan(
            [X_test_low_t2m] + X_test_low_aux_list + y_test_aux_list + [y_test_target])

        if TRAIN_LOSS_MASK == 'headline':
            apply_headline(y_train_target, loss_px, label="train target (loss)")
            apply_headline(y_val_target, loss_px, label="val target (early stopping)")

        train_ds = RandomCropDataset([X_train_t2m] + X_train_aux_list, y_train_aux_list, y_train_target,
                                     positions, h, w, uf, BATCH_SIZE, seed=CROP_SEED)
        val_fit = fixed_crops([X_val_t2m] + X_val_aux_list, y_val_aux_list, y_val_target,
                              positions, h, w, uf, seed=CROP_SEED + 1)
        print(f"  training: {train_ds.n} random windows per epoch ({len(train_ds)} batches of {BATCH_SIZE}); "
              f"early-stopping validation: {val_fit[1].shape[0]} fixed random windows")

        # From here on validation and test are the Milan box
        X_val_t2m, X_val_aux_list, y_val_aux_list, y_val_target = X_val_t2m_m, X_val_aux_m, y_val_aux_m, y_val_target_m
        X_test_low_t2m, X_test_low_aux_list, y_test_aux_list, y_test_target = X_test_t2m_m, X_test_aux_m, y_test_aux_m, y_test_target_m
        del X_val_t2m_m, X_val_aux_m, y_val_aux_m, y_val_target_m, X_test_t2m_m, X_test_aux_m, y_test_aux_m, y_test_target_m
        lats, lons = lats[uf * r0:uf * (r0 + h)], lons[uf * c0:uf * (c0 + w)]
        # Test scored on the headline pixels only, with the Po Valley project's mask (main body of the headline
        # mask of the whole valley, cut to the Milan box): drops the 19 pre-Alpine cells above 300 m in the
        # box's top rows. Training already used the headline mask; the QM fit is unchanged.
        eval_headline = main_region(headline_full)[rs_f, cs_f][uf * r0:uf * (r0 + h), uf * c0:uf * (c0 + w)]
        apply_headline(y_test_target, eval_headline, label="test target (Milan box, Po Valley mask)")
        input_shape_t2m = X_val_t2m.shape[1:]
        input_shape_aux_list = [a.shape[1:] for a in X_val_aux_list]
        input_shape_aux_fine_list = [a.shape[1:] for a in y_val_aux_list]
        print(f"  model input shapes: {input_shape_t2m}, {input_shape_aux_list}, {input_shape_aux_fine_list}")

        # Sanity: the Milan box test target must be the XVII test target (non-fatal check)
        try:
            ref = xr.open_dataset(MILAN_YTEST_PATH)["t2m"]
            common, ia, ib = np.intersect1d(np.asarray(test_times).astype("datetime64[ns]"),
                                            ref["valid_time"].values.astype("datetime64[ns]"), return_indices=True)
            y_k = (y_test_target[ia, :, :, 0] * scaler_high_t2m.scale_[0] + scaler_high_t2m.mean_[0])
            y_k = np.where(y_test_target[ia, :, :, 1] == 1.0, y_k, np.nan)
            d = y_k - ref.values[ib]
            print(f"  [sanity] Milan box test target vs XVII ({len(common)} common steps): "
                  f"RMS diff {np.sqrt(np.nanmean(d ** 2)):.4f} K, valid px here {int(np.isfinite(y_k).sum())} "
                  f"vs XVII {int(np.isfinite(ref.values[ib]).sum())}")
        except Exception as _e:
            print(f"  ⚠️  sanity check vs {MILAN_YTEST_PATH} skipped: {_e}")

        if os.environ.get("XVIII_DRY_RUN"):
            # sbatch --export=ALL,XVIII_DRY_RUN=1 Downscaling.slurm : check data + crops, no training
            x_b, y_b = train_ds[0]
            print(f"  [dry run] first batch: {[a.shape for a in x_b]} -> {y_b.shape}; stopping before training")
            raise SystemExit(0)

        print("\n[STEP 5/9] MODEL TRAINING/LOADING\n")

        model, val_inputs, history = train_load_model(MODEL_PATH, FORCE_RETRAIN, input_shape_t2m, input_shape_aux_list, input_shape_aux_fine_list, metadata,
                                                      X_train_t2m, X_train_aux_list, y_train_aux_list, X_val_t2m, X_val_aux_list, y_val_aux_list,
                                                      y_train_target, y_val_target, LOSS_PLOT,
                                                      train_data=train_ds, val_data=val_fit)

        # ── BN MODE CHECK ────────────────────────────────────────────────
        # mc_dropout_passes calls model(X, training=True), which puts BN into
        # batch-statistics mode as well as enabling dropout. If BN layers
        # exist, MC and deterministic predictions use different normalization
        # statistics, and MC would be using test-batch stats (leakage).
        bn_layers = [l.name for l in model.layers
                     if isinstance(l, tf.keras.layers.BatchNormalization)]
        print(f"\n[BN CHECK] BatchNormalization layers found: {len(bn_layers)}")
        if bn_layers:
            print(f"  {bn_layers[:8]}{' ...' if len(bn_layers) > 8 else ''}")
            print("  ⚠️  MC passes use training=True → BN batch stats, NOT running "
                  "averages. Deterministic and MC paths are not comparable, and MC "
                  "uncertainty is contaminated by batch composition. See MCDropout fix.")
        else:
            print("  ✓ No BN — training=True affects Dropout only; MC and "
                  "deterministic paths share normalization.")
            
        # No uncertainty calibration: only the epistemic MC Dropout spread is used.
        # s = 1 (no scaling) and tau_inv = 0 (no observation-noise term), so every
        # uncertainty below is the standard deviation of the T passes, sqrt(var_mc).
        s, tau_inv = 1.0, 0.0

        print("\n[STEP 6/9] GENERATING TEST PREDICTIONS")

        test_inputs, preds_denorm, ytest_denorm, preds_da_sorted, ytest_da_sorted = test_predictions(OUTPUT_DIR, X_test_low_t2m, X_test_low_aux_list, y_test_aux_list, model, scaler_high_t2m, y_test_target,
                                                                                                     PRED_PATH, test_times, lats, lons, YTEST_PATH)
 
        if len(hw_idx) > 0:
            i = hw_idx[0]

            # Build a single-sample batch for each model input branch
            # X_test_low_t2m shape:    (N, H_low, W_low, C_t2m)
            # X_test_low_aux_list:     list of (N, H_low, W_low, C_aux)  or similar
            # y_test_aux_list:         list of (N, H_high, W_high, C_aux_fine)
            single_t2m  = X_test_low_t2m[i:i+1]                          # (1, ...)
            single_aux  = [a[i:i+1] for a in X_test_low_aux_list]        # list of (1, ...)
            single_fine = [a[i:i+1] for a in y_test_aux_list]            # list of (1, ...)

            # training=False → dropout disabled → deterministic forward pass
            # Adapt the input list order to match exactly what train_load_model expects
            raw_pred = model(
                [single_t2m] + single_aux + single_fine,
                training=False
            ).numpy()[0, :, :, 0]   # (H_high, W_high)

            # Stats on valid pixels only — the model's near-constant output over
            # invalid/out-of-domain pixels otherwise deflates the std and can
            # falsely trip the "collapsed to mean" reading below.
            hw_valid = (y_test_target[i, :, :, 1] == 1.0)
            raw_pred_valid = raw_pred[hw_valid]

            print(f"\n--- DIAGNOSTIC 2: model output (normalised) on {heatwave_date} ---")
            if raw_pred_valid.size == 0:
                print("  (no valid pixels this timestep — skipping)")
            else:
                print(f"  raw pred (valid px) | mean={raw_pred_valid.mean():.6f}  std={raw_pred_valid.std():.6f}  "
                    f"min={raw_pred_valid.min():.4f}  max={raw_pred_valid.max():.4f}")
                print(f"  t2m input (norm) | mean={X_test_low_t2m[i,:,:,0].mean():.4f}  "
                    f"std={X_test_low_t2m[i,:,:,0].std():.4f}")
                print()
                print("  Interpretation:")
                print(f"    raw_pred std ≈ 0  → model has COLLAPSED to mean (training failure / weight_decay too high)")
                print(f"    raw_pred std > 0  but LST std ≈ 0 from Diag 1 → LST cloud-masking is the culprit")
                print(f"    raw_pred std > 0  and inputs look healthy → check scaler (run Diag 3)")
        # If std ≈ 0.0, the model is collapsed regardless of input

        print("\n[STEP 7/9] MC DROPOUT UNCERTAINTY ESTIMATION ")
        
        # Reuses mc_mean.npy / mc_std.npy when they match this model (sha256),
        # s, tau_inv, T and test set; otherwise runs the T passes and saves
        # mc_mean.npy, mc_std.npy and mc_test_cache.json.
        mean_test_denorm, std_test_denorm = MC_uncertainty_estimation_cached(
            model, test_inputs, scaler_high_t2m, test_times, lats, lons, OUTPUT_DIR, s,
            tau_inv=tau_inv,     # empirical noise variance (K²) fit on validation — not refit here
            MODEL_PATH=MODEL_PATH,
            valid_mask=(y_test_target[..., 1] == 1.0),  # mask the saved uncertainty NetCDF
            T= T,
            p_keep=p_keep,       # provenance only — no longer enters the uncertainty computation
            N_train = X_train_t2m.shape[0],   # provenance only
            weight_decay=weight_decay, # provenance only (L2 value from train_load_model.py)
            force=FORCE_RECOMPUTE_MC,
        )

        # MC ensemble mean as a sorted, masked DataArray — mirrors preds_da_sorted
        # in test_predictions.py so it can go straight into the academic figures.
        mc_valid_mask = (y_test_target[..., 1] == 1.0)          # same convention used elsewhere
        assert mean_test_denorm.shape == mc_valid_mask.shape, (
            f"MC mean {mean_test_denorm.shape} != target grid {mc_valid_mask.shape}."
        )
        mc_mean_masked = np.where(mc_valid_mask, mean_test_denorm, np.nan)

        mc_mean_da_sorted = xr.DataArray(
            mc_mean_masked,
            coords={"valid_time": test_times, "latitude": lats, "longitude": lons},
            dims=("valid_time", "latitude", "longitude"),
            name="t2m",
            attrs={"units": "K", "long_name": "SRDRN MC-Dropout ensemble mean t2m"},
        ).sortby("valid_time")

        print("\n[STEP 8/9] COMPLETE MODEL EVALUATION (DETERMINISTIC)\n")

        evaluation_results, _, _ = evaluate_model_complete(
            model=model,
            X_test_low_t2m=X_test_low_t2m,
            X_test_low_aux=X_test_low_aux_list,
            y_aux_fine=y_test_aux_list,
            y_test_high=y_test_target,
            s=s,
            scaler_high=scaler_high_t2m,
            create_baseline=False,
            use_mc_dropout=False,
            output_dir=os.path.join(OUTPUT_DIR, "eval_deterministic"),
            verbose=True,
            y_pred_denorm=preds_denorm,  # Pre-computed predictions
            uncertainty_denorm=None
        )
        
        print("\n[STEP 8.1/9] COMPLETE MODEL EVALUATION (MC DROPOUT MEAN)\n")
        
        evaluation_results_MC, _, _ = evaluate_model_complete(
            model=model,
            X_test_low_t2m=X_test_low_t2m,
            X_test_low_aux=X_test_low_aux_list,
            y_aux_fine=y_test_aux_list,
            y_test_high=y_test_target,
            s=s,
            scaler_high=scaler_high_t2m,
            create_baseline=False,  # Skip baseline to save computation (already done above)
            use_mc_dropout=False,  # Don't re-compute MC, we're using pre-computed uncertainty
            output_dir=os.path.join(OUTPUT_DIR, "eval_mc"),
            verbose=True,
            y_pred_denorm=mean_test_denorm,  # Pre-computed MC mean
            uncertainty_denorm=None  # accuracy only: the spread is not calibrated, so no coverage/reliability
        )

        print("\n[STEP 8.2/9] SPATIAL BIAS MAP\n")

        # preds_denorm and ytest_denorm should be shape (N, H, W)
        # If they are xarray DataArrays, convert with .values first
        preds_np   = preds_denorm.values   if hasattr(preds_denorm,   'values') else preds_denorm
        ytest_np   = ytest_denorm.values   if hasattr(ytest_denorm,   'values') else ytest_denorm

        # Same valid-pixel mask convention used elsewhere (channel 1 of the
        # target = 1 where the pixel is valid), so 0-filled invalid/out-of-domain
        # pixels don't leak into the bias map.
        bias_mask   = (y_test_target[..., 1] == 1.0)
        bias_period = f"test set {test_years[0]}-{test_years[-1]}"

        # Deterministic-prediction bias
        compute_spatial_bias_map(
            preds_np, ytest_np,
            lats=lats, lons=lons, output_dir=OUTPUT_DIR,
            label="T2m+LST_deterministic", period=bias_period,
            vmax=None, mask=bias_mask,
        )
        # MC-Dropout ensemble-mean bias
        compute_spatial_bias_map(
            mean_test_denorm, ytest_np,
            lats=lats, lons=lons, output_dir=OUTPUT_DIR,
            label="T2m+LST_mc_mean", period=bias_period,
            vmax=None, mask=bias_mask,
        )
        

        print("\n[STEP 9/9] CREATING VISUALIZATIONS")

        creating_visualization(preds_da_sorted, ytest_da_sorted, PLOT_DIR, 
                               scale, mean_test_denorm, test_times, ytest_denorm, 
                               std_test_denorm, preds_denorm)

        # Same valid-pixel mask used everywhere else (channel 1 of the
        # target = 1 where the pixel is valid), so invalid/out-of-domain
        # pixels don't leak into the scatter plot stats.
        scatter_valid_mask = (y_test_target[..., 1] == 1.0)

        scatter_obs_vs_pred(
            preds_denorm=preds_denorm,
            ytest_denorm=ytest_denorm,
            mean_test_denorm=mean_test_denorm,
            std_test_denorm=std_test_denorm,
            valid_mask=scatter_valid_mask,
            PLOT_DIR=PLOT_DIR,
        )

        try:
            decompose_mc_variance(
                std_test_denorm=std_test_denorm,
                mean_test_denorm=mean_test_denorm,
                ytest_denorm=(ytest_denorm.values if hasattr(ytest_denorm, 'values')
                                else ytest_denorm),
                valid_mask=(y_test_target[..., 1] == 1.0),
                test_times=test_times,
                lats=lats, lons=lons,
                s=s, tau_inv=tau_inv,
                out_dir=os.path.join(PLOT_DIR, "mc_variance"),
            )
        except Exception as _e:
            print(f"  ⚠️  mc_variance_decomposition skipped (non-fatal): {_e}")

        if RUN_FEATURE_IMPORTANCE:
            print("\n FEATURE IMPORTANCE COMPUTATION: PFI & SHAP:\n")

            # Sanity check to ensure feature_names order matches test_inputs order
            assert len(feature_names) == len(test_inputs), \
                f"feature_names length ({len(feature_names)}) must match test_inputs length ({len(test_inputs)})"
            print("Feature importance mapping check:")
            for i, (name, arr) in enumerate(zip(feature_names, test_inputs)):
                print(f"  [{i}] {name}: input shape = {arr.shape}")

            # All real outputs (predictions, uncertainty, metrics, NetCDFs) are
            # already saved by this point; a plotting failure here should not fail
            # the whole run.
            try:
                # PFI and SHAP explain the MC-Dropout mean (settings: FI_DEFAULTS
                # in utils/feature_importance.py); the Step-7 MC mean is passed
                # in to cross-check the PFI baseline. Checkpoints go to
                # OUTPUT_DIR/feature_importance, so an interrupted run resumes.
                feature_importance(
                    y_test_target, model, test_inputs, feature_names, PLOT_DIR,
                    work_dir=os.path.join(OUTPUT_DIR, "feature_importance"),
                    test_times=test_times,
                    scaler_high=scaler_high_t2m,
                    reference_mc_mean=mean_test_denorm,
                    lats=lats, lons=lons,
                )
            except Exception as _e:
                print(f"  ⚠️  feature_importance skipped (non-fatal): {_e}")
        else:
            print("\n FEATURE IMPORTANCE COMPUTATION: skipped (RUN_FEATURE_IMPORTANCE = False)\n")

        try:
            plot_academic_figures(mc_mean_da_sorted, ytest_da_sorted, PLOT_DIR, unit="K",
                                  pred_label="SRDRN, MC-Dropout mean")
        except Exception as _e:
            print(f"  ⚠️  plot_academic_figures skipped (non-fatal): {_e}")

        mc_pred_path  = os.path.join(OUTPUT_DIR, "predictions_test_mc_mean.nc")
        bilinear_path = os.path.join(OUTPUT_DIR, "predictions_test_bilinear.nc")
        try:
            # The metric maps below need NetCDF PATHS, not arrays.
            mc_mean_da_sorted.to_netcdf(mc_pred_path)
        except Exception as _e:
            print(f"  ⚠️  saving {mc_pred_path} failed (non-fatal): {_e}")

        try:
            # Benchmark to beat: ERA5 t2m (0.1°) bilinearly interpolated onto the
            # 0.05° test grid (scatter_t2m_bilinear.png here; its maps are drawn
            # with the SRDRN ones below).
            build_bilinear_benchmark(MILAN_ERA5_PATH, YTEST_PATH, bilinear_path)  # same ERA5 file as XVII
            plot_bilinear_benchmark_figures(bilinear_path, YTEST_PATH, PLOT_DIR, metric_maps=False)
        except Exception as _e:
            print(f"  ⚠️  bilinear benchmark skipped (non-fatal): {_e}")

        try:
            # Empirical quantile mapping of both SRDRN predictions against MERIDA,
            # fit per pixel and UTC hour on the VALIDATION years and applied to the
            # test years, so the test observations it is scored on never enter the
            # fit. Writes predictions_test_qm_*.nc (picked up by the metric maps
            # below), plots/quantile_mapping/scores_*.csv and scatter_t2m_qm_*.png.
            print("\n[STEP 9.1/9] QUANTILE MAPPING (fit on validation, applied to test)\n")
            val_pred_paths = save_validation_predictions(
                model, val_inputs, scaler_high_t2m, y_val_target, val_times, lats, lons,
                OUTPUT_DIR, MODEL_PATH, T=T)
            quantile_map_srdrn(
                val_paths   = val_pred_paths,
                test_paths  = {"deterministic": PRED_PATH, "mc_mean": mc_pred_path, "obs": YTEST_PATH},
                output_dir  = OUTPUT_DIR,
                plot_dir    = PLOT_DIR,
                metric_maps = False,   # drawn with every prediction just below
            )
        except Exception as _e:
            print(f"  ⚠️  quantile mapping skipped (non-fatal): {_e}")

        try:
            # Independent check against ARPA Lombardia ground stations, and the
            # same quantile mapping fit against THEM instead of MERIDA, at the
            # cells holding a station (option A: no gridded product). Fit per
            # station and UTC hour, leave-one-year-out, so no year is corrected
            # with its own observations. Unlike MERIDA — the training target,
            # which nudges to SYNOP every 3 h — these stations are independent.
            # Needs station_data/arpa_lombardia/raw/ next to this script.
            print("\n[STEP 9.2/9] STATION BIAS CORRECTION (ARPA Lombardia)\n")
            run_station_bias_correction(data_dir=OUTPUT_DIR)
        except Exception as _e:
            print(f"  ⚠️  station bias correction skipped (non-fatal): {_e}")

        try:
            # Pixel-wise metric maps for every test prediction, on colour scales
            # SHARED by all predictions so the maps can be compared directly:
            #   metrics/<name>/                all test timesteps
            #   metrics/p98/<name>/spatial_*   per pixel, only timesteps with obs ≥
            #                                  that pixel's P98 (+ preds at them)
            #   metrics/p98/<name>/residual_exceedance_p98[_hot_p98].png
            #                                  per pixel, timesteps with |pred − obs|
            #                                  above the domain-wide P98 (at any
            #                                  temperature / only obs ≥ pixel P98)
            # Quantile-mapped predictions from an earlier utils.quantile_mapping
            # run are included when their NetCDFs exist.
            plot_comparable_metric_maps(
                preds = {
                    "deterministic": (PRED_PATH,     MAP_LABELS["deterministic"]),   # Step 6
                    "mc_mean":       (mc_pred_path,  MAP_LABELS["mc_mean"]),         # Step 7
                    "bilinear":      (bilinear_path, MAP_LABELS["bilinear"]),
                    **find_predictions(OUTPUT_DIR, names=("qm_deterministic", "qm_mc_mean")),
                },
                obs_path    = YTEST_PATH,
                metrics_dir = os.path.join(PLOT_DIR, "metrics"),
                percentile  = 98,
                unit        = "K",
            )
        except Exception as _e:
            print(f"  ⚠️  plot_comparable_metric_maps skipped (non-fatal): {_e}")

        ######################### THE END #########################
        print("\n" + "="*80)
        print(" "*25 + "PIPELINE COMPLETE!")
        print("="*80)

    except Exception as e:
        print("\n" + "="*80)
        print(" "*30 + "ERROR OCCURRED")
        print("="*80)
        print(f"\n[ERROR] {str(e)}")
        print("\nFull traceback:")
        import traceback
        traceback.print_exc()
        print("\n" + "="*80)
        print()
        import sys
        sys.exit(1)