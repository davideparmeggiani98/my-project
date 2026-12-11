import numpy as np
import os 
from utils.denormalization import denormalize_predictions, denormalize_uncertainty
import xarray as xr

def test_predictions(OUTPUT_DIR, X_test_low_t2m, X_test_low_aux_list, X_test_high_aux_list, model, scaler_high_t2m, X_test_high_target,
 PRED_PATH, test_times, lats, lons, YTEST_PATH):
           
    test_inputs = [X_test_low_t2m] + X_test_low_aux_list + X_test_high_aux_list

    # preds_denorm is returned in index order while preds_da_sorted is .sortby'd;
    # they only stay aligned for downstream consumers if test_times is sorted.
    assert (np.diff(np.asarray(test_times)) >= np.timedelta64(0)).all(), (
        "test_times is not sorted ascending — preds_denorm (index order) and "
        "preds_da_sorted (.sortby) would be misaligned downstream."
    )

    print("Generating deterministic predictions...")
    preds = model.predict(test_inputs, verbose=1)
    assert preds.shape[-1] == 1, (
        f"Expected single-channel model output, got shape {preds.shape}. "
        "The unconditional .squeeze(-1) below hard-assumes exactly one output "
        "channel; a future multi-channel model would need explicit per-channel "
        "handling here instead of squeezing blindly."
    )
    preds_denorm = denormalize_predictions(
        preds, scaler_high_t2m, verbose=True
    ).squeeze(-1).astype(np.float32)

    # Save raw predictions for debugging
    np.save(os.path.join(OUTPUT_DIR, "predictions_raw_unmasked.npy"), preds_denorm)

    
    ytest_denorm = denormalize_predictions(
        X_test_high_target[..., 0:1],  # Extract data channel only
        scaler_high_t2m, 
        verbose=True).squeeze(-1).astype(np.float32)

    # ========================================
    # CREATE SPATIAL MASK AND APPLY TO XARRAY
    # ========================================
    print(f"\n[APPLYING SPATIAL MASK]")

    # Extract the mask channel (valid_mask from your code)
    valid_mask = (X_test_high_target[..., 1] == 1.0)  # Shape: (time, lat, lon)

    print(f"  Total pixels: {valid_mask.size:,}")
    print(f"  Valid pixels: {np.sum(valid_mask):,}")
    print(f"  Invalid pixels: {np.sum(~valid_mask):,}")

    # Explicit shape check — otherwise the np.where below fails with a cryptic
    # broadcast error when model output (coarse dims x upscale_factor) doesn't
    # match the high-res (lat, lon) target grid.
    assert preds_denorm.shape == valid_mask.shape, (
        f"Model output {preds_denorm.shape} != target grid {valid_mask.shape}."
    )
    assert ytest_denorm.shape == valid_mask.shape, (
        f"Ground-truth {ytest_denorm.shape} != target grid {valid_mask.shape}."
    )

    # Apply mask by setting invalid pixels to NaN
    # This preserves the shape (time, lat, lon) which is needed for the boxplot
    preds_denorm_masked = np.where(valid_mask, preds_denorm, np.nan)
    ytest_denorm_masked = np.where(valid_mask, ytest_denorm, np.nan)

    # Verify
    n_nan_pred = np.sum(np.isnan(preds_denorm_masked))
    n_nan_true = np.sum(np.isnan(ytest_denorm_masked))
    print(f"  Predictions NaN count: {n_nan_pred:,}")
    print(f"  Ground truth NaN count: {n_nan_true:,}")
    
    print("\nSaving predictions to NetCDF...")
    preds_da = xr.DataArray(
        preds_denorm_masked,
        coords={"valid_time": test_times, "latitude": lats, "longitude": lons},
        dims=("valid_time", "latitude", "longitude"),
        name="t2m",
        attrs={
            'units': 'K',
            'long_name': 'SRDRNN downscaled 2m temperature',
            'description': 'Statistical downscaling using SRDRNN model'
        }
    )
    preds_da_sorted = preds_da.sortby('valid_time')
    preds_da_sorted.to_netcdf(PRED_PATH)
    print(f"✓ Predictions saved to {PRED_PATH}")

    ytest_da = xr.DataArray(
        ytest_denorm_masked,
        coords={"valid_time": test_times, "latitude": lats, "longitude": lons},
        dims=("valid_time", "latitude", "longitude"),
        name="t2m",
        attrs={
            'units': 'K',
            'long_name': 'High-resolution 2m temperature',
            'description': 'Ground truth high-resolution temperature data'
        }
    )
    ytest_da_sorted = ytest_da.sortby('valid_time')
    ytest_da_sorted.to_netcdf(YTEST_PATH)
    print(f"✓ Ground truth saved to {YTEST_PATH}")

    return test_inputs, preds_denorm, ytest_denorm, preds_da_sorted, ytest_da_sorted