from scipy.ndimage import zoom
import numpy as np


def compare_with_baseline(y_true, y_pred, s, y_baseline, scaler=None, method_names=['SRDRNN', 'Baseline']):
    """
    Compare SRDRNN predictions with a baseline method.

    Parameters:
    -----------
    y_true : np.ndarray
        Ground truth high-resolution data (n_samples, height, width, channels)
    y_pred : np.ndarray
        SRDRNN predictions (same shape as y_true)
    s : float
        Scaling factor for uncertainty calibration
    y_baseline : np.ndarray
        Baseline predictions (same shape as y_true, e.g., bilinear interpolation)
    scaler : sklearn scaler, optional
        Scaler for denormalization (if data is normalized)
    method_names : list of str
        Names for the methods being compared [model_name, baseline_name]
        (default: ['SRDRNN', 'Baseline'])

    Returns:
    --------
    dict
        Dictionary with comparison metrics and improvements
    """
    
    print("\n" + "="*60)
    print(f"COMPARING {method_names[0].upper()} WITH {method_names[1].upper()}")
    print("="*60)
    
    # ========================================
    # INPUT VALIDATION
    # ========================================
    # Check shapes match
    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"Shape mismatch: y_true {y_true.shape} vs y_pred {y_pred.shape}"
        )
    if y_true.shape != y_baseline.shape:
        raise ValueError(
            f"Shape mismatch: y_true {y_true.shape} vs y_baseline {y_baseline.shape}"
        )
    
    # Check for Inf values (but allow NaN and -9999 since we'll filter them)
    for name, data in [("y_pred", y_pred), ("y_baseline", y_baseline)]:
        if np.any(np.isinf(data)):
            raise ValueError(f"{name} contains Inf values")
    
    # ========================================
    # FILTER OUT SENTINEL VALUES (-9999) AND NaN
    # ========================================
    # Create mask to exclude sentinel values and NaN
    valid_mask = (~np.isnan(y_true)) & (y_true != -9999)
    
    # Apply mask to all inputs
    y_true_filtered = y_true[valid_mask]
    y_pred_filtered = y_pred[valid_mask]
    y_baseline_filtered = y_baseline[valid_mask]
    
    # Store original shapes for reporting
    n_total = y_true.size
    n_valid = np.sum(valid_mask)
    n_sentinel = np.sum(y_true == -9999)
    
    print(f"\n[FILTERING]")
    print(f"  Total samples: {n_total}")
    print(f"  Valid samples: {n_valid} ({n_valid/n_total*100:.1f}%)")
    print(f"  Filtered (sentinel -9999): {n_sentinel}")
    
    # Verify we have valid data
    if n_valid == 0:
        raise ValueError("No valid samples after filtering sentinel values")
    
    # Now check for NaN/Inf in filtered data (should be none)
    for name, data in [("y_true_filtered", y_true_filtered), ("y_pred_filtered", y_pred_filtered), ("y_baseline_filtered", y_baseline_filtered)]:
        if np.any(np.isnan(data)):
            raise ValueError(f"{name} contains NaN values after filtering")
        if np.any(np.isinf(data)):
            raise ValueError(f"{name} contains Inf values")
    
    print(f"\n[INPUT VALIDATION]")
    print(f"  Data shape: {y_true.shape}")
    print(f"  Total samples: {y_true.shape[0]}")
    print(f"  Spatial dims: {y_true.shape[1]}x{y_true.shape[2]}")
    if len(y_true.shape) > 3:
        print(f"  Channels: {y_true.shape[3]}")
    else:
        print(f"  Channels: 1 (single channel data)")
    print(f"  Scaling factor (s): {s}")
    
    # Import locally to avoid circular imports at module import time
    from utils.metrics import evaluate_srdrnn_predictions

    # ========================================
    # EVALUATE BOTH METHODS
    # ========================================
    print(f"\n[EVALUATING {method_names[0].upper()}]")
    try:
        srdrnn_results = evaluate_srdrnn_predictions(
            y_true_filtered, y_pred_filtered, s, scaler, 
            metrics=['rmse', 'mae', 'r2', 'bias', 'kge', 'var'],
            verbose=False
        )
    except Exception as e:
        raise RuntimeError(f"Failed to evaluate {method_names[0]}: {e}")
    
    print(f"\n[EVALUATING {method_names[1].upper()}]")
    try:
        baseline_results = evaluate_srdrnn_predictions(
            y_true_filtered, y_baseline_filtered, s, scaler, 
            metrics=['rmse', 'mae', 'r2', 'bias', 'kge', 'var'],
            verbose=False
        )
    except Exception as e:
        raise RuntimeError(f"Failed to evaluate {method_names[1]}: {e}")

    # ========================================
    # CALCULATE IMPROVEMENTS
    # ========================================
    print(f"\n[COMPUTING IMPROVEMENTS]")
    
    # Helper function for safe percentage calculation
    def safe_percent_improvement(baseline_val, model_val, lower_is_better=True):
        """Calculate percentage improvement, handling division by zero."""
        if np.abs(baseline_val) < 1e-10:
            return 0.0  # No baseline value, can't compute improvement
        
        if lower_is_better:
            # For metrics like RMSE, MAE where lower is better
            return ((baseline_val - model_val) / baseline_val) * 100
        else:
            # For metrics like R2 where higher is better
            return ((model_val - baseline_val) / np.abs(baseline_val)) * 100
    
    # RMSE improvement (lower is better)
    rmse_improvement = safe_percent_improvement(
        baseline_results['RMSE'], srdrnn_results['RMSE'], lower_is_better=True
    )
    
    # MAE improvement (lower is better)
    mae_improvement = safe_percent_improvement(
        baseline_results['MAE'], srdrnn_results['MAE'], lower_is_better=True
    )
    
    # Variance improvement (lower is better)
    var_improvement = safe_percent_improvement(
        baseline_results['VAR'], srdrnn_results['VAR'], lower_is_better=True
    )
    
    # R² improvement (higher is better, use absolute difference)
    r2_improvement = srdrnn_results['R2'] - baseline_results['R2']
    
    # KGE improvement (higher is better, use absolute difference)
    kge_improvement = srdrnn_results['KGE'] - baseline_results['KGE']
    
    # Bias improvement (closer to 0 is better)
    # Calculate as absolute reduction in bias
    baseline_abs_bias = np.abs(baseline_results['Bias'])
    srdrnn_abs_bias = np.abs(srdrnn_results['Bias'])
    bias_improvement = baseline_abs_bias - srdrnn_abs_bias  # Positive = improvement
    
    # Alternative: percentage reduction in absolute bias
    bias_improvement_percent = safe_percent_improvement(
        baseline_abs_bias, srdrnn_abs_bias, lower_is_better=True
    )

    # ========================================
    # COMPILE RESULTS
    # ========================================
    comparison_results = {
        method_names[0]: srdrnn_results,
        method_names[1]: baseline_results,
        'Improvements': {
            'RMSE_improvement_percent': rmse_improvement,
            'MAE_improvement_percent': mae_improvement,
            'VAR_improvement_percent': var_improvement,
            'R2_improvement': r2_improvement,
            'KGE_improvement': kge_improvement,
            'Bias_improvement': bias_improvement,  # Absolute reduction
            'Bias_improvement_percent': bias_improvement_percent  # Percentage reduction
        }
    }

    # ========================================
    # PRINT RESULTS
    # ========================================
    print("\n" + "="*60)
    print("COMPARISON RESULTS")
    print("="*60)
    
    print(f"\n[ROOT MEAN SQUARE ERROR (Lower is Better)]")
    print(f"  {method_names[0]}: {srdrnn_results['RMSE']:.4f}")
    print(f"  {method_names[1]}: {baseline_results['RMSE']:.4f}")
    print(f"  → Improvement: {rmse_improvement:+.2f}%")
    if rmse_improvement > 0:
        print(f"    ✓ {method_names[0]} is better")
    elif rmse_improvement < 0:
        print(f"    ✗ {method_names[1]} is better")
    else:
        print(f"    = No difference")
    
    print(f"\n[MEAN ABSOLUTE ERROR (Lower is Better)]")
    print(f"  {method_names[0]}: {srdrnn_results['MAE']:.4f}")
    print(f"  {method_names[1]}: {baseline_results['MAE']:.4f}")
    print(f"  → Improvement: {mae_improvement:+.2f}%")
    if mae_improvement > 0:
        print(f"    ✓ {method_names[0]} is better")
    elif mae_improvement < 0:
        print(f"    ✗ {method_names[1]} is better")
    else:
        print(f"    = No difference")
    
    print(f"\n[R² SCORE (Higher is Better)]")
    print(f"  {method_names[0]}: {srdrnn_results['R2']:.4f}")
    print(f"  {method_names[1]}: {baseline_results['R2']:.4f}")
    print(f"  → Improvement: {r2_improvement:+.4f}")
    if r2_improvement > 0:
        print(f"    ✓ {method_names[0]} is better")
    elif r2_improvement < 0:
        print(f"    ✗ {method_names[1]} is better")
    else:
        print(f"    = No difference")
    
    print(f"\n[KLING-GUPTA EFFICIENCY (Higher is Better)]")
    print(f"  {method_names[0]}: {srdrnn_results['KGE']:.4f}")
    print(f"  {method_names[1]}: {baseline_results['KGE']:.4f}")
    print(f"  → Improvement: {kge_improvement:+.4f}")
    if kge_improvement > 0:
        print(f"    ✓ {method_names[0]} is better")
    elif kge_improvement < 0:
        print(f"    ✗ {method_names[1]} is better")
    else:
        print(f"    = No difference")
    
    print(f"\n[BIAS (Closer to 0 is Better)]")
    print(f"  {method_names[0]}: {srdrnn_results['Bias']:+.4f} (|{srdrnn_abs_bias:.4f}|)")
    print(f"  {method_names[1]}: {baseline_results['Bias']:+.4f} (|{baseline_abs_bias:.4f}|)")
    print(f"  → Absolute bias reduction: {bias_improvement:+.4f}")
    print(f"  → Percentage reduction: {bias_improvement_percent:+.2f}%")
    if bias_improvement > 0:
        print(f"    ✓ {method_names[0]} is better (less biased)")
    elif bias_improvement < 0:
        print(f"    ✗ {method_names[1]} is better (less biased)")
    else:
        print(f"    = No difference")
    
    print(f"\n[VARIANCE (Lower is Better)]")
    print(f"  {method_names[0]}: {srdrnn_results['VAR']:.4f}")
    print(f"  {method_names[1]}: {baseline_results['VAR']:.4f}")
    print(f"  → Improvement: {var_improvement:+.2f}%")
    if var_improvement > 0:
        print(f"    ✓ {method_names[0]} is better")
    elif var_improvement < 0:
        print(f"    ✗ {method_names[1]} is better")
    else:
        print(f"    = No difference")
    
    print("\n" + "="*60 + "\n")

    return comparison_results


def create_bilinear_baseline(X_low_res, target_shape, verbose=True):
    """
    Create bilinear interpolation baseline for comparison.

    Parameters:
    -----------
    X_low_res : np.ndarray
        Low resolution input data (n_samples, height, width, channels)
    target_shape : tuple
        Target shape for high resolution (height, width)
    verbose : bool
        If True, print progress information (default: True)

    Returns:
    --------
    np.ndarray
        Bilinearly upsampled data (n_samples, target_h, target_w, channels)
    """
    
    if verbose:
        print("\n" + "="*60)
        print("CREATING BILINEAR BASELINE")
        print("="*60)
    
    # ========================================
    # INPUT VALIDATION
    # ========================================
    if X_low_res.ndim != 4:
        raise ValueError(
            f"X_low_res must be 4D (n_samples, height, width, channels), "
            f"got shape {X_low_res.shape}"
        )
    
    if len(target_shape) != 2:
        raise ValueError(
            f"target_shape must be (height, width), got {target_shape}"
        )
    
    n_samples, low_h, low_w, channels = X_low_res.shape
    target_h, target_w = target_shape
    
    # Validate target shape is larger than input
    if target_h < low_h or target_w < low_w:
        raise ValueError(
            f"Target shape {target_shape} must be larger than input shape ({low_h}, {low_w})"
        )
    
    # Calculate zoom factors
    zoom_h = target_h / low_h
    zoom_w = target_w / low_w
    
    if verbose:
        print(f"\n[UPSAMPLING CONFIGURATION]")
        print(f"  Input shape: {X_low_res.shape}")
        print(f"  Output shape: ({n_samples}, {target_h}, {target_w}, {channels})")
        print(f"  Zoom factors: height={zoom_h:.2f}x, width={zoom_w:.2f}x")
        print(f"  Total upscale: {zoom_h:.2f}x")
        print(f"  Interpolation method: Bilinear (order=1)")
    
    # Check for NaN or Inf in input
    if np.any(np.isnan(X_low_res)):
        raise ValueError("X_low_res contains NaN values")
    if np.any(np.isinf(X_low_res)):
        raise ValueError("X_low_res contains Inf values")
    
    # ========================================
    # UPSAMPLING
    # ========================================
    # This pipeline represents each variable as a [value, mask] channel pair
    # (see data/nan_masking.py: concatenate_with_mask), with invalid/
    # out-of-domain pixels 0-filled in the value channel. Naively zooming the
    # 0-filled value channel directly would blend those fabricated zeros into
    # real neighbouring values near domain/cloud-mask boundaries — an unfair
    # comparison against SRDRNN, which sees the mask during training. When
    # the channel count is even (matching this [data, mask] pairing
    # convention), use mask-weighted interpolation for each data channel:
    # zoom(data*mask) and zoom(mask) separately, then divide, so invalid
    # pixels contribute zero weight instead of a fabricated zero value.
    has_paired_masks = (channels % 2 == 0)
    if verbose:
        if has_paired_masks:
            print(f"  Validity masking: even channel count ({channels}) — treating channels as "
                  f"[data, mask] pairs and using mask-weighted interpolation.")
        else:
            print(f"  WARNING: odd channel count ({channels}) — cannot infer [data, mask] pairs, "
                  f"falling back to unmasked interpolation for all channels.")

    # Pre-allocate output array
    X_upsampled = np.zeros((n_samples, target_h, target_w, channels), dtype=X_low_res.dtype)

    if verbose:
        print(f"\n[PROCESSING]")

    try:
        # Process each sample and channel
        for i in range(n_samples):
            if verbose and (i % max(1, n_samples // 10) == 0 or i == n_samples - 1):
                progress = (i + 1) / n_samples * 100
                print(f"  Progress: {i+1}/{n_samples} samples ({progress:.1f}%)")

            c = 0
            while c < channels:
                if has_paired_masks and c % 2 == 0:
                    # Data channel with a paired mask channel at c+1.
                    data_c = X_low_res[i, :, :, c]
                    mask_c = X_low_res[i, :, :, c + 1]
                    zoomed_weighted = zoom(
                        data_c * mask_c, (zoom_h, zoom_w),
                        order=1, mode='nearest', prefilter=True
                    )
                    zoomed_mask = zoom(
                        mask_c, (zoom_h, zoom_w),
                        order=1, mode='nearest', prefilter=True
                    )
                    with np.errstate(divide='ignore', invalid='ignore'):
                        interp_data = np.where(zoomed_mask > 1e-6, zoomed_weighted / zoomed_mask, 0.0)
                    X_upsampled[i, :, :, c] = interp_data
                    X_upsampled[i, :, :, c + 1] = zoomed_mask
                    c += 2
                else:
                    # Bilinear interpolation (order=1)
                    X_upsampled[i, :, :, c] = zoom(
                        X_low_res[i, :, :, c],
                        (zoom_h, zoom_w),
                        order=1,  # Bilinear interpolation
                        mode='nearest',  # Handle edges
                        prefilter=True  # Apply pre-filtering for better quality
                    )
                    c += 1
    except Exception as e:
        raise RuntimeError(f"Failed during upsampling at sample {i}, channel {c}: {e}")
    
    # ========================================
    # VALIDATE OUTPUT
    # ========================================
    # Check output shape
    expected_shape = (n_samples, target_h, target_w, channels)
    if X_upsampled.shape != expected_shape:
        raise RuntimeError(
            f"Output shape mismatch: expected {expected_shape}, got {X_upsampled.shape}"
        )
    
    # Check for NaN or Inf in output
    if np.any(np.isnan(X_upsampled)):
        raise RuntimeError("Upsampled data contains NaN values")
    if np.any(np.isinf(X_upsampled)):
        raise RuntimeError("Upsampled data contains Inf values")
    
    if verbose:
        print(f"\n[OUTPUT STATISTICS]")
        print(f"  Shape: {X_upsampled.shape}")
        print(f"  Range: [{X_upsampled.min():.4f}, {X_upsampled.max():.4f}]")
        print(f"  Mean: {X_upsampled.mean():.4f}")
        print(f"  Std: {X_upsampled.std():.4f}")
        
        # Compare statistics with input
        print(f"\n[INPUT vs OUTPUT COMPARISON]")
        print(f"  Input range: [{X_low_res.min():.4f}, {X_low_res.max():.4f}]")
        print(f"  Output range: [{X_upsampled.min():.4f}, {X_upsampled.max():.4f}]")
        print(f"  Input mean: {X_low_res.mean():.4f}")
        print(f"  Output mean: {X_upsampled.mean():.4f}")
        
        print("\n" + "="*60)
        print("✓ BASELINE CREATED SUCCESSFULLY")
        print("="*60 + "\n")

    return X_upsampled


def create_bicubic_baseline(X_low_res, target_shape, verbose=True):
    """
    Create bicubic interpolation baseline for comparison (higher quality than bilinear).

    Parameters:
    -----------
    X_low_res : np.ndarray
        Low resolution input data (n_samples, height, width, channels)
    target_shape : tuple
        Target shape for high resolution (height, width)
    verbose : bool
        If True, print progress information (default: True)

    Returns:
    --------
    np.ndarray
        Bicubically upsampled data (n_samples, target_h, target_w, channels)
    """
    
    if verbose:
        print("\n[INFO] Creating bicubic baseline (order=3)...")
    
    # Validate inputs (reuse validation from bilinear)
    if X_low_res.ndim != 4:
        raise ValueError(
            f"X_low_res must be 4D (n_samples, height, width, channels), "
            f"got shape {X_low_res.shape}"
        )
    
    n_samples, low_h, low_w, channels = X_low_res.shape
    target_h, target_w = target_shape
    
    zoom_h = target_h / low_h
    zoom_w = target_w / low_w

    # See create_bilinear_baseline for why: this pipeline pairs each
    # variable as [data, mask] channels with invalid pixels 0-filled, so a
    # naive zoom would blend fabricated zeros into real values near
    # domain/cloud-mask boundaries. Use mask-weighted interpolation when the
    # channel count matches that [data, mask] pairing convention.
    has_paired_masks = (channels % 2 == 0)
    if verbose:
        if has_paired_masks:
            print(f"  Validity masking: even channel count ({channels}) — using mask-weighted "
                  f"interpolation for [data, mask] channel pairs.")
        else:
            print(f"  WARNING: odd channel count ({channels}) — cannot infer [data, mask] pairs, "
                  f"falling back to unmasked interpolation for all channels.")

    X_upsampled = np.zeros((n_samples, target_h, target_w, channels), dtype=X_low_res.dtype)

    try:
        for i in range(n_samples):
            if verbose and (i % max(1, n_samples // 10) == 0 or i == n_samples - 1):
                progress = (i + 1) / n_samples * 100
                print(f"  Progress: {i+1}/{n_samples} samples ({progress:.1f}%)")

            c = 0
            while c < channels:
                if has_paired_masks and c % 2 == 0:
                    data_c = X_low_res[i, :, :, c]
                    mask_c = X_low_res[i, :, :, c + 1]
                    zoomed_weighted = zoom(
                        data_c * mask_c, (zoom_h, zoom_w),
                        order=3, mode='nearest', prefilter=True
                    )
                    zoomed_mask = zoom(
                        mask_c, (zoom_h, zoom_w),
                        order=3, mode='nearest', prefilter=True
                    )
                    with np.errstate(divide='ignore', invalid='ignore'):
                        interp_data = np.where(zoomed_mask > 1e-6, zoomed_weighted / zoomed_mask, 0.0)
                    X_upsampled[i, :, :, c] = interp_data
                    X_upsampled[i, :, :, c + 1] = zoomed_mask
                    c += 2
                else:
                    # Bicubic interpolation (order=3)
                    X_upsampled[i, :, :, c] = zoom(
                        X_low_res[i, :, :, c],
                        (zoom_h, zoom_w),
                        order=3,  # Bicubic interpolation
                        mode='nearest',
                        prefilter=True
                    )
                    c += 1
    except Exception as e:
        raise RuntimeError(f"Failed during bicubic upsampling: {e}")
    
    if verbose:
        print(f"  ✓ Bicubic baseline created: {X_upsampled.shape}")
    
    return X_upsampled