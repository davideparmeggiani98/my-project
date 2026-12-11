import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler


def denormalize_predictions(predictions, scaler, original_shape=None, verbose=False):
    """
    Denormalize predictions back to original scale.
    Also handles sentinel value -9999 (used for masking) by converting to NaN.
    """
    
    # If no scaler, return unchanged
    if scaler is None:
        if verbose:
            print("[DENORMALIZE] No scaler provided, returning predictions unchanged")
        return predictions
    
    # ========================================
    # INPUT VALIDATION
    # ========================================
    if predictions.size == 0:
        raise ValueError("predictions array is empty")

    #Check for NaN and Inf without rejecting them
    has_nan = np.isnan(predictions).any()
    has_inf = np.isinf(predictions).any()

    if has_inf:
        raise ValueError("predictions contains Inf values")
    '''
    if np.any(np.isnan(predictions)):
        raise ValueError("predictions contains NaN values")'''
    
    # Store original shape for restoration
    input_shape = predictions.shape
    
    if verbose:
        print(f"\n[DENORMALIZE PREDICTIONS]")
        print(f"  Input shape: {input_shape}")
        print(f"  Scaler type: {type(scaler).__name__}")
        if has_nan:
            n_nan = np.isnan(predictions).sum()
            print(f"  Contains NaN: Yes ({n_nan:,} values, {100*n_nan/predictions.size:.1f}%)")
        else:
            print(f"  Contains NaN: No")
    
    # ========================================
    # DETERMINE NUMBER OF FEATURES
    # ========================================
    # For multi-dimensional data, last dimension is features
    n_features = predictions.shape[-1] if predictions.ndim > 1 else 1
    
    # Validate scaler has correct number of features
    if hasattr(scaler, 'n_features_in_'):
        if scaler.n_features_in_ != n_features:
            raise ValueError(
                f"Scaler expects {scaler.n_features_in_} features, "
                f"but predictions have {n_features} features"
            )
    
    if verbose:
        print(f"  Number of features: {n_features}")
    
    # ========================================
    # RESHAPE FOR INVERSE TRANSFORM
    # ========================================
    # Flatten all dimensions except last (features)
    # Shape: (..., n_features) -> (n_samples_flat, n_features)
    pred_flat = predictions.reshape(-1, n_features)
    
    if verbose:
        print(f"  Flattened shape: {pred_flat.shape}")
    
    # ========================================
    # DENORMALIZE (handling NaN values)
    # ========================================
    try:
        if has_nan:
            # Replace NaNs with a placeholder, run scaler.inverse_transform()
            # on the FULL array in one vectorized call, then restore NaN at
            # the exact same positions. This guarantees correctness by
            # construction for ANY scikit-learn-compatible scaler
            # (StandardScaler, MinMaxScaler, etc.), instead of hand-deriving
            # a separate formula per scaler type — which is easy to get
            # subtly wrong, since e.g. MinMaxScaler's `scale_` attribute
            # plays a different role than StandardScaler's `scale_`
            # (X_orig = (X_scaled - min_) / scale_ for MinMaxScaler vs.
            # X_orig = X_scaled * scale_ + mean_ for StandardScaler).
            nan_mask = np.isnan(pred_flat)
            pred_placeholder = np.where(nan_mask, 0.0, pred_flat)
            denorm_placeholder = scaler.inverse_transform(pred_placeholder)
            denorm_flat = np.where(nan_mask, np.nan, denorm_placeholder).astype(np.float64)

            if verbose:
                n_valid_total = np.sum(~np.isnan(denorm_flat))
                n_total = denorm_flat.size
                print(f"  Element-wise denormalization: {n_valid_total:,} / {n_total:,} values retained")
        
        else:
            # No NaN - straightforward denormalization
            denorm_flat = scaler.inverse_transform(pred_flat)

    except Exception as e:
        raise RuntimeError(f"Failed to denormalize predictions: {e}")
    
    # ========================================
    # RESHAPE TO OUTPUT SHAPE
    # ========================================
    if original_shape is not None:
        # Validate original_shape is compatible
        if np.prod(original_shape) != denorm_flat.size:
            raise ValueError(
                f"original_shape {original_shape} is incompatible with "
                f"denormalized data size {denorm_flat.size}"
            )
        denormalized = denorm_flat.reshape(original_shape)
    else:
        # Restore original input shape
        denormalized = denorm_flat.reshape(input_shape)
    
    if verbose:
        print(f"  Output shape: {denormalized.shape}")

        # Compute stats on valid (non -NaN) values only
        valid_values = denormalized[~np.isnan(denormalized)]
        if len(valid_values) > 0:
            print(f"  Valid value range: [{valid_values.min():.4f}, {valid_values.max():.4f}]")
            print(f"  Valid value mean: {valid_values.mean():.4f}")
        else:
            print(f"  No valid values in output")
        print(f"  Denormalization complete")
    
    return denormalized


def denormalize_uncertainty(std_norm, scaler, channel_idx=0, verbose=False):
    """
    Convert a standard deviation from normalized space to original space.
    
    This function scales uncertainty (std) from normalized space back to original scale
    without adding means/offsets. Works for StandardScaler and MinMaxScaler.
    """
    
    # If no scaler or no uncertainty, return unchanged
    if scaler is None or std_norm is None:
        if verbose:
            print("[DENORMALIZE UNCERTAINTY] No scaler or uncertainty provided, returning unchanged")
        return std_norm
    
    # ========================================
    # INPUT VALIDATION
    # ========================================
    if isinstance(std_norm, np.ndarray):
        if std_norm.size == 0:
            raise ValueError("std_norm array is empty")
        # NaN is allowed from spatial masking
        if np.any(np.isinf(std_norm)):
            raise ValueError("std_norm contains Inf values")
        if np.any(std_norm[~np.isnan(std_norm)] < 0):
            raise ValueError("std_norm contains negative values (std must be non-negative)")
    elif isinstance(std_norm, (int, float)):
        if np.isnan(std_norm) or np.isinf(std_norm):
            raise ValueError("std_norm is NaN or Inf")
        if std_norm < 0:
            raise ValueError("std_norm is negative (std must be non-negative)")
    else:
        raise TypeError(f"std_norm must be numpy array or numeric, got {type(std_norm)}")
    
    if verbose:
        print(f"\n[DENORMALIZE UNCERTAINTY]")
        print(f"  Scaler type: {type(scaler).__name__}")
        print(f"  Channel index: {channel_idx}")
        if isinstance(std_norm, np.ndarray):
            print(f"  Input shape: {std_norm.shape}")
            print(f"  Input range: [{std_norm.min():.6f}, {std_norm.max():.6f}]")
        else:
            print(f"  Input value: {std_norm:.6f}")
    
    # ========================================
    # CALCULATE SCALING FACTOR
    # ========================================
    scaling_factor = None
    
    if isinstance(scaler, StandardScaler):
        # StandardScaler: x' = (x - mean_) / scale_
        # Therefore: std_orig = std_norm * scale_
        if not hasattr(scaler, 'scale_'):
            raise ValueError("StandardScaler has not been fitted (missing 'scale_' attribute)")
        
        scale_array = np.asarray(scaler.scale_)
        
        # Validate channel_idx
        if channel_idx >= len(scale_array):
            raise ValueError(
                f"channel_idx {channel_idx} out of bounds for scaler with "
                f"{len(scale_array)} features"
            )
        
        scaling_factor = scale_array[channel_idx]
        
        if verbose:
            print(f"  StandardScaler scale: {scaling_factor:.6f}")
    
    elif isinstance(scaler, MinMaxScaler):
        # MinMaxScaler: x' = (x - data_min_) / data_range_ * (fr_max - fr_min) + fr_min
        # Therefore: std_orig = std_norm * data_range_ / (fr_max - fr_min)
        if not hasattr(scaler, 'data_range_'):
            raise ValueError("MinMaxScaler has not been fitted (missing 'data_range_' attribute)")
        
        if not hasattr(scaler, 'feature_range'):
            raise ValueError("MinMaxScaler missing 'feature_range' attribute")
        
        data_range_array = np.asarray(scaler.data_range_)
        fr_min, fr_max = scaler.feature_range
        
        # Validate channel_idx
        if channel_idx >= len(data_range_array):
            raise ValueError(
                f"channel_idx {channel_idx} out of bounds for scaler with "
                f"{len(data_range_array)} features"
            )
        
        scaling_factor = data_range_array[channel_idx] / (fr_max - fr_min)
        
        if verbose:
            print(f"  MinMaxScaler data_range: {data_range_array[channel_idx]:.6f}")
            print(f"  MinMaxScaler feature_range: ({fr_min}, {fr_max})")
            print(f"  Scaling factor: {scaling_factor:.6f}")
    
    else:
        # Unsupported scaler type
        raise ValueError(
            f"Unsupported scaler type: {type(scaler).__name__}. "
            f"Only StandardScaler and MinMaxScaler are supported."
        )
    
    # ========================================
    # VALIDATE SCALING FACTOR
    # ========================================
    if scaling_factor <= 0:
        raise ValueError(
            f"Invalid scaling factor: {scaling_factor}. "
            f"Scaling factor must be positive."
        )
    
    if np.isnan(scaling_factor) or np.isinf(scaling_factor):
        raise ValueError(f"Scaling factor is NaN or Inf: {scaling_factor}")
    
    # ========================================
    # APPLY SCALING
    # ========================================
    std_orig = std_norm * scaling_factor
    
    if verbose:
        if isinstance(std_orig, np.ndarray):
            print(f"  Output shape: {std_orig.shape}")
            print(f"  Output range: [{std_orig.min():.6f}, {std_orig.max():.6f}]")
        else:
            print(f"  Output value: {std_orig:.6f}")
    
    return std_orig


def denormalize_multi_channel_uncertainty(std_norm, scalers, verbose=False):
    """
    Denormalize uncertainty for multi-channel data where each channel has its own scaler.
    
    Parameters:
    -----------
    std_norm : np.ndarray
        Standard deviation in normalized space (..., n_channels)
    scalers : list of sklearn scalers
        List of fitted scaler objects, one per channel
    verbose : bool
        If True, print denormalization info (default: False)
    
    Returns:
    --------
    np.ndarray
        Standard deviation in original scale (same shape as std_norm)
    """
    
    if std_norm is None:
        return None
    
    if not isinstance(scalers, (list, tuple)):
        raise TypeError(f"scalers must be a list or tuple, got {type(scalers)}")
    
    # Get number of channels
    n_channels = std_norm.shape[-1] if std_norm.ndim > 0 else 1
    
    if len(scalers) != n_channels:
        raise ValueError(
            f"Number of scalers ({len(scalers)}) must match number of channels ({n_channels})"
        )
    
    if verbose:
        print(f"\n[DENORMALIZE MULTI-CHANNEL UNCERTAINTY]")
        print(f"  Number of channels: {n_channels}")
        print(f"  Input shape: {std_norm.shape}")
    
    # Denormalize each channel separately
    std_orig = np.zeros_like(std_norm)
    
    for i, scaler in enumerate(scalers):
        if verbose:
            print(f"\n  Processing channel {i}...")
        
        std_orig[..., i] = denormalize_uncertainty(
            std_norm[..., i], 
            scaler, 
            channel_idx=0,  # Each scaler handles one feature
            verbose=verbose
        )
    
    if verbose:
        print(f"\n  Final output shape: {std_orig.shape}")
        print(f"  Final output range: [{std_orig.min():.6f}, {std_orig.max():.6f}]")
    
    return std_orig


def validate_denormalization(original, normalized, denormalized, scaler, rtol=1e-4, atol=1e-6):
    """
    Validate that denormalization correctly inverts normalization.
    
    Parameters:
    -----------
    original : np.ndarray
        Original data before normalization
    normalized : np.ndarray
        Normalized data
    denormalized : np.ndarray
        Denormalized data (should match original)
    scaler : sklearn scaler
        Scaler used for normalization/denormalization
    rtol : float
        Relative tolerance for comparison (default: 1e-4)
    atol : float
        Absolute tolerance for comparison (default: 1e-6)
    
    Returns:
    --------
    bool
        True if denormalization is valid, raises AssertionError otherwise
    """
    
    print(f"\n[VALIDATING DENORMALIZATION]")
    print(f"  Scaler: {type(scaler).__name__}")
    print(f"  Original shape: {original.shape}")
    print(f"  Normalized shape: {normalized.shape}")
    print(f"  Denormalized shape: {denormalized.shape}")
    
    # Check shapes match
    assert original.shape == denormalized.shape, \
        f"Shape mismatch: original {original.shape} vs denormalized {denormalized.shape}"
    
    # Check values match within tolerance
    max_diff = np.abs(original - denormalized).max()
    mean_diff = np.abs(original - denormalized).mean()
    
    print(f"  Max absolute difference: {max_diff:.6e}")
    print(f"  Mean absolute difference: {mean_diff:.6e}")
    
    if not np.allclose(original, denormalized, rtol=rtol, atol=atol):
        print(f"  ✗ VALIDATION FAILED")
        print(f"  Original range: [{original.min():.6f}, {original.max():.6f}]")
        print(f"  Denormalized range: [{denormalized.min():.6f}, {denormalized.max():.6f}]")
        raise AssertionError(
            f"Denormalization validation failed: max_diff={max_diff:.6e} exceeds tolerance"
        )
    
    print(f"  ✓ VALIDATION PASSED")
    
    return True
