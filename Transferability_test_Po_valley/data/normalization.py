import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler


def data_normalization(
    X_train, X_val, y_train, y_val, X_test_low, X_test_high, 
    normalize=True,
    scaler_type='standard',
    use_same_scaler=False,
    verbose=True
):
    """
    Normalize training, validation, and test data using per-channel scaling.
    """

    # ========================================
    # INPUT VALIDATION
    # ========================================

    if verbose:

        print("\nDATA NORMALIZATION\n")
    
    # Validate input shapes
    assert X_train.ndim == 4, f"Expected 4D input, got X_train.shape={X_train.shape}"
    assert X_val.ndim == 4, f"Expected 4D input, got X_val.shape={X_val.shape}"
    assert X_test_low.ndim == 4, f"Expected 4D input, got X_test_low.shape={X_test_low.shape}"
    assert y_train.ndim == 4, f"Expected 4D input, got y_train.shape={y_train.shape}"
    assert y_val.ndim == 4, f"Expected 4D input, got y_val.shape={y_val.shape}"
    assert X_test_high.ndim == 4, f"Expected 4D input, got X_test_high.shape={X_test_high.shape}"
    
    # Check channel consistency
    n_channels_low = X_train.shape[-1]
    n_channels_high = y_train.shape[-1]
    
    assert X_val.shape[-1] == n_channels_low, f"Channel mismatch: X_train has {n_channels_low}, X_val has {X_val.shape[-1]}"
    assert X_test_low.shape[-1] == n_channels_low, f"Channel mismatch: X_train has {n_channels_low}, X_test_low has {X_test_low.shape[-1]}"
    assert y_val.shape[-1] == n_channels_high, f"Channel mismatch: y_train has {n_channels_high}, y_val has {y_val.shape[-1]}"
    assert X_test_high.shape[-1] == n_channels_high, f"Channel mismatch: y_train has {n_channels_high}, X_test_high has {X_test_high.shape[-1]}"

    # Sample-count consistency across splits (low vs high, and X vs y).
    assert X_train.shape[0] == y_train.shape[0], \
        f"Sample count mismatch: X_train {X_train.shape[0]} vs y_train {y_train.shape[0]}"
    assert X_val.shape[0] == y_val.shape[0], \
        f"Sample count mismatch: X_val {X_val.shape[0]} vs y_val {y_val.shape[0]}"
    assert X_test_low.shape[0] == X_test_high.shape[0], \
        f"Sample count mismatch: X_test_low {X_test_low.shape[0]} vs X_test_high {X_test_high.shape[0]}"
    
    if verbose:
        
        # Show what channels represent
        if n_channels_low == n_channels_high:
            channel_names = ["t2m"] + [f"aux{i}" for i in range(1, n_channels_low)]
            print(f"  Channel mapping: {channel_names}")
        else:
            print(f"  WARNING: Low and high have different number of channels!")
        
        # PRE-NORMALIZATION RAW STATISTICS
        print(f"\n[PRE-NORMALIZATION RAW DATA STATISTICS]")
        print(f"  Overall (all channels combined):")
        print(f"    Low res - X_train: mean={np.nanmean(X_train):.3f}, std={np.nanstd(X_train):.3f}, range=[{np.nanmin(X_train):.3f}, {np.nanmax(X_train):.3f}]")
        print(f"    High res - y_train: mean={np.nanmean(y_train):.3f}, std={np.nanstd(y_train):.3f}, range=[{np.nanmin(y_train):.3f}, {np.nanmax(y_train):.3f}]")
    
    # Initialize scaler lists
    scaler_low = []
    scaler_high = []
    
    # ========================================
    # NORMALIZATION
    # ========================================
    if not normalize or scaler_type.lower() == 'none':
        print("\n[WARNING] Normalization skipped (normalize=False or scaler_type='none').")
        print("  Returning ORIGINAL data and EMPTY scaler lists. Downstream code that")
        print("  indexes scaler_low[0] / scaler_high[0] (data_quality_check, denormalization)")
        print("  will raise IndexError — only take this path deliberately.")
        # Return original data with empty scalers
        return X_train, X_val, X_test_low, scaler_low, y_train, y_val, X_test_high, scaler_high
    
    if verbose:
        print(f"\n[NORMALIZATION] Using {scaler_type.upper()} scaler")
        print(f"  use_same_scaler: {use_same_scaler}")
    
    # Choose scaler class
    if scaler_type.lower() == 'standard':
        scaler_cls = StandardScaler
    elif scaler_type.lower() == 'minmax':
        scaler_cls = MinMaxScaler
    else:
        raise ValueError(f"scaler_type must be 'standard', 'minmax', or 'none', got '{scaler_type}'")
    
    # ========================================
    # FLATTEN DATA FOR PER-CHANNEL SCALING
    # ========================================
    # .copy() is REQUIRED: reshape() returns a VIEW on a contiguous array, so
    # the in-place writes below (X_train_flat[:, i] = ...) would otherwise
    # normalize the CALLER's arrays too — silently turning X_low_train_raw,
    # y_train_raw, X_low_test_raw and y_test_raw in main.py into normalized
    # arrays. Any diagnostic or anomaly-target computation that reads a *_raw
    # array after this call would then be reading normalized values in Kelvin's
    # place.
    X_train_flat = X_train.reshape(-1, n_channels_low).copy()
    X_val_flat = X_val.reshape(-1, n_channels_low).copy()
    X_test_low_flat = X_test_low.reshape(-1, n_channels_low).copy()

    y_train_flat = y_train.reshape(-1, n_channels_high).copy()
    y_val_flat = y_val.reshape(-1, n_channels_high).copy()
    X_test_high_flat = X_test_high.reshape(-1, n_channels_high).copy()
    
    if verbose:
        print(f"\n[FLATTENED SHAPES]")
        print(f"  X_train_flat: {X_train_flat.shape}")
        print(f"  y_train_flat: {y_train_flat.shape}")
    
    # ========================================
    # SCALE LOW RESOLUTION DATA
    # ========================================
    channel_names_low = ["t2m"] + [f"aux{i}" for i in range(1, n_channels_low)]
    
    if verbose:
        print(f"\n[LOW RES SCALING] Processing {n_channels_low} channel(s)...")
    
    for i in range(n_channels_low):
        # Fit scaler on training data only
        s_low = scaler_cls()
        
        # Extract channel data (keep 2D for sklearn)
        train_channel = X_train_flat[:, i:i+1]
        
        # Check for Inf values
        if np.any(np.isinf(train_channel)):
            raise ValueError(
                f"Low-res channel {i} ({channel_names_low[i]}) contains Inf values in training data!"
            )
        
        # Remove NaN values before fitting
        valid_mask = ~np.isnan(train_channel).ravel()
        train_channel_clean = train_channel[valid_mask]
        
        if len(train_channel_clean) == 0:
            raise ValueError(
                f"Low-res channel {i} ({channel_names_low[i]}) has no valid (non-NaN) values in training data!"
            )
        
        # Fit scaler on clean data
        s_low.fit(train_channel_clean)

        # Physical sanity: channel 0 is t2m in Kelvin. A StandardScaler mean far
        # outside the plausible surface-air-temperature band means the wrong
        # channel, wrong units, or contamination from fill values.
        if i == 0 and hasattr(s_low, 'mean_') and not (200.0 < s_low.mean_[0] < 340.0):
            raise ValueError(
                f"Low-res t2m scaler mean {s_low.mean_[0]:.2f} K is outside 200-340 K; "
                f"check channel order / units / fill values."
            )

        # Transform all datasets (NaN values remain NaN after transform)
        X_train_flat[:, i] = s_low.transform(X_train_flat[:, i:i+1]).ravel()
        X_val_flat[:, i] = s_low.transform(X_val_flat[:, i:i+1]).ravel()
        X_test_low_flat[:, i] = s_low.transform(X_test_low_flat[:, i:i+1]).ravel()
        
        scaler_low.append(s_low)

        # Warn (don't raise) if val/test have no valid values for this channel:
        # they become all-NaN after transform and silently turn into a dead input.
        for _split_name, _split_flat in (("val", X_val_flat), ("test", X_test_low_flat)):
            if not np.any(~np.isnan(_split_flat[:, i])):
                print(f"  ⚠️  Low-res channel {i} ({channel_names_low[i]}) has NO valid "
                      f"values in the {_split_name} set (all-NaN after transform)")

        if verbose:
            channel_name = channel_names_low[i] if i < len(channel_names_low) else f"ch{i}"
            # Branch on actual scaler type: StandardScaler exposes .mean_/
            # .var_, while MinMaxScaler has no such attributes (it exposes
            # .data_min_/.data_max_/.scale_/.min_ instead) and would raise
            # AttributeError if we assumed StandardScaler unconditionally.
            if hasattr(s_low, 'mean_'):
                print(f"  Channel {i} ({channel_name}): mean={s_low.mean_[0]:.3f}, std={np.sqrt(s_low.var_[0]):.3f}")
            elif hasattr(s_low, 'data_min_'):
                print(f"  Channel {i} ({channel_name}): data_min={s_low.data_min_[0]:.3f}, data_max={s_low.data_max_[0]:.3f}")
            else:
                print(f"  Channel {i} ({channel_name}): (unrecognized scaler type {type(s_low).__name__}, stats unavailable)")
    
    # ========================================
    # SCALE HIGH RESOLUTION DATA
    # ========================================
    channel_names_high = ["t2m"] + [f"aux{i}" for i in range(1, n_channels_high)]
    
    if verbose:
        print(f"\n[HIGH RES SCALING] Processing {n_channels_high} channel(s)...")
        if use_same_scaler:
            print("  Using same scalers as low-res data")
    
    for i in range(n_channels_high):
        if use_same_scaler:
            # Use the same scaler from low-res
            if i >= len(scaler_low):
                raise ValueError(
                    f"use_same_scaler=True but high-res has {n_channels_high} channels "
                    f"while low-res has only {len(scaler_low)} scalers"
                )
            s_high = scaler_low[i]
            
            if verbose:
                channel_name = channel_names_high[i] if i < len(channel_names_high) else f"ch{i}"
                # See branch below for why we can't assume .mean_ exists.
                if hasattr(s_high, 'mean_'):
                    print(f"  Channel {i} ({channel_name}): using low-res scaler (mean={s_high.mean_[0]:.3f})")
                elif hasattr(s_high, 'data_min_'):
                    print(f"  Channel {i} ({channel_name}): using low-res scaler (data_min={s_high.data_min_[0]:.3f}, data_max={s_high.data_max_[0]:.3f})")
                else:
                    print(f"  Channel {i} ({channel_name}): using low-res scaler (unrecognized scaler type {type(s_high).__name__}, stats unavailable)")
        else:
            # Fit new scaler on high-res training data
            s_high = scaler_cls()
            
            # Extract channel data
            train_channel = y_train_flat[:, i:i+1]
            
            # Check for Inf values
            if np.any(np.isinf(train_channel)):
                raise ValueError(
                    f"High-res channel {i} ({channel_names_high[i]}) contains Inf values in training data!"
                )
            
            # Remove NaN values before fitting
            valid_mask = ~np.isnan(train_channel).ravel()
            train_channel_clean = train_channel[valid_mask]
            
            if len(train_channel_clean) == 0:
                raise ValueError(
                    f"High-res channel {i} ({channel_names_high[i]}) has no valid (non-NaN) values in training data!"
                )
            
            # Fit scaler on clean data
            s_high.fit(train_channel_clean)

            # Same physical-sanity guard as low-res (channel 0 = t2m in Kelvin).
            if i == 0 and hasattr(s_high, 'mean_') and not (200.0 < s_high.mean_[0] < 340.0):
                raise ValueError(
                    f"High-res t2m scaler mean {s_high.mean_[0]:.2f} K is outside 200-340 K; "
                    f"check channel order / units / fill values."
                )

            if verbose:
                channel_name = channel_names_high[i] if i < len(channel_names_high) else f"ch{i}"
                # Branch on actual scaler type (StandardScaler vs MinMaxScaler)
                # instead of hardcoding StandardScaler attribute names.
                if hasattr(s_high, 'mean_'):
                    print(f"  Channel {i} ({channel_name}): mean={s_high.mean_[0]:.3f}, std={np.sqrt(s_high.var_[0]):.3f}")
                elif hasattr(s_high, 'data_min_'):
                    print(f"  Channel {i} ({channel_name}): data_min={s_high.data_min_[0]:.3f}, data_max={s_high.data_max_[0]:.3f}")
                else:
                    print(f"  Channel {i} ({channel_name}): (unrecognized scaler type {type(s_high).__name__}, stats unavailable)")
        
        # Transform all datasets (consistent reshape pattern)
        y_train_transformed = s_high.transform(y_train_flat[:, i:i+1]).ravel()
        y_val_transformed = s_high.transform(y_val_flat[:, i:i+1]).ravel()
        X_test_high_transformed = s_high.transform(X_test_high_flat[:, i:i+1]).ravel()
        
        # Restore transformed values
        y_train_flat[:, i] = y_train_transformed
        y_val_flat[:, i] = y_val_transformed
        X_test_high_flat[:, i] = X_test_high_transformed
        
        scaler_high.append(s_high)

        # Warn (don't raise) if val/test have no valid values for this channel.
        for _split_name, _split_flat in (("val", y_val_flat), ("test", X_test_high_flat)):
            if not np.any(~np.isnan(_split_flat[:, i])):
                print(f"  ⚠️  High-res channel {i} ({channel_names_high[i]}) has NO valid "
                      f"values in the {_split_name} set (all-NaN after transform)")

        # Validate transformation (optional debug info)
        if verbose and i == 0:  # Only show for first channel to reduce verbosity
            non_nan_count_test = np.sum(~np.isnan(X_test_high_flat[:, i]))
            total_count = X_test_high_flat.shape[0]
            nan_count_test = np.sum(np.isnan(X_test_high_flat[:, i]))
            print(f"    Post-norm: {non_nan_count_test}/{total_count} non-NaN values ({non_nan_count_test/total_count*100:.1f}%), {nan_count_test} NaN values")
    
    # ========================================
    # RESHAPE BACK TO ORIGINAL DIMENSIONS
    # ========================================
    X_train = X_train_flat.reshape(X_train.shape)
    X_val = X_val_flat.reshape(X_val.shape)
    X_test_low = X_test_low_flat.reshape(X_test_low.shape)
    
    y_train = y_train_flat.reshape(y_train.shape)
    y_val = y_val_flat.reshape(y_val.shape)
    X_test_high = X_test_high_flat.reshape(X_test_high.shape)

    # Flat copies no longer needed.
    del X_train_flat, X_val_flat, X_test_low_flat, y_train_flat, y_val_flat, X_test_high_flat

    # sklearn transforms return float64; cast every split the same way so the
    # model never sees a train vs val/test dtype split.
    X_train     = X_train.astype(np.float32)
    X_val       = X_val.astype(np.float32)
    X_test_low  = X_test_low.astype(np.float32)
    y_train     = y_train.astype(np.float32)
    y_val       = y_val.astype(np.float32)
    X_test_high = X_test_high.astype(np.float32)

    # ========================================
    # POST-NORMALIZATION VALIDATION
    # ========================================
    if verbose:
        print(f"\n[POST-NORMALIZATION STATS]")
        print(f"  Low res:")
        print(f"    X_train:  mean={np.nanmean(X_train):.3f}, std={np.nanstd(X_train):.3f}, range=[{np.nanmin(X_train):.3f}, {np.nanmax(X_train):.3f}]")
        print(f"    X_val:    mean={np.nanmean(X_val):.3f}, std={np.nanstd(X_val):.3f}, range=[{np.nanmin(X_val):.3f}, {np.nanmax(X_val):.3f}]")
        print(f"    X_test:   mean={np.nanmean(X_test_low):.3f}, std={np.nanstd(X_test_low):.3f}, range=[{np.nanmin(X_test_low):.3f}, {np.nanmax(X_test_low):.3f}]")
        
        print(f"  High res:")
        print(f"    y_train:  mean={np.nanmean(y_train):.3f}, std={np.nanstd(y_train):.3f}, range=[{np.nanmin(y_train):.3f}, {np.nanmax(y_train):.3f}]")
        print(f"    y_val:    mean={np.nanmean(y_val):.3f}, std={np.nanstd(y_val):.3f}, range=[{np.nanmin(y_val):.3f}, {np.nanmax(y_val):.3f}]")
        print(f"    y_test:   mean={np.nanmean(X_test_high):.3f}, std={np.nanstd(X_test_high):.3f}, range=[{np.nanmin(X_test_high):.3f}, {np.nanmax(X_test_high):.3f}]")
        
        # Count NaNs for diagnostic
        print(f"\n  NaN counts:")
        for name, data in [("X_train", X_train), ("X_val", X_val), ("X_test_low", X_test_low),
                           ("y_train", y_train), ("y_val", y_val), ("X_test_high", X_test_high)]:
            nan_count = np.sum(np.isnan(data))
            total_count = data.size
            print(f"    {name}: {nan_count}/{total_count} NaN ({nan_count/total_count*100:.2f}%)")
        
        # PER-CHANNEL STATISTICS
        print(f"\n[PER-CHANNEL STATISTICS AFTER NORMALIZATION]")
        print(f"  Low resolution data:")
        for i in range(n_channels_low):
            channel_name = channel_names_low[i] if i < len(channel_names_low) else f"ch{i}"
            train_ch = X_train[..., i]
            val_ch = X_val[..., i]
            test_ch = X_test_low[..., i]
            
            # Get valid (non-NaN) statistics
            train_valid = train_ch[~np.isnan(train_ch)]
            val_valid = val_ch[~np.isnan(val_ch)]
            test_valid = test_ch[~np.isnan(test_ch)]
            
            print(f"    Channel {i} ({channel_name}):")
            if len(train_valid) > 0:
                print(f"      Train: mean={np.mean(train_valid):.4f}, std={np.std(train_valid):.4f}, "
                      f"min={np.min(train_valid):.4f}, max={np.max(train_valid):.4f}, "
                      f"valid={len(train_valid)}/{train_ch.size}")
            if len(val_valid) > 0:
                print(f"      Val:   mean={np.mean(val_valid):.4f}, std={np.std(val_valid):.4f}, "
                      f"min={np.min(val_valid):.4f}, max={np.max(val_valid):.4f}, "
                      f"valid={len(val_valid)}/{val_ch.size}")
            if len(test_valid) > 0:
                print(f"      Test:  mean={np.mean(test_valid):.4f}, std={np.std(test_valid):.4f}, "
                      f"min={np.min(test_valid):.4f}, max={np.max(test_valid):.4f}, "
                      f"valid={len(test_valid)}/{test_ch.size}")
        
        print(f"  High resolution data:")
        for i in range(n_channels_high):
            channel_name = channel_names_high[i] if i < len(channel_names_high) else f"ch{i}"
            train_ch = y_train[..., i]
            val_ch = y_val[..., i]
            test_ch = X_test_high[..., i]
            
            # Get valid (non-NaN) statistics
            train_valid = train_ch[~np.isnan(train_ch)]
            val_valid = val_ch[~np.isnan(val_ch)]
            test_valid = test_ch[~np.isnan(test_ch)]
            
            print(f"    Channel {i} ({channel_name}):")
            if len(train_valid) > 0:
                print(f"      Train: mean={np.mean(train_valid):.4f}, std={np.std(train_valid):.4f}, "
                      f"min={np.min(train_valid):.4f}, max={np.max(train_valid):.4f}, "
                      f"valid={len(train_valid)}/{train_ch.size}")
            if len(val_valid) > 0:
                print(f"      Val:   mean={np.mean(val_valid):.4f}, std={np.std(val_valid):.4f}, "
                      f"min={np.min(val_valid):.4f}, max={np.max(val_valid):.4f}, "
                      f"valid={len(val_valid)}/{val_ch.size}")
            if len(test_valid) > 0:
                print(f"      Test:  mean={np.mean(test_valid):.4f}, std={np.std(test_valid):.4f}, "
                      f"min={np.min(test_valid):.4f}, max={np.max(test_valid):.4f}, "
                      f"valid={len(test_valid)}/{test_ch.size}")
    
    # Check for Inf after normalization (but allow NaN from masking)
    for name, data in [("X_train", X_train), ("X_val", X_val), ("X_test_low", X_test_low),
                       ("y_train", y_train), ("y_val", y_val), ("X_test_high", X_test_high)]:
        if np.any(np.isinf(data)):
            raise ValueError(f"{name} contains Inf values after normalization!")
        # Note: NaN values are allowed from spatial masking
    
    # Validate scaler counts
    assert len(scaler_low) == n_channels_low, \
        f"Expected {n_channels_low} low-res scalers, got {len(scaler_low)}"
    assert len(scaler_high) == n_channels_high, \
        f"Expected {n_channels_high} high-res scalers, got {len(scaler_high)}"
    
    if verbose:
        print("\n" + "="*60)
        print("✓ NORMALIZATION COMPLETE")
        print("="*60)
        print(f"Scalers created: {len(scaler_low)} low-res, {len(scaler_high)} high-res")
        if n_channels_low > 1:
            print(f"  Low-res channels: {channel_names_low}")
        if n_channels_high > 1:
            print(f"  High-res channels: {channel_names_high}")
        print("="*60 + "\n")
    
    return X_train, X_val, X_test_low, scaler_low, y_train, y_val, X_test_high, scaler_high