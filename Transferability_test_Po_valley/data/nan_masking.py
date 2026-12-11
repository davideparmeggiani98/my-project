import numpy as np

def nan_masking(y_train, num_low_vars, num_high_vars, X_train, X_val, X_test_low, y_val, X_test_high,
                split_label="train"):
    # split_label only names the first (diagnosed) split in the log, e.g. "test"
    # when a caller feeds the same test arrays into every slot.

    # Channel labels, extended generically so nothing here assumes exactly
    # [T2M, LST] (t2m-only ablation, or an extra auxiliary variable).
    var_names = ['T2M', 'LST'] + [f'aux_{k}' for k in range(2, max(num_low_vars, num_high_vars))]

    print("\n[RAW DATA DIAGNOSTIC - BEFORE MASKING]\n")
    print(f"y_{split_label} shape (before masking): {y_train.shape}")

    # Per-channel NaN diagnostic, generic over num_high_vars (channel 0 = T2M).
    for c in range(min(num_high_vars, y_train.shape[-1])):
        ch = y_train[..., c]
        name_c = var_names[c] if c < len(var_names) else f"ch{c}"
        n_nan = np.sum(np.isnan(ch))
        print(f"  {name_c} (channel {c}) - original NaN: {n_nan} ({n_nan / ch.size * 100:.1f}%)")

    print(f"Input channels: {num_low_vars} (T2M + {num_low_vars-1} auxiliary)")
    print(f"Target channels: {num_high_vars} (T2M + {num_high_vars-1} auxiliary)")

    def split_channels(data, num_channels):
        """Split multi-channel data into list of single-channel arrays"""
        return [data[..., i:i+1] for i in range(num_channels)]

    # Coarse resolution (low-res inputs)
    X_train_channels = split_channels(X_train, num_low_vars)
    X_val_channels = split_channels(X_val, num_low_vars)
    X_test_low_channels = split_channels(X_test_low, num_low_vars)

    # Fine resolution (high-res targets and auxiliary)
    y_train_channels = split_channels(y_train, num_high_vars)
    y_val_channels = split_channels(y_val, num_high_vars)
    X_test_high_channels = split_channels(X_test_high, num_high_vars)

    print(f"✓ Channels split into {num_low_vars} coarse + {num_high_vars} fine arrays")

    def create_mask_and_fill(data_channel):
        """
        Create binary mask (1=valid, 0=NaN or Inf) and fill NaN/Inf with 0.
        Inf is treated as invalid too: previously only np.isnan was checked,
        so a stray +-Inf value would be marked "valid" by the mask while
        nan_to_num's default posinf/neginf silently replaced it with a huge
        finite value (~3.4e38) instead of 0, risking NaN loss during training.
        """
        invalid = np.isnan(data_channel) | np.isinf(data_channel)
        mask = (~invalid).astype(np.float32)
        filled = np.nan_to_num(data_channel, nan=0.0, posinf=0.0, neginf=0.0)
        # Post-conditions the rest of the pipeline relies on: the fill leaves
        # nothing non-finite, and mask==0 marks exactly the invalid pixels.
        assert np.isfinite(filled).all(), "nan_to_num left non-finite values"
        assert int((mask == 0.0).sum()) == int(invalid.sum())
        return filled, mask

    # Process coarse channels
    X_train_filled, X_train_masks = [], []
    X_val_filled, X_val_masks = [], []
    X_test_low_filled, X_test_low_masks = [], []

    for i in range(num_low_vars):
        # Training
        filled, mask = create_mask_and_fill(X_train_channels[i])
        X_train_filled.append(filled)
        X_train_masks.append(mask)
        
        # Validation
        filled, mask = create_mask_and_fill(X_val_channels[i])
        X_val_filled.append(filled)
        X_val_masks.append(mask)
        
        # Test
        filled, mask = create_mask_and_fill(X_test_low_channels[i])
        X_test_low_filled.append(filled)
        X_test_low_masks.append(mask)

    # Process fine channels
    y_train_filled, y_train_masks = [], []
    y_val_filled, y_val_masks = [], []
    X_test_high_filled, X_test_high_masks = [], []

    for i in range(num_high_vars):
        # Training
        filled, mask = create_mask_and_fill(y_train_channels[i])
        y_train_filled.append(filled)
        y_train_masks.append(mask)
        
        # Validation
        filled, mask = create_mask_and_fill(y_val_channels[i])
        y_val_filled.append(filled)
        y_val_masks.append(mask)
        
        # Test
        filled, mask = create_mask_and_fill(X_test_high_channels[i])
        X_test_high_filled.append(filled)
        X_test_high_masks.append(mask)

    # NaN <-> mask correspondence for the TEST target (channel 0). Every
    # downstream metric masks with y_test_target[..., 1] == 1.0, so verify it
    # here, before concatenation hides the pre-fill state.
    _test_invalid = np.isnan(X_test_high_channels[0]) | np.isinf(X_test_high_channels[0])
    assert int(_test_invalid.sum()) == int((X_test_high_masks[0] == 0.0).sum()), (
        f"Test-target mask mismatch: {int(_test_invalid.sum())} invalid pixels vs "
        f"{int((X_test_high_masks[0] == 0.0).sum())} masked"
    )

    print(f"✓ Created binary masks and filled NaNs with 0")

    def concatenate_with_mask(filled_list, mask_list):
        """
        Concatenate each feature channel with its mask channel
        """
        return [np.concatenate([f, m], axis=-1) for f, m in zip(filled_list, mask_list)]

    # Coarse inputs (each becomes 2 channels)
    X_train_with_masks = concatenate_with_mask(X_train_filled, X_train_masks)
    X_val_with_masks = concatenate_with_mask(X_val_filled, X_val_masks)
    X_test_low_with_masks = concatenate_with_mask(X_test_low_filled, X_test_low_masks)

    # Fine inputs (each becomes 2 channels)
    y_train_with_masks = concatenate_with_mask(y_train_filled, y_train_masks)
    y_val_with_masks = concatenate_with_mask(y_val_filled, y_val_masks)
    X_test_high_with_masks = concatenate_with_mask(X_test_high_filled, X_test_high_masks)

    print(f"\n[DATA SHAPES AFTER MASKING]")
    print(f"Coarse T2M: {X_train_with_masks[0].shape} (was (N,H,W,1), now (N,H,W,2))")
    print(f"Fine T2M:   {y_train_with_masks[0].shape}")

    print(f"\nCoarse auxiliary variables:")
    for i in range(1, len(X_train_with_masks)):
        var_name = var_names[i] if i < len(var_names) else f"aux_{i}"
        print(f"  {var_name}: {X_train_with_masks[i].shape}")

    print(f"\nFine auxiliary variables:")
    for i in range(1, len(y_train_with_masks)):
        var_name = var_names[i] if i < len(var_names) else f"aux_{i}"
        print(f"  {var_name}: {y_train_with_masks[i].shape}")

    print(f"\n[MASKING STATISTICS]")
    print("-" * 60)

    def print_mask_stats(data_list, mask_list, names, prefix=""):
        """Print statistics about masked vs valid pixels"""
        for i, (data, mask, name) in enumerate(zip(data_list, mask_list, names)):
            n_total = mask.size
            n_valid = np.sum(mask == 1.0)
            n_masked = np.sum(mask == 0.0)
            pct_valid = (n_valid / n_total * 100) if n_total > 0 else 0
            
            # Check for legitimate 0 values in valid pixels
            valid_zeros = np.sum((data == 0.0) & (mask == 1.0))
            
            print(f"{prefix}{name}:")
            print(f"  Valid pixels:  {n_valid:,} ({pct_valid:.1f}%)")
            print(f"  Masked pixels: {n_masked:,} ({100-pct_valid:.1f}%)")
            if valid_zeros > 0:
                print(f"  Valid zeros:   {valid_zeros:,} (legitimate 0 values)")

    # Training set statistics
    print("TRAINING SET:" if split_label == "train" else f"{split_label.upper()} SET:")
    print_mask_stats(
        y_train_filled, y_train_masks, var_names[:len(y_train_filled)], 
        prefix="  "
    )

    return X_train_with_masks, X_val_with_masks, X_test_low_with_masks, y_train_with_masks, y_val_with_masks, X_test_high_with_masks