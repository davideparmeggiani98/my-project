import numpy as np


def fin_input_preparation(X_train_with_masks, X_val_with_masks, X_test_low_with_masks, y_train_with_masks, y_val_with_masks, X_test_high_with_masks):

    # T2M is always first, then auxiliary variables
    X_train_t2m = X_train_with_masks[0]  # Shape: (N, H_coarse, W_coarse, 2)
    X_train_aux_list = X_train_with_masks[1:]  # List of (N, H_coarse, W_coarse, 2)

    X_val_t2m = X_val_with_masks[0]
    X_val_aux_list = X_val_with_masks[1:]

    X_test_low_t2m = X_test_low_with_masks[0]
    X_test_low_aux_list = X_test_low_with_masks[1:]

    # Fine resolution auxiliary (for late fusion)
    y_train_aux_list = y_train_with_masks[1:]  # List of (N, H_fine, W_fine, 2)
    y_val_aux_list = y_val_with_masks[1:]
    X_test_high_aux_list = X_test_high_with_masks[1:]

    # Target (only T2M channel with its mask)
    y_train_target = y_train_with_masks[0]  # Shape: (N, H_fine, W_fine, 2)
    y_val_target = y_val_with_masks[0]
    X_test_high_target = X_test_high_with_masks[0]

    print(f"\n[FINAL INPUT PREPARATION]")
    print(f"✓ T2M coarse: {X_train_t2m.shape}")
    # Guard against an empty auxiliary-variable list (e.g. an ablation run
    # with zero auxiliary features), which would otherwise raise an
    # IndexError when indexing element [0] of an empty list.
    if len(X_train_aux_list) > 0:
        print(f"✓ Auxiliary coarse: {len(X_train_aux_list)} inputs of shape {X_train_aux_list[0].shape}")
    else:
        print(f"✓ Auxiliary coarse: 0 inputs (no auxiliary variables configured)")
    if len(y_train_aux_list) > 0:
        print(f"✓ Auxiliary fine: {len(y_train_aux_list)} inputs of shape {y_train_aux_list[0].shape}")
    else:
        print(f"✓ Auxiliary fine: 0 inputs (no auxiliary variables configured)")
    print(f"✓ Target: {y_train_target.shape}")

    print("\n[CRITICAL DIAGNOSTIC]")
    print(f"X_test_high_target shape: {X_test_high_target.shape}")
    print(f"Channel 0 (T2M):")
    print(f"  Range: [{np.nanmin(X_test_high_target[..., 0]):.3f}, {np.nanmax(X_test_high_target[..., 0]):.3f}]")
    print(f"  NaN count: {np.sum(np.isnan(X_test_high_target[..., 0]))}")
    print(f"  Total pixels: {X_test_high_target[..., 0].size}")
    print(f"Channel 1 (Mask):")
    print(f"  Unique values: {np.unique(X_test_high_target[..., 1])}")
    print(f"  Pixels with mask==0: {np.sum(X_test_high_target[..., 1] == 0)}")
    print(f"  Pixels with mask==1: {np.sum(X_test_high_target[..., 1] == 1)}")
    print(f"\n[VERIFICATION]")
    # Channel 0 is already NaN-filled here, so counting NaNs in it is always 0;
    # the real NaN<->mask correspondence is asserted in nan_masking() before the
    # fill. What we can still check post-fill: every masked pixel was filled to 0.
    n_masked = int(np.sum(X_test_high_target[..., 1] == 0))
    n_filled_zero = int(np.sum((X_test_high_target[..., 0] == 0.0) & (X_test_high_target[..., 1] == 0)))
    print(f"  Masked (mask==0) pixels: {n_masked}")
    print(f"  ...filled to 0 in channel 0: {n_filled_zero}  (should equal masked count)")

    input_shape_t2m = X_train_t2m.shape[1:]  # (H_coarse, W_coarse, 2)
    input_shape_aux_list = [aux.shape[1:] for aux in X_train_aux_list]
    input_shape_aux_fine_list = [aux.shape[1:] for aux in y_train_aux_list]

    # ========================================
    # STEP 6: Define input shapes for model
    # =======================================

    # Check no NaN remains — train, val AND test. A leftover NaN in a val/test
    # array silently corrupts the loss / every downstream metric.
    print(f"\n[VERIFICATION: NaN CHECK]")
    nan_check_groups = {
        "train": [X_train_t2m] + X_train_aux_list + y_train_aux_list + [y_train_target],
        "val":   [X_val_t2m] + X_val_aux_list + y_val_aux_list + [y_val_target],
        "test":  [X_test_low_t2m] + X_test_low_aux_list + X_test_high_aux_list + [X_test_high_target],
    }
    for split_name, arrays in nan_check_groups.items():
        total_nan = 0
        for i, arr in enumerate(arrays):
            n_nan = int(np.sum(np.isnan(arr)))
            total_nan += n_nan
            if n_nan > 0:
                print(f"  ⚠️ {split_name} array {i}: {n_nan} NaN values found!")
        if total_nan == 0:
            print(f"  ✓ {split_name}: no NaN in any input/target array")

    print(f"\n✓ Updated input shapes (with masks):")
    print(f"  T2m coarse: {input_shape_t2m}")
    print(f"  Aux coarse: {input_shape_aux_list}")
    print(f"  Aux fine: {input_shape_aux_fine_list}")

    # ========================================
    # FINAL VERIFICATION
    # ========================================

    print(f"\n[FINAL INPUT VERIFICATION BEFORE MODEL CREATION]")
    print(f"  T2m coarse input: {X_train_t2m.shape}")
    print(f"  Coarse auxiliary inputs ({len(X_train_aux_list)}):")
    aux_var_names = ['LST', 'spatial_mask']
    for i, aux in enumerate(X_train_aux_list):
        var_name = aux_var_names[i] if i < len(aux_var_names) else f"aux_{i}"
        print(f"    {i+1}. {var_name}: {aux.shape}")
    print(f"  Fine auxiliary inputs ({len(y_train_aux_list)}):")
    for i, aux in enumerate(y_train_aux_list):
        var_name = aux_var_names[i] if i < len(aux_var_names) else f"aux_{i}"
        print(f"    {i+1}. {var_name}: {aux.shape}")
    
    total_expected_inputs = 1 + len(X_train_aux_list) + len(y_train_aux_list)
    print(f"\n  Expected total model inputs: {total_expected_inputs}")
    print(f"    = 1 (T2m coarse) + {len(X_train_aux_list)} (coarse aux) + {len(y_train_aux_list)} (fine aux)")

    return input_shape_t2m, input_shape_aux_list, input_shape_aux_fine_list, X_train_t2m, X_train_aux_list, X_val_t2m, X_val_aux_list, X_test_low_t2m, X_test_low_aux_list, y_train_aux_list, y_val_aux_list, X_test_high_aux_list, y_train_target, y_val_target, X_test_high_target