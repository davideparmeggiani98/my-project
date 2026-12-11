import numpy as np
import os

def data_quality_check(X_train, X_val, X_test_low, y_train, y_val, X_test_high,
                       scaler_low, scaler_high, OUTPUT_DIR):
    
    # Check for extreme values that could cause NaN
    for name, data in [("X_train", X_train), ("X_val", X_val), ("X_test_low", X_test_low),
                        ("y_train", y_train), ("y_val", y_val), ("X_test_high", X_test_high)]:
        # Check for Inf
        n_inf = np.sum(np.isinf(data))
        if n_inf > 0:
            print(f"⚠️  {name} contains {n_inf} Inf values!")
        
        # Check for extreme normalized values (> 5 or < -5 for normalized data is suspicious)
        valid_data = data[~np.isnan(data)]
        n_extreme = np.sum(np.abs(valid_data) > 10)
        if n_extreme > 0:
            extreme_pct = n_extreme / len(valid_data) * 100
            print(f"⚠️  {name}: {n_extreme} values > 10x std ({extreme_pct:.2f}% of valid data)")
            print(f"    Range: [{np.nanmin(data):.3f}, {np.nanmax(data):.3f}]")
        
        # All-NaN / near-all-NaN array: abort instead of proceeding to fit
        # scalers and train on a dead array.
        n_total = data.size
        n_nan = np.sum(np.isnan(data))
        if n_nan == n_total:
            raise ValueError(f"{name} is completely NaN — cannot continue.")
        elif n_nan > 0.95 * n_total:
            raise ValueError(f"{name} is >95% NaN ({n_nan}/{n_total}) — cannot continue.")

    num_low_vars = X_train.shape[-1]  # Number of low-res channels
    num_high_vars = y_train.shape[-1]  # Number of high-res channels
    
    if not isinstance(scaler_low, (list, tuple)) or len(scaler_low) != num_low_vars:
        raise ValueError(
            f"Expected scaler_low to be list/tuple with {num_low_vars} elements, "
            f"got {type(scaler_low)} with length {len(scaler_low) if isinstance(scaler_low, (list, tuple)) else 'N/A'}"
        )
    
    if not isinstance(scaler_high, (list, tuple)) or len(scaler_high) != num_high_vars:
        raise ValueError(
            f"Expected scaler_high to be list/tuple with {num_high_vars} elements, "
            f"got {type(scaler_high)} with length {len(scaler_high) if isinstance(scaler_high, (list, tuple)) else 'N/A'}"
        )
    
    # Extract scalers for each variable
    scaler_low_t2m = scaler_low[0]
    scaler_low_aux_list = scaler_low[1:]  # All auxiliary scalers
    scaler_high_t2m = scaler_high[0]
    scaler_high_aux_list = scaler_high[1:] if len(scaler_high) > 1 else []  # Auxiliary scalers if available

    scaler_stats_path = os.path.join(OUTPUT_DIR, "scaler_statistics.npz")

    # Determine which attributes to compare based on the actual scaler type.
    # StandardScaler exposes .mean_/.var_; MinMaxScaler exposes .data_min_/
    # .data_max_ instead and has no .mean_/.var_ at all. Accessing .mean_/
    # .var_ unconditionally would raise an opaque AttributeError whenever
    # scaler_type='minmax' is used (see data/normalization.py).
    if hasattr(scaler_low_t2m, 'mean_') and hasattr(scaler_high_t2m, 'mean_'):
        scaler_kind = 'standard'
        low_stat1, low_stat2 = scaler_low_t2m.mean_, scaler_low_t2m.var_
        high_stat1, high_stat2 = scaler_high_t2m.mean_, scaler_high_t2m.var_
    elif hasattr(scaler_low_t2m, 'data_min_') and hasattr(scaler_high_t2m, 'data_min_'):
        scaler_kind = 'minmax'
        low_stat1, low_stat2 = scaler_low_t2m.data_min_, scaler_low_t2m.data_max_
        high_stat1, high_stat2 = scaler_high_t2m.data_min_, scaler_high_t2m.data_max_
    else:
        raise TypeError(
            f"Unsupported scaler type(s) for drift check: "
            f"scaler_low_t2m={type(scaler_low_t2m).__name__}, "
            f"scaler_high_t2m={type(scaler_high_t2m).__name__}. "
            "Expected StandardScaler (.mean_/.var_) or MinMaxScaler (.data_min_/.data_max_)."
        )

    # Compare against a PRIOR run's saved reference BEFORE overwriting it.
    # Previously the current run's stats were written to scaler_stats_path
    # and then immediately read back from that same freshly-written file,
    # so the comparison always matched itself and could never detect real
    # drift between separate runs.
    if os.path.exists(scaler_stats_path):
        saved_stats = np.load(scaler_stats_path)
        saved_kind = str(saved_stats['scaler_kind']) if 'scaler_kind' in saved_stats.files else 'standard'
        if saved_kind != scaler_kind:
            print(f"⚠️  WARNING: Reference scaler type ('{saved_kind}') differs from current run ('{scaler_kind}'); skipping numeric drift comparison.")
        elif 'scaler_high_t2m_stat1' in saved_stats.files:
            if not np.allclose(saved_stats['scaler_high_t2m_stat1'], high_stat1):
                print("⚠️  WARNING: Scaler statistics changed between runs!")
            else:
                print("✓ Scaler statistics consistent with the previous run.")
        else:
            print("⚠️  WARNING: Existing scaler reference file has an unexpected format; skipping drift comparison.")
    else:
        print(f"No prior scaler reference found at {scaler_stats_path}; this run's stats become the new reference.")

    # Only now write/overwrite the reference file with the current run's stats.
    np.savez(
        scaler_stats_path,
        scaler_kind=scaler_kind,
        scaler_low_t2m_stat1=low_stat1,
        scaler_low_t2m_stat2=low_stat2,
        scaler_high_t2m_stat1=high_stat1,
        scaler_high_t2m_stat2=high_stat2,
    )
    print(f"Scaler statistics saved to {scaler_stats_path}")
    
    print(f"✓ Scalers extracted:")
    print(f"  Low res: {num_low_vars} channels (t2m + {len(scaler_low_aux_list)} auxiliary variables)")
    print(f"  High res: {num_high_vars} channels (t2m + {len(scaler_high_aux_list)} auxiliary variables)")

    return num_low_vars, num_high_vars, scaler_low_t2m, scaler_low_aux_list, scaler_high_t2m, scaler_high_aux_list