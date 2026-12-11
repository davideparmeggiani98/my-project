import numpy as np
import pandas as pd

def temporal_split_by_year(valid_time_values, train_years, val_years, test_years):
    """
    Split data by year to avoid temporal leakage.
    """
    # Guard against overlapping year lists: each split mask below is computed
    # independently via np.isin, so an overlapping year would silently end up
    # in more than one split (temporal leakage) with no error.
    train_set, val_set, test_set = set(train_years), set(val_years), set(test_years)
    overlap_train_val = train_set & val_set
    overlap_train_test = train_set & test_set
    overlap_val_test = val_set & test_set
    if overlap_train_val or overlap_train_test or overlap_val_test:
        raise ValueError(
            "train_years/val_years/test_years must be disjoint to avoid temporal "
            f"leakage. Overlaps found - train∩val: {sorted(overlap_train_val)}, "
            f"train∩test: {sorted(overlap_train_test)}, "
            f"val∩test: {sorted(overlap_val_test)}"
        )

    # Convert datetime64 to pandas DatetimeIndex for easier year extraction
    times = pd.DatetimeIndex(valid_time_values)
    years = times.year.values # years are now Numpy Array!
    
    # Create Boolean masks
    train_mask = np.isin(years, train_years)
    val_mask = np.isin(years, val_years)
    test_mask = np.isin(years, test_years)

    # Coverage check: the three masks are built independently, so any timestamp
    # whose year is in none of train/val/test is silently excluded from every
    # split -- real (and easy to miss) data loss.
    covered = train_mask | val_mask | test_mask
    if not covered.all():
        n_dropped = int((~covered).sum())
        dropped_years = sorted(set(years[~covered].tolist()))
        print(f"  ⚠️  {n_dropped} sample(s) in year(s) {dropped_years} fall in no "
              f"split (train/val/test) and are dropped")

    # Get indices
    train_idx = np.where(train_mask)[0] #np.where creates a tuple, so to get the array with True index you need to extract with [0]
    val_idx = np.where(val_mask)[0]
    test_idx = np.where(test_mask)[0]

    return train_idx, val_idx, test_idx


def print_split_info(train_idx, val_idx, test_idx, valid_time_values):
    """Print detailed information about the data split."""
    years = np.array([np.datetime64(t, 'Y').astype(int) + 1970 
                      for t in valid_time_values])
    
    print("\n" + "="*60)
    print("DATA SPLIT INFORMATION")
    print("="*60)
    
    total = len(valid_time_values)
    
    for name, idx in [("TRAIN", train_idx), ("VAL", val_idx), ("TEST", test_idx)]:
        years_in_split = np.unique(years[idx])
        print(f"\n{name} SET:")
        print(f"  Samples: {len(idx):,} ({len(idx)/total*100:.1f}%)")
        print(f"  Years: {years_in_split.tolist()}")
        print(f"  Date range: {valid_time_values[idx].min()} to {valid_time_values[idx].max()}")
        
        # Check monthly distribution
        months = np.array([np.datetime64(t, 'M').astype(int) % 12 + 1 
                          for t in valid_time_values[idx]])
        unique_months = np.unique(months)
        print(f"  Months present: {unique_months.tolist()}")
    
    print("\n" + "="*60 + "\n")


def validate_data_shapes(X_train, X_val, X_test, y_train, y_val, y_test, name="data"):
    """Validate that all data shapes are consistent."""
    print(f"\n[VALIDATION] Checking {name} shapes...")

    # Check train/val/test have same dimensions except first
    # (explicit checks instead of `assert` so these invariants cannot be
    # silently stripped out when Python is run with -O / PYTHONOPTIMIZE)
    if not (X_train.shape[1:] == X_val.shape[1:] == X_test.shape[1:]):
        raise ValueError(
            f"Input shape mismatch: train{X_train.shape[1:]}, val{X_val.shape[1:]}, test{X_test.shape[1:]}"
        )

    if not (y_train.shape[1:] == y_val.shape[1:] == y_test.shape[1:]):
        raise ValueError(
            f"Output shape mismatch: train{y_train.shape[1:]}, val{y_val.shape[1:]}, test{y_test.shape[1:]}"
        )

    # Check no empty datasets
    if not (X_train.shape[0] > 0 and y_train.shape[0] > 0):
        raise ValueError("Training set is empty!")
    if not (X_val.shape[0] > 0 and y_val.shape[0] > 0):
        raise ValueError("Validation set is empty!")
    if not (X_test.shape[0] > 0 and y_test.shape[0] > 0):
        raise ValueError("Test set is empty!")
    
    print(f"✓ All shapes valid:")
    print(f"  Train: X{X_train.shape}, y{y_train.shape}")
    print(f"  Val:   X{X_val.shape}, y{y_val.shape}")
    print(f"  Test:  X{X_test.shape}, y{y_test.shape}")