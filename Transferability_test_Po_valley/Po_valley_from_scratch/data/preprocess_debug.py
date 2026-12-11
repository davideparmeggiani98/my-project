def preprocess_debug(X_low, X_high, all_vars, ERA5, metadata, MER):
    print(f"✓ Paired data shapes: X_low{X_low.shape}, X_high{X_high.shape}")
    if X_low.shape[-1] != len(all_vars):
        print(f"  ⚠️  WARNING: Expected {len(all_vars)} channels but got {X_low.shape[-1]}")

    # Get valid_time for splitting
    times_all = metadata.get('valid_times', ERA5.valid_time.values)

    if len(times_all) != X_low.shape[0]:
        raise ValueError(
            f"Time mismatch! {len(times_all)} timestamps but {X_low.shape[0]} samples."
        )

    print(f"✓ Time alignment verified: {len(times_all)} samples")
    # Get spatial coordinates
    lats = MER.latitude.values
    lons = MER.longitude.values
    print(f"✓ Spatial grid: {len(lats)} lats * {len(lons)} lons = {len(lats)*len(lons)} points")

    return times_all, lats, lons

def handle_duplicates(da, name, method):
    """Handle duplicate timestamps in a DataArray."""
    if da.get_index('valid_time').duplicated().any():
        n_duplicates = da.get_index('valid_time').duplicated().sum()
        print(f"  Found {n_duplicates} duplicate timestamps in {name} data.")

        if method == 'average':
            print(f"  Taking average of duplicates in {name} data...")
            return da.groupby('valid_time').mean()
        elif method == 'first':
            print(f"  Keeping first occurrence of duplicates in {name} data...")
            return da.groupby('valid_time').first()
        elif method == 'last':
            print(f"  Keeping last occurrence of duplicates in {name} data...")
            return da.groupby('valid_time').last()
        elif method == 'expand':
            print(f"  WARNING: 'expand' method may cause issues with time indexing!")
            print(f"  Expanding duplicates as separate samples in {name} data...")
            # Add a duplicate index to make timestamps unique
            times = da['valid_time'].values
            
            # Create new coordinate for duplicate index
            dup_indices = []
            for time_val in times:
                count_so_far = sum(t == time_val for t in times[:len(dup_indices)])
                dup_indices.append(count_so_far)

            # Create multi-index with time and duplicate number
            da = da.assign_coords(duplicate_idx=('valid_time', dup_indices))
            return da.set_index({'valid_time': ['valid_time', 'duplicate_idx']})
        elif method == 'error':
            raise ValueError(f"Duplicate timestamps found in {name} data. Please choose a different duplicate_handling method.")
        else:
            raise ValueError("duplicate_handling must be 'average', 'first', 'last', 'expand', or 'error'")
    else:
        print(f"  ✓ No duplicate timestamps found in {name} data.")
        return da