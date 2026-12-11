import numpy as np
from data.preprocess_debug import handle_duplicates

# Mirrors data/preprocess.py's prepare_paired_dataarrays_for_srdrnn, except
# Step "FILTER BAD VALUES" below never deletes a timestep: a bad/NaN pixel
# stays in X_low/X_high exactly as it was, and is instead recorded in a
# per-pixel boolean mask so it can be queried later (e.g. bad_pixel_mask_high
# [t, :, :, 1] for the LST channel of timestep t). See data/preprocess.py's
# whole-timestep drop (np.any(..., axis=(1,2,3)) then np.delete) for the
# original behavior this intentionally does NOT reproduce.


def prepare_paired_dataarrays_keep_all(da_low_res, da_high_res, duplicate_handling='average',
                                        verbose=True):
    """
    Same alignment/thresholding as prepare_paired_dataarrays_for_srdrnn, but
    every shared timestep is kept -- bad pixels are flagged, not deleted.
    """

    print("\nPREPARING PAIRED DATAARRAYS (keep-all variant, no timestep drop)\n")

    print("\n Checking for duplicate timestamps...")
    da_low_res_processed = handle_duplicates(da_low_res, "low resolution", duplicate_handling)
    da_high_res_processed = handle_duplicates(da_high_res, "high resolution", duplicate_handling)

    print("\nAligning timestamps...")
    low_res_times = da_low_res_processed['valid_time'].values
    high_res_times = da_high_res_processed['valid_time'].values

    shared_times = np.intersect1d(low_res_times, high_res_times)

    if len(shared_times) == 0:
        raise ValueError(
            "No shared timestamps found between low and high resolution data after handling duplicates. "
            f"Low res: {len(low_res_times)} times, High res: {len(high_res_times)} times"
        )

    print(f"  ✓ Found {len(shared_times)} shared timestamps")
    print(f"    Low res had: {len(low_res_times)} times")
    print(f"    High res had: {len(high_res_times)} times")
    print(f"    Overlap: {len(shared_times)/max(len(low_res_times), len(high_res_times))*100:.1f}%")

    da_low_res_aligned = da_low_res_processed.sel(valid_time=shared_times)
    da_high_res_aligned = da_high_res_processed.sel(valid_time=shared_times)

    valid_times = shared_times.copy()

    print("\nConverting to numpy arrays...")
    X_low = da_low_res_aligned.values   # (time, lat, lon, channels)
    X_high = da_high_res_aligned.values

    print(f"  Shapes: X_low={X_low.shape}, X_high={X_high.shape}")

    # FLAG BAD VALUES (CHANNEL-SPECIFIC) -- same thresholds as preprocess.py,
    # but only ever written into a mask, never used to drop a timestep.
    channel_thresholds = {
        0: 273,   # t2m
        1: 273,   # LST
    }
    expected_channels = ['t2m', 'LST']
    n_channels = X_high.shape[-1]

    if n_channels != len(expected_channels):
        print(f"  ⚠️  WARNING: Expected {len(expected_channels)} channels but got {n_channels}!")

    print(f"\nFlagging bad values (channel-specific thresholds, nothing dropped)...")
    bad_pixel_mask_high = np.zeros(X_high.shape, dtype=bool)
    bad_pixel_mask_low = np.zeros(X_low.shape, dtype=bool)

    for ch, threshold in channel_thresholds.items():
        if ch >= n_channels:
            continue
        ch_name = expected_channels[ch] if ch < len(expected_channels) else f"channel_{ch}"

        # NaN comparisons are always False under IEEE754, so `< threshold` alone
        # would let NaN pass through unflagged -- treat NaN as bad explicitly.
        bad_high = (X_high[..., ch] < threshold) | np.isnan(X_high[..., ch])
        bad_low = (X_low[..., ch] < threshold) | np.isnan(X_low[..., ch])
        bad_pixel_mask_high[..., ch] = bad_high
        bad_pixel_mask_low[..., ch] = bad_low

        print(f"    Ch{ch} ({ch_name}) high-res: {bad_high.sum():,} bad px / {bad_high.size:,} "
              f"({100*bad_high.sum()/bad_high.size:.2f}%)")
        print(f"    Ch{ch} ({ch_name}) low-res:  {bad_low.sum():,} bad px / {bad_low.size:,} "
              f"({100*bad_low.sum()/bad_low.size:.2f}%)")

    # Actually apply the flags: turn every bad pixel into a real NaN, not just
    # a metadata note. Without this, a bad-but-non-NaN value (e.g. a literal
    # 0.0 K fill/sentinel from the regrid, which is < threshold but not NaN)
    # sails straight through normalization.py's NaN-only scaler-fit filter
    # and nan_masking.py's np.isnan-based mask -- silently standardized and
    # trained on as if it were a real ~-63 sigma observation.
    n_newly_nanned_high = int((bad_pixel_mask_high & ~np.isnan(X_high)).sum())
    n_newly_nanned_low = int((bad_pixel_mask_low & ~np.isnan(X_low)).sum())
    X_high[bad_pixel_mask_high] = np.nan
    X_low[bad_pixel_mask_low] = np.nan
    if n_newly_nanned_high or n_newly_nanned_low:
        print(f"\n  Converted {n_newly_nanned_high:,} non-NaN bad (sub-threshold) high-res "
              f"pixels and {n_newly_nanned_low:,} low-res pixels to NaN "
              f"(these were previously invisible to normalization/nan_masking).")

    # Per-timestep bad-pixel share, per channel -- this is what preprocess.py
    # collapses to a single True/False-per-timestep before deleting the row.
    # Here it's kept as a queryable number instead.
    pct_bad_per_timestep_high = 100 * bad_pixel_mask_high.mean(axis=(1, 2))   # (n_time, n_channels)
    pct_bad_per_timestep_low = 100 * bad_pixel_mask_low.mean(axis=(1, 2))

    # For reference only: how many timesteps the ORIGINAL whole-timestep-drop
    # filter would have removed, so the two approaches stay comparable.
    would_drop_high = np.any(bad_pixel_mask_high, axis=(1, 2, 3))
    would_drop_low = np.any(bad_pixel_mask_low, axis=(1, 2, 3))
    would_drop = would_drop_high | would_drop_low
    print(f"\n  (For comparison: the original whole-timestep filter would have dropped "
          f"{would_drop.sum():,} / {len(would_drop):,} timesteps = "
          f"{100*would_drop.sum()/len(would_drop):.1f}%. None dropped here.)")

    n_nan_high = np.isnan(X_high).sum()
    n_nan_low = np.isnan(X_low).sum()
    print(f"\n  X_high NaN: {n_nan_high:,} / {X_high.size:,} ({100*n_nan_high/X_high.size:.2f}%)")
    print(f"  X_low  NaN: {n_nan_low:,} / {X_low.size:,} ({100*n_nan_low/X_low.size:.2f}%)")
    print(f"  Final shapes (unchanged from input): X_low={X_low.shape}, X_high={X_high.shape}")

    upscale_factor_lat = X_high.shape[1] / X_low.shape[1]
    upscale_factor_lon = X_high.shape[2] / X_low.shape[2]
    if not np.isclose(upscale_factor_lat, upscale_factor_lon, atol=0.01):
        print(f"  [WARNING] Anisotropic upscale factor: lat={upscale_factor_lat:.3f} vs lon={upscale_factor_lon:.3f}")
    upscale_factor = upscale_factor_lat

    metadata = {
        'n_snapshots': X_low.shape[0],
        'low_res_spatial_dims': X_low.shape[1:3],
        'high_res_spatial_dims': X_high.shape[1:3],
        'upscale_factor': upscale_factor,
        'n_channels': X_low.shape[-1],

        'valid_times': valid_times,
        'time_range': (str(valid_times[0]), str(valid_times[-1])),
        'n_times_original': len(shared_times),
        'n_times_kept': X_low.shape[0],
        'n_times_that_original_filter_would_drop': int(would_drop.sum()),

        'low_res_range': (float(np.nanmin(X_low)), float(np.nanmax(X_low))),
        'high_res_range': (float(np.nanmin(X_high)), float(np.nanmax(X_high))),
        'low_res_range_per_channel': [(float(np.nanmin(X_low[..., i])), float(np.nanmax(X_low[..., i])))
                                       for i in range(X_low.shape[-1])],
        'high_res_range_per_channel': [(float(np.nanmin(X_high[..., i])), float(np.nanmax(X_high[..., i])))
                                        for i in range(X_high.shape[-1])],

        # Queryable invalid-pixel info -- this is the point of this variant.
        'bad_pixel_mask_high': bad_pixel_mask_high,     # (time, lat, lon, channel) bool
        'bad_pixel_mask_low': bad_pixel_mask_low,
        'pct_bad_per_timestep_high': pct_bad_per_timestep_high,  # (time, channel)
        'pct_bad_per_timestep_low': pct_bad_per_timestep_low,
        'channel_names': expected_channels,

        'duplicate_handling': duplicate_handling,
    }

    assert X_low.shape[0] == X_high.shape[0]
    assert len(valid_times) == X_low.shape[0]

    return X_low, X_high, metadata
