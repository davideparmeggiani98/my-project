import numpy as np

def debug_duplicate_times(times, ds_like=None, max_show=5):
    """
    Debug function to identify and display duplicate timestamps.
    """
    unique_times, counts = np.unique(times, return_counts=True)
    duplicate_times = unique_times[counts > 1] #Boolean indexing! You use the information from the second array

    print(f"Total time steps: {len(times)}")
    print(f"Unique time steps: {len(unique_times)}")
    print(f"Duplicate time steps: {len(duplicate_times)}")

    if duplicate_times.size > 0 and ds_like is not None: 
        print("\nInspecting a few duplicate timestamps (shapes only):")
        for dt in duplicate_times[:max_show]:
            sel = ds_like.sel(valid_time=dt)
            try:
                shape = sel.shape
            except Exception:
                shape = "n/a"
            print(f"Duplicate time: {np.datetime_as_string(dt, unit='s')} shape={shape}")