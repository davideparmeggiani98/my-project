import xarray as xr
import pandas as pd
from datetime import datetime, timedelta
import os
import glob

# Define the conversion function
def wrf_xtime_to_datetime(xtime_array):
    datetimes = []
    for val in xtime_array:
        date_str = str(int(val))
        frac_day = val - int(val)
        total_seconds = round(frac_day * 24 * 3600) # An hour becomes 3600.0288 s
        hours = total_seconds // 3600 # to round seconds in 3600s
        minutes = (total_seconds % 3600) // 60
        seconds = total_seconds % 60
        
        base_date = datetime.strptime(date_str, "%Y%m%d")
        full_date = base_date + timedelta(hours=hours, minutes=minutes, seconds=seconds)
        datetimes.append(full_date)
    return pd.to_datetime(datetimes)

# Function to process a single file
def process_merida_file(filepath):
    print(f"Processing: {filepath}")
    
    # Open dataset
    ds = xr.open_dataset(filepath)
    
    # Check if this file already has 'Times' variable or has been processed
    if 'Times' in ds.variables or 'Times' in ds.dims:
        # File needs processing
        ds = ds.rename({'Times': 'XTIME'})
        
        # Convert time
        xtime_converted = wrf_xtime_to_datetime(ds['XTIME'].values)
        
        # Assign new time coordinate
        ds = ds.assign_coords(time=("XTIME", xtime_converted))
        
        # Swap dimensions
        ds = ds.swap_dims({"XTIME": "time"}) #It changes the XTIME dimension with time coordinate
        
        # Clean up
        ds = ds.drop_vars("XTIME")
        ds = ds.rename({'time': 'XTIME'})
    else:
        print(f"  File already processed, skipping time conversion")
    
    # Fix conflicting FillValue and missing_value
    for var_name in ds.data_vars:
        if 't2m' in var_name or True:  # Apply to all variables
            # Remove conflicting attributes
            if '_FillValue' in ds[var_name].attrs and 'missing_value' in ds[var_name].attrs: # if you 
                print(f"  Fixing conflicting attributes in {var_name}")
                # Keep _FillValue, remove missing_value
                del ds[var_name].attrs['missing_value']
    
    return ds

# SPECIFY THE FILES - MAKE SURE THESE ARE THE ORIGINAL FILES (not the processed ones)
from paths import DATA_DIR
folder_path = os.path.join(DATA_DIR, 'MERIDA', 'raw')   # monthly files of download_MERIDA_T2.sh

all_files = sorted(glob.glob(os.path.join(folder_path, 'MERIDA_HRES_T2_*.nc')))
# two_files = [f for f in all_files if not f.endswith('_.nc')][:2]

print(f"Processing {len(all_files)} files:")
for f in all_files:
    print(f"  {f}")

# Process the two files
processed_datasets = []
for file in all_files:
    try:
        ds = process_merida_file(file)
        processed_datasets.append(ds)
    except Exception as e:
        print(f"Error processing {file}: {e}")
        import traceback
        traceback.print_exc()

# Merge datasets
if processed_datasets:
    print("\nMerging datasets...")
    merged_ds = xr.concat(processed_datasets, dim='XTIME')
    
    # Sort by time
    merged_ds = merged_ds.sortby('XTIME')
    
    print(f"Merged dataset time range: {merged_ds.XTIME.values[0]} to {merged_ds.XTIME.values[-1]}")
    print(f"Total time steps: {len(merged_ds.XTIME)}")
    print(f"First few timestamps:\n{merged_ds.XTIME.values[:5]}")
    print(f"Last few timestamps:\n{merged_ds.XTIME.values[-5:]}")
    
    # Fix encoding for the merged dataset
    # Remove problematic encoding
    for var in merged_ds.variables:
        if 'missing_value' in merged_ds[var].encoding:
            del merged_ds[var].encoding['missing_value']
    
    # Save merged dataset
    output_path = os.path.join(DATA_DIR, 'MERIDA', 'MERIDA_HRES_T2_1986_2024.nc')
    print(f"\nSaving to: {output_path}")
    
    encoding = {
        'XTIME': {
            'units': 'hours since 1986-06-01 00:00:00',
            'calendar': 'proleptic_gregorian'
        }
    }
    
    merged_ds.to_netcdf(output_path, engine='netcdf4', encoding=encoding)
    print("Done!")
else:
    print("No datasets were successfully processed!")