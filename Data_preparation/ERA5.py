### LIBRARIES ###
import cdsapi
import xarray as xr
import os
import zipfile
import sys

### INPUT DEFINITIONS ###

start_y =1986
start_e = 2021
start = 6
end = 9
from paths import DATA_DIR
# Requires a Copernicus CDS account and ~/.cdsapirc (https://cds.climate.copernicus.eu/how-to-api)
DATADIR = os.path.join(DATA_DIR, 'ERA5_data')
os.makedirs(DATADIR, exist_ok=True)

### FUNCTIONS ###

def Scarica_dati():
    for year in range(start_y, start_e):
        for month in range(start, end):
            dataset = "reanalysis-era5-land"
            request = {
                "variable": [
                    #"2m_dewpoint_temperature",
                    "2m_temperature",
                    "skin_temperature",
                    "forecast_albedo",
                    #"surface_net_solar_radiation",
                    #"surface_solar_radiation_downwards",
                    #"10m_u_component_of_wind",
                    #"10m_v_component_of_wind",
                    #"total_precipitation",
                    #"high_vegetation_cover",
                    #"low_vegetation_cover",
                ],
                "year": year,
                "month": month,
                "day": [
                    "01", "02", "03",
                    "04", "05", "06",
                    "07", "08", "09",
                    "10", "11", "12",
                    "13", "14", "15",
                    "16", "17", "18",
                    "19", "20", "21",
                    "22", "23", "24",
                    "25", "26", "27",
                    "28", "29", "30"
                ],
                "time": [
                    "00:00", "01:00", "02:00",
                    "03:00", "04:00", "05:00",
                    "06:00", "18:00","19:00", "20:00",
                    "21:00", "22:00", "23:00"
                ],
                "data_format": "netcdf",
                "download_format": "unarchived",
                "area": [46.0, 6.0, 43.0, 13.6]
            }

            client = cdsapi.Client()
            out_name = os.path.join(DATADIR, f'ERA5_Data_{year}_{month:02d}.nc')
            # download to a clearly named file (zero-padded month)
            client.retrieve(dataset, request).download(out_name)

            # Some CDS responses are zipped archives (even when named .nc).
            # If the downloaded file is a zip, extract the first .nc member
            # and replace the archive with the extracted file for consistency.
            try:
                if zipfile.is_zipfile(out_name):
                    with zipfile.ZipFile(out_name, 'r') as z:
                        # find first .nc inside
                        nc_members = [n for n in z.namelist() if n.lower().endswith('.nc')]
                        if nc_members:
                            member = nc_members[0]
                            tmp_extracted = out_name + '.extracted'
                            with z.open(member) as src, open(tmp_extracted, 'wb') as dst:
                                dst.write(src.read())
                            os.replace(tmp_extracted, out_name)
                            print(f"Extracted {member} into {out_name}")
                        else:
                            print(f"Warning: zip {out_name} contains no .nc members")
            except Exception as e:
                print(f"Warning while handling downloaded archive {out_name}: {e}")
            
### CODE ###

Scarica_dati()

ERA5 = []

for year in range(start_y, start_e):
    for month in range(start, end):
        fname = os.path.join(DATADIR, f'ERA5_Data_{year}_{month:02d}.nc')
        if not os.path.exists(fname):
            print(f"Warning: file not found, skipping: {fname}")
            continue
        try:
            data = xr.open_dataset(fname, engine='netcdf4')
            ERA5.append(data)
            print(f"Opened: {os.path.basename(fname)}")
        except Exception as e:
            print(f"Error opening {fname}: {e}")
            continue

if len(ERA5) == 0:
    raise RuntimeError('No ERA5 files were opened; aborting concat')

ERA5 = xr.concat(ERA5, dim='valid_time')
ERA5 = ERA5.rename({'fal':'albedo'})
outpath = os.path.join(DATADIR, f'ERA5_{start_y}_{start_e}_{start}_{end}.nc')
ERA5.to_netcdf(outpath)
print(ERA5)
