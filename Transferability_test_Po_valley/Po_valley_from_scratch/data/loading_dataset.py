import xarray as xr
from config import ERA5_PATH, MERIDA_PATH
from data.duplicate import debug_duplicate_times

# Dimensions we expect to survive into the paired arrays. Anything else
# (expver, number, nbnds, ...) must be a droppable singleton, otherwise the
# transpose below fails with a cryptic "permutation of all dimensions" error.
_EXPECTED_DIMS = ("valid_time", "latitude", "longitude", "variable")


def _time_coord(ds):
    """CDS downloads use 'valid_time'; older/native files use 'time'."""
    for name in ("valid_time", "time"):
        if name in ds.coords or name in ds.dims:
            return name
    raise KeyError(f"No 'valid_time'/'time' coordinate found; coords: {list(ds.coords)}")


def _check_requested_vars(ds, all_vars, label):
    missing = [v for v in all_vars if v not in ds.data_vars]
    if missing:
        raise KeyError(
            f"{label} is missing requested variable(s) {missing}. "
            f"Available: {list(ds.data_vars.keys())}"
        )


def _collapse_extra_dims(da, label):
    """Drop singleton dims not in _EXPECTED_DIMS; raise on real extras."""
    for d in [d for d in da.dims if d not in _EXPECTED_DIMS]:
        if da.sizes[d] == 1:
            da = da.isel({d: 0}, drop=True)
            print(f"  {label}: dropped singleton dimension '{d}'")
        else:
            raise ValueError(
                f"{label} has an unexpected non-singleton dimension '{d}' "
                f"(size {da.sizes[d]}). If this is ERA5 'expver', merge the "
                f"slices first, e.g. ds.sel(expver=1).fillna(ds.sel(expver=5))."
            )
    return da


def loading_dataset(all_vars):
    all_vars = list(all_vars)

    try:
        ERA5 = xr.open_dataset(ERA5_PATH)
        #print(f"\nERA5 dataset:\n", ERA5)
        #ERA5 = ERA5.drop_vars('spatial_ref')
        #ERA5 = ERA5.rename({'y' : 'latitude', 'x' : 'longitude'})
        print(f"✓ Loaded ERA5: {ERA5_PATH}")
    except (FileNotFoundError, OSError) as e:
        raise FileNotFoundError(f"ERA5 file could not be opened: {ERA5_PATH} ({e})")

    try:
        MER = xr.open_dataset(MERIDA_PATH)
        #print("\nMERIDA dataset:\n", MER)
        #MER = MER.drop_vars('spatial_ref')
        # Rename only if the file still uses projected x/y names; the "fixed"
        # MERIDA files may already carry latitude/longitude, and an
        # unconditional rename then raises ValueError.
        rename_map = {k: v for k, v in {"y": "latitude", "x": "longitude"}.items()
                      if k in MER.dims or k in MER.coords}
        if rename_map:
            MER = MER.rename(rename_map)
        #print(f"✓ Loaded MERIDA: {MERIDA_PATH}")
    except (FileNotFoundError, OSError) as e:
        raise FileNotFoundError(f"MERIDA file could not be opened: {MERIDA_PATH} ({e})")

    # Check duplicates on BOTH sides — a duplicate/overlapping timestamp on the
    # low-res side corrupts the pairing in the next step just as badly.
    print("\nChecking for duplicate timestamps...")
    print("  ERA5:")
    debug_duplicate_times(ERA5[_time_coord(ERA5)].values, ds_like=ERA5)
    print("  MERIDA:")
    debug_duplicate_times(MER[_time_coord(MER)].values, ds_like=MER)

    # DEBUG: Check which variables actually exist in each dataset — then guard,
    # BEFORE the selection below turns a missing var into a bare KeyError.
    print("\n[VARIABLE AVAILABILITY CHECK]")
    print(f"  ERA5 available variables: {list(ERA5.data_vars.keys())}")
    print(f"  MER available variables: {list(MER.data_vars.keys())}")
    print(f"  Requested variables: {all_vars}")
    _check_requested_vars(ERA5, all_vars, "ERA5")
    _check_requested_vars(MER, all_vars, "MERIDA")

    # Latitude orientation must match, otherwise the paired low/high arrays end
    # up vertically flipped relative to each other — no crash, just poor skill
    # that is very hard to trace back to here.
    print("\n[LATITUDE ORIENTATION CHECK]")
    era5_lat, mer_lat = ERA5["latitude"].values, MER["latitude"].values
    era5_desc = era5_lat[0] > era5_lat[-1]
    mer_desc = mer_lat[0] > mer_lat[-1]
    print(f"  ERA5 latitude[0,-1] = [{era5_lat[0]:.4f}, {era5_lat[-1]:.4f}]  "
          f"({'descending' if era5_desc else 'ascending'})")
    print(f"  MER  latitude[0,-1] = [{mer_lat[0]:.4f}, {mer_lat[-1]:.4f}]  "
          f"({'descending' if mer_desc else 'ascending'})")
    if era5_desc != mer_desc:
        raise ValueError(
            "ERA5 and MERIDA latitude axes run in opposite directions; reindex "
            "one (e.g. ds.reindex(latitude=ds.latitude[::-1])) before pairing."
        )

    ERA5 = _collapse_extra_dims(ERA5[all_vars].to_array(), "ERA5")
    MER = _collapse_extra_dims(MER[all_vars].to_array(), "MERIDA")
    ERA5 = ERA5.transpose("valid_time", "latitude", "longitude", "variable")
    MER = MER.transpose("valid_time", "latitude", "longitude", "variable")

    print(f"\n[VARIABLE ORDER VERIFICATION]")
    print(f"  Requested order: {all_vars}")
    print(f"  ERA5 shape: {ERA5.shape}")
    print(f"  MER shape: {MER.shape}")
    print(f"  ERA5 variable order: {list(ERA5.coords['variable'].values)}")
    print(f"  MER variable order: {list(MER.coords['variable'].values)}")

    # Downstream channel indexing is hard-coded (0 = t2m, 1 = LST, ...), so a
    # silent reordering here would swap channels everywhere.
    assert list(ERA5.coords["variable"].values) == all_vars, \
        f"ERA5 variable order {list(ERA5.coords['variable'].values)} != {all_vars}"
    assert list(MER.coords["variable"].values) == all_vars, \
        f"MER variable order {list(MER.coords['variable'].values)} != {all_vars}"

    return ERA5, MER
