"""
utils/station_bias_correction.py
─────────────────────────────────────────────────────────────────────────────
Bias-correct the SRDRN t2m predictions against ARPA Lombardia ground stations
(option A: at the station cells only, no gridded product).

Why the stations and not MERIDA: MERIDA HRES is the model's training target,
and it nudges its own 2 m temperature towards SYNOP reports every 3 h. The
ARPA regional stations are independent of it, so they say how far the
downscaled field is from a real thermometer — including whatever bias SRDRN
inherited from MERIDA.

What it does
------------
1. Reads the raw ARPA CSVs (`Id Sensore,Data-Ora, Medio`, solar time UTC+1,
   -999 = missing) and quality-controls them: physical range, sensor
   placeholders (-30.0 / -42.0), isolated spikes.
2. Converts to UTC and builds, for every prediction timestep, a value centred
   on it. ARPA's "Medio" is the mean over the interval ENDING at the stamp, so
   the records at t and at the next stamp are averaged: that window is centred
   on t and has no half-step lag. Mixed resolutions (10-min, 30-min, hourly)
   are handled per timestamp, so the 2011-2013 hourly period is treated
   correctly.
3. Matches each station to the grid cell containing it and pairs it with the
   SRDRN prediction and the MERIDA target for that cell.
4. Quantile-maps the predictions per station and UTC hour with
   LEAVE-ONE-YEAR-OUT fitting: the mapping applied to a year is fit on all the
   OTHER years, so no year is corrected with its own observations.

The correction is the same empirical quantile mapping as utils.quantile_mapping
(matched quantiles, linear interpolation, constant correction beyond the
fitted range) — `_map_block` and `distribution_scores` are imported from there
rather than reimplemented.

Outputs, in <out_dir> (default station_data/station_bias_correction/)
    station_pairs.csv.gz        every paired timestep: station, MERIDA, raw and
                                corrected predictions
    scores_overall.csv          RMSE/MAE/bias/std ratio/P98 vs the stations
    scores_by_station.csv       the same per station
    qc_report.csv               per station: rows read, QC drops, coverage

Usage
-----
    python -m utils.station_bias_correction
    python -m utils.station_bias_correction --n_quantiles 50 --no_by_hour
─────────────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
import xarray as xr

from utils.quantile_mapping import _map_block, distribution_scores
from utils.spatial_metric_maps import _load_field

_PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_STATION_DIR = os.path.join(_PROJECT_DIR, "station_data")

DEFAULT_RAW_DIR = os.path.join(_STATION_DIR, "arpa_lombardia", "raw")
DEFAULT_INVENTORY = os.path.join(_STATION_DIR, "arpa_lombardia_temperature_sensors_in_domain.csv")
DEFAULT_OUT_DIR = os.path.join(_STATION_DIR, "station_bias_correction")

# Prediction files paired with the stations: name -> (filename, label)
PRED_SOURCES = {
    "det": ("predictions_test_temporal.nc", "predictions_val_temporal.nc", "SRDRN deterministic"),
    "mc":  ("predictions_test_mc_mean.nc",  "predictions_val_mc_mean.nc",  "SRDRN MC-Dropout mean"),
}
OBS_SOURCES = ("X_high_test_temporal.nc", "X_high_val_temporal.nc")

# Quality control. The raw series spans whole years, so the plausibility range
# for it is the annual one for the Po valley; the tighter range applies to the
# summer-night values actually used.
QC_MIN_C, QC_MAX_C = -25.0, 45.0
QC_NIGHT_MIN_C, QC_NIGHT_MAX_C = 0.0, 45.0
QC_PLACEHOLDERS = (-999.0, -30.0, -42.0)
QC_SPIKE_K = 5.0        # |v - mean(neighbours)| above this, with neighbours agreeing
QC_NEIGHBOUR_K = 3.0    # ... to within this
KELVIN = 273.15


# ─────────────────────────────────────────────────────────────────────────────
# ARPA raw files
# ─────────────────────────────────────────────────────────────────────────────
def _read_raw_file(path):
    """One ARPA CSV -> Series of °C indexed by UTC time (placeholders -> NaN)."""
    d = pd.read_csv(path, encoding="utf-8-sig")
    d.columns = [c.strip() for c in d.columns]
    t = pd.to_datetime(d["Data-Ora"], format="%Y/%m/%d %H:%M")
    v = pd.to_numeric(d["Medio"], errors="coerce")
    v = v.mask(v.isin(QC_PLACEHOLDERS))
    # solar time (UTC+1) -> UTC
    s = pd.Series(v.to_numpy(), index=pd.DatetimeIndex(t) - pd.Timedelta(hours=1))
    return s[~s.index.duplicated()].sort_index()


def _despike(s):
    """NaN out isolated spikes: a value far from both neighbours, which agree."""
    prev, nxt = s.shift(1), s.shift(-1)
    spike = ((s - (prev + nxt) / 2).abs() > QC_SPIKE_K) & ((prev - nxt).abs() < QC_NEIGHBOUR_K)
    return s.mask(spike.fillna(False)), int(spike.sum())


def _centred_on(s, targets):
    """
    Value centred on each target time, from a series whose stamps label the END
    of the averaging interval: mean of the record AT t and the NEXT record.
    Mixed resolutions are fine — the next stamp is found per timestamp. Both
    records must exist and be at most 60 min apart, so no half-step lag is
    introduced.
    """
    idx = s.index
    nxt_val = pd.Series(s.to_numpy()[1:], index=idx[:-1]).reindex(idx)
    gap_min = pd.Series((idx[1:] - idx[:-1]).total_seconds() / 60.0, index=idx[:-1]).reindex(idx)
    centred = pd.Series(np.where(gap_min.to_numpy() <= 60.0,
                                 (s.to_numpy() + nxt_val.to_numpy()) / 2.0, np.nan), index=idx)
    return centred.reindex(pd.DatetimeIndex(targets))


def load_station_series(raw_dir, targets, verbose=True):
    """
    {sensor id: Series of °C at *targets* (UTC)} plus a QC report DataFrame.
    """
    files = sorted(glob.glob(os.path.join(raw_dir, "*", "*_1.csv")))
    if not files:
        raise FileNotFoundError(f"No ARPA CSVs under {raw_dir} (expected <request>/RW_*_<id>_1.csv)")
    series, report = {}, []
    for f in files:
        sid = int(re.search(r"_(\d+)_1\.csv$", os.path.basename(f)).group(1))
        raw = _read_raw_file(f)
        n_read, n_missing = len(raw), int(raw.isna().sum())
        out_of_range = int(((raw < QC_MIN_C) | (raw > QC_MAX_C)).sum())
        raw = raw.mask((raw < QC_MIN_C) | (raw > QC_MAX_C))
        raw, n_spikes = _despike(raw)
        vals = _centred_on(raw, targets)
        n_night_bad = int(((vals < QC_NIGHT_MIN_C) | (vals > QC_NIGHT_MAX_C)).sum())
        vals = vals.mask((vals < QC_NIGHT_MIN_C) | (vals > QC_NIGHT_MAX_C))
        series[sid] = vals
        report.append(dict(sensor=sid, rows_read=n_read, missing_or_placeholder=n_missing,
                           out_of_range=out_of_range, out_of_range_night=n_night_bad,
                           spikes=n_spikes,
                           target_steps=len(targets), target_covered=int(vals.notna().sum()),
                           coverage_pct=round(100 * vals.notna().mean(), 2),
                           first=raw.index.min(), last=raw.index.max()))
    rep = pd.DataFrame(report).sort_values("sensor")
    if verbose:
        print(f"  Stations read: {len(series)} | median coverage of prediction timesteps: "
              f"{rep.coverage_pct.median():.1f}% | QC drops: "
              f"{int(rep.out_of_range_night.sum())} night values out of range, "
              f"{int(rep.spikes.sum())} spikes ({int(rep.out_of_range.sum())} out-of-range "
              f"values elsewhere in the year, unused)")
        thin = rep[rep.coverage_pct < 50]
        if len(thin):
            print(f"  [WARN] {len(thin)} station(s) cover < 50% of the timesteps: "
                  f"{thin.sensor.tolist()}")
    return series, rep


# ─────────────────────────────────────────────────────────────────────────────
# Pairing with the predictions
# ─────────────────────────────────────────────────────────────────────────────
def _open_sources(data_dir, kind):
    """Concatenate the test and validation files of one source, when present."""
    paths = [os.path.join(data_dir, f) for f in kind]
    das = [_load_field(p, "t2m").transpose("valid_time", "latitude", "longitude")
           for p in paths if os.path.isfile(p)]
    if not das:
        return None
    da = xr.concat(das, dim="valid_time") if len(das) > 1 else das[0]
    return da.sortby("valid_time")


def build_station_pairs(data_dir, raw_dir=DEFAULT_RAW_DIR, inventory=DEFAULT_INVENTORY,
                        verbose=True, test_only=False):
    """
    Tidy DataFrame with one row per (timestep, station): the station reading,
    the MERIDA target and each SRDRN prediction for the cell holding it.
    Validation-year predictions are included when their NetCDFs exist, unless
    *test_only*.
    """
    obs = _open_sources(data_dir, OBS_SOURCES[:1] if test_only else OBS_SOURCES)
    if obs is None:
        raise FileNotFoundError(f"No MERIDA target file in {data_dir} ({OBS_SOURCES[0]})")
    preds = {}
    for name, (test_f, val_f, _lab) in PRED_SOURCES.items():
        da = _open_sources(data_dir, (test_f,) if test_only else (test_f, val_f))
        if da is None:
            print(f"  [WARN] {name}: no prediction file in {data_dir} — skipped.")
            continue
        preds[name] = da.sel(valid_time=obs["valid_time"])

    times = pd.DatetimeIndex(obs["valid_time"].values)
    lats = obs["latitude"].values
    lons = obs["longitude"].values
    if verbose:
        years = sorted(times.year.unique().tolist())
        print(f"  Predictions: {list(preds)} | {len(times)} timesteps, years {years[0]}-{years[-1]}")
        if len(years) < 10 and not test_only:
            print("  [NOTE] Validation-year predictions (predictions_val_*.nc) are absent, so the "
                  "leave-one-year-out fit uses the test years only. Run main.py Step 10.1 to add them.")

    inv = pd.read_csv(inventory)
    series, qc = load_station_series(raw_dir, times, verbose=verbose)

    # nearest cell centre, rejecting anything beyond half a cell (i.e. off-grid)
    dlat = abs(float(np.diff(lats)[0])) if lats.size > 1 else 0.05
    dlon = abs(float(np.diff(lons)[0])) if lons.size > 1 else 0.05
    # Inventory rows for sensors that do not span the period were never
    # requested; only their absence is worth reporting.
    expected = set(inv.loc[inv.get("covers_2011_2020_JJA_mostly", True) == True, "idsensore"])
    rows, skipped = [], []
    for r in inv.itertuples():
        sid = int(r.idsensore)
        if sid not in series:
            if sid in expected:
                skipped.append((sid, "no raw file"))
            continue
        i = int(np.argmin(np.abs(lats - r.lat)))
        j = int(np.argmin(np.abs(lons - r.lng)))
        if abs(lats[i] - r.lat) > dlat / 2 or abs(lons[j] - r.lng) > dlon / 2:
            skipped.append((sid, "outside the grid"))
            continue
        d = pd.DataFrame({"time": times, "sensor": sid, "station_name": r.nomestazione,
                          "lat": r.lat, "lon": r.lng, "elev_m": r.quota,
                          "row": i, "col": j,
                          "station": series[sid].to_numpy() + KELVIN,
                          "merida": obs.values[:, i, j]})
        for name, da in preds.items():
            d[name] = da.values[:, i, j]
        rows.append(d)
    if skipped and verbose:
        print(f"  [WARN] skipped stations: {skipped}")

    pairs = pd.concat(rows, ignore_index=True)
    pairs["year"] = pairs.time.dt.year
    pairs["hour"] = pairs.time.dt.hour
    keep_cols = ["station", "merida"] + list(preds)
    pairs = pairs.dropna(subset=keep_cols)
    if verbose:
        n_cells = pairs.groupby(["row", "col"]).ngroups
        print(f"  Paired samples: {len(pairs):,} from {pairs.sensor.nunique()} stations "
              f"in {n_cells} grid cells")
    return pairs, qc, list(preds)


# ─────────────────────────────────────────────────────────────────────────────
# Leave-one-year-out quantile mapping, per station and UTC hour
# ─────────────────────────────────────────────────────────────────────────────
def _fit_apply_1d(pred_fit, obs_fit, pred_apply, tau):
    """Quantile-map a 1-D block, reusing the gridded implementation."""
    pq = np.nanquantile(pred_fit, tau)[:, None, None]
    oq = np.nanquantile(obs_fit, tau)[:, None, None]
    return _map_block(np.asarray(pred_apply, dtype=np.float64)[:, None, None], pq, oq)[:, 0, 0]


def quantile_map_stations(pairs, value_cols, n_quantiles=100, min_samples=100,
                          by_hour=True, verbose=True):
    """
    Add a `<col>_qm` column for every prediction column, fit leave-one-year-out
    per station (and UTC hour). Falls back to that station pooled over hours,
    then to all stations pooled, when a group has < `min_samples` fit rows.
    """
    tau = (np.arange(n_quantiles) + 0.5) / n_quantiles
    years = np.sort(pairs.year.unique())
    if years.size < 2:
        raise ValueError("Leave-one-year-out needs at least 2 years of paired data.")
    out = {c: np.full(len(pairs), np.nan) for c in value_cols}
    fallback = {c: dict(group=0, station=0, pooled=0) for c in value_cols}

    pairs = pairs.reset_index(drop=True)
    group_keys = ["sensor", "hour"] if by_hour else ["sensor"]
    pos = {k: np.asarray(v) for k, v in pairs.groupby(group_keys, sort=False).indices.items()}
    year_arr = pairs.year.to_numpy()
    for col in value_cols:
        p_all = pairs[col].to_numpy(dtype=np.float64)
        o_all = pairs["station"].to_numpy(dtype=np.float64)
        sensor_arr = pairs.sensor.to_numpy()
        for key, idx in pos.items():
            sid = key[0] if isinstance(key, tuple) else key
            sta_idx = np.where(sensor_arr == sid)[0]
            for y in years:
                apply_i = idx[year_arr[idx] == y]
                if apply_i.size == 0:
                    continue
                fit_i = idx[year_arr[idx] != y]
                which = "group"
                if fit_i.size < min_samples:            # this station, all hours
                    fit_i = sta_idx[year_arr[sta_idx] != y]
                    which = "station"
                if fit_i.size < min_samples:            # every station
                    fit_i = np.where(year_arr != y)[0]
                    which = "pooled"
                out[col][apply_i] = _fit_apply_1d(p_all[fit_i], o_all[fit_i], p_all[apply_i], tau)
                fallback[col][which] += apply_i.size

    for col in value_cols:
        pairs[f"{col}_qm"] = out[col]
        if verbose:
            f = fallback[col]
            tot = max(sum(f.values()), 1)
            print(f"  {col}: fit per station×hour {100*f['group']/tot:.1f}%, "
                  f"station pooled {100*f['station']/tot:.1f}%, all-station {100*f['pooled']/tot:.1f}%")
    return pairs


# ─────────────────────────────────────────────────────────────────────────────
# Scoring
# ─────────────────────────────────────────────────────────────────────────────
def _matrix(pairs, col):
    """(time × station) matrix, so the gridded scorer treats stations as pixels."""
    return pairs.pivot_table(index="time", columns="sensor", values=col, aggfunc="mean").to_numpy()


def score_against_stations(pairs, value_cols, verbose=True):
    """Scores of every field against the station readings, overall and per station."""
    obs = _matrix(pairs, "station")
    fields = {"merida (target)": "merida"}
    for c in value_cols:
        fields[c] = c
        fields[f"{c}_qm"] = f"{c}_qm"

    overall = {name: distribution_scores(_matrix(pairs, col), obs) for name, col in fields.items()}
    table = pd.DataFrame(overall).T

    by_station = []
    for sid, g in pairs.groupby("sensor"):
        o = g["station"].to_numpy()[:, None]
        row = {"sensor": sid, "station_name": g.station_name.iloc[0], "n": len(g),
               "elev_m": g.elev_m.iloc[0]}
        for name, col in fields.items():
            sc = distribution_scores(g[col].to_numpy()[:, None], o)
            row[f"{name}_bias"] = sc["bias"]
            row[f"{name}_rmse"] = sc["rmse"]
        by_station.append(row)
    per_station = pd.DataFrame(by_station).sort_values("merida (target)_bias")

    if verbose:
        print("\n  Against ARPA stations (K), leave-one-year-out quantile mapping:")
        print(table[["n", "rmse", "mae", "bias", "std_ratio", "p98_bias", "bias_obs_ge_p98"]]
              .to_string(float_format=lambda v: f"{v:+.4f}"))
    return table, per_station


# ─────────────────────────────────────────────────────────────────────────────
# Driver
# ─────────────────────────────────────────────────────────────────────────────
def run_station_bias_correction(data_dir=_PROJECT_DIR, raw_dir=DEFAULT_RAW_DIR,
                                inventory=DEFAULT_INVENTORY, out_dir=DEFAULT_OUT_DIR,
                                n_quantiles=100, min_samples=100, by_hour=True, verbose=True,
                                test_only=False):
    """Pair, correct and score; write the CSVs. Returns (pairs, overall, per_station)."""
    os.makedirs(out_dir, exist_ok=True)
    pairs, qc, value_cols = build_station_pairs(data_dir, raw_dir, inventory, verbose=verbose,
                                                test_only=test_only)
    pairs = quantile_map_stations(pairs, value_cols, n_quantiles=n_quantiles,
                                  min_samples=min_samples, by_hour=by_hour, verbose=verbose)
    overall, per_station = score_against_stations(pairs, value_cols, verbose=verbose)

    qc.to_csv(os.path.join(out_dir, "qc_report.csv"), index=False)
    overall.to_csv(os.path.join(out_dir, "scores_overall.csv"))
    per_station.to_csv(os.path.join(out_dir, "scores_by_station.csv"), index=False)
    pairs.to_csv(os.path.join(out_dir, "station_pairs.csv.gz"), index=False, compression="gzip")
    if verbose:
        print(f"\n  ✓ Written to {out_dir}")
    return pairs, overall, per_station


def _parse_args():
    p = argparse.ArgumentParser(description="Bias-correct SRDRN predictions against ARPA stations.")
    p.add_argument("--data_dir", default=_PROJECT_DIR, help="Folder with the prediction NetCDFs")
    p.add_argument("--raw_dir", default=DEFAULT_RAW_DIR)
    p.add_argument("--inventory", default=DEFAULT_INVENTORY)
    p.add_argument("--out_dir", default=None,
                   help=f"Default: {DEFAULT_OUT_DIR} (+ '_test_only' with --test_only)")
    p.add_argument("--n_quantiles", type=int, default=100)
    p.add_argument("--min_samples", type=int, default=100)
    p.add_argument("--no_by_hour", action="store_true", help="One mapping per station, pooled over UTC hours")
    p.add_argument("--test_only", action="store_true",
                   help="Pair and leave-one-year-out correct the test years only (no validation years)")
    return p.parse_args()


if __name__ == "__main__":
    a = _parse_args()
    out_dir = a.out_dir or (DEFAULT_OUT_DIR + "_test_only" if a.test_only else DEFAULT_OUT_DIR)
    run_station_bias_correction(a.data_dir, a.raw_dir, a.inventory, out_dir,
                                n_quantiles=a.n_quantiles, min_samples=a.min_samples,
                                by_hour=not a.no_by_hour, test_only=a.test_only)
