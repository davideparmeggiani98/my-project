"""
tile_common.py
==============
Shared set-up of the sliding-window (tiled) inference, used by tile_transfer_valley.py.

Every RCAB block uses GlobalAveragePooling2D (channel attention), so a prediction depends
on the size of the input map. The Milan model (7x13 coarse input) is therefore applied on
Milan-sized windows. This module loads the Milan model, the Milan scalers and the Po Valley
inputs, and provides:

  load_setup(years)      model, scalers and normalised Po Valley inputs (as Transfer_po_valley.py)
  fill_masked_nearest    masked coarse cells filled from the nearest valid cells
  det_predict            deterministic prediction in chunks
  full_domain_det        the same model rebuilt at the full valley size (comparison only)
  sanity_milan_box       one tile on the Milan box vs the Milan run's own predictions

Paths, scalers and the year split come from Transfer_po_valley.py (imported as tp).
"""

import os
import json
from types import SimpleNamespace
import joblib
import numpy as np
import pandas as pd
import xarray as xr

import Transfer_po_valley as tp          # config + matplotlib setup, main() not run
from tensorflow.keras.models import load_model

from model.architecture import SRDRNN_late_fusion
from data.config_reproducibility import configuration, reproducibility
import data.loading_dataset as ld_mod
from data.loading_dataset import loading_dataset
from data.preprocess_debug import preprocess_debug
from data.nan_masking import nan_masking
from data.preparation import fin_input_preparation
from data.preprocess_keep_all import prepare_paired_dataarrays_keep_all
from utils.denormalization import denormalize_predictions
from utils.eval_mask import load_headline, apply_headline
from data.lst_climatology import fill_gaps

# Milan run's deterministic test predictions, for the sanity check on the Milan box
MILAN_RUN_PRED = os.path.join(tp.MILAN_RUN_DIR, "predictions_test_temporal.nc")


def fill_masked_nearest(arr):
    """
    arr (N, h, w, 2) = [value, mask]. Masked cells get the mean of their valid
    3x3 neighbours, repeated outward until the window is full; mask set to 1.
    Frames with no valid cell at all are left untouched.
    """
    v = arr[..., 0].astype(np.float64).copy()
    m = arr[..., 1] > 0.5
    h, w = v.shape[1:]
    while True:
        bad = ~m
        if not bad.any():
            break
        vp = np.pad(np.where(m, v, 0.0), ((0, 0), (1, 1), (1, 1)))
        mp = np.pad(m.astype(np.float64), ((0, 0), (1, 1), (1, 1)))
        s = sum(vp[:, 1 + di:1 + di + h, 1 + dj:1 + dj + w] for di in (-1, 0, 1) for dj in (-1, 0, 1))
        c = sum(mp[:, 1 + di:1 + di + h, 1 + dj:1 + dj + w] for di in (-1, 0, 1) for dj in (-1, 0, 1))
        new = bad & (c > 0)
        if not new.any():
            break
        v[new] = s[new] / c[new]
        m |= new
    return np.stack([np.where(m, v, 0.0), m.astype(np.float64)], axis=-1).astype(np.float32)


def cut(inputs, r0, c0, h, w, uf):
    """Slice [t2m_coarse, aux_coarse..., aux_fine...] to the window (fine = uf x coarse)."""
    n_coarse = len(inputs) - sum(1 for a in inputs if a.shape[1] > inputs[0].shape[1])
    out = []
    for k, a in enumerate(inputs):
        if k < n_coarse:
            out.append(a[:, r0:r0 + h, c0:c0 + w])
        else:
            out.append(a[:, uf * r0:uf * (r0 + h), uf * c0:uf * (c0 + w)])
    return out


def load_setup(years):
    """
    Milan model (native 7x13) + Milan scalers + Po Valley inputs for
    `years`, prepared exactly as Transfer_po_valley.py. Returns a SimpleNamespace.
    """
    configuration()
    reproducibility()

    # ── Milan model and scalers ─────────────────────────────────────
    milan_model = load_model(tp.MODEL_PATH, compile=False)
    in_shapes = [tuple(x.shape[1:]) for x in milan_model.inputs]
    h, w = in_shapes[0][:2]
    print(f"Milan model inputs: {in_shapes}")

    if not (os.path.exists(tp.SCALER_PATH) and os.path.exists(tp.LST_CLIM_PATH)):
        tp.rebuild_training_domain_artifacts()
    scalers = joblib.load(tp.SCALER_PATH)
    sc_low_t2m, sc_low_aux = scalers["low_t2m"], scalers["low_aux"]
    sc_high_t2m, sc_high_aux = scalers["high_t2m"], scalers["high_aux"]
    # milan_scalers.joblib is shared across transfer runs: make sure it belongs
    # to the Milan run whose model is loaded (fixed_XX), not an older one.
    ref = np.load(tp.MILAN_SCALER_STATS)
    if not (np.allclose(ref["scaler_high_t2m_stat1"], sc_high_t2m.mean_)
            and np.allclose(ref["scaler_high_t2m_stat2"], sc_high_t2m.var_)):
        raise ValueError(f"{tp.SCALER_PATH} does not match {tp.MILAN_SCALER_STATS}; delete it and "
                         f"let Transfer_po_valley.py rebuild it.")
    # No uncertainty calibration: the MC std is the epistemic spread sqrt(var_mc).
    s_milan, tau_inv = 1.0, 0.0

    # ── Po Valley data, prepared exactly as Transfer_po_valley.py ─────────────
    ld_mod.ERA5_PATH, ld_mod.MERIDA_PATH = tp.PO_ERA5_PATH, tp.PO_MERIDA_PATH
    ERA5_po, MER_po = loading_dataset(tp.all_vars)
    lat_c, lon_c = ERA5_po.latitude.values, ERA5_po.longitude.values
    X_low_po, X_high_po, meta = prepare_paired_dataarrays_keep_all(
        ERA5_po, MER_po, duplicate_handling="average", verbose=False)
    times_po, lat_f, lon_f = preprocess_debug(X_low_po, X_high_po, tp.all_vars, ERA5_po, meta, MER_po)
    del ERA5_po, MER_po
    uf = int(meta["upscale_factor"])
    assert np.allclose(lat_f[::uf], lat_c + (lat_f[0] - lat_c[0]), atol=1e-3), "coarse/fine lat grids misaligned"
    assert np.allclose(lon_f[::uf], lon_c + (lon_f[0] - lon_c[0]), atol=1e-3), "coarse/fine lon grids misaligned"

    idx = np.where(pd.DatetimeIndex(times_po).year.isin(years))[0]
    times = times_po[idx]
    X_low, y_high = X_low_po[idx], X_high_po[idx]
    del X_low_po, X_high_po

    def _tr(a, s):
        return s.transform(a.reshape(-1, 1)).reshape(a.shape).astype(np.float32)
    X_low_n = np.concatenate([_tr(X_low[..., 0:1], sc_low_t2m)] +
                             [_tr(X_low[..., i:i + 1], s) for i, s in enumerate(sc_low_aux, 1)], -1)
    y_n = np.concatenate([_tr(y_high[..., 0:1], sc_high_t2m)] +
                         [_tr(y_high[..., i:i + 1], s) for i, s in enumerate(sc_high_aux, 1)], -1)
    n_low, n_high = X_low_n.shape[-1], y_n.shape[-1]
    _, _, Xl_m, _, _, y_m = nan_masking(y_n, n_low, n_high, X_low_n, X_low_n, X_low_n, y_n, y_n, split_label="test")
    (shp_t2m, shp_aux, shp_aux_f, _, _, _, _, X_t2m, X_aux, _, _, y_aux_f, _, _, y_target) = \
        fin_input_preparation(Xl_m, Xl_m, Xl_m, y_m, y_m, y_m)
    # Run XX: fine-LST gaps -> training-years climatology (pixel, month, UTC hour), as in its training
    fill_gaps(y_aux_f[0], times, tp.load_lst_climatology(lat_f, lon_f, sc_high_aux[0]), "tile run")
    # Only the headline pixels (land <= 300 m with DEM data) are scored: the target's mask channel is
    # zeroed elsewhere, so obs / valid, the saved fields and every score below exclude water, land above
    # 300 m and pixels outside Italy. The model inputs (X_*, y_aux_f) are untouched.
    y_target = apply_headline(y_target, load_headline(tp.EVAL_MASK_PATH, lat_f, lon_f), label="tile run")
    obs = denormalize_predictions(y_target[..., 0:1], sc_high_t2m, verbose=False).squeeze(-1)
    valid = y_target[..., 1] == 1.0
    return SimpleNamespace(
        milan_model=milan_model, in_shapes=in_shapes, h=h, w=w, sc_high_t2m=sc_high_t2m,
        s_milan=s_milan, tau_inv=tau_inv, lat_c=lat_c, lon_c=lon_c, lat_f=lat_f, lon_f=lon_f,
        uf=uf, times=times, full_inputs=[X_t2m] + X_aux + y_aux_f, n_coarse=1 + len(X_aux),
        shapes=(shp_t2m, shp_aux, shp_aux_f), obs=np.where(valid, obs, np.nan), valid=valid)


def det_predict(model, inputs, scaler, batch_size=64, chunk=20000):
    """Deterministic prediction, run in chunks of `chunk` samples: model.predict copies its whole input to the
    GPU, which runs out of memory on the valley tiling (millions of stacked tile samples)."""
    n = len(inputs[0])
    p = np.concatenate([model.predict([a[i:i + chunk] for a in inputs], batch_size=batch_size, verbose=0)
                        for i in range(0, n, chunk)], axis=0)
    return denormalize_predictions(p, scaler, verbose=False).squeeze(-1).astype(np.float32)


def full_domain_det(S):
    """Same model rebuilt at the full valley size (Transfer_po_valley.py step 6), deterministic."""
    shp_t2m, shp_aux, shp_aux_f = S.shapes
    print("\n[full domain] rebuilding at", shp_t2m)
    cfg = tp.FALLBACK_ARCH
    cfg_path = os.path.splitext(tp.MODEL_PATH)[0] + ".config.json"
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            cfg = json.load(f)
    full_model = SRDRNN_late_fusion(
        input_shape_T2m=shp_t2m, input_shape_aux_list=shp_aux, input_shape_aux_fine_list=shp_aux_f,
        upscale_factor=S.uf, num_res_blocks=cfg["num_res_blocks"], filters=cfg["filters"],
        l2_factor=cfg["l2_factor"], dropout_rate_input=cfg["dropout_rate_input"],
        dropout_rate_resblock=cfg["dropout_rate_resblock"])
    full_model.set_weights(S.milan_model.get_weights())
    return det_predict(full_model, S.full_inputs, S.sc_high_t2m)


def sanity_milan_box(S, full_det, out_json=None):
    """
    Tile on the Milan box vs the Milan run's own deterministic predictions, and
    the full-domain model on the same box. Returns (and optionally saves) the
    RMS / mean differences; an empty dict if the check could not run.
    """
    print("\n[sanity] Milan box tile vs Milan run predictions")
    res = {}
    try:
        h, w, uf, lat_c, lon_c, lat_f, lon_f = S.h, S.w, S.uf, S.lat_c, S.lon_c, S.lat_f, S.lon_f
        mp = xr.open_dataset(MILAN_RUN_PRED)["t2m"]
        mr0 = int(np.abs(lat_c - (mp.latitude.values[0] - (lat_f[0] - lat_c[0]))).argmin())
        mc0 = int(np.abs(lon_c - (mp.longitude.values[0] - (lon_f[0] - lon_c[0]))).argmin())
        fr, fc = slice(uf * mr0, uf * (mr0 + h)), slice(uf * mc0, uf * (mc0 + w))
        assert np.allclose(lat_f[fr], mp.latitude.values, atol=1e-3) and np.allclose(lon_f[fc], mp.longitude.values, atol=1e-3)
        common, ia, ib = np.intersect1d(np.asarray(S.times).astype("datetime64[ns]"),
                                        mp.valid_time.values.astype("datetime64[ns]"), return_indices=True)
        tin = [a[ia] for a in cut(S.full_inputs, mr0, mc0, h, w, uf)]
        tin_B = [fill_masked_nearest(a) if k < S.n_coarse else a for k, a in enumerate(tin)]
        ref_p = mp.values[ib]
        for key, name, pred in (("tileB", "tile B", det_predict(S.milan_model, tin_B, S.sc_high_t2m)),
                                ("full_domain", "full domain", full_det[ia][:, fr, fc])):
            d = pred - ref_p
            ok = np.isfinite(d)
            res[key] = {"rms_diff_K": float(np.sqrt(np.mean(d[ok] ** 2))), "mean_diff_K": float(d[ok].mean()),
                        "n_steps": int(len(common))}
            print(f"  {name:12s} vs Milan run: RMS diff {res[key]['rms_diff_K']:.3f} K, "
                  f"mean diff {res[key]['mean_diff_K']:+.3f} K  ({len(common)} steps)")
        if out_json:
            with open(out_json, "w") as f:
                json.dump(res, f, indent=2)
    except Exception as e:
        print(f"  sanity check skipped: {e}")
    return res
