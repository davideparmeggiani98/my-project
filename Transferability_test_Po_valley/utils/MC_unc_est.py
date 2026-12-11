from utils.dropout_2 import mc_dropout_passes, mc_dropout_pass_iter
import numpy as np
import xarray as xr
import os
import json
import hashlib
from utils.denormalization import denormalize_predictions


def compute_mc_epistemic_uncertainty(model, inputs, scaler_high_t2m,
                                     T=50, tau_inv=None,
                                     verbose_prefix=""):
    """
    Run T MC-Dropout forward passes and return the mean prediction, the MC
    variance and the std, all in PHYSICAL space (Kelvin). Shared core of
    MC_uncertainty_estimation() (test set) and the quantile mapping
    (validation set).

    Each of the T forward passes is denormalized individually BEFORE
    computing the variance, so tau_inv and the MC variance are in the same
    physical units (K2).

    Predictive variance in physical space:
        Var[y] = tau_inv + Var_MC_phys
    where:
        Var_MC_phys = sample variance across T denormalized passes
        tau_inv     = optional observation-noise variance (K2). The pipeline
                      uses no calibration, so it passes 0 (or None) and the
                      std is the epistemic MC spread sqrt(Var_MC_phys).

    Parameters
    ----------
    model           : Keras model with dropout layers
    inputs          : list of input arrays (test OR validation set)
    scaler_high_t2m : StandardScaler used to normalise the high-res t2m
    T               : number of MC forward passes
    tau_inv         : observation-noise variance in K2, or None. None and 0
                      both return the std sqrt(Var_MC) alone.
    verbose_prefix  : string prefix for progress logs (e.g. "Test"/"Validation")

    Returns
    -------
    mean_phys           : (N, H, W, 1) float32 - denormalised mean prediction
    var_mc              : (N, H, W, 1) float64 - MC variance (K2), tau-free
    predictive_std_phys : (N, H, W, 1) float32 - UNCALIBRATED std (K),
                          sqrt(tau_inv + var_mc) when tau_inv is given
    """
    # ----------------------------------------------------------------
    # 1-3. Streaming accumulation of count / sum / sum-of-squares in
    #      physical space. Each pass is denormalized then discarded, so
    #      peak memory is O(N*H*W) instead of O(T*N*H*W).
    #
    #      Values are accumulated as (x - offset) with offset = the
    #      scaler mean (~293 K). Without it, sum-of-squares would be
    #      ~86000 K2 while the variance we want to recover is ~0.15 K2,
    #      losing ~6 digits to cancellation.
    # ----------------------------------------------------------------
    offset = float(scaler_high_t2m.mean_[0]) if hasattr(scaler_high_t2m, 'mean_') else 0.0

    count = s1 = s2 = None
    gmin, gmax = np.inf, -np.inf

    for pred_norm in mc_dropout_pass_iter(model, inputs, T=T,
                                          verbose_prefix=verbose_prefix):
        x = denormalize_predictions(pred_norm, scaler_high_t2m,
                                    verbose=False).astype(np.float64)
        if count is None:
            count = np.zeros(x.shape, dtype=np.float64)
            s1 = np.zeros(x.shape, dtype=np.float64)
            s2 = np.zeros(x.shape, dtype=np.float64)

        valid = ~np.isnan(x)
        d = np.where(valid, x - offset, 0.0)
        count += valid
        s1 += d
        s2 += d * d
        if valid.any():
            gmin = min(gmin, np.nanmin(x))
            gmax = max(gmax, np.nanmax(x))
        del x, d, valid, pred_norm

    print(f"  [{verbose_prefix}] Physical space predictions range: "
          f"[{gmin:.2f}, {gmax:.2f}] K")

    with np.errstate(invalid='ignore', divide='ignore'):
        mean_d = np.where(count > 0, s1 / np.maximum(count, 1), np.nan)
        var_mc = np.where(count >= 2,
                          (s2 - count * mean_d ** 2) / np.maximum(count - 1, 1),
                          np.nan)
    # Pixels with fewer than 2 finite passes are already NaN from the
    # np.where above, and NaN propagates through maximum — so var_mc is
    # NaN exactly where the variance is undefined.
    var_mc = np.maximum(var_mc, 0.0)
    mean_phys = (mean_d + offset).astype(np.float32)
    del s1, s2, mean_d

    print(f"  [{verbose_prefix}] MC variance in physical space: "
          f"mean={np.nanmean(var_mc):.4f} K2, max={np.nanmax(var_mc):.4f} K2")

    # ----------------------------------------------------------------
    # 4. Add the observation-noise variance tau_inv (K2), if given. The
    #    pipeline passes 0: no calibration, std = sqrt(var_mc).
    # ----------------------------------------------------------------
    if tau_inv is None:
        print(f"  [{verbose_prefix}][tau] tau_inv not supplied -- returning "
              f"sqrt(var_mc).")
        predictive_var = var_mc
    else:
        tau_inv = float(tau_inv)
        if not np.isfinite(tau_inv) or tau_inv < 0:
            raise ValueError(
                f"compute_mc_epistemic_uncertainty: tau_inv must be a "
                f"non-negative finite number (K2), got {tau_inv}."
            )
        print(f"  [{verbose_prefix}][tau] Adding empirical tau_inv="
              f"{tau_inv:.4f} K2 to var_mc "
              f"(mean var_mc={np.nanmean(var_mc):.4f} K2)")
        predictive_var = tau_inv + var_mc

    # ----------------------------------------------------------------
    # 5. Predictive std in physical space (uncalibrated -- `s` not applied)
    # ----------------------------------------------------------------
    predictive_std_phys = np.sqrt(np.maximum(predictive_var, 0.0))
    predictive_std_phys = np.where(count >= 2, predictive_std_phys, np.nan).astype(np.float32)
    # shape: (N, H, W, 1)

    return mean_phys, var_mc, predictive_std_phys


def MC_uncertainty_estimation(model, test_inputs, scaler_high_t2m,
                              test_times, lats, lons, OUTPUT_DIR, s,
                              tau_inv,
                              valid_mask=None,
                              T=50,
                              p_keep=0.85,
                              N_train=10000,
                              weight_decay=1e-3):
    """
    Run MC Dropout inference on the test set and compute CALIBRATED
    predictive uncertainty in PHYSICAL SPACE (Kelvin), via
    compute_mc_epistemic_uncertainty(), then save it to NetCDF.

    Parameters
    ----------
    model           : Keras model with dropout layers
    test_inputs     : list of input arrays for the test set
    scaler_high_t2m : StandardScaler used to normalise the high-res t2m
    test_times      : time coordinates for the output DataArray
    lats, lons      : spatial coordinates
    OUTPUT_DIR      : directory to save the uncertainty NetCDF
    s               : multiplicative factor of the std. The pipeline passes 1.0:
                      no calibration, the epistemic MC spread is used as it is.
    tau_inv         : observation-noise variance (K2) added to the MC variance.
                      The pipeline passes 0.0, so the std is sqrt(var_mc).
    T               : number of MC forward passes
    p_keep          : dropout keep probability = 1 - dropout_rate.
                      Recorded as provenance only; it no longer enters the
                      uncertainty computation.
    N_train         : number of training samples -- provenance only.
    weight_decay    : L2 regularization coefficient -- provenance only.
    valid_mask      : optional bool array (N, H, W). If given, the SAVED NetCDF
                      is masked to NaN outside it (the returned arrays are left
                      unmasked so pre-existing callers are unaffected).

    Returns
    -------
    mean_test_denorm     : (N, H, W) float32 - denormalised mean prediction
    epistemic_std_denorm : (N, H, W) float32 - calibrated predictive std (K)
    """

    assert np.isfinite(s) and s > 0, f"calibration factor s must be positive and finite, got {s}"
    assert np.isfinite(tau_inv) and tau_inv >= 0, (
        f"tau_inv must be a non-negative finite variance in K2, got {tau_inv}"
    )

    print(f"  Running MC Dropout: T={T}, p_keep={p_keep}, "
          f"N_train={N_train}, weight_decay={weight_decay}")
    print(f"  Uncertainty: tau_inv={tau_inv:.4f} K2, s={s:.4f} (0 and 1 = MC spread only, no calibration)")

    mean_phys, var_mc, predictive_std_phys = compute_mc_epistemic_uncertainty(
        model, test_inputs, scaler_high_t2m,
        T=T, tau_inv=tau_inv,
        verbose_prefix="Test"
    )
    mean_var_mc = float(np.nanmean(var_mc))
    del var_mc

    # ----------------------------------------------------------------
    # Squeeze channel dim and apply calibration factor s
    # ----------------------------------------------------------------
    mean_test_denorm = mean_phys.squeeze(-1).astype(np.float32)
    epistemic_std_denorm = (s * predictive_std_phys.squeeze(-1)).astype(np.float32)

    print(f"  Epistemic std (physical, calibrated): "
          f"min={np.nanmin(epistemic_std_denorm):.4f}, "
          f"max={np.nanmax(epistemic_std_denorm):.4f}, "
          f"mean={np.nanmean(epistemic_std_denorm):.4f} K")

    # ----------------------------------------------------------------
    # Save to NetCDF
    # ----------------------------------------------------------------
    tau_note = (
        f"tau_inv={tau_inv:.4f} K2 (empirical, from validation residuals: "
        f"mean(resid^2) - mean(var_mc)) added to the MC variance."
        if tau_inv > 0 else
        "tau_inv estimated as <= 0 on validation (the MC spread already covers "
        "the validation error), so only the MC variance is used."
    )

    # Mask the SAVED field to NaN outside the valid domain (the model still
    # produces values there from 0-fed inputs). Returned arrays stay unmasked.
    std_for_nc = epistemic_std_denorm
    mask_note = ""
    if valid_mask is not None:
        if valid_mask.shape != epistemic_std_denorm.shape:
            raise ValueError(
                f"valid_mask shape {valid_mask.shape} != uncertainty shape "
                f"{epistemic_std_denorm.shape}"
            )
        std_for_nc = np.where(valid_mask, epistemic_std_denorm, np.nan).astype(np.float32)
        mask_note = " Invalid/out-of-domain pixels set to NaN."

    uncertainty_da = xr.DataArray(
        std_for_nc,
        coords={"valid_time": test_times, "latitude": lats, "longitude": lons},
        dims=("valid_time", "latitude", "longitude"),
        name="t2m_epistemic_uncertainty",
        attrs={
            'units': 'K',
            'long_name': ('Epistemic uncertainty (standard deviation of the MC Dropout passes)'
                          if (tau_inv == 0 and s == 1.0) else 'Predictive uncertainty (standard deviation)'),
            'description': (
                (f'MC Dropout epistemic uncertainty -- Gal & Ghahramani (2016): standard '
                 f'deviation of T={T} stochastic passes, computed in physical space (K) by '
                 f'denormalizing each pass before computing the variance. No calibration '
                 f'and no observation-noise term.{mask_note}')
                if (tau_inv == 0 and s == 1.0) else
                (f'MC Dropout uncertainty -- Gal & Ghahramani (2016) MC variance '
                 f'plus an empirically estimated observation-noise term. '
                 f'Variance computed in physical space (K2) by denormalizing '
                 f'each of T={T} passes individually before computing variance. '
                 f'{tau_note}{mask_note} '
                 f'Calibrated with s={s:.4f}.')
            ),
            'calibration_factor': float(s),
            'T_mc_passes': T,
            'p_keep': p_keep,
            'N_train': N_train,
            'weight_decay': weight_decay,
            'tau_inv_phys_K2': float(tau_inv),
            'tau_inv_method': 'empirical: mean(resid_val**2) - mean(var_mc_val) on valid pixels',
            'tau_inv_included': int(tau_inv > 0),
            'mean_var_mc_K2': mean_var_mc,
        }
    )

    uncertainty_da_sorted = uncertainty_da.sortby('valid_time')
    uncertainty_path = os.path.join(OUTPUT_DIR,
                                    "epistemic_uncertainty_test.nc")
    uncertainty_da_sorted.to_netcdf(uncertainty_path)
    print(f"  Epistemic uncertainty saved to {uncertainty_path}")

    return mean_test_denorm, epistemic_std_denorm


# --------------------------------------------------------------------------
# Reuse of saved Step-8 outputs
# --------------------------------------------------------------------------
MC_MEAN_NAME = "mc_mean.npy"
MC_STD_NAME = "mc_std.npy"
MC_NC_NAME = "epistemic_uncertainty_test.nc"
MC_CACHE_META_NAME = "mc_test_cache.json"


def _file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def arrays_sha256(arrays):
    """sha256 over the shape, dtype and bytes of each array, in order."""
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(a)
        h.update(f"{a.shape}|{a.dtype}|".encode())
        h.update(memoryview(a).cast("B"))
    return h.hexdigest()


def _load_cached_mc(OUTPUT_DIR, expected_shape, test_times, s, tau_inv, T,
                    model_sha256, inputs_sha256=None):
    """
    Return (mean_test_denorm, std_test_denorm) from mc_mean.npy / mc_std.npy
    if they were produced by this model, these s and tau_inv, this T and
    this test set; otherwise print why and return None.

    Two ways to verify them:
      - mc_test_cache.json, written next to the .npy files by every run of
        MC_uncertainty_estimation_cached (model sha256, T, s, tau_inv, test
        time span).
      - Legacy outputs saved before the sidecar existed: the provenance attrs
        of epistemic_uncertainty_test.nc, written in the same Step-8 call.
        The model is not recorded there, so legacy outputs are trusted only if
        s, tau_inv, T and the time span match. mc_std.npy must also equal the NetCDF values, so the .npy files and
        the attrs come from the same run. On success the sidecar is written.

    inputs_sha256 : optional fingerprint of the model inputs (arrays_sha256).
        When given, the sidecar must carry the same value; legacy outputs
        without a sidecar cannot be checked against it and are recomputed.
    """
    mean_path = os.path.join(OUTPUT_DIR, MC_MEAN_NAME)
    std_path = os.path.join(OUTPUT_DIR, MC_STD_NAME)
    nc_path = os.path.join(OUTPUT_DIR, MC_NC_NAME)
    meta_path = os.path.join(OUTPUT_DIR, MC_CACHE_META_NAME)

    missing = [os.path.basename(p) for p in (mean_path, std_path, nc_path)
               if not os.path.exists(p)]
    if missing:
        print(f"  No reusable MC outputs ({', '.join(missing)} missing).")
        return None

    mean = np.load(mean_path)
    std = np.load(std_path)
    if mean.shape != expected_shape or std.shape != expected_shape:
        print(f"  ⚠️  Saved MC shapes mean {mean.shape} / std {std.shape} != "
              f"test grid {expected_shape} — recomputing.")
        return None

    # test_predictions() asserts test_times is sorted, so it matches both the
    # .npy sample order and the NetCDF's sorted valid_time axis.
    times = np.asarray(test_times).astype("datetime64[ns]")
    first_time, last_time = str(times[0]), str(times[-1])

    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        source = MC_CACHE_META_NAME
        cached = {"T": meta.get("T"), "s": meta.get("s"), "tau_inv": meta.get("tau_inv")}
        if meta.get("model_sha256") != model_sha256:
            print(f"  ⚠️  Model changed since the MC outputs were saved "
                  f"({str(meta.get('model_sha256'))[:12]} vs {model_sha256[:12]}) — recomputing.")
            return None
        if (meta.get("first_time"), meta.get("last_time")) != (first_time, last_time):
            print(f"  ⚠️  Saved MC outputs cover {meta.get('first_time')} → "
                  f"{meta.get('last_time')}, test set is {first_time} → {last_time} — recomputing.")
            return None
        if inputs_sha256 is not None and meta.get("inputs_sha256") != inputs_sha256:
            print(f"  ⚠️  Input data changed since the MC outputs were saved "
                  f"({str(meta.get('inputs_sha256'))[:12]} vs {inputs_sha256[:12]}) — recomputing.")
            return None
    else:
        if inputs_sha256 is not None:
            print(f"  No {MC_CACHE_META_NAME} to verify the saved MC outputs' input data — recomputing.")
            return None
        source = f"{MC_NC_NAME} attributes"
        with xr.open_dataset(nc_path) as ds:
            da = ds["t2m_epistemic_uncertainty"]
            cached = {"T": da.attrs.get("T_mc_passes"),
                      "s": da.attrs.get("calibration_factor"),
                      "tau_inv": da.attrs.get("tau_inv_phys_K2")}
            nc_times = da["valid_time"].values.astype("datetime64[ns]")
            nc_std = da.values
        if not np.array_equal(nc_times, times):
            print(f"  ⚠️  {MC_NC_NAME} time axis does not match the test set — recomputing.")
            return None
        finite = np.isfinite(nc_std)
        if not np.allclose(std[finite], nc_std[finite], rtol=0.0, atol=1e-6):
            print(f"  ⚠️  {MC_STD_NAME} does not match {MC_NC_NAME} "
                  f"(saved by different runs) — recomputing.")
            return None

    current = {"T": int(T), "s": float(s), "tau_inv": float(tau_inv)}
    mismatches = {k: (cached[k], v) for k, v in current.items()
                  if cached[k] is None
                  or not np.isclose(float(cached[k]), v, rtol=1e-9, atol=0.0)}
    if mismatches:
        print(f"  ⚠️  Saved MC outputs were made with different settings ({source}) — recomputing:")
        for k, (cached_val, current_val) in mismatches.items():
            print(f"    {k}: saved={cached_val}  current={current_val}")
        return None

    if not os.path.exists(meta_path):
        _write_mc_cache_meta(meta_path, model_sha256, T, s, tau_inv, expected_shape,
                             first_time, last_time)
        print(f"  ✓ Legacy MC outputs verified against {source}; wrote {MC_CACHE_META_NAME}")

    print(f"  ✓ Reusing saved MC Dropout outputs ({MC_MEAN_NAME}, {MC_STD_NAME}): "
          f"T={T}, s={s:.4f}, tau_inv={tau_inv:.4f} K², model {model_sha256[:12]}")
    print(f"    Skipped {T} MC forward passes. Set FORCE_RECOMPUTE_MC = True to rerun them.")
    return mean.astype(np.float32), std.astype(np.float32)


def _write_mc_cache_meta(meta_path, model_sha256, T, s, tau_inv, shape,
                         first_time, last_time, inputs_sha256=None):
    meta = {
        "model_sha256": model_sha256,
        "T": int(T),
        "s": float(s),
        "tau_inv": float(tau_inv),
        "shape": list(shape),
        "first_time": first_time,
        "last_time": last_time,
    }
    if inputs_sha256 is not None:
        meta["inputs_sha256"] = inputs_sha256
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)


def MC_uncertainty_estimation_cached(model, test_inputs, scaler_high_t2m,
                                     test_times, lats, lons, OUTPUT_DIR, s,
                                     tau_inv, MODEL_PATH,
                                     valid_mask=None,
                                     T=50,
                                     p_keep=0.85,
                                     N_train=10000,
                                     weight_decay=1e-3,
                                     force=False,
                                     inputs_sha256=None):
    """
    Step 8 with reuse: load mc_mean.npy / mc_std.npy when they match the
    current model, calibration (s, tau_inv), T and test set (see
    _load_cached_mc); otherwise run MC_uncertainty_estimation() and save
    mc_mean.npy, mc_std.npy and mc_test_cache.json.

    force : True reruns the MC passes even if valid saved outputs exist.
    inputs_sha256 : optional arrays_sha256() of the model inputs; when given,
                    saved outputs are reused only if made from the same data.

    Returns the same (mean_test_denorm, std_test_denorm) as
    MC_uncertainty_estimation().
    """
    model_sha256 = (_file_sha256(MODEL_PATH)
                    if MODEL_PATH and os.path.exists(MODEL_PATH) else None)
    expected_shape = (len(test_times), len(lats), len(lons))

    if force:
        print("  FORCE_RECOMPUTE_MC = True — rerunning MC Dropout on the test set.")
    elif model_sha256 is None:
        print(f"  ⚠️  Model file {MODEL_PATH} not found, so saved MC outputs "
              f"cannot be verified — recomputing.")
    else:
        cached = _load_cached_mc(OUTPUT_DIR, expected_shape, test_times,
                                 s, tau_inv, T, model_sha256, inputs_sha256)
        if cached is not None:
            return cached

    mean_test_denorm, std_test_denorm = MC_uncertainty_estimation(
        model, test_inputs, scaler_high_t2m, test_times, lats, lons, OUTPUT_DIR, s,
        tau_inv=tau_inv, valid_mask=valid_mask, T=T, p_keep=p_keep,
        N_train=N_train, weight_decay=weight_decay,
    )

    np.save(os.path.join(OUTPUT_DIR, MC_MEAN_NAME), mean_test_denorm)
    np.save(os.path.join(OUTPUT_DIR, MC_STD_NAME), std_test_denorm)
    # Written last: if the run dies before this, no sidecar vouches for
    # half-written .npy files.
    if model_sha256 is not None:
        times = np.asarray(test_times).astype("datetime64[ns]")
        _write_mc_cache_meta(os.path.join(OUTPUT_DIR, MC_CACHE_META_NAME),
                             model_sha256, T, s, tau_inv, mean_test_denorm.shape,
                             str(times[0]), str(times[-1]), inputs_sha256)
    return mean_test_denorm, std_test_denorm
