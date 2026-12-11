"""
utils/quantile_mapping.py
─────────────────────────────────────────────────────────────────────────────
Empirical quantile mapping (QM) of the SRDRN t2m predictions against MERIDA.

For every pixel — and, by default, every UTC hour — the mapping is fit on the
VALIDATION years, where both the SRDRN prediction and the observation exist:

    x_qm = F_obs⁻¹( F_pred(x) )

F_pred / F_obs are the empirical CDFs of the validation prediction and
observation, stored as `n_quantiles` matched quantiles and interpolated
linearly. Beyond the outermost fitted quantiles the correction is held
constant (x + the offset at the first / last quantile), so test values warmer
than anything seen in validation are shifted, not clipped.

The mapping is then applied to the TEST predictions and scored against the
test observations. The test observations never enter the fit (fitting on the
data it is scored on would make the evaluation circular), and
run_quantile_mapping() refuses overlapping validation / test timesteps.

Fallback when a group has fewer than `min_samples` valid validation samples:
pixel-hour → that pixel pooled over all hours → the domain-pooled mapping.

Only the prediction is mapped: the MC-Dropout std (and `s`, `tau_inv`) are
left as fit on the raw MC mean.

Outputs (same layout as predictions_test_temporal.nc, so the SRDRN figures are
drawn unchanged):
    predictions_val_temporal.nc, predictions_val_mc_mean.nc,
    X_high_val_temporal.nc                        validation sample the QM is fit on
    predictions_test_qm_<name>.nc                 name = deterministic | mc_mean
    quantile_mapping_<name>.npz                   fitted quantiles
    plots/quantile_mapping/scores_<name>.csv      raw vs QM test scores
    plots/scatter_t2m_qm_<name>.png
    plots/quantile_mapping/bias_change_map_qm_<name>.png   |bias| after − before QM
    plots/quantile_mapping/exceedance_qm_<name>.png/.csv   obs vs raw vs QM exceedance
    plots/metrics/qm_<name>/, plots/metrics/p98/qm_<name>/

Usage (from the project root, once main.py has written the validation files)
----------------------------------------------------------------------------
    python -m utils.quantile_mapping
    python -m utils.quantile_mapping --no_by_hour --n_quantiles 50
─────────────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import argparse
import hashlib
import os
import warnings

import numpy as np
import pandas as pd
import xarray as xr

from utils.spatial_metric_maps import _load_field, plot_spatial_metric_maps
from utils.residual_exceedance_map import plot_residual_exceedance_map
from utils.scatter_plot import plot_scatter_obs_vs_pred
from utils.bias_correction_plots import plot_bias_change_map, plot_exceedance_curves

_PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

VAL_FILES = {
    "deterministic": "predictions_val_temporal.nc",
    "mc_mean":       "predictions_val_mc_mean.nc",
    "obs":           "X_high_val_temporal.nc",
}
TEST_FILES = {
    "deterministic": "predictions_test_temporal.nc",
    "mc_mean":       "predictions_test_mc_mean.nc",
    "obs":           "X_high_test_temporal.nc",
}
LABELS = {
    "deterministic": "SRDRN deterministic + QM",
    "mc_mean":       "SRDRN MC-Dropout mean + QM",
}
_DIMS = ("valid_time", "latitude", "longitude")


def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ─────────────────────────────────────────────────────────────────────────────
# Validation sample (needs the model; everything below it works on files)
# ─────────────────────────────────────────────────────────────────────────────
def save_validation_predictions(model, val_inputs, scaler_high_t2m, y_val_target,
                                val_times, lats, lons, output_dir, model_path, T):
    """
    Save the deterministic and MC-Dropout-mean predictions and the observations
    for the validation years as NetCDF, masked with the target's validity
    channel — the sample the quantile mapping is fit on. The T-pass MC run is
    skipped when files written for the same model file (sha256), T and number
    of validation timesteps already exist. Returns {name: path}.
    """
    paths = {k: os.path.join(output_dir, f) for k, f in VAL_FILES.items()}
    model_sha256 = _file_sha256(model_path) if model_path and os.path.isfile(model_path) else ""

    if model_sha256 and all(os.path.isfile(p) for p in paths.values()):
        try:
            fresh = True
            for p in paths.values():
                with xr.open_dataset(p) as ds:
                    # DataArray.to_netcdf stores attrs on the variable, not the dataset
                    attrs = ds["t2m"].attrs
                    fresh = fresh and (attrs.get("model_sha256") == model_sha256
                                       and int(attrs.get("T_mc_passes", -1)) == int(T)
                                       and ds.sizes.get("valid_time") == len(val_times))
            if fresh:
                print(f"  ✓ Reusing validation predictions (model {model_sha256[:12]}, T={T})")
                return paths
        except Exception as e:
            print(f"  [WARN] Could not check cached validation predictions ({e}) — recomputing.")

    # Only this step needs TensorFlow; imported here so the CLI runs without it.
    from utils.denormalization import denormalize_predictions
    from utils.MC_unc_est import compute_mc_epistemic_uncertainty

    valid = (y_val_target[..., 1] == 1.0)

    print("  Deterministic predictions on the validation set...")
    det = denormalize_predictions(model.predict(val_inputs, verbose=1),
                                  scaler_high_t2m).squeeze(-1)
    mc_mean, _, _ = compute_mc_epistemic_uncertainty(
        model, val_inputs, scaler_high_t2m, T=T, tau_inv=None,
        verbose_prefix="Validation (QM)")
    obs = denormalize_predictions(y_val_target[..., 0:1], scaler_high_t2m).squeeze(-1)

    for key, arr, long_name in (
        ("deterministic", det,                 "SRDRN deterministic 2m temperature (validation)"),
        ("mc_mean",       mc_mean.squeeze(-1), "SRDRN MC-Dropout ensemble mean 2m temperature (validation)"),
        ("obs",           obs,                 "High-resolution 2m temperature (validation ground truth)"),
    ):
        assert arr.shape == valid.shape, f"{key} {arr.shape} != target grid {valid.shape}"
        xr.DataArray(
            np.where(valid, arr, np.nan).astype(np.float32),
            coords={"valid_time": val_times, "latitude": lats, "longitude": lons},
            dims=_DIMS,
            name="t2m",
            attrs={"units": "K", "long_name": long_name,
                   "model_sha256": model_sha256, "T_mc_passes": int(T)},
        ).sortby("valid_time").to_netcdf(paths[key])
        print(f"  ✓ Saved {paths[key]}")
    return paths


# ─────────────────────────────────────────────────────────────────────────────
# Fit / apply
# ─────────────────────────────────────────────────────────────────────────────
def fit_quantile_mapping(pred, obs, times, n_quantiles=100, by_hour=True, min_samples=100):
    """
    Fit per-pixel empirical quantile mappings on paired (N, H, W) arrays
    (NaN = missing). Returns a dict of plain arrays (saved as .npz):

      tau                   (Q,)          quantile levels (k + 0.5) / Q
      groups                (G,)          UTC hours with their own mapping (empty if not by_hour)
      pred_q, obs_q         (G, Q, H, W)  matched quantiles per hour group
      n, source             (G, H, W)     valid samples per group; 0 = own samples,
                                          1 = pixel pooled over hours, 2 = domain-pooled
      pred_q_all, obs_q_all (Q, H, W)     pooled over hours (also used for unseen hours)
      n_all, source_all     (H, W)        same for the pooled mapping (source 0 or 2)
    """
    pred = np.asarray(pred, dtype=np.float64)
    obs = np.asarray(obs, dtype=np.float64)
    if pred.shape != obs.shape or pred.ndim != 3:
        raise ValueError(f"pred {pred.shape} and obs {obs.shape} must be matching (N, H, W) arrays")
    ok = np.isfinite(pred) & np.isfinite(obs)
    if not ok.any():
        raise ValueError("No valid (prediction, observation) pairs to fit the quantile mapping on.")

    p = np.where(ok, pred, np.nan)
    o = np.where(ok, obs, np.nan)
    tau = (np.arange(n_quantiles) + 0.5) / n_quantiles
    hours = pd.DatetimeIndex(times).hour.values
    min_samples = max(int(min_samples), 2)

    def _quantiles(sel):
        with warnings.catch_warnings():
            # all-NaN pixels give NaN quantiles; they are replaced by a fallback
            warnings.simplefilter("ignore", RuntimeWarning)
            return (np.nanquantile(p[sel], tau, axis=0),
                    np.nanquantile(o[sel], tau, axis=0),
                    ok[sel].sum(axis=0))

    pq_dom, oq_dom = np.quantile(pred[ok], tau), np.quantile(obs[ok], tau)

    pq_all, oq_all, n_all = _quantiles(np.ones(len(hours), dtype=bool))
    pix_few = n_all < min_samples
    pq_all[:, pix_few] = pq_dom[:, None]
    oq_all[:, pix_few] = oq_dom[:, None]

    groups = np.unique(hours) if by_hour else np.array([], dtype=int)
    G, (H, W) = len(groups), pred.shape[1:]
    pred_q = np.empty((G, n_quantiles, H, W))
    obs_q = np.empty((G, n_quantiles, H, W))
    n = np.zeros((G, H, W), dtype=np.int64)
    source = np.zeros((G, H, W), dtype=np.int8)
    for gi, h in enumerate(groups):
        pq, oq, cnt = _quantiles(hours == h)
        few = cnt < min_samples
        pq[:, few] = pq_all[:, few]
        oq[:, few] = oq_all[:, few]
        pred_q[gi], obs_q[gi], n[gi] = pq, oq, cnt
        source[gi] = np.where(pix_few, 2, np.where(few, 1, 0))

    has_obs = ok.any(axis=0)   # pixels never valid need no mapping in the report
    if by_hour:
        src = source[:, has_obs]
        print(f"  QM fit: {G} UTC-hour groups × {int(has_obs.sum())} pixels, {n_quantiles} quantiles, "
              f"median {int(np.median(n[:, has_obs]))} samples per group | fallback to "
              f"all-hour {np.mean(src == 1):.1%}, domain {np.mean(src == 2):.1%}")
    else:
        print(f"  QM fit: {int(has_obs.sum())} pixels pooled over hours, {n_quantiles} quantiles, "
              f"median {int(np.median(n_all[has_obs]))} samples per pixel | fallback to "
              f"domain {np.mean(pix_few[has_obs]):.1%}")

    times = pd.DatetimeIndex(times)
    return dict(
        tau=tau, groups=groups, pred_q=pred_q, obs_q=obs_q, n=n, source=source,
        pred_q_all=pq_all, obs_q_all=oq_all, n_all=n_all,
        source_all=np.where(pix_few, 2, 0).astype(np.int8),
        n_quantiles=n_quantiles, by_hour=bool(by_hour), min_samples=min_samples,
        fit_start=str(times.min()), fit_end=str(times.max()),
    )


def _map_block(x, pq, oq):
    """Map (n, H, W) values through per-pixel matched quantiles (Q, H, W)."""
    out = np.full(x.shape, np.nan)
    for i in range(x.shape[1]):
        for j in range(x.shape[2]):
            xp, fp, v = pq[:, i, j], oq[:, i, j], x[:, i, j]
            y = np.interp(v, xp, fp)
            # constant correction beyond the fitted range
            y = np.where(v < xp[0], v + (fp[0] - xp[0]), y)
            y = np.where(v > xp[-1], v + (fp[-1] - xp[-1]), y)
            out[:, i, j] = y
    return out


def apply_quantile_mapping(pred, times, qmap):
    """Apply a fit_quantile_mapping() result to (N, H, W) predictions at *times*."""
    x = np.asarray(pred, dtype=np.float64)
    hours = pd.DatetimeIndex(times).hour.values
    out = np.full(x.shape, np.nan)
    covered = np.zeros(len(hours), dtype=bool)
    groups = np.asarray(qmap["groups"])
    with np.errstate(invalid="ignore"):
        for gi, h in enumerate(groups):
            sel = hours == h
            if sel.any():
                out[sel] = _map_block(x[sel], qmap["pred_q"][gi], qmap["obs_q"][gi])
                covered |= sel
        rest = ~covered
        if rest.any():
            if groups.size:
                print(f"  [WARN] {int(rest.sum())} timesteps at UTC hours absent from the fit "
                      f"period — using the all-hour mapping for them.")
            out[rest] = _map_block(x[rest], qmap["pred_q_all"], qmap["obs_q_all"])
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Scores
# ─────────────────────────────────────────────────────────────────────────────
def distribution_scores(pred, obs):
    """
    Point and distribution scores on paired (N, H, W) arrays, K.
    p98_bias / p02_bias compare each pixel's predicted and observed percentile
    (the distribution QM corrects); bias_obs_ge_p98 is the mean error at the
    timesteps where the observation is ≥ its pixel's P98 (a conditional error,
    which QM only partly fixes).
    """
    ok = np.isfinite(pred) & np.isfinite(obs)
    p = np.where(ok, pred, np.nan)
    o = np.where(ok, obs, np.nan)
    d = (pred - obs)[ok]
    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        p98_o, p98_p = np.nanpercentile(o, 98, axis=0), np.nanpercentile(p, 98, axis=0)
        p02_o, p02_p = np.nanpercentile(o, 2, axis=0), np.nanpercentile(p, 2, axis=0)
        hot = ok & (o >= p98_o)
        return {
            "n":                   int(ok.sum()),
            "rmse":                float(np.sqrt(np.mean(d ** 2))),
            "mae":                 float(np.mean(np.abs(d))),
            "bias":                float(np.mean(d)),
            "mean_abs_pixel_bias": float(np.nanmean(np.abs(np.nanmean(p - o, axis=0)))),
            "std_ratio":           float(np.nanmean(np.nanstd(p, axis=0) / np.nanstd(o, axis=0))),
            "p98_bias":            float(np.nanmean(p98_p - p98_o)),
            "p02_bias":            float(np.nanmean(p02_p - p02_o)),
            "bias_obs_ge_p98":     float(np.mean((pred - obs)[hot])),
        }


# ─────────────────────────────────────────────────────────────────────────────
# File-based driver
# ─────────────────────────────────────────────────────────────────────────────
def run_quantile_mapping(val_pred_path, val_obs_path, test_pred_path, test_obs_path,
                         out_path, plot_dir, name, label=None, n_quantiles=100,
                         by_hour=True, min_samples=100, make_plots=True, metric_maps=True,
                         var="t2m"):
    """
    Fit QM on the validation files, apply it to the test prediction, save
    *out_path* (masked like the test observations), print and save raw vs QM
    test scores, and draw the SRDRN evaluation figures for the QM prediction.
    Returns {"raw": scores, "qm": scores}.
    """
    label = label or LABELS.get(name, f"{name} + QM")
    vp, vo = xr.align(_load_field(val_pred_path, var), _load_field(val_obs_path, var), join="inner")
    tp, to = xr.align(_load_field(test_pred_path, var), _load_field(test_obs_path, var), join="inner")
    vp, vo, tp, to = (da.transpose(*_DIMS) for da in (vp, vo, tp, to))

    overlap = np.intersect1d(vp["valid_time"].values, tp["valid_time"].values)
    if overlap.size:
        raise ValueError(f"{overlap.size} timesteps are in both the fit and the test files "
                         f"(first: {overlap[0]}) — the QM evaluation would be circular.")
    for c in ("latitude", "longitude"):
        if vp[c].size != tp[c].size or not np.allclose(vp[c].values, tp[c].values):
            raise ValueError(f"Validation and test {c} coordinates differ.")

    print(f"\n  [QM {name}] fit on {vp.sizes['valid_time']} validation steps "
          f"({str(vp['valid_time'].values[0])[:10]} → {str(vp['valid_time'].values[-1])[:10]}), "
          f"applied to {tp.sizes['valid_time']} test steps")
    qmap = fit_quantile_mapping(vp.values, vo.values, vp["valid_time"].values,
                                n_quantiles=n_quantiles, by_hour=by_hour, min_samples=min_samples)
    np.savez(os.path.join(os.path.dirname(os.path.abspath(out_path)), f"quantile_mapping_{name}.npz"), **qmap)

    obs = to.values.astype(np.float64)
    keep = np.isfinite(obs) & np.isfinite(tp.values)
    raw = np.where(keep, tp.values, np.nan).astype(np.float64)
    qm = np.where(keep, apply_quantile_mapping(raw, tp["valid_time"].values, qmap), np.nan)

    xr.DataArray(
        qm.astype(np.float32),
        coords={c: tp[c].values for c in _DIMS},
        dims=_DIMS,
        name=var,
        attrs={
            "units": tp.attrs.get("units", "K"),
            "long_name": f"{label}, 2m temperature",
            "description": (f"{os.path.basename(test_pred_path)} after empirical quantile mapping "
                            f"fit on {os.path.basename(val_pred_path)} vs "
                            f"{os.path.basename(val_obs_path)} ({qmap['fit_start'][:10]} to "
                            f"{qmap['fit_end'][:10]}), per pixel"
                            f"{' and UTC hour' if by_hour else ''}, constant correction "
                            f"beyond the fitted range"),
            "n_quantiles": int(n_quantiles),
            "by_utc_hour": int(by_hour),
            "min_samples": int(qmap["min_samples"]),
        },
    ).to_netcdf(out_path)
    print(f"  ✓ Saved {out_path}")

    scores = {"raw": distribution_scores(raw, obs), "qm": distribution_scores(qm, obs)}
    table = pd.DataFrame(scores).T
    print(f"\n  Test scores, {name} (K; std_ratio = mean per-pixel std pred / std obs):")
    print(table.to_string(float_format=lambda v: f"{v:+.4f}"))
    score_dir = os.path.join(plot_dir, "quantile_mapping")
    os.makedirs(score_dir, exist_ok=True)
    table.to_csv(os.path.join(score_dir, f"scores_{name}.csv"))

    if make_plots:
        _plot_qm_figures(out_path, test_obs_path, plot_dir, name, label, qm, obs, var,
                         metric_maps=metric_maps, raw=raw,
                         lats=tp["latitude"].values, lons=tp["longitude"].values)
    return scores


def _plot_qm_figures(qm_path, obs_path, plot_dir, name, label, qm, obs, var="t2m",
                     metric_maps=True, raw=None, lats=None, lons=None):
    """Same figures as the bilinear benchmark; each one is non-fatal. With
    metric_maps=False only the scatter is drawn — use it when the caller draws
    the metric / exceedance maps for every prediction on shared colour scales
    (utils.comparable_metric_maps), which would otherwise be done twice.
    With *raw* (the uncorrected prediction) the before / after QM bias-change
    map and exceedance curve are drawn too (utils.bias_correction_plots)."""
    metrics_dir = os.path.join(plot_dir, "metrics")
    tag = f"qm_{name}"

    def _try(what, fn):
        try:
            fn()
        except Exception as e:
            print(f"  ⚠️  QM {name} {what} skipped (non-fatal): {e}")

    _try("scatter", lambda: plot_scatter_obs_vs_pred(
        y_pred=qm, y_obs=obs, output_dir=plot_dir, tag=tag,
        valid_mask=np.isfinite(obs), label=label))
    if raw is not None:
        raw_label = label[:-len(" + QM")] if label.endswith(" + QM") else label
        bc_dir = os.path.join(plot_dir, "quantile_mapping")
        if lats is not None and lons is not None:
            _try("bias change map", lambda: plot_bias_change_map(
                raw, qm, obs, lats, lons, bc_dir, tag, label=raw_label, correction="QM"))
        _try("exceedance curve", lambda: plot_exceedance_curves(
            raw, qm, obs, bc_dir, tag, label=raw_label, correction="QM"))
    if not metric_maps:
        return
    _try("metric maps", lambda: plot_spatial_metric_maps(
        qm_path, obs_path, out_dir=os.path.join(metrics_dir, tag), var=var, model_name=label))
    _try("metric maps (P98)", lambda: plot_spatial_metric_maps(
        qm_path, obs_path, out_dir=os.path.join(metrics_dir, "p98", tag),
        var=var, model_name=label, percentile=98))
    for hot in (None, 98):
        _try(f"residual exceedance (hot_percentile={hot})",
             lambda hot=hot: plot_residual_exceedance_map(
                 qm_path, obs_path, out_dir=os.path.join(metrics_dir, "p98", tag),
                 percentile=98, hot_percentile=hot, label=label, var=var))


def quantile_map_srdrn(val_paths, test_paths, output_dir, plot_dir, names=("deterministic", "mc_mean"), **kwargs):
    """
    run_quantile_mapping() for each SRDRN prediction in *names*.
    *val_paths* / *test_paths*: {"deterministic": ..., "mc_mean": ..., "obs": ...}.
    A failure on one prediction does not stop the other.
    """
    results = {}
    for name in names:
        try:
            results[name] = run_quantile_mapping(
                val_paths[name], val_paths["obs"], test_paths[name], test_paths["obs"],
                out_path=os.path.join(output_dir, f"predictions_test_qm_{name}.nc"),
                plot_dir=plot_dir, name=name, **kwargs)
        except Exception as e:
            print(f"  ⚠️  quantile mapping for {name} skipped (non-fatal): {e}")
    return results


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
def _parse_args():
    p = argparse.ArgumentParser(
        description="Quantile-map the SRDRN test predictions with a mapping fit on the validation years."
    )
    p.add_argument("--data_dir",    default=_PROJECT_DIR, help="Folder with the val/test NetCDFs; outputs go here too")
    p.add_argument("--plot_dir",    default=None,         help="Default: <data_dir>/plots")
    p.add_argument("--n_quantiles", type=int, default=100)
    p.add_argument("--min_samples", type=int, default=100)
    p.add_argument("--no_by_hour",  action="store_true",  help="One mapping per pixel, pooled over UTC hours")
    p.add_argument("--skip_plots",  action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    quantile_map_srdrn(
        val_paths={k: os.path.join(args.data_dir, f) for k, f in VAL_FILES.items()},
        test_paths={k: os.path.join(args.data_dir, f) for k, f in TEST_FILES.items()},
        output_dir=args.data_dir,
        plot_dir=args.plot_dir or os.path.join(args.data_dir, "plots"),
        n_quantiles=args.n_quantiles,
        by_hour=not args.no_by_hour,
        min_samples=args.min_samples,
        make_plots=not args.skip_plots,
    )
