"""
tile_transfer_valley.py
=======================
Valley-wide tiled inference of the Milan-trained SRDRNN (no retraining).

The Po Valley grid (24x66 coarse) is covered with overlapping Milan-sized
tiles (7x13 coarse -> 14x26 fine); each tile is predicted by the ORIGINAL
Milan model, so its global pooling sees the training extent (see
tile_common.py). Masked coarse cells are filled from the nearest
valid cells. Overlapping predictions are blended with a
pyramid weight that is highest at the tile centre, which removes the tile
seams where the convolutions see zero padding.

Saved (on the full fine grid, NaN outside the valid target):
  obs.nc, pred_full_det.nc (whole-domain model, for comparison),
  pred_tile_det.nc, pred_tile_mc.nc (MC mean), pred_tile_mc_std.nc
  (epistemic std of the MC passes, no calibration), tiles.json,
  sanity_milan_box.json
Metrics, tables and figures: transfer_report.py.

Runtime: all tiles are stacked into one batch dimension. T MC passes are
checkpointed every --ckpt_every passes (mc_checkpoint.npz); if the job hits
the time limit, resubmit the same command and it resumes. Each pass reseeds
the dropout generators with SEED_BASE + pass index, so a resumed run draws
exactly the passes the uninterrupted run would have drawn.

Usage:  python -u tile_transfer_valley.py [--T 50] [--stride 4 7] [--years 2014 2020] [--batch 256]
"""

import os
import json
import time
import argparse
import numpy as np
import xarray as xr

# Shared setup; tile_common imports Transfer_po_valley (paths, split) as tp
from tile_common import tp, load_setup, det_predict, full_domain_det, sanity_milan_box, fill_masked_nearest
from utils.mc_predict import seed_dropout_generators
from utils.MC_unc_est import _file_sha256

SEED_BASE = 20260930


def tile_positions(H, W, h, w, sr, sc):
    """Top-left corners covering the whole grid with strides (sr, sc); the last row/col is flush with the edge."""
    rows = sorted(set(list(range(0, H - h + 1, sr)) + [H - h]))
    cols = sorted(set(list(range(0, W - w + 1, sc)) + [W - w]))
    return [(r, c) for r in rows for c in cols]


def pyramid_weight(hf, wf):
    """Fine-grid blending weight: 1 at the tile edge, rising linearly towards the centre."""
    wr = np.minimum(np.arange(hf) + 1, hf - np.arange(hf))
    wc = np.minimum(np.arange(wf) + 1, wf - np.arange(wf))
    return np.outer(wr, wc).astype(np.float64)


def stitch(tile_preds, positions, weight, uf, H_f, W_f):
    """tile_preds (n_tiles, N, hf, wf) -> weighted mean on the (N, H_f, W_f) grid."""
    N = tile_preds.shape[1]
    hf, wf = weight.shape
    num = np.zeros((N, H_f, W_f))
    den = np.zeros((H_f, W_f))
    for k, (r, c) in enumerate(positions):
        fr, fc = slice(uf * r, uf * r + hf), slice(uf * c, uf * c + wf)
        num[:, fr, fc] += tile_preds[k] * weight
        den[fr, fc] += weight
    with np.errstate(invalid="ignore"):
        return (num / den).astype(np.float32)


def save_field(arr, S, valid, path, **attrs):
    xr.DataArray(np.where(valid, arr, np.nan).astype(np.float32),
                 coords={"valid_time": S.times, "latitude": S.lat_f, "longitude": S.lon_f},
                 dims=("valid_time", "latitude", "longitude"), name="t2m",
                 attrs={"units": "K", **attrs}).to_netcdf(path)


def quick_scores(name, pred, obs, valid):
    d = (pred - obs)[valid]
    print(f"  {name:16s} RMSE {np.sqrt(np.mean(d ** 2)):.3f} K   bias {d.mean():+.3f} K")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--T", type=int, default=50, help="MC-Dropout passes (MC-mean sampling noise ~0.05 K at T=50)")
    ap.add_argument("--stride", type=int, nargs=2, default=[4, 7], help="tile stride in coarse cells (rows, cols)")
    ap.add_argument("--years", type=int, nargs=2, default=[tp.test_years[0], tp.test_years[-1]])
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--ckpt_every", type=int, default=5, help="save MC progress every N passes")
    ap.add_argument("--no_mc", action="store_true")
    ap.add_argument("--tag", default="", help="suffix of the output folder (e.g. _stride2x2), so a new stride does not "
                                              "overwrite the existing valley_tiles_<years> results")
    args = ap.parse_args()
    years = list(range(args.years[0], args.years[1] + 1))
    out_dir = os.path.join(tp.PO_OUTPUT_ROOT, f"valley_tiles_{years[0]}_{years[-1]}{args.tag}")
    os.makedirs(out_dir, exist_ok=True)

    S = load_setup(years)
    h, w, uf = S.h, S.w, S.uf
    H, W = len(S.lat_c), len(S.lon_c)
    H_f, W_f = len(S.lat_f), len(S.lon_f)
    N = len(S.times)

    # ── 1) Whole-domain model (the "before") + Milan-box sanity check ─────────
    full_det = full_domain_det(S)
    sanity_milan_box(S, full_det, out_json=os.path.join(out_dir, "sanity_milan_box.json"))
    save_field(S.obs, S, S.valid, os.path.join(out_dir, "obs.nc"), long_name="MERIDA t2m (ground truth)")
    save_field(full_det, S, S.valid, os.path.join(out_dir, "pred_full_det.nc"),
               long_name="Milan model rebuilt at the full Po Valley size, deterministic")

    # ── 2) Tiles: keep those with any valid target pixel ──────────────────────
    # S.valid is already restricted to the headline pixels (load_setup -> utils.eval_mask), so only
    # tiles that cover a scored pixel are run, and no field saved below holds an excluded pixel.
    valid_px = S.valid.mean(0) >= 0.5                                  # (H_f, W_f)
    print(f"  headline pixels to cover: {int(valid_px.sum())} of {valid_px.size}")
    positions = [(r, c) for r, c in tile_positions(H, W, h, w, *args.stride)
                 if valid_px[uf * r:uf * (r + h), uf * c:uf * (c + w)].any()]
    cover = np.zeros((H_f, W_f), int)
    for r, c in positions:
        cover[uf * r:uf * (r + h), uf * c:uf * (c + w)] += 1
    assert (cover[valid_px] > 0).all(), "some valid pixels are not covered by any tile"
    print(f"\n[tiles] {len(positions)} tiles of {h}x{w} coarse, stride {tuple(args.stride)}; "
          f"valid pixels covered by {cover[valid_px].min()}-{cover[valid_px].max()} tiles")
    with open(os.path.join(out_dir, "tiles.json"), "w") as f:
        json.dump({"positions_rc": positions, "tile_hw_coarse": [h, w], "stride": args.stride,
                   "lat_c": S.lat_c.tolist(), "lon_c": S.lon_c.tolist()}, f)

    # Stack every tile along the batch axis (tile-major), coarse inputs nearest-filled
    stacked = []
    for k in range(len(S.full_inputs)):
        parts = []
        for r, c in positions:
            if k < S.n_coarse:
                parts.append(fill_masked_nearest(S.full_inputs[k][:, r:r + h, c:c + w]))
            else:
                parts.append(S.full_inputs[k][:, uf * r:uf * (r + h), uf * c:uf * (c + w)])
        stacked.append(np.concatenate(parts, axis=0))
        del parts
    assert [a.shape[1:] for a in stacked] == S.in_shapes
    n_tiles = len(positions)
    weight = pyramid_weight(uf * h, uf * w)
    masked_share = 1 - np.mean([S.full_inputs[0][:, r:r + h, c:c + w, 1].mean() for r, c in positions])
    print(f"  stacked samples: {stacked[0].shape[0]:,} ({n_tiles} tiles x {N} steps); "
          f"masked coarse cells filled: {100 * masked_share:.1f}%")

    # ── 3) Tiled deterministic ─────────────────────────────────────────────────
    t0 = time.time()
    tile_det = det_predict(S.milan_model, stacked, S.sc_high_t2m, batch_size=args.batch)
    tile_det = stitch(tile_det.reshape(n_tiles, N, uf * h, uf * w), positions, weight, uf, H_f, W_f)
    save_field(tile_det, S, S.valid, os.path.join(out_dir, "pred_tile_det.nc"),
               long_name="Milan model on Milan-sized tiles, deterministic, blended")
    print(f"  tiled deterministic done in {(time.time() - t0) / 60:.1f} min")

    print("\n[quick scores, all valid pixels]")
    quick_scores("full-domain det", full_det, S.obs, S.valid)
    quick_scores("tile det", tile_det, S.obs, S.valid)
    if args.no_mc:
        return

    # ── 4) Tiled MC Dropout, checkpointed ─────────────────────────────────────
    ckpt = os.path.join(out_dir, "mc_checkpoint.npz")
    sig = {"model_sha256": _file_sha256(tp.MODEL_PATH), "years": years, "stride": args.stride,
           "n_tiles": n_tiles, "N": N, "seed_base": SEED_BASE}
    n_samples = stacked[0].shape[0]
    s1 = np.zeros((n_samples, uf * h, uf * w))
    s2 = np.zeros_like(s1)
    t_done = 0
    if os.path.exists(ckpt):
        z = np.load(ckpt, allow_pickle=False)
        if json.loads(str(z["sig"])) == sig and int(z["t_done"]) <= args.T:
            s1, s2, t_done = z["s1"], z["s2"], int(z["t_done"])
            print(f"  resuming MC from checkpoint: {t_done}/{args.T} passes done")
        else:
            print("  checkpoint does not match this run (model/years/tiles) — starting over")
    for t in range(t_done, args.T):
        tp_start = time.time()
        seed_dropout_generators(S.milan_model, SEED_BASE + t)
        for i in range(0, n_samples, args.batch):
            p = S.milan_model([a[i:i + args.batch] for a in stacked], training=True)
            p = np.asarray(p, dtype=np.float64)[..., 0]
            s1[i:i + args.batch] += p
            s2[i:i + args.batch] += p * p
        done = t + 1
        dt = time.time() - tp_start
        print(f"  MC pass {done}/{args.T}: {dt / 60:.1f} min  (ETA {dt * (args.T - done) / 3600:.1f} h)", flush=True)
        if done % args.ckpt_every == 0 or done == args.T:
            np.savez(ckpt + ".tmp.npz", s1=s1, s2=s2, t_done=done, sig=json.dumps(sig))
            os.replace(ckpt + ".tmp.npz", ckpt)

    # Normalized-space moments -> physical (StandardScaler: x = z * scale + mean)
    scale = float(S.sc_high_t2m.scale_[0])
    mean_n = s1 / args.T
    var_n = np.maximum(s2 / args.T - mean_n ** 2, 0.0) * args.T / max(args.T - 1, 1)
    mc_mean = mean_n * scale + float(S.sc_high_t2m.mean_[0])
    var_mc = var_n * scale ** 2
    mc_mean = stitch(mc_mean.reshape(n_tiles, N, uf * h, uf * w), positions, weight, uf, H_f, W_f)
    var_mc = stitch(var_mc.reshape(n_tiles, N, uf * h, uf * w), positions, weight, uf, H_f, W_f)
    mc_std = S.s_milan * np.sqrt(S.tau_inv + var_mc)
    save_field(mc_mean, S, S.valid, os.path.join(out_dir, "pred_tile_mc.nc"),
               long_name="Milan model on Milan-sized tiles, MC-Dropout mean, blended", T_mc_passes=args.T)
    save_field(mc_std, S, S.valid, os.path.join(out_dir, "pred_tile_mc_std.nc"),
               long_name="Epistemic uncertainty (std of the MC Dropout passes, no calibration)", T_mc_passes=args.T,
               calibration_factor=S.s_milan, tau_inv_phys_K2=S.tau_inv)
    quick_scores("tile MC mean", mc_mean, S.obs, S.valid)
    print(f"  -> {out_dir}")


if __name__ == "__main__":
    main()
