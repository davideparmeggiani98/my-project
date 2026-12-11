"""
transfer_report.py
==================
Scores the Milan-trained SRDRNN on the Po Valley from the files the transfer runs
saved. ONLY the HEADLINE pixels are scored (eval_masks_Po_valley.nc, Build_eval_masks.py):

  headline : land, TINITALY elevation <= 300 m, with DEM data, MINUS the pixels outside the main valley
             listed in po_valley_headline_mask_dropped_pixels.csv (foothills, Ligurian/Adriatic coast,
             lagoon; 147 pixels), MINUS the XX training region (MILAN_BOX, in-domain in space; --keep-milan-box
             keeps it and adds the strata 'excl. XX training region' / 'XX training region only')   <- the transfer score
  headline, water-adjacent : headline pixels next to a masked (water) coarse cell, shown apart

Water (sea and lakes), land above 300 m and pixels outside Italy never appear in any table,
figure or CSV. The mask is enforced HERE as well, whatever the input files hold, so outputs of
a run made without it cannot leak excluded pixels either.

Inputs (any that exist are used)
  tiles run  <root>/valley_tiles_<y0>_<y1>/ : obs.nc, pred_full_det.nc, pred_tile_det.nc,
                                              pred_tile_mc.nc, pred_tile_mc_std.nc
  stride run <root>/valley_tiles_<y0>_<y1>_stride2x2/ : same files, scored as run "tiles_stride2x2" (if present)
  full run   <root>/full_<y0>_<y1>/         : y.nc, predictions.nc, predictions_mc_mean.nc,
                                              epistemic_uncertainty_test.nc (epistemic MC std)
  masks      eval_masks_Po_valley.nc (next to this script by default)
  dropped    po_valley_headline_mask_dropped_pixels.csv (next to this script; --dropped '' = keep them)
  baseline   ERA5 0.1 deg t2m bilinearly interpolated to the fine grid (--era5)

All methods are compared on the SAME pixels and steps (finite observation, every
prediction and the baseline). No NaN is filled. This script needs no TensorFlow.

Usage (from the run folder)
    python transfer_report.py
    python transfer_report.py --years 2014 2020 --era5 ERA5_LST_1986_2020_clipped_Po_valley.nc
"""

import argparse
import os
import warnings

import numpy as np
import pandas as pd
import xarray as xr

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "transfer_from_milan")
MILAN_LAT, MILAN_LON = 45.4642, 9.1900
Z = {"68%": 0.994458, "90%": 1.644854, "95%": 1.959964, "99%": 2.575829}   # two-sided normal
DIST_BINS = [0, 25, 50, 100, 150, 200, np.inf]
DIST_LABELS = ["0-25km", "25-50km", "50-100km", "100-150km", "150-200km", ">200km"]
HEAD = "HEADLINE (land <=300 m, main valley, excl. XX training region)"
INTERIOR = "headline, interior (not water-adjacent)"
ADJACENT = "headline, water-adjacent"
WEST_LON = 8.1                      # west edge = Piedmont foothills; defined AFTER seeing the maps (post hoc), so
EXCL_WEST = f"headline, excl. west edge (lon >= {WEST_LON}E)"   # the headline score is always printed with and without it
WEST = f"headline, west edge only (lon < {WEST_LON}E)"
# Run XX training region (config.TRAIN_REGION: 13x19 coarse = 26x38 fine cells of 0.05 deg; cell edges, from
# the XX run's lst_climatology.npz lats/lons). XX trained on random 7x13 crops ANYWHERE in it, so all of its
# pixels are in-domain in space (different years only), and the headline (pure-transfer score) excludes them.
# (Name kept from the XVII transfer, whose training window was the 7x13 Milan box 45.05-45.75N, 8.45-9.75E.)
MILAN_BOX = dict(lat=(44.75, 46.05), lon=(8.15, 10.05))
EXCL_MILAN = "headline, excl. XX training region"
MILAN_ONLY = "headline, XX training region only"


def milan_box(lat, lon):
    """(H, W) boolean mask of the Milan training window on a (lat, lon) grid of pixel centres."""
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    return ((la >= MILAN_BOX["lat"][0]) & (la <= MILAN_BOX["lat"][1]) &
            (lo >= MILAN_BOX["lon"][0]) & (lo <= MILAN_BOX["lon"][1]))
# East Alps / Friuli corner (post hoc box, the same one as the "north-east" region below)
NE_LON, NE_LAT = 12.2, 45.5
EXCL_FRIULI = f"headline, excl. east Alps/Friuli (lon>{NE_LON}E & lat>{NE_LAT}N)"
FRIULI_ONLY = f"headline, east Alps/Friuli only (lon>{NE_LON}E & lat>{NE_LAT}N)"
# Exclusive regions, assigned in this order (post hoc boxes, for describing where the skill comes from)
REGION_ORDER = [f"west edge (lon<{WEST_LON}E)", "north-east (lon>12.2E, lat>45.5N)", "east/Adriatic (lon>12E, lat<45.5N)",
                "south Apennine strip (lat<44.6N, lon<12E)", "rest of the valley"]


# ───────────────────────────── helpers ─────────────────────────────────────
def load_t2m(path):
    """First field of a NetCDF as (valid_time, latitude, longitude): 't2m' in the prediction files,
    't2m_epistemic_uncertainty' (epistemic MC std) in epistemic_uncertainty_test.nc."""
    ds = xr.open_dataset(path)
    name = "t2m" if "t2m" in ds else list(ds.data_vars)[0]
    return ds[name].transpose("valid_time", "latitude", "longitude").sortby("valid_time")


def scores(pred, obs):
    """pred, obs: 1D float arrays of the same finite samples."""
    if pred.size == 0:
        return dict(n=0, rmse=np.nan, mae=np.nan, bias=np.nan, r2=np.nan, kge=np.nan, std_ratio=np.nan,
                    var_obs=np.nan, var_pred=np.nan, var_ratio=np.nan, err_var=np.nan)
    e = pred - obs
    sst = ((obs - obs.mean()) ** 2).sum()
    r = np.corrcoef(pred, obs)[0, 1] if pred.std() > 0 and obs.std() > 0 else np.nan
    alpha, beta = pred.std() / obs.std(), pred.mean() / obs.mean()
    # Variances (K^2) of the pooled samples: var_ratio = var_pred / var_obs (= std_ratio^2, <1 means damped
    # variability); err_var = variance of the error, so MSE = bias^2 + err_var (rmse^2 = bias^2 + err_var).
    return dict(n=int(pred.size), rmse=float(np.sqrt((e ** 2).mean())), mae=float(np.abs(e).mean()),
                bias=float(e.mean()), r2=float(1 - (e ** 2).sum() / sst),
                kge=float(1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)),
                std_ratio=float(alpha), var_obs=float(obs.var()), var_pred=float(pred.var()),
                var_ratio=float(pred.var() / obs.var()), err_var=float(e.var()))


def bilinear_to(era5_path, like):
    """
    ERA5 t2m bilinearly interpolated onto the fine grid of `like` (edge cells linearly extrapolated).
    ERA5-Land is NaN over water, so a fine pixel next to water has a NaN neighbour: there the
    interpolation is renormalised over the valid neighbours only (weights clipped to [0, 1]).
    Pixels whose four neighbours are all valid are interpolated exactly as before. Without this
    the baseline is NaN at the coast and those pixels drop out of every method's score.
    """
    era = load_t2m(era5_path).sortby(["latitude", "longitude"])
    miss = np.setdiff1d(like.valid_time.values, era.valid_time.values)
    if miss.size:
        raise ValueError(f"{miss.size} steps of the predictions are missing from {era5_path}")
    era = era.sel(valid_time=like.valid_time.values)

    def w(src, dst):
        i1 = np.clip(np.searchsorted(src, dst), 1, src.size - 1)
        i0 = i1 - 1
        return i0, i1, (dst - src[i0]) / (src[i1] - src[i0])

    i0, i1, wy = w(era.latitude.values, like.latitude.values)
    j0, j1, wx = w(era.longitude.values, like.longitude.values)
    e = era.values.astype(np.float64)
    rows = e[:, i0, :] * (1 - wy)[None, :, None] + e[:, i1, :] * wy[None, :, None]
    out = rows[:, :, j0] * (1 - wx)[None, None, :] + rows[:, :, j1] * wx[None, None, :]   # NaN if any neighbour is NaN

    ok = np.isfinite(e)
    e0 = np.where(ok, e, 0.0)
    wyc, wxc = np.clip(wy, 0, 1), np.clip(wx, 0, 1)
    num = np.zeros_like(out)
    den = np.zeros_like(out)
    for ii, wi in ((i0, 1 - wyc), (i1, wyc)):
        for jj, wj in ((j0, 1 - wxc), (j1, wxc)):
            wgt = (wi[:, None] * wj[None, :])[None] * ok[:, ii][:, :, jj]
            num += e0[:, ii][:, :, jj] * wgt
            den += wgt
    with np.errstate(invalid="ignore", divide="ignore"):
        fallback = np.where(den > 0, num / den, np.nan)
    out = np.where(np.isfinite(out), out, fallback)
    return xr.DataArray(out.astype(np.float32), coords=like.coords, dims=like.dims)


def load_masks(path, like):
    m = xr.open_dataset(path)
    for ax in ("latitude", "longitude"):
        a, b = m[ax].values, like[ax].values
        if a.shape != b.shape or not np.allclose(a, b, atol=1e-4):
            raise ValueError(f"The mask grid and the prediction grid differ in {ax} "
                             f"({a.shape} vs {b.shape}): rebuild the masks on this grid.")
    return {k: m[k].values for k in m.data_vars}, m


def load_dropped(path, like):
    """(H, W) boolean mask of the pixels listed (latitude, longitude centres) in the dropped-pixels CSV."""
    d = pd.read_csv(path)
    lat, lon = like.latitude.values, like.longitude.values
    i = np.abs(lat[:, None] - d.latitude.values[None]).argmin(0)
    j = np.abs(lon[:, None] - d.longitude.values[None]).argmin(0)
    if np.abs(lat[i] - d.latitude.values).max() > 1e-3 or np.abs(lon[j] - d.longitude.values).max() > 1e-3:
        raise ValueError(f"{path}: some pixel centres are not on the prediction grid.")
    out = np.zeros((lat.size, lon.size), bool)
    out[i, j] = True
    return out


def add_skill(df, by):
    """skill_vs_bilinear_pct = 100 * (1 - rmse / rmse of bilinear_ERA5) within each group of `by`."""
    if "bilinear_ERA5" not in set(df.method):
        return df
    ref = df.assign(_b=np.where(df.method == "bilinear_ERA5", df.rmse, np.nan)).groupby(by)["_b"].transform("max")
    df["skill_vs_bilinear_pct"] = 100 * (1 - df.rmse / ref)
    return df


def region_masks(lat, lon, headline):
    """Exclusive (H, W) boolean masks of REGION_ORDER over the headline pixels."""
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    boxes = [lo < WEST_LON, (lo > NE_LON) & (la > NE_LAT), (lo > 12.0) & (la < 45.5), (la < 44.6) & (lo < 12.0)]
    out, left = {}, headline.copy()
    for name, b in zip(REGION_ORDER[:-1], boxes):
        out[name] = left & b
        left = left & ~b
    out[REGION_ORDER[-1]] = left
    return out


def distance_km(lat, lon):
    lo, la = np.meshgrid(lon, lat)
    return np.sqrt(((la - MILAN_LAT) * 111.0) ** 2 + ((lo - MILAN_LON) * 111.0 * np.cos(np.radians(MILAN_LAT))) ** 2)


# ───────────────────────────── one group of runs ───────────────────────────
def report_group(tag, obs_path, fields, std_path, era5_path, masks, out_dir):
    """fields: {name: path}. Returns the DataFrames of this group."""
    print("\n" + "=" * 100 + f"\nRUN: {tag}\n" + "=" * 100)
    obs = load_t2m(obs_path)
    preds = {k: load_t2m(p) for k, p in fields.items()}
    # same steps for everything
    times = obs.valid_time.values
    for p in preds.values():
        times = np.intersect1d(times, p.valid_time.values)
    obs = obs.sel(valid_time=times)
    preds = {k: p.sel(valid_time=times) for k, p in preds.items()}
    std = load_t2m(std_path).sel(valid_time=times) if std_path and os.path.exists(std_path) else None
    if era5_path:
        preds["bilinear_ERA5"] = bilinear_to(era5_path, obs)
    print(f"  {len(times)} steps, grid {obs.shape[1]} x {obs.shape[2]}; methods: {list(preds)}")

    O = obs.values.astype(np.float32)
    P = {k: v.values.astype(np.float32) for k, v in preds.items()}
    headline = masks["headline"].astype(bool)
    adj = masks["water_adjacent"].astype(bool)
    n_obs_all = int(np.isfinite(O).sum())
    # EVALUATION MASK, enforced here whatever the input files hold: nothing outside the headline is scored
    O = np.where(headline[None], O, np.nan).astype(np.float32)
    common = np.isfinite(O)
    n_obs_head = int(common.sum())
    for v in P.values():
        common &= np.isfinite(v)
    print(f"  evaluation mask: {int(headline.sum())} headline pixels of {headline.size}; "
          f"{n_obs_all - n_obs_head:,} observations outside it dropped ({100 * (n_obs_all - n_obs_head) / max(n_obs_all, 1):.1f}%)")
    print(f"  samples with observation and every method: {common.sum():,} of {n_obs_head:,} headline observations "
          f"({100 * common.sum() / max(n_obs_head, 1):.1f}%)")

    west = (obs.longitude.values < WEST_LON)[None, :] & np.ones_like(headline)
    la2, lo2 = np.meshgrid(obs.latitude.values, obs.longitude.values, indexing="ij")
    milan = milan_box(obs.latitude.values, obs.longitude.values)
    friuli = (la2 > NE_LAT) & (lo2 > NE_LON)
    strata = {HEAD: headline}
    if (headline & milan).any():              # only with --keep-milan-box: the headline then holds the Milan window
        strata.update({EXCL_MILAN: headline & ~milan, MILAN_ONLY: headline & milan})
    strata.update({EXCL_FRIULI: headline & ~friuli, FRIULI_ONLY: headline & friuli,
                   EXCL_WEST: headline & ~west, WEST: headline & west,
                   INTERIOR: headline & ~adj, ADJACENT: headline & adj})

    def sample(mask2d, k):
        sel = common & mask2d[None, :, :]
        return P[k][sel].astype(np.float64), O[sel].astype(np.float64)

    # 1) strata. "pixels" = pixels that actually contribute samples (not the mask size)
    rows = []
    for sname, m in strata.items():
        npx = int((common & m[None]).any(0).sum())
        for k in P:
            p, o = sample(m, k)
            rows.append(dict(run=tag, stratum=sname, method=k, pixels=npx, **scores(p, o)))
    df_str = add_skill(pd.DataFrame(rows), ["stratum"])

    # 1b) regions (exclusive, post hoc boxes): where does the skill over bilinear come from
    rows = []
    for rname, m in region_masks(obs.latitude.values, obs.longitude.values, headline).items():
        npx = int((common & m[None]).any(0).sum())
        for k in P:
            p, o = sample(m, k)
            rows.append(dict(run=tag, region=rname, method=k, pixels=npx, **scores(p, o)))
    df_reg = add_skill(pd.DataFrame(rows), ["region"])

    # 2) distance from Milan, headline only
    dist = distance_km(obs.latitude.values, obs.longitude.values)
    rows = []
    for b, lab in enumerate(DIST_LABELS):
        m = headline & (dist >= DIST_BINS[b]) & (dist < DIST_BINS[b + 1])
        if not m.any():
            continue
        for k in P:
            p, o = sample(m, k)
            rows.append(dict(run=tag, distance=lab, method=k, pixels=int(m.sum()), **scores(p, o)))
    df_dist = pd.DataFrame(rows)

    # 3) hot tail: observation >= the pixel's own P98 (headline pixels)
    rows = []
    Oh = np.where(common & headline[None], O, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)           # all-NaN pixels outside the headline mask
        p98 = np.nanpercentile(Oh, 98, axis=0)
    hot = common & headline[None] & (O >= p98[None])
    for k in P:
        p, o = P[k][hot].astype(np.float64), O[hot].astype(np.float64)
        rows.append(dict(run=tag, subset="obs >= pixel P98 (headline)", method=k, **scores(p, o)))
    df_hot = pd.DataFrame(rows)

    # 4) coverage of the MC interval (epistemic spread only, no calibration), per stratum
    rows = []
    if std is not None:
        S = std.values.astype(np.float32)
        mc_keys = [k for k in P if "mc" in k]
        for k in mc_keys:
            for sname in [s for s in (HEAD, EXCL_MILAN, EXCL_FRIULI, ADJACENT) if s in strata]:
                sel = common & strata[sname][None] & np.isfinite(S)
                z = np.abs(O[sel] - P[k][sel]) / S[sel]
                rows.append(dict(run=tag, method=k, stratum=sname, n=int(sel.sum()),
                                 mean_std_K=float(S[sel].mean()) if sel.any() else np.nan,
                                 **{f"cov_{q}": float((z <= zq).mean()) if z.size else np.nan for q, zq in Z.items()}))
    df_cov = pd.DataFrame(rows)

    # print the main table
    print("\n  HEADLINE (land, elevation <= 300 m, with DEM data): same pixels and steps for every method")
    h = df_str[df_str.stratum == HEAD].set_index("method")
    print(h[["pixels", "n", "rmse", "mae", "bias", "r2", "kge", "std_ratio",
             "var_obs", "var_pred", "var_ratio", "err_var"]].round(3).to_string())
    if "bilinear_ERA5" in h.index:
        for k in h.index:
            if k != "bilinear_ERA5":
                print(f"    skill of {k:18s} vs bilinear: RMSE {100 * (1 - h.loc[k, 'rmse'] / h.loc['bilinear_ERA5', 'rmse']):+.1f}%")
    print("\n  RMSE (K) by stratum")
    print(df_str.pivot(index="stratum", columns="method", values="rmse").loc[list(strata)].round(3).to_string())
    print("\n  Bias (K) by stratum")
    print(df_str.pivot(index="stratum", columns="method", values="bias").loc[list(strata)].round(3).to_string())
    print("\n  Variance ratio var(pred)/var(obs) by stratum (1 = variability preserved)")
    print(df_str.pivot(index="stratum", columns="method", values="var_ratio").loc[list(strata)].round(3).to_string())
    if "skill_vs_bilinear_pct" in df_str:
        print("\n  Skill vs bilinear ERA5 (% RMSE reduction) by stratum")
        print(df_str[df_str.method != "bilinear_ERA5"].pivot(index="stratum", columns="method", values="skill_vs_bilinear_pct")
              .loc[list(strata)].round(1).to_string())
    print("\n  Pixels contributing samples (mask size in brackets): " + "; ".join(
        f"{s}: {df_str[df_str.stratum == s].pixels.iloc[0]} [{int(m.sum())}]" for s, m in strata.items()))
    print("\n  RMSE (K) by region (exclusive post hoc boxes; n pixels in brackets)")
    pr = df_reg.pivot(index="region", columns="method", values="rmse").loc[REGION_ORDER]
    pr.index = [f"{r} [{df_reg[df_reg.region == r].pixels.iloc[0]}]" for r in REGION_ORDER]
    print(pr.round(3).to_string())
    if "skill_vs_bilinear_pct" in df_reg:
        print("  skill vs bilinear (%) by region")
        ps = df_reg[df_reg.method != "bilinear_ERA5"].pivot(index="region", columns="method", values="skill_vs_bilinear_pct").loc[REGION_ORDER]
        ps.index = pr.index
        print(ps.round(1).to_string())
    print("  bias (K) by region")
    pb = df_reg.pivot(index="region", columns="method", values="bias").loc[REGION_ORDER]
    pb.index = pr.index
    print(pb.round(3).to_string())
    if not df_dist.empty:
        print("\n  RMSE (K) by distance from Milan (headline)")
        print(df_dist.pivot(index="distance", columns="method", values="rmse").loc[[d for d in DIST_LABELS if d in set(df_dist.distance)]].round(3).to_string())
    print("\n  Hot tail (obs >= pixel P98, headline)")
    print(df_hot.set_index("method")[["n", "rmse", "bias"]].round(3).to_string())
    if not df_cov.empty:
        print("\n  Coverage of the MC interval, epistemic spread only, not calibrated (nominal 68/90/95/99%)")
        print(df_cov.round(3).to_string(index=False))

    # figures
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        piv = df_str.pivot(index="stratum", columns="method", values="rmse").loc[list(strata)]
        ax = piv.plot(kind="bar", figsize=(12, 5))
        ax.set_ylabel("RMSE (K)"); ax.set_title(f"{tag}: RMSE by stratum (same samples for every method)")
        ax.set_ylim(0, piv.values.max() * 1.3); ax.legend(ncol=len(piv.columns), loc="upper left", fontsize=8)   # legend off the bars
        plt.xticks(rotation=25, ha="right"); plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"{tag}_rmse_by_stratum.png"), dpi=120); plt.close()

        best = [k for k in P if k != "bilinear_ERA5"][-1]
        ext = [obs.longitude.min() - 0.025, obs.longitude.max() + 0.025, obs.latitude.min() - 0.025, obs.latitude.max() + 0.025]
        fig, axs = plt.subplots(1, 3, figsize=(17, 4.6))
        for ax, (key, title) in zip(axs, ((best, f"RMSE (K), {best}"), ("bilinear_ERA5", "RMSE (K), bilinear ERA5"))):
            if key not in P:
                continue
            e2 = np.where(common & strata[HEAD][None], (P[key] - O) ** 2, np.nan)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                im = ax.imshow(np.sqrt(np.nanmean(e2, axis=0)), extent=ext, vmin=0.5, vmax=2.5, cmap="viridis")
            ax.set_title(title + " (headline pixels)"); fig.colorbar(im, ax=ax, shrink=0.8)
        eb = np.where(common & strata[HEAD][None], P[best] - O, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            im = axs[2].imshow(np.nanmean(eb, axis=0), extent=ext, vmin=-2, vmax=2, cmap="RdBu_r")
        axs[2].set_title(f"mean bias (K), {best}"); fig.colorbar(im, ax=axs[2], shrink=0.8)
        fig.tight_layout(); fig.savefig(os.path.join(out_dir, f"{tag}_maps_headline.png"), dpi=120); plt.close(fig)
    except Exception as e:                                   # figures must not lose the tables
        print(f"  (figures skipped: {e})")
    return df_str, df_dist, df_hot, df_cov, df_reg


# ───────────────────────────── main ────────────────────────────────────────
def main():
    global HEAD
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--years", type=int, nargs=2, default=[2014, 2020])
    ap.add_argument("--root", default=ROOT, help="transfer_from_milan folder")
    ap.add_argument("--masks", default=os.path.join(HERE, "eval_masks_Po_valley.nc"))
    ap.add_argument("--keep-milan-box", action="store_true",
                    help="keep the XX training region (MILAN_BOX) in the headline (default: excluded, it is in-domain in space)")
    ap.add_argument("--dropped", default=os.path.join(HERE, "po_valley_headline_mask_dropped_pixels.csv"),
                    help="CSV (latitude, longitude) of headline pixels outside the main valley, removed from the "
                         "headline ('' = keep them)")
    ap.add_argument("--era5", default=os.path.join(HERE, "ERA5_LST_1986_2020_clipped_Po_valley.nc"),
                    help="ERA5 file for the bilinear baseline ('' = skip the baseline)")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    y0, y1 = args.years
    if args.keep_milan_box:
        HEAD = "HEADLINE (land <=300 m, main valley, incl. XX training region)"
    tiles_dir = os.path.join(args.root, f"valley_tiles_{y0}_{y1}")
    full_dir = os.path.join(args.root, f"full_{y0}_{y1}")
    out_dir = args.out_dir or os.path.join(args.root, f"report_{y0}_{y1}")
    os.makedirs(out_dir, exist_ok=True)
    if not os.path.exists(args.masks):
        raise FileNotFoundError(f"{args.masks} not found: run script/Build_eval_masks.py and copy "
                                f"Masks/eval_masks_Po_valley.nc next to this script (or pass --masks).")
    if args.dropped and not os.path.exists(args.dropped):
        raise FileNotFoundError(f"{args.dropped} not found: copy Masks/po_valley_headline_mask_dropped_pixels.csv "
                                f"next to this script (or pass --dropped, or --dropped '' to keep those pixels).")
    era5 = args.era5 if args.era5 and os.path.exists(args.era5) else None
    if not era5:
        print("No ERA5 file: the bilinear baseline is skipped.")

    groups = []
    # tiles = default tiling (valley_tiles_<y0>_<y1>); tiles_stride2x2 = overlapping 2x2-stride tiling
    # (valley_tiles_<y0>_<y1>_stride2x2), scored the same way when its folder exists (run column 'tiles_stride2x2')
    for tag, tdir in (("tiles", tiles_dir), ("tiles_stride2x2", tiles_dir + "_stride2x2")):
        if not os.path.exists(os.path.join(tdir, "obs.nc")):
            continue
        f = {"full_domain_det": "pred_full_det.nc", "tile_det": "pred_tile_det.nc", "tile_mc_mean": "pred_tile_mc.nc"}
        groups.append((tag, os.path.join(tdir, "obs.nc"),
                       {k: os.path.join(tdir, v) for k, v in f.items() if os.path.exists(os.path.join(tdir, v))},
                       os.path.join(tdir, "pred_tile_mc_std.nc")))
    if os.path.exists(os.path.join(full_dir, "y.nc")):
        f = {"transfer_full_det": "predictions.nc", "transfer_full_mc_mean": "predictions_mc_mean.nc"}
        groups.append(("fullrun", os.path.join(full_dir, "y.nc"),
                       {k: os.path.join(full_dir, v) for k, v in f.items() if os.path.exists(os.path.join(full_dir, v))},
                       os.path.join(full_dir, "epistemic_uncertainty_test.nc")))   # epistemic MC std (no calibration)
    if not groups:
        raise FileNotFoundError(f"Neither {tiles_dir} nor {full_dir} holds saved outputs.")

    all_str, all_dist, all_hot, all_cov, all_reg = [], [], [], [], []
    for tag, obs_path, fields, std_path in groups:
        if not fields:
            continue
        like = load_t2m(obs_path)
        masks, _ = load_masks(args.masks, like)
        if args.dropped:
            drop = load_dropped(args.dropped, like)
            n0 = int(masks["headline"].astype(bool).sum())
            masks["headline"] = masks["headline"].astype(bool) & ~drop
            print(f"\n[{tag}] main-valley mask: {n0} headline pixels - {n0 - int(masks['headline'].sum())} dropped "
                  f"(outside the valley) = {int(masks['headline'].sum())}")
        if not args.keep_milan_box:
            n1 = int(masks["headline"].sum())
            masks["headline"] = masks["headline"].astype(bool) & ~milan_box(like.latitude.values, like.longitude.values)
            print(f"[{tag}] XX training region removed: {n1} - {n1 - int(masks['headline'].sum())} = {int(masks['headline'].sum())} "
                  f"headline pixels")
        d = report_group(tag, obs_path, fields, std_path, era5, masks, out_dir)
        for lst, df in zip((all_str, all_dist, all_hot, all_cov, all_reg), d):
            lst.append(df)
    for name, lst in (("scores_by_stratum", all_str), ("scores_by_distance", all_dist),
                      ("scores_hot_tail", all_hot), ("coverage_mc", all_cov), ("scores_by_region", all_reg)):
        df = pd.concat([x for x in lst if not x.empty], ignore_index=True) if any(not x.empty for x in lst) else pd.DataFrame()
        df.to_csv(os.path.join(out_dir, f"{name}.csv"), index=False)
    print(f"\nTables and figures written to {out_dir}")


if __name__ == "__main__":
    main()
