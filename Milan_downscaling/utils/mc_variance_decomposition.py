"""
MC-variance decomposition diagnostic.

Answers one question: is the elevated Var_MC in the top uncertainty decile a
STATIC SPATIAL pattern (the model is structurally weak at certain pixels) or a
TEMPORAL response (the model disagrees with itself under unusual conditions,
i.e. distribution shift)?

The two readings imply very different effective sample sizes for the top-decile
error excess, so this also determines whether that excess is significant at all.

Reads only arrays already produced by STEP 8 — no model inference, no retraining.
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def _nan_ptp(a):
    return float(np.nanmax(a) - np.nanmin(a))


def decompose_mc_variance(std_test_denorm,
                          mean_test_denorm,
                          ytest_denorm,
                          valid_mask,
                          test_times,
                          lats,
                          lons,
                          s,
                          tau_inv,
                          out_dir,
                          n_bins=10,
                          verbose=True):
    """
    Parameters
    ----------
    std_test_denorm  : (N, H, W) calibrated predictive std, K  -- STEP 8 output
    mean_test_denorm : (N, H, W) MC ensemble mean, K           -- STEP 8 output
    ytest_denorm     : (N, H, W) ground truth, K
    valid_mask       : (N, H, W) bool, True where the pixel is valid
    test_times       : (N,) datetime64
    lats, lons       : coordinate vectors
    s                : calibration factor from STEP 6
    tau_inv          : observation-noise variance (K^2) from STEP 6
    out_dir          : directory for the three diagnostic figures

    Returns
    -------
    dict of the numbers needed to write the section.
    """
    os.makedirs(out_dir, exist_ok=True)
    res = {}

    # ------------------------------------------------------------------
    # 1. Recover the raw MC variance.
    #    std = s * sqrt(tau_inv + var_mc)  =>  var_mc = (std/s)^2 - tau_inv
    # ------------------------------------------------------------------
    v = (std_test_denorm.astype(np.float64) / s) ** 2 - tau_inv
    v = np.where(valid_mask, v, np.nan)

    # Round-trip check: negative values beyond float error mean s/tau_inv
    # do not match the ones used to build std_test_denorm.
    n_neg = int(np.nansum(v < -1e-9))
    if n_neg:
        print(f"  [WARN] {n_neg:,} pixels with var_mc < 0 after inversion — "
              f"s={s} / tau_inv={tau_inv} may not match STEP 8.")
    v = np.maximum(v, 0.0)

    err = np.where(valid_mask, mean_test_denorm - ytest_denorm, np.nan)

    if verbose:
        print("\n" + "=" * 60)
        print("MC VARIANCE DECOMPOSITION")
        print("=" * 60)
        print(f"  var_mc  mean={np.nanmean(v):.4f} K2  max={np.nanmax(v):.4f} K2")
        print(f"  valid pixels: {int(np.isfinite(v).sum()):,}")

    # ------------------------------------------------------------------
    # 2. Two-way decomposition:  v[t,i,j] ~ grand + a[i,j] + b[t] + resid
    # ------------------------------------------------------------------
    grand = np.nanmean(v)
    a_map = np.nanmean(v, axis=0) - grand          # (H, W) spatial component
    b_ser = np.nanmean(v, axis=(1, 2)) - grand     # (N,)   temporal component

    var_total = float(np.nanvar(v))
    var_a = float(np.nanvar(a_map))
    var_b = float(np.nanvar(b_ser))
    var_resid = max(var_total - var_a - var_b, 0.0)

    res.update(var_total=var_total, var_spatial=var_a,
               var_temporal=var_b, var_residual=var_resid)

    if verbose:
        print("\n[VARIANCE OF Var_MC — WHERE DOES THE STRUCTURE LIVE?]")
        print(f"  total                 : {var_total:.6f}")
        print(f"  spatial  (per-pixel)  : {var_a:.6f}  ({100*var_a/var_total:5.1f}%)")
        print(f"  temporal (per-step)   : {var_b:.6f}  ({100*var_b/var_total:5.1f}%)")
        print(f"  pixel-time residual   : {var_resid:.6f}  ({100*var_resid/var_total:5.1f}%)")
        print("\n  Reading:")
        print("    spatial >> temporal -> static structural weakness; use a")
        print("                           per-pixel tau_inv(lat,lon) instead.")
        print("    temporal comparable -> conditions drive disagreement; check")
        print("                           the temperature response below.")
        print("    residual dominates  -> pixel-time noise; top decile is an")
        print("                           artifact, do not report it.")

    # ------------------------------------------------------------------
    # 3. Top-decile composition and significance
    # ------------------------------------------------------------------
    flat_v = v.ravel()
    finite = np.isfinite(flat_v)
    thr = np.percentile(flat_v[finite], 100 * (n_bins - 1) / n_bins)

    top = np.isfinite(v) & (v >= thr)
    t_idx, i_idx, j_idx = np.nonzero(top)

    n_top = t_idx.size
    n_steps_hit = int(np.unique(t_idx).size)
    n_pix_hit = int(np.unique(i_idx * v.shape[2] + j_idx).size)
    n_steps, n_pix = v.shape[0], v.shape[1] * v.shape[2]

    rmse_top = float(np.sqrt(np.nanmean(err[top] ** 2)))
    rmse_all = float(np.sqrt(np.nanmean(err ** 2)))
    excess = rmse_top / rmse_all - 1.0

    # Two candidate effective sample sizes; the truth is bounded by them.
    se_time = rmse_top / np.sqrt(2 * max(n_steps_hit, 1))
    se_space = rmse_top / np.sqrt(2 * max(n_steps_hit, 1))  # placeholder, see below
    # If the top decile is spread over many nights, nights are the independent
    # unit; if it sits on a few pixels across all nights, nights still are.
    # The binding constraint is the number of DISTINCT NIGHTS represented.
    nights = np.unique(np.asarray(test_times, dtype='datetime64[D]')[t_idx])
    n_nights_hit = int(nights.size)
    se_nights = rmse_top / np.sqrt(2 * max(n_nights_hit, 1))

    res.update(threshold=float(thr), n_top=n_top,
               n_steps_hit=n_steps_hit, n_pixels_hit=n_pix_hit,
               n_nights_hit=n_nights_hit,
               rmse_top=rmse_top, rmse_all=rmse_all, excess=excess)

    if verbose:
        print("\n[TOP-DECILE COMPOSITION]")
        print(f"  threshold var_mc >= {thr:.4f} K2 -> {n_top:,} pixels")
        print(f"  distinct timesteps : {n_steps_hit:,} / {n_steps:,} "
              f"({100*n_steps_hit/n_steps:.1f}%)")
        print(f"  distinct pixels    : {n_pix_hit:,} / {n_pix:,} "
              f"({100*n_pix_hit/n_pix:.1f}%)")
        print(f"  distinct nights    : {n_nights_hit:,}")
        print(f"\n  RMSE in top decile : {rmse_top:.4f} K")
        print(f"  RMSE overall       : {rmse_all:.4f} K")
        print(f"  excess             : {100*excess:+.1f}%")
        print(f"  SE (nights as independent unit): {se_nights:.4f} K")
        print(f"  -> {abs(rmse_top-rmse_all)/max(se_nights,1e-9):.1f} sigma")
        print("     (< 2 sigma: do not report the excess as a finding)")

    # ------------------------------------------------------------------
    # 4. Temperature response — is b[t] driven by warm anomalies?
    # ------------------------------------------------------------------
    t_dom = np.nanmean(np.where(valid_mask, ytest_denorm, np.nan), axis=(1, 2))
    ok = np.isfinite(t_dom) & np.isfinite(b_ser)
    if ok.sum() > 2:
        r_temp = float(np.corrcoef(t_dom[ok], b_ser[ok])[0, 1])
    else:
        r_temp = np.nan
    res['corr_varmc_temperature'] = r_temp

    # The five hottest timesteps: is var_mc actually elevated there?
    hottest = np.argsort(np.where(np.isfinite(t_dom), t_dom, -np.inf))[-5:][::-1]
    v_hot = float(np.nanmean(v[hottest]))
    res['var_mc_hottest5'] = v_hot
    res['var_mc_mean'] = float(grand)

    if verbose:
        print("\n[TEMPERATURE RESPONSE]")
        print(f"  corr(domain-mean T, domain-mean var_mc) = {r_temp:+.3f}")
        print(f"  var_mc on the 5 hottest timesteps : {v_hot:.4f} K2")
        print(f"  var_mc overall mean               : {grand:.4f} K2")
        print(f"  ratio                             : {v_hot/grand:.2f}x")
        for k in hottest:
            print(f"    {str(test_times[k])[:16]}  T={t_dom[k]:.2f} K  "
                  f"var_mc={np.nanmean(v[k]):.4f} K2")
        print("  ratio ~1 -> the OOD/heatwave reading is finished.")

    # ------------------------------------------------------------------
    # 5. Figures
    # ------------------------------------------------------------------
    try:
        # (a) spatial component map
        fig, ax = plt.subplots(figsize=(7, 4.2))
        m = ax.pcolormesh(lons, lats, a_map + grand, shading='auto', cmap='magma')
        fig.colorbar(m, ax=ax, label='time-mean Var$_{MC}$ (K$^2$)')
        ax.set_title('Spatial component of MC variance')
        ax.set_xlabel('longitude'); ax.set_ylabel('latitude')
        fig.savefig(os.path.join(out_dir, 'varmc_spatial_component.png'),
                    dpi=150, bbox_inches='tight')
        plt.close(fig)

        # (b) temporal component vs domain-mean temperature
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.scatter(t_dom[ok], (b_ser + grand)[ok], s=4, alpha=0.25,
                   color='steelblue', edgecolors='none')
        ax.set_xlabel('domain-mean observed T2m (K)')
        ax.set_ylabel('domain-mean Var$_{MC}$ (K$^2$)')
        ax.set_title(f'Temporal component vs temperature (r = {r_temp:+.3f})')
        ax.grid(alpha=0.3)
        fig.savefig(os.path.join(out_dir, 'varmc_vs_temperature.png'),
                    dpi=150, bbox_inches='tight')
        plt.close(fig)

        # (c) observed RMSE per var_mc decile — the spread-skill picture
        order = np.argsort(flat_v[finite])
        ve = flat_v[finite][order]
        ee = err.ravel()[finite][order]
        edges = np.linspace(0, ve.size, n_bins + 1).astype(int)
        rmv, rms = [], []
        for k in range(n_bins):
            sl = slice(edges[k], edges[k + 1])
            rmv.append(np.sqrt(np.mean(ve[sl] + tau_inv) * s ** 2))
            rms.append(np.sqrt(np.mean(ee[sl] ** 2)))
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.plot(rmv, rms, 'o-', color='steelblue')
        lim = [min(rmv + rms) * 0.98, max(rmv + rms) * 1.02]
        ax.plot(lim, lim, 'k--', alpha=0.6, label='perfect')
        ax.set_xlabel('predicted RMV (K)'); ax.set_ylabel('observed RMSE (K)')
        ax.set_title('Spread-skill by uncertainty decile')
        ax.legend(); ax.grid(alpha=0.3)
        fig.savefig(os.path.join(out_dir, 'varmc_spread_skill.png'),
                    dpi=150, bbox_inches='tight')
        plt.close(fig)

        res['rmv_bins'] = list(map(float, rmv))
        res['rmse_bins'] = list(map(float, rms))
        if verbose:
            print(f"\n  Figures written to {out_dir}")
    except Exception as e:
        print(f"  [WARN] figure generation failed (non-fatal): {e}")

    if verbose:
        print("=" * 60 + "\n")

    return res