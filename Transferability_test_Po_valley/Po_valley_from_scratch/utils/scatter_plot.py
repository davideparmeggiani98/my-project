"""
utils/scatter_plot.py
─────────────────────────────────────────────────────────────────────────────
Scatter plot  —  Downscaled (predicted) vs Observed t2m
                 + residuals (downscaled − observed) vs Observed t2m
─────────────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations
import os
from pathlib import Path
from typing import Optional
import numpy as np
import matplotlib as mpl
mpl.use('Agg')  # Use non-GUI backend for headless environments
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LogNorm
from scipy import stats

# ── style constants ────────────────────────────────────────────────────────────
_CMAP_HEX   = "plasma"          # hexbin colour-map
_CMAP_STD   = "coolwarm"        # optional std colour-map for 2nd panel
_TITLE      = "Air temperature at 2m (t2m) [K]"
_FIG_DPI    = 180
_ALPHA_1TO1 = 0.75              # opacity of the 1-to-1 diagonal
_RES_N_BINS = 25                # observed-t2m bins for the binned mean residual
_RES_MIN_BIN_N = 100            # bins with fewer samples are not drawn
_RES_BOX_ASPECT = 0.62          # height/width of the residual panels

# Fixed axes of every scatter / residual panel, so all the plots can be compared directly:
# scatter x and y, and residual x, 280-310 K; residual y +-8 K. No padding: the axes end exactly there.
FIXED_AXIS_LIMITS = dict(lo=280.0, hi=310.0, obs_lo=280.0, obs_hi=310.0, rmax=8.0, pad_frac=0.0)


# ── helpers ────────────────────────────────────────────────────────────────────

def _flatten_and_mask(
    arr_a: np.ndarray,
    arr_b: np.ndarray,
    mask: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Flatten *arr_a* and *arr_b* to 1-D and return only the entries that
    are finite in BOTH arrays (optionally AND-ed with *mask*), computed as
    ONE joint boolean mask before any slicing. This keeps the two returned
    arrays paired/aligned index-for-index, unlike filtering each array
    independently by its own isfinite() first."""
    a = arr_a.ravel().astype(np.float64)
    b = arr_b.ravel().astype(np.float64)
    valid = np.isfinite(a) & np.isfinite(b)
    if mask is not None:
        valid &= mask.ravel().astype(bool)
    return a[valid], b[valid]


def _compute_stats(pred: np.ndarray, obs: np.ndarray) -> dict:
    """Compute regression + skill statistics on paired 1-D arrays."""
    mask = np.isfinite(pred) & np.isfinite(obs)
    p, o = pred[mask], obs[mask]
    n = len(p)

    slope, intercept, r, *_ = stats.linregress(p, o)
    rmse  = float(np.sqrt(np.mean((p - o) ** 2)))
    mae   = float(np.mean(np.abs(p - o)))
    bias  = float(np.mean(p - o))
    # Coefficient of determination (1 − SSE/SST), identical to sklearn's
    # r2_score(obs, pred) used in metrics.py — not the squared Pearson r,
    # which ignores bias and scale errors.
    r2    = float(1.0 - np.sum((o - p) ** 2) / np.sum((o - o.mean()) ** 2))

    return dict(n=n, slope=slope, intercept=intercept,
                r=float(r), r2=r2, rmse=rmse, mae=mae, bias=bias)


def scatter_axis_limits(pred_flat: np.ndarray, obs_flat: np.ndarray) -> dict:
    """Data-driven axis limits of one prediction column, before padding:
    'lo' / 'hi' for the scatter (prediction and observation pooled),
    'obs_lo' / 'obs_hi' for the residual panel's x axis and 'rmax' for its
    symmetric y axis. Pass them as *axis_limits* to plot_scatter_obs_vs_pred()
    to draw another prediction on the same axes (default there: FIXED_AXIS_LIMITS)."""
    return dict(
        lo=float(min(pred_flat.min(), obs_flat.min())),
        hi=float(max(pred_flat.max(), obs_flat.max())),
        obs_lo=float(obs_flat.min()),
        obs_hi=float(obs_flat.max()),
        rmax=float(np.abs(pred_flat - obs_flat).max()) * 1.05,
        pad_frac=0.03,
    )


def _stats_text(s: dict) -> str:
    return (
        f"$n$      = {s['n']:,}\n"
        f"$R^2$   = {s['r2']:.4f}\n"
        f"RMSE = {s['rmse']:.4f} K\n"
        f"MAE  = {s['mae']:.4f} K\n"
        f"Bias  = {s['bias']:+.4f} K"
    )


def _add_diagonal(ax: plt.Axes, vmin: float, vmax: float) -> None:
    """Draw the perfect-prediction 1:1 line."""
    ax.plot(
        [vmin, vmax], [vmin, vmax],
        color="white", linewidth=1.4,
        linestyle="--", alpha=_ALPHA_1TO1,
        label="1:1 line", zorder=5,
    )


def _add_regression_line(
    ax: plt.Axes, s: dict, vmin: float, vmax: float
) -> None:
    """Draw the OLS regression line."""
    xs = np.array([vmin, vmax])
    ys = s["slope"] * xs + s["intercept"]
    ax.plot(xs, ys, color="#FFD700", linewidth=1.6,
            linestyle="-", alpha=0.85, label="OLS fit", zorder=6)


def _hexbin_panel(
    ax: plt.Axes,
    pred_flat: np.ndarray,
    obs_flat: np.ndarray,
    gridsize: int = 80,
    title: str = "",
    limits: Optional[dict] = None,
) -> tuple[mpl.collections.PolyCollection, dict]:
    """Draw a hexbin density panel; return (collection, stats_dict).
    *limits*: fixed axis limits as from scatter_axis_limits() (default: the data's)."""

    lim  = limits or scatter_axis_limits(pred_flat, obs_flat)
    vmin, vmax = lim["lo"], lim["hi"]
    pad  = (vmax - vmin) * lim.get("pad_frac", 0.03)

    hb = ax.hexbin(
        pred_flat, obs_flat,
        gridsize=gridsize,
        cmap=_CMAP_HEX,
        norm=LogNorm(vmin=1),
        mincnt=1,
        linewidths=0.0,
        extent=[vmin - pad, vmax + pad, vmin - pad, vmax + pad],
        zorder=2,
    )

    s = _compute_stats(pred_flat, obs_flat)
    _add_diagonal(ax, vmin - pad, vmax + pad)
    _add_regression_line(ax, s, vmin - pad, vmax + pad)

    ax.set_xlim(vmin - pad, vmax + pad)
    ax.set_ylim(vmin - pad, vmax + pad)
    ax.set_aspect("equal", adjustable="box")

    ax.set_xlabel("Downscaled t2m [K]", fontsize=11, labelpad=6)
    ax.set_ylabel("Observed t2m [K]",   fontsize=11, labelpad=6)
    ax.set_title(title or _TITLE, fontsize=12, fontweight="bold", pad=10)

    # Stats box (upper-left, inside axes)
    ax.text(
        0.04, 0.96, _stats_text(s),
        transform=ax.transAxes,
        fontsize=9, va="top", ha="left",
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#1a1a2e",
                  edgecolor="white", alpha=0.75),
        color="white", zorder=10,
    )

    ax.legend(fontsize=9, loc="lower right",
              framealpha=0.6, facecolor="#1a1a2e", labelcolor="white")

    return hb, s


def _residual_stats_text(res: np.ndarray) -> str:
    p5, p95 = np.percentile(res, [5, 95])
    return (
        f"$n$      = {res.size:,}\n"
        f"Mean  = {res.mean():+.4f} K\n"
        f"SD     = {res.std():.4f} K\n"
        f"P5     = {p5:+.4f} K\n"
        f"P95   = {p95:+.4f} K"
    )


def _residual_panel(
    ax: plt.Axes,
    pred_flat: np.ndarray,
    obs_flat: np.ndarray,
    gridsize: int = 80,
    title: str = "",
    limits: Optional[dict] = None,
) -> mpl.collections.PolyCollection:
    """Draw a hexbin density panel of residuals (pred − obs) against observed
    t2m, with the zero line and the binned mean residual (conditional bias).
    *limits*: fixed axis limits as from scatter_axis_limits() (default: the data's)."""

    res = pred_flat - obs_flat

    lim  = limits or scatter_axis_limits(pred_flat, obs_flat)
    xmin, xmax = lim["obs_lo"], lim["obs_hi"]
    xpad = (xmax - xmin) * lim.get("pad_frac", 0.03)
    # Symmetric about zero so over- and under-estimation share one scale
    rmax = lim["rmax"]

    hb = ax.hexbin(
        obs_flat, res,
        gridsize=gridsize,
        cmap=_CMAP_HEX,
        norm=LogNorm(vmin=1),
        mincnt=1,
        linewidths=0.0,
        extent=[xmin - xpad, xmax + xpad, -rmax, rmax],
        zorder=2,
    )

    ax.axhline(0.0, color="white", linewidth=1.4, linestyle="--",
               alpha=_ALPHA_1TO1, label="Zero residual", zorder=5)

    # Binned mean residual; sparse tail bins are dropped rather than drawn noisy
    edges = np.linspace(xmin, xmax, _RES_N_BINS + 1)
    mean_res, _, _ = stats.binned_statistic(obs_flat, res, statistic="mean", bins=edges)
    counts, _, _   = stats.binned_statistic(obs_flat, res, statistic="count", bins=edges)
    centres = 0.5 * (edges[:-1] + edges[1:])
    keep = counts >= _RES_MIN_BIN_N
    ax.plot(centres[keep], mean_res[keep], color="#FFD700", linewidth=1.6,
            marker="o", markersize=3, alpha=0.85,
            label=f"Binned mean (bins ≥ {_RES_MIN_BIN_N} px)", zorder=6)

    ax.set_xlim(xmin - xpad, xmax + xpad)
    ax.set_ylim(-rmax, rmax)
    ax.set_box_aspect(_RES_BOX_ASPECT)

    ax.set_xlabel("Observed t2m [K]", fontsize=11, labelpad=6)
    ax.set_ylabel("Residual (downscaled − observed) [K]", fontsize=11, labelpad=6)
    ax.set_title(title or "Residuals", fontsize=12, fontweight="bold", pad=10)

    ax.text(
        0.04, 0.96, _residual_stats_text(res),
        transform=ax.transAxes,
        fontsize=9, va="top", ha="left",
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#1a1a2e",
                  edgecolor="white", alpha=0.75),
        color="white", zorder=10,
    )

    ax.legend(fontsize=9, loc="upper right",
              framealpha=0.6, facecolor="#1a1a2e", labelcolor="white")

    return hb


def _add_count_colorbar(fig: plt.Figure, hb, ax: plt.Axes) -> None:
    cb = fig.colorbar(hb, ax=ax, pad=0.02, shrink=0.82)
    cb.set_label("Sample count (log)", fontsize=9, color="white")
    cb.ax.yaxis.set_tick_params(color="white", labelsize=8)
    plt.setp(cb.ax.yaxis.get_ticklabels(), color="white")


# ── public API ─────────────────────────────────────────────────────────────────

def plot_scatter_obs_vs_pred(
    y_pred: np.ndarray,
    y_obs: np.ndarray,
    *,
    output_dir: str | Path = ".",
    tag: str = "",
    valid_mask: Optional[np.ndarray] = None,
    mc_pred: Optional[np.ndarray] = None,
    mc_std: Optional[np.ndarray] = None,
    gridsize: int = 80,
    dpi: int = _FIG_DPI,
    show: bool = False,
    label: str = "Ensemble mean",
    axis_limits: Optional[dict] = None,
) -> Path:
    """
    Generate and save a scatter / density plot of predicted vs observed t2m
    (top row) and of residuals (predicted − observed) vs observed t2m
    (bottom row), one column per prediction. *label* names the *y_pred* column.
    *axis_limits* sets the axes of every column (default FIXED_AXIS_LIMITS: 280-310 K,
    residuals +-8 K), or as returned by scatter_axis_limits() for data-driven ones.
    """
    if axis_limits is None:
        axis_limits = FIXED_AXIS_LIMITS

    os.makedirs(output_dir, exist_ok=True)

    # ── flatten data ──────────────────────────────────────────────────────────
    pred_flat, obs_flat = _flatten_and_mask(y_pred, y_obs, valid_mask)

    # ── decide layout ─────────────────────────────────────────────────────────
    has_mc = mc_pred is not None

    n_panels = 2 if has_mc else 1
    fig_w    = 6.5 * n_panels

    plt.style.use("dark_background")
    fig = plt.figure(figsize=(fig_w, 10.4), dpi=dpi, facecolor="#0d0d1a")

    gs = gridspec.GridSpec(
        2, n_panels,
        figure=fig,
        height_ratios=[1.0, _RES_BOX_ASPECT],
        wspace=0.32, hspace=0.30,
        left=0.08, right=0.96,
        bottom=0.07, top=0.92,
    )

    axes: list[plt.Axes]     = [fig.add_subplot(gs[0, i]) for i in range(n_panels)]
    res_axes: list[plt.Axes] = [fig.add_subplot(gs[1, i]) for i in range(n_panels)]

    for ax in axes + res_axes:
        ax.set_facecolor("#0d0d1a")
        ax.tick_params(colors="white", labelsize=9)
        for spine in ax.spines.values():
            spine.set_edgecolor("#444466")

    # ── column 0 : y_pred (named by *label*) ──────────────────────────────────
    if axis_limits is not None:
        # Fixed axes: report what this one loses
        lo, hi   = axis_limits["lo"], axis_limits["hi"]
        pad      = (hi - lo) * axis_limits.get("pad_frac", 0.03)
        n_sc     = int(np.sum((np.minimum(pred_flat, obs_flat) < lo - pad)
                              | (np.maximum(pred_flat, obs_flat) > hi + pad)))
        xlo, xhi = axis_limits["obs_lo"], axis_limits["obs_hi"]
        xpad     = (xhi - xlo) * axis_limits.get("pad_frac", 0.03)
        n_res    = int(np.sum((obs_flat < xlo - xpad) | (obs_flat > xhi + xpad)
                              | (np.abs(pred_flat - obs_flat) > axis_limits["rmax"])))
        if n_sc or n_res:
            print(f"  [WARN] fixed scatter axes: {n_sc:,} (scatter) and {n_res:,} (residuals) "
                  f"of {pred_flat.size:,} samples fall outside and are not drawn.")

    hb0, s0 = _hexbin_panel(
        axes[0], pred_flat, obs_flat, gridsize=gridsize,
        title=f"{_TITLE}  —  {label}", limits=axis_limits,
    )
    _add_count_colorbar(fig, hb0, axes[0])

    hr0 = _residual_panel(
        res_axes[0], pred_flat, obs_flat, gridsize=gridsize,
        title=f"Residuals  —  {label}", limits=axis_limits,
    )
    _add_count_colorbar(fig, hr0, res_axes[0])

    # ── column 1 : MC-Dropout mean (optional) ────────────────────────────────
    if has_mc:
        mc_pred_flat, obs_for_mc_flat = _flatten_and_mask(mc_pred, y_obs, valid_mask)
        hb1, s1 = _hexbin_panel(
            axes[1],
            mc_pred_flat,
            obs_for_mc_flat,
            gridsize=gridsize,
            title=f"{_TITLE}  —  MC-Dropout mean", limits=axis_limits,
        )
        _add_count_colorbar(fig, hb1, axes[1])

        hr1 = _residual_panel(
            res_axes[1], mc_pred_flat, obs_for_mc_flat, gridsize=gridsize,
            title="Residuals  —  MC-Dropout mean", limits=axis_limits,
        )
        _add_count_colorbar(fig, hr1, res_axes[1])

    # ── main title ────────────────────────────────────────────────────────────
    fig.suptitle(
        _TITLE,
        fontsize=14, fontweight="bold",
        color="white", y=0.97,
    )

    # ── save ──────────────────────────────────────────────────────────────────
    suffix   = f"_{tag}" if tag else ""
    filename = f"scatter_t2m{suffix}.png"
    out_path = Path(output_dir) / filename

    fig.savefig(out_path, dpi=dpi, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    print(f"  ✓ Scatter plot saved → {out_path}")

    if show:
        plt.show()
    plt.close(fig)

    return out_path


# ── convenience wrapper kept for backward compatibility ───────────────────────

def scatter_obs_vs_pred(
    preds_denorm: np.ndarray,
    ytest_denorm: np.ndarray,
    mean_test_denorm: np.ndarray,
    std_test_denorm: np.ndarray,
    valid_mask: np.ndarray,
    PLOT_DIR: str | Path,
) -> None:
    """
    Thin wrapper matching the argument style used in ``creating_visualization``.
    Produces two PNG files:
        scatter_t2m_ensemble.png
        scatter_t2m_mc.png
    """
    # 1. Deterministic prediction vs observation (+ MC-Dropout mean column)
    plot_scatter_obs_vs_pred(
        y_pred     = preds_denorm,
        y_obs      = ytest_denorm,
        output_dir = PLOT_DIR,
        tag        = "ensemble",
        valid_mask = valid_mask,
        mc_pred    = mean_test_denorm,
        label      = "Deterministic",
    )

    # 2. MC-Dropout mean vs observation  (separate file, uncertainty visible)
    plot_scatter_obs_vs_pred(
        y_pred     = mean_test_denorm,
        y_obs      = ytest_denorm,
        output_dir = PLOT_DIR,
        tag        = "mc",
        valid_mask = valid_mask,
        label      = "MC-Dropout mean",
    )