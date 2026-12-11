"""
data/lst_climatology.py
=======================
Gap filling of the fine satellite LST with its climatology (run XIX).

The fine LST is cloud-gapped (valid ~45% of the time steps). nan_masking() puts 0 in the
gaps, and 0 in the normalized LST means "an average LST", not "no data": in half of the
samples the model sees no city at all, so it learned to drop the urban heat island (XVIII).

Here every gap is filled with the LST climatology of that pixel for that calendar month and
UTC hour: the mean of the VALID LST values of the training years only, at the same pixel,
month and hour. The mask channel is NOT changed, so the model still knows which values were
observed and which are filled.

  fit_climatology   (12, 24, H, W) mean of the valid training values per month and hour,
                    with fall-backs where a pixel never has data at that month/hour
  fill_gaps         replace the data channel where mask == 0 by the climatology (in place)

Everything works on the normalized [data, mask] arrays made by nan_masking(), so the
filled values are on the same scale as the observed ones.
"""

import numpy as np
import pandas as pd


def _month_hour(times):
    t = pd.DatetimeIndex(times)
    return t.month.values - 1, t.hour.values


def fit_climatology(lst, times):
    """
    lst: (N, H, W, 2) [normalized LST, mask] of the TRAINING years; times: their valid_time.
    Returns (clim (12, 24, H, W) float32, count (12, 24, H, W) int) of the valid values.
    Where a pixel has no valid value at a (month, hour), the climatology falls back to that
    pixel's monthly mean over all hours, then to its all-time mean, then to 0 (the training mean).
    """
    m_idx, h_idx = _month_hour(times)
    val, ok = lst[..., 0].astype(np.float64), lst[..., 1] == 1.0
    H, W = val.shape[1:]
    s = np.zeros((12, 24, H, W)); n = np.zeros((12, 24, H, W))
    for m in range(12):
        for h in np.unique(h_idx[m_idx == m]):
            sel = (m_idx == m) & (h_idx == h)
            s[m, h] = np.where(ok[sel], val[sel], 0.0).sum(0)
            n[m, h] = ok[sel].sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        clim = s / n                                                   # NaN where n == 0
        month = s.sum(1) / n.sum(1)                                    # (12, H, W)
        overall = s.sum((0, 1)) / n.sum((0, 1))                        # (H, W)
    clim = np.where(np.isfinite(clim), clim, month[:, None])
    clim = np.where(np.isfinite(clim), clim, overall[None, None])
    clim = np.where(np.isfinite(clim), clim, 0.0)
    return clim.astype(np.float32), n.astype(np.int64)


def fill_gaps(lst, times, clim, label=""):
    """lst (N, H, W, 2) [data, mask]: data <- clim[month, hour] where mask == 0. In place; also returned."""
    m_idx, h_idx = _month_hour(times)
    gap = lst[..., 1] == 0.0
    lst[..., 0] = np.where(gap, clim[m_idx, h_idx], lst[..., 0])
    print(f"  [LST CLIM] {label}: {gap.mean():.1%} of the fine LST values filled with the climatology "
          f"(mask channel unchanged)")
    return lst
