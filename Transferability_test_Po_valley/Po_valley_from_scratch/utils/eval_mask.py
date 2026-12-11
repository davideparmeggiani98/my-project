"""
utils/eval_mask.py
==================
The evaluation mask of the Po Valley transfer test (made by script/Build_eval_masks.py).

ONLY the HEADLINE pixels are ever scored: land, TINITALY elevation <= 300 m, with DEM data.
Water (sea, lakes), land above 300 m and pixels outside Italy never enter any metric, map,
table or figure of the transfer evaluation. The model still RUNS on the whole map (its inputs
are untouched); the mask acts on the TARGET only, with the same convention as
data/nan_masking.py: mask channel 0 and value 0 where a pixel is not evaluated.

No TensorFlow needed.
"""

import os

import numpy as np
import xarray as xr
from scipy import ndimage


def load_headline(mask_path, lats, lons, tol=1e-4):
    """Boolean (H, W) headline mask, checked against the prediction grid. Stops if the file is missing:
    scoring everything silently is exactly what this mask exists to prevent."""
    if not os.path.exists(mask_path):
        raise FileNotFoundError(
            f"Evaluation mask not found: {mask_path}\n"
            f"Run script/Build_eval_masks.py and copy Masks/eval_masks_Po_valley.nc next to this script.")
    with xr.open_dataset(mask_path) as m:
        la, lo = m["latitude"].values, m["longitude"].values
        if la.shape != np.shape(lats) or lo.shape != np.shape(lons) or \
                not (np.allclose(la, lats, atol=tol) and np.allclose(lo, lons, atol=tol)):
            raise ValueError(f"The evaluation mask grid {la.shape}x{lo.shape} differs from the data grid "
                             f"{np.shape(lats)}x{np.shape(lons)}: rebuild the masks on this grid.")
        headline = m["headline"].values.astype(bool)
    if not headline.any():
        raise ValueError("The headline mask is empty.")
    return headline


def apply_headline(y_target, headline, label="test target"):
    """
    y_target (N, H, W, 2) = [value, mask] -> pixels outside `headline` get mask 0 and value 0
    (in place; also returned). Every downstream consumer (test_predictions, evaluate_model_complete,
    the MC cache, bias maps, scatter plots, distance bands, UHI) takes its valid pixels from the
    mask channel, so none of them can see an excluded pixel.
    """
    keep = headline[None, :, :]
    before = int((y_target[..., 1] == 1.0).sum())
    y_target[..., 1] = y_target[..., 1] * keep
    y_target[..., 0] = np.where(keep, y_target[..., 0], 0.0)
    after = int((y_target[..., 1] == 1.0).sum())
    per_step = int(headline.sum())
    print(f"  [EVAL MASK] {label}: {per_step} headline pixels per step "
          f"({100 * per_step / headline.size:.1f}% of the grid). Valid target samples {before:,} -> {after:,}; "
          f"water, land above 300 m and pixels without DEM are excluded from every score.")
    return y_target


def main_region(headline):
    """
    Keep only the main body of the headline mask: its largest 8-connected component. The few headline
    pixels isolated from it (a handful of Alpine / Apennine valley floors, 1-5 px each) are dropped, so the
    maps show one compact Po Valley. Returns a new boolean (H, W) array; prints what was dropped.
    """
    lab, n = ndimage.label(headline, structure=np.ones((3, 3)))
    size = np.bincount(lab.ravel())
    size[0] = 0
    keep = lab == size.argmax()
    print(f"  [EVAL MASK] main region: {int(keep.sum())} of {int(headline.sum())} headline pixels kept; "
          f"{n - 1} isolated groups ({int(headline.sum() - keep.sum())} px) dropped.")
    return keep
