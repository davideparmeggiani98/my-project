"""
utils/tiled_model.py
====================
Whole-valley inference with the 7x13-coarse model (Po Valley run).

The model input is fixed to the crop size (config.CROP_HW), so validation and test on the
full 24x66 grid are predicted tile by tile: the grid is covered with overlapping model-sized
tiles, every tile goes through the model, and the overlapping predictions are blended with
a pyramid weight that is highest at the tile centre (it removes the seams where the
convolutions see zero padding). Same tiling and blending as the zero-shot transfer
(../tile_transfer_valley.py), so the scores are comparable.
Unlike there, masked coarse cells are NOT nearest-filled: this model was trained on crops
that contain them (zero value + mask channel).

TiledModel wraps the model so that model.predict(inputs) and model(inputs, training=True)
take and return FULL-GRID arrays; test_predictions, MC_uncertainty_estimation_cached and
quantile_mapping.save_validation_predictions therefore run unchanged.
Fine pixels covered by no tile (tiles without any headline pixel are skipped) are NaN.
"""

import numpy as np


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


class TiledModel:
    """
    model      : keras model with inputs [t2m_coarse, aux_coarse..., aux_fine...] of crop size
    n_coarse   : number of coarse inputs (the rest are fine)
    grid_hw    : (H, W) coarse grid size
    hw, uf     : crop size (coarse) and upscale factor
    keep_px    : (H_f, W_f) bool, pixels that must be covered (tiles without any are skipped)
    stride     : tile stride in coarse cells
    tile_batch : tiles per forward pass
    """

    def __init__(self, model, n_coarse, grid_hw, hw, uf, keep_px, stride=(4, 7), tile_batch=1024):
        self.model, self.n_coarse, self.uf, self.tile_batch = model, n_coarse, uf, tile_batch
        (H, W), (self.h, self.w) = grid_hw, hw
        self.H_f, self.W_f = uf * H, uf * W
        self.positions = [(r, c) for r, c in tile_positions(H, W, self.h, self.w, *stride)
                          if keep_px[uf * r:uf * (r + self.h), uf * c:uf * (c + self.w)].any()]
        self.weight = pyramid_weight(uf * self.h, uf * self.w)
        den = np.zeros((self.H_f, self.W_f))
        for r, c in self.positions:
            den[self._fine(r, c)] += self.weight
        assert (den[keep_px] > 0).all(), "some pixels to keep are not covered by any tile"
        self.den = den
        print(f"  [tiles] {len(self.positions)} tiles of {self.h}x{self.w} coarse, stride {tuple(stride)}; "
              f"pixels to keep covered by {self.coverage(keep_px)} tiles")

    def coverage(self, keep_px):
        cover = np.zeros((self.H_f, self.W_f), int)
        for r, c in self.positions:
            cover[self._fine(r, c)] += 1
        return f"{cover[keep_px].min()}-{cover[keep_px].max()}"

    def _fine(self, r, c):
        uf = self.uf
        return slice(uf * r, uf * (r + self.h)), slice(uf * c, uf * (c + self.w))

    def _run(self, X, training):
        """X: full-grid inputs (B, ...) -> (B, H_f, W_f, 1) float32, blended tiles."""
        B = X[0].shape[0]
        stacked = []   # tile-major: sample k*B + i = tile k of time step i
        for k, a in enumerate(X):
            if k < self.n_coarse:
                parts = [a[:, r:r + self.h, c:c + self.w] for r, c in self.positions]
            else:
                parts = [a[:, fr, fc] for fr, fc in (self._fine(r, c) for r, c in self.positions)]
            stacked.append(np.concatenate(parts, axis=0))
        n = stacked[0].shape[0]
        out = np.empty((n, self.uf * self.h, self.uf * self.w), np.float64)
        for i in range(0, n, self.tile_batch):
            p = self.model([a[i:i + self.tile_batch] for a in stacked], training=training)
            out[i:i + self.tile_batch] = np.asarray(p, dtype=np.float64)[..., 0]
        out = out.reshape(len(self.positions), B, *out.shape[1:])
        num = np.zeros((B, self.H_f, self.W_f))
        for k, (r, c) in enumerate(self.positions):
            fr, fc = self._fine(r, c)
            num[:, fr, fc] += out[k] * self.weight
        with np.errstate(invalid="ignore"):
            return (num / self.den).astype(np.float32)[..., None]

    def __call__(self, X, training=False):
        return self._run(list(X), training)

    def predict(self, X, verbose=0, batch_size=64):
        X = list(X)
        n = X[0].shape[0]
        out = []
        for i in range(0, n, batch_size):
            out.append(self._run([a[i:i + batch_size] for a in X], training=False))
            if verbose and (i // batch_size) % 20 == 0:
                print(f"  tiled predict: {min(i + batch_size, n)}/{n} steps", flush=True)
        return np.concatenate(out, axis=0)

    def __getattr__(self, name):
        # anything else (layers, output_shape, ...) comes from the wrapped model
        return getattr(self.model, name)
