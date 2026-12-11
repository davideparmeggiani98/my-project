"""
data/random_crops.py
====================
Random-crop training around Milan (run XVIII).

Run XVII trained on ONE fixed 7x13 coarse window (the Milan box), so Milan sat at the
same pixel of every training sample and the model learned a warm bump at that pixel
instead of reading the urban signal from the inputs (the bump moves with the window
in the tiled Po Valley inference). Here the inputs/targets cover a larger region around
Milan (config.TRAIN_REGION, cut from the Po Valley grid; the rest of the valley stays
unseen for the zero-shot test) and every training sample is a 7x13 coarse (14x26 fine)
window cut at a random position, redrawn every epoch, so no location is tied to a fixed
window pixel.

  region_slices      coarse slices of the training region
  milan_box_origin   coarse (row, col) of the XVII Milan box in the (clipped) grid
  valid_positions    window origins whose fine target has enough loss pixels
  crop_window        slice coarse / fine arrays to one window
  RandomCropDataset  keras PyDataset: one random window per time step per epoch
  fixed_crops        seeded random windows, drawn once (validation for early stopping)

The model architecture and input size are unchanged (7x13 coarse), so evaluation on
the Milan box and the tiled Po Valley inference work exactly as for XVII.
"""

import math

import numpy as np
import xarray as xr
import keras


def region_slices(lat_c, lon_c, lat_bounds, lon_bounds, tol=1e-6):
    """Coarse (row, col) slices of the cells whose centres fall inside the bounds (inclusive)."""
    def _sl(v, lo, hi):
        idx = np.where((v >= lo - tol) & (v <= hi + tol))[0]
        assert idx.size and np.all(np.diff(idx) == 1), f"no contiguous cells in [{lo}, {hi}]"
        return slice(int(idx[0]), int(idx[-1]) + 1)
    return _sl(lat_c, *sorted(lat_bounds)), _sl(lon_c, *sorted(lon_bounds))


def milan_box_origin(lat_c, lon_c, lat_f, lon_f, milan_merida_path, uf, h, w, tol=1e-3):
    """Coarse (r0, c0) of the XVII Milan box, found from the fine coords of its MERIDA file."""
    with xr.open_dataset(milan_merida_path) as m:
        rename = {k: v for k, v in {"y": "latitude", "x": "longitude"}.items() if k in m.dims or k in m.coords}
        m = m.rename(rename) if rename else m
        mlat, mlon = m["latitude"].values, m["longitude"].values
    assert mlat.size == uf * h and mlon.size == uf * w, \
        f"Milan box is {mlat.size}x{mlon.size} fine, expected {uf * h}x{uf * w}"
    fr0, fc0 = int(np.abs(lat_f - mlat[0]).argmin()), int(np.abs(lon_f - mlon[0]).argmin())
    assert fr0 % uf == 0 and fc0 % uf == 0, f"Milan box fine origin ({fr0},{fc0}) not on the coarse grid"
    assert np.allclose(lat_f[fr0:fr0 + uf * h], mlat, atol=tol) and np.allclose(lon_f[fc0:fc0 + uf * w], mlon, atol=tol), \
        "Milan box coordinates do not match the Po Valley fine grid"
    return fr0 // uf, fc0 // uf


def valid_positions(loss_px, h, w, uf, min_frac):
    """(K, 2) coarse origins of the windows whose fine pixels are >= min_frac loss pixels.
    loss_px: (H_f, W_f) bool, pixels that enter the loss (e.g. the headline mask)."""
    H_f, W_f = loss_px.shape
    cs = np.pad(loss_px.astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    rows, cols = np.arange(0, H_f // uf - h + 1), np.arange(0, W_f // uf - w + 1)
    R, C = np.meshgrid(rows, cols, indexing="ij")
    r0, c0, r1, c1 = uf * R, uf * C, uf * (R + h), uf * (C + w)
    frac = (cs[r1, c1] - cs[r0, c1] - cs[r1, c0] + cs[r0, c0]) / (uf * h * uf * w)
    ok = frac >= min_frac
    return np.stack([R[ok], C[ok]], axis=1)


def crop_window(arrays, r0, c0, h, w, uf, fine):
    """Slice a list of (N, H, W, C) arrays to the window with coarse origin (r0, c0);
    fine[k] tells whether arrays[k] is on the fine grid (uf x coarse)."""
    return [a[:, uf * r0:uf * (r0 + h), uf * c0:uf * (c0 + w)] if f else a[:, r0:r0 + h, c0:c0 + w]
            for a, f in zip(arrays, fine)]


def _gather(a, idx, pos, size, scale):
    """a[idx[i], scale*r_i : scale*(r_i+h), scale*c_i : scale*(c_i+w)] for every i -> (n, sh, sw, C)."""
    h, w = size
    rr = scale * pos[:, 0, None] + np.arange(scale * h)[None, :]           # (n, sh)
    cc = scale * pos[:, 1, None] + np.arange(scale * w)[None, :]           # (n, sw)
    return a[idx[:, None, None], rr[:, :, None], cc[:, None, :]]


class RandomCropDataset(keras.utils.PyDataset):
    """
    One random window per time step per epoch. Batches are
    ([t2m_coarse, aux_coarse..., aux_fine...], target) with the same layout as XVII.
    Positions and sample order are redrawn at every epoch from `seed + epoch`.
    """

    def __init__(self, coarse, fine, target, positions, h, w, uf, batch_size, seed=42, **kwargs):
        super().__init__(**kwargs)
        self.coarse, self.fine, self.target = list(coarse), list(fine), target
        self.positions, self.h, self.w, self.uf = np.asarray(positions), h, w, uf
        self.batch_size, self.seed, self.epoch = batch_size, seed, 0
        self.n = target.shape[0]
        assert all(a.shape[0] == self.n for a in self.coarse + self.fine)
        self._draw()

    def _draw(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        self.order = rng.permutation(self.n)
        self.pos = self.positions[rng.integers(0, len(self.positions), self.n)]   # per time step

    def __len__(self):
        return math.ceil(self.n / self.batch_size)

    def __getitem__(self, i):
        idx = self.order[i * self.batch_size:(i + 1) * self.batch_size]
        pos = self.pos[idx]
        # tuple, not list: keras' PyDataset adapter cannot build a tf.data signature from a list
        x = tuple([_gather(a, idx, pos, (self.h, self.w), 1) for a in self.coarse] +
                  [_gather(a, idx, pos, (self.h, self.w), self.uf) for a in self.fine])
        return x, _gather(self.target, idx, pos, (self.h, self.w), self.uf)

    def on_epoch_end(self):
        self.epoch += 1
        self._draw()


def fixed_crops(coarse, fine, target, positions, h, w, uf, seed=0):
    """One seeded random window per time step, drawn once: a fixed validation set for early stopping."""
    n = target.shape[0]
    rng = np.random.default_rng(seed)
    pos = np.asarray(positions)[rng.integers(0, len(positions), n)]
    idx = np.arange(n)
    x = [_gather(a, idx, pos, (h, w), 1) for a in coarse] + [_gather(a, idx, pos, (h, w), uf) for a in fine]
    return x, _gather(target, idx, pos, (h, w), uf)
