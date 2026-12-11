"""
Builds the EVALUATION MASKS for the Po Valley transfer test, on the 48 x 132
(0.05 deg) fine grid of MER_HRES_t2m_lst_1986_2020_clipped_Po_valley.nc.

The model is run on every pixel; these masks are applied only when SCORING
(transfer_report.py), so a rule can change (300 m -> 400 m, ...) without
rerunning the MC passes.

Per fine pixel:
  elevation_mean / elevation_std : TINITALY 10 m DEM (dem_merged.tif) aggregated to
                                   the 0.05 deg pixel (from a 100 m decimated read)
  dem_valid_frac                 : share of the pixel area with DEM data
  frac_above_300                 : share of DEM cells above 300 m inside the pixel
  coarse_valid                   : parent ERA5(-Land) 0.1 deg cell has data at any step
                                   (it is NaN over lakes and sea)
  lst_valid_frac                 : share of the 37,800 steps with a valid fine LST
                                   (CM SAF LST is land-only: 0 over water)
  water_frac_lc                  : share of the pixel covered by class 210 (water bodies) of the
                                   ESA CCI land cover (300 m, year 2007; 18 x 18 cells per pixel).
                                   The only signal that sees LAKES: ERA5-Land and the LST product
                                   do not mask them.
  band (int8)                    : 0 land, elevation_mean <= 300 m
                                   1 land, 300-600 m
                                   2 land, > 600 m
                                   3 land WITHOUT DEM data (outside Italy: not scored)
                                   4 water: coarse cell NaN, or LST never valid, or
                                     water_frac_lc >= WATER_FRAC_MIN (0.5)
  headline                       : band == 0  -> the transfer score
  analysis_domain                : band in 0-2 -> every pixel scored in some stratum;
                                   also the pixels the tile run has to cover
  water_adjacent                 : pixel whose coarse parent cell or one of its 8
                                   coarse neighbours is NaN (degraded coarse input)

Only Italy has DEM data: pixels without it (Switzerland, France, Slovenia, sea) are
excluded from every score, by choice.

Run locally (needs rasterio, pyproj, xarray, matplotlib):
    python Build_eval_masks.py
"""

import os

import numpy as np
import xarray as xr
import rasterio
from rasterio.enums import Resampling
from pyproj import Transformer

from paths import DATA_DIR
BASE = DATA_DIR
DEM_PATH = f"{BASE}/DEM/dem_merged.tif"
MER_PATH = f"{BASE}/MERIDA/Po_valley/MER_HRES_t2m_lst_1986_2020_clipped_Po_valley.nc"
ERA5_PATH = f"{BASE}/ERA5_data/Clipped_Dataset/ERA5_LST_1986_2020_clipped_Po_valley.nc"
# ESA CCI land cover (CDS download of ESA_CCI_LC.py, area 43-47N / 6-14E; the file holds one map, 2007)
LC_PATH = f"{BASE}/ESA_CCI_LC/ESA_CCI_LC_Milan_1992_2012_extracted.nc"   # ESA CCI land cover, class 210 = water
LC_WATER_CLASS = 210        # lccs_class "water bodies"
WATER_FRAC_MIN = 0.5        # a pixel is water when at least this share of it is class 210
OUT_DIR = f"{BASE}/Masks"
OUT_NC = f"{OUT_DIR}/eval_masks_Po_valley.nc"
OUT_PNG = f"{OUT_DIR}/eval_masks_Po_valley.png"

ELEV_HEADLINE_M = 300.0     # headline mask: elevation_mean <= this
ELEV_BANDS_M = (300.0, 600.0)
DEC = 10                    # DEM decimation: 10 m -> 100 m cells
MIN_DEM_FRAC = 0.5          # a pixel needs DEM data on at least this share of its area
BLOCK = 2000                # time steps per read block


def pixel_index(lat_axis, lon_axis, lat, lon):
    """Row / column of the fine pixel containing each (lat, lon); -1 when outside the grid."""
    dlat = abs(lat_axis[1] - lat_axis[0])
    dlon = abs(lon_axis[1] - lon_axis[0])
    top = lat_axis.max() + dlat / 2 if lat_axis[0] > lat_axis[-1] else lat_axis.min() - dlat / 2
    left = lon_axis.min() - dlon / 2
    row = np.floor((top - lat) / dlat).astype(np.int64) if lat_axis[0] > lat_axis[-1] else np.floor((lat - top) / dlat).astype(np.int64)
    col = np.floor((lon - left) / dlon).astype(np.int64)
    ok = (row >= 0) & (row < len(lat_axis)) & (col >= 0) & (col < len(lon_axis))
    return np.where(ok, row, -1), np.where(ok, col, -1)


# ── grid and ERA5 / LST validity ─────────────────────────────────────────────
mer = xr.open_dataset(MER_PATH)
lat_f, lon_f = mer.latitude.values.astype(float), mer.longitude.values.astype(float)
H, W = len(lat_f), len(lon_f)
print(f"Fine grid: {H} x {W}, lat {lat_f[0]:.3f} -> {lat_f[-1]:.3f}, lon {lon_f[0]:.3f} -> {lon_f[-1]:.3f}")

era5 = xr.open_dataset(ERA5_PATH)
lat_c, lon_c = era5.latitude.values.astype(float), era5.longitude.values.astype(float)
coarse_any = np.zeros((len(lat_c), len(lon_c)), bool)
for s in range(0, era5.sizes["valid_time"], BLOCK):
    coarse_any |= np.isfinite(era5["t2m"].isel(valid_time=slice(s, s + BLOCK)).values).any(axis=0)
coarse_valid_c = coarse_any                               # (24, 66)
print(f"ERA5 coarse cells with data: {coarse_valid_c.sum()} / {coarse_valid_c.size}")

# parent coarse cell of every fine row / column (exact 2:1 nesting)
par_r = np.abs(lat_f[:, None] - lat_c[None, :]).argmin(axis=1)
par_c = np.abs(lon_f[:, None] - lon_c[None, :]).argmin(axis=1)
assert (np.bincount(par_r, minlength=len(lat_c)) == 2).all() and (np.bincount(par_c, minlength=len(lon_c)) == 2).all()
coarse_valid = coarse_valid_c[np.ix_(par_r, par_c)]
# water-adjacent: the coarse parent cell or one of its 8 neighbours is NaN
inv = ~coarse_valid_c
pad = np.pad(inv, 1, constant_values=False)
near_inv_c = np.zeros_like(inv)
for di in (-1, 0, 1):
    for dj in (-1, 0, 1):
        near_inv_c |= pad[1 + di:1 + di + inv.shape[0], 1 + dj:1 + dj + inv.shape[1]]
water_adjacent_all = near_inv_c[np.ix_(par_r, par_c)]

n_valid = np.zeros((H, W))
n_tot = 0
for s in range(0, mer.sizes["valid_time"], BLOCK):
    blk = mer["LST"].isel(valid_time=slice(s, s + BLOCK)).values
    n_valid += np.isfinite(blk).sum(axis=0)
    n_tot += blk.shape[0]
lst_valid_frac = (n_valid / n_tot).astype(np.float32)
print(f"Fine LST valid share: mean {lst_valid_frac.mean():.3f}; pixels never valid: {(lst_valid_frac == 0).sum()}")

# ── DEM -> 0.05 deg pixel statistics ─────────────────────────────────────────
print(f"\nReading the DEM ({DEC}x decimated) ...")
with rasterio.open(DEM_PATH) as d:
    out_shape = (d.height // DEC, d.width // DEC)
    dem = d.read(1, out_shape=out_shape, resampling=Resampling.average, masked=True)
    tr = d.transform
    crs = d.crs
    xres, yres = tr.a * d.width / out_shape[1], -tr.e * d.height / out_shape[0]
    x0, y0 = tr.c, tr.f
print(f"  decimated DEM {dem.shape}, cell {xres:.0f} x {yres:.0f} m, valid cells {(~np.ma.getmaskarray(dem)).sum():,}")

rows_i, cols_i = np.meshgrid(np.arange(out_shape[0]), np.arange(out_shape[1]), indexing="ij")
xs = x0 + (cols_i + 0.5) * xres
ys = y0 - (rows_i + 0.5) * yres
lon_d, lat_d = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(xs.ravel(), ys.ravel())
pr, pc = pixel_index(lat_f, lon_f, np.asarray(lat_d), np.asarray(lon_d))
inside = pr >= 0
flat = (pr * W + pc)[inside]
z = np.ma.getdata(dem).ravel()[inside].astype(np.float64)
ok = ~np.ma.getmaskarray(dem).ravel()[inside]
nb = H * W
cnt = np.bincount(flat[ok], minlength=nb)
s1 = np.bincount(flat[ok], weights=z[ok], minlength=nb)
s2 = np.bincount(flat[ok], weights=z[ok] ** 2, minlength=nb)
above = np.bincount(flat[ok], weights=(z[ok] > ELEV_HEADLINE_M).astype(float), minlength=nb)
with np.errstate(invalid="ignore", divide="ignore"):
    elev_mean = np.where(cnt > 0, s1 / cnt, np.nan)
    elev_std = np.where(cnt > 0, np.sqrt(np.maximum(s2 / cnt - elev_mean ** 2, 0)), np.nan)
    frac_above = np.where(cnt > 0, above / cnt, np.nan)
cell_km2 = (xres / 1000.0) * (yres / 1000.0)
pix_km2 = (0.05 * 111.195) * (0.05 * 111.195 * np.cos(np.radians(lat_f)))[:, None] * np.ones((1, W))
dem_frac = np.minimum(cnt.reshape(H, W) * cell_km2 / pix_km2, 1.0)
elev_mean, elev_std, frac_above = (a.reshape(H, W) for a in (elev_mean, elev_std, frac_above))
has_dem = dem_frac >= MIN_DEM_FRAC

# ── ESA CCI land cover: share of each pixel that is water (lakes included) ───
print("\nReading the ESA CCI land cover ...")
lc = xr.open_dataset(LC_PATH)["lccs_class"].squeeze(drop=True)
lc_lat, lc_lon = lc["lat"].values, lc["lon"].values
rsel = np.where((lc_lat >= lat_f.min() - 0.05) & (lc_lat <= lat_f.max() + 0.05))[0]
csel = np.where((lc_lon >= lon_f.min() - 0.05) & (lc_lon <= lon_f.max() + 0.05))[0]
lc_box = lc.isel(lat=rsel, lon=csel).values
LCLA, LCLO = np.meshgrid(lc_lat[rsel], lc_lon[csel], indexing="ij")
lr, lcc = pixel_index(lat_f, lon_f, LCLA.ravel(), LCLO.ravel())
inb = lr >= 0
lflat = (lr * W + lcc)[inb]
is_water = (lc_box.ravel()[inb] == LC_WATER_CLASS)
lc_total = np.bincount(lflat, minlength=H * W)
lc_water = np.bincount(lflat, weights=is_water.astype(float), minlength=H * W)
with np.errstate(invalid="ignore", divide="ignore"):
    water_frac_lc = np.where(lc_total > 0, lc_water / lc_total, np.nan).reshape(H, W)
print(f"  land-cover cells per pixel: min {lc_total.min()}, max {lc_total.max()} (expected 324); "
      f"pixels with >=50% water: {int((water_frac_lc >= WATER_FRAC_MIN).sum())}, with 10-50%: "
      f"{int(((water_frac_lc >= 0.1) & (water_frac_lc < WATER_FRAC_MIN)).sum())}")

# ── classes ─────────────────────────────────────────────────────────────────
water_lc = np.nan_to_num(water_frac_lc, nan=0.0) >= WATER_FRAC_MIN
water = (~coarse_valid) | (lst_valid_frac == 0) | water_lc
band = np.full((H, W), 3, np.int8)                                  # land without DEM
band[has_dem & (elev_mean <= ELEV_BANDS_M[0])] = 0
band[has_dem & (elev_mean > ELEV_BANDS_M[0]) & (elev_mean <= ELEV_BANDS_M[1])] = 1
band[has_dem & (elev_mean > ELEV_BANDS_M[1])] = 2
band[water] = 4
headline = band == 0
analysis = band <= 2
water_adjacent = water_adjacent_all & headline

n = band.size
print("\nPixel classes (of %d):" % n)
for code, name in ((0, "land <= 300 m (HEADLINE)"), (1, "land 300-600 m"), (2, "land > 600 m"),
                   (3, "land without DEM (not scored)"), (4, "water (not scored)")):
    print(f"  {code}  {name:32s} {int((band == code).sum()):5d}  ({100 * (band == code).mean():5.1f}%)")
print(f"  headline & water-adjacent       : {int(water_adjacent.sum())} of {int(headline.sum())} headline pixels")
w_coarse, w_lst = ~coarse_valid, lst_valid_frac == 0
print(f"  water pixels: {int(water.sum())} = coarse NaN {int(w_coarse.sum())}, LST never valid {int(w_lst.sum())}, "
      f"land cover >= {WATER_FRAC_MIN:.0%} {int(water_lc.sum())}")
print(f"  ... added ONLY by the land cover (the lakes): {int((water_lc & ~w_coarse & ~w_lst).sum())} pixels; "
      f"missed by the land cover but flagged by the others: {int(((w_coarse | w_lst) & ~water_lc).sum())}")
print(f"  land pixels without DEM and with elevation_mean NaN: {int(((band == 3) & np.isnan(elev_mean)).sum())}")

# ── sanity: known places ────────────────────────────────────────────────────
print("\nSanity (pixel containing the place):")
for name, la, lo in (("Milano", 45.464, 9.190), ("Torino", 45.070, 7.686), ("Bologna", 44.494, 11.343),
                     ("Monviso", 44.667, 7.092), ("Lago di Garda", 45.65, 10.70), ("Adriatico", 44.90, 12.80),
                     ("Cuneo", 44.384, 7.543), ("Aosta", 45.737, 7.320), ("Genova", 44.407, 8.934)):
    i, j = int(np.abs(lat_f - la).argmin()), int(np.abs(lon_f - lo).argmin())
    em = "nan" if np.isnan(elev_mean[i, j]) else f"{elev_mean[i, j]:.0f} m (std {elev_std[i, j]:.0f})"
    print(f"  {name:14s} band {band[i, j]}  elevation {em:22s} dem {dem_frac[i, j]:.2f}  coarse_valid {int(coarse_valid[i, j])}  LST valid {lst_valid_frac[i, j]:.2f}  LC water {water_frac_lc[i, j]:.2f}")
print("Lakes (pixel containing the lake centre):")
for name, la, lo in (("Garda (south)", 45.58, 10.70), ("Garda (middle)", 45.65, 10.72), ("Maggiore", 45.95, 8.65),
                     ("Como", 45.95, 9.25), ("Iseo", 45.72, 10.07), ("Lugano", 45.98, 8.97), ("Piacenza (land, control)", 45.05, 9.70)):
    i, j = int(np.abs(lat_f - la).argmin()), int(np.abs(lon_f - lo).argmin())
    print(f"  {name:40s} band {band[i, j]}  LC water {water_frac_lc[i, j]:.2f}")

# ── save ────────────────────────────────────────────────────────────────────
os.makedirs(OUT_DIR, exist_ok=True)
coords = {"latitude": lat_f, "longitude": lon_f}
dims = ("latitude", "longitude")
ds = xr.Dataset(
    {
        "elevation_mean": (dims, elev_mean.astype(np.float32), {"units": "m", "long_name": "TINITALY mean elevation in the 0.05 deg pixel"}),
        "elevation_std": (dims, elev_std.astype(np.float32), {"units": "m", "long_name": "std of TINITALY elevation inside the pixel"}),
        "dem_valid_frac": (dims, dem_frac.astype(np.float32), {"long_name": "share of the pixel area with DEM data"}),
        "frac_above_300": (dims, frac_above.astype(np.float32), {"long_name": "share of DEM cells above 300 m inside the pixel"}),
        "lst_valid_frac": (dims, lst_valid_frac, {"long_name": "share of time steps with a valid fine LST"}),
        "coarse_valid": (dims, coarse_valid.astype(np.int8), {"long_name": "parent ERA5 cell has data"}),
        "water_frac_lc": (dims, water_frac_lc.astype(np.float32), {"long_name": "share of the pixel that is ESA CCI land-cover class 210 (water bodies)"}),
        "band": (dims, band, {"long_name": "0 land<=300m, 1 land 300-600m, 2 land>600m, 3 land without DEM, 4 water"}),
        "headline": (dims, headline.astype(np.int8), {"long_name": "land, elevation_mean <= 300 m, with DEM"}),
        "analysis_domain": (dims, analysis.astype(np.int8), {"long_name": "land with DEM (bands 0-2)"}),
        "water_adjacent": (dims, water_adjacent.astype(np.int8), {"long_name": "headline pixel whose coarse parent or neighbour cell is NaN"}),
    },
    coords=coords,
    attrs={"description": "Evaluation masks for the Po Valley transfer test (Build_eval_masks.py)",
           "elevation_headline_m": ELEV_HEADLINE_M, "min_dem_frac": MIN_DEM_FRAC,
           "dem": os.path.basename(DEM_PATH), "dem_decimation": DEC,
           "land_cover": os.path.basename(LC_PATH), "lc_water_class": LC_WATER_CLASS, "water_frac_min": WATER_FRAC_MIN},
)
ds.to_netcdf(OUT_NC)
print(f"\nSaved {OUT_NC}")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    ext = [lon_f.min() - 0.025, lon_f.max() + 0.025, lat_f.min() - 0.025, lat_f.max() + 0.025]
    fig, ax = plt.subplots(2, 3, figsize=(20, 8.5))
    im = ax[0, 0].imshow(np.where(band <= 3, elev_mean, np.nan), extent=ext, cmap="terrain", vmin=0, vmax=2500)
    ax[0, 0].set_title("DEM mean elevation per 0.05 deg pixel (m)"); fig.colorbar(im, ax=ax[0, 0], shrink=0.8)
    im = ax[0, 1].imshow(water_frac_lc, extent=ext, cmap="Blues", vmin=0, vmax=1)
    ax[0, 1].set_title("ESA CCI land cover: water share of the pixel"); fig.colorbar(im, ax=ax[0, 1], shrink=0.8)
    cm = ListedColormap(["#2ca25f", "#fec44f", "#d95f0e", "#bdbdbd", "#3182bd"])
    ax[0, 2].imshow(band, extent=ext, cmap=cm, vmin=-0.5, vmax=4.5)
    ax[0, 2].set_title("band: green <=300 | yellow 300-600 | orange >600 | grey no DEM | blue water", fontsize=9)
    ax[1, 0].imshow(headline, extent=ext, cmap="Greens", vmin=0, vmax=1)
    ax[1, 0].set_title(f"HEADLINE mask ({int(headline.sum())} pixels)")
    ax[1, 1].imshow(np.where(headline, 1 + water_adjacent.astype(int), 0), extent=ext, cmap=ListedColormap(["white", "#2ca25f", "#e6550d"]), vmin=0, vmax=2)
    ax[1, 1].set_title("headline pixels: green interior, red water-adjacent")
    only_lc = water_lc & ~w_coarse & ~w_lst
    ax[1, 2].imshow(np.where(only_lc, 2, np.where(water, 1, 0)), extent=ext, cmap=ListedColormap(["white", "#9ecae1", "#e6550d"]), vmin=0, vmax=2)
    ax[1, 2].set_title(f"water: light blue = coarse NaN / LST never valid, red = lakes added by land cover ({int(only_lc.sum())})", fontsize=9)
    for a in ax.ravel():
        a.set_xlabel("lon"); a.set_ylabel("lat")
    fig.tight_layout(); fig.savefig(OUT_PNG, dpi=110)
    print(f"Saved {OUT_PNG}")
except Exception as e:
    print("preview figure skipped:", e)
