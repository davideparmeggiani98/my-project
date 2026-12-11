"""
utils/city_uhi.py
─────────────────────────────────────────────────────────────────────────────
Nocturnal urban heat island (UHI) of the Po Valley cities, ground truth vs
model, as a two-panel dumbbell figure.

For each city:

    Urban pixels  0.05° pixel centres inside the ISTAT municipality boundary
    Rural pixels  pixel centres 5–15 km outside that boundary, whose elevation
                  is within ±50 m of the city's mean elevation (so foothill
                  cities are not compared with the hills or the lower plain),
                  excluding sea pixels and every listed municipality (incl.
                  Milan) so no other city core leaks into a rural ring
    UHI           mean over the test timesteps of
                  (mean urban T − mean rural T), each spatial mean taken over
                  the pixels valid at that timestep

Only pixels valid in ≥ 90% of the test timesteps are used, i.e. inside the
ERA5 valley outline. The same masks and timesteps are used for the ground
truth and the prediction, so the two panels are directly comparable.

Figure: one row per city, sorted by observed UHI. Left dot = rural mean,
right dot = urban mean (a negative UHI puts the urban dot on the left), the
bar between them is the UHI, printed at the end of the row. Both panels share
the temperature axis.

Inputs that must sit in the run folder (created once from the ISTAT 2026
boundaries and DEM/PO_valley_corrected.nc):
    Shp_reprojected/PoValley_cities_ISTAT2026.shp   (EPSG:32632)
    DEM_PO_valley_0p1deg.nc                          (0.1° elevation, m)

Standalone use, from the saved transfer outputs (no model run needed):
    python -m utils.city_uhi
    python -m utils.city_uhi --pred transfer_from_milan/valley_tiles_2014_2020/pred_tile_det.nc \
        --pred_label "SRDRN deterministic" --tag deterministic
─────────────────────────────────────────────────────────────────────────────
"""

from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use('Agg')  # Use non-GUI backend for headless environments
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CITY_SHP = os.path.join(HERE, "Shp_reprojected", "PoValley_cities_ISTAT2026.shp")
DEM_PATH = os.path.join(HERE, "DEM_PO_valley_0p1deg.nc")
DROPPED_PIXELS_PATH = os.path.join(HERE, "po_valley_headline_mask_dropped_pixels.csv")

# Plot label -> ISTAT COMUNE name
'''
CITIES = {
    "Turin": "Torino", "Brescia": "Brescia", "Bergamo": "Bergamo", "Verona": "Verona",
    "Bologna": "Bologna", "Modena": "Modena", "Parma": "Parma", "Padova": "Padova",
}
'''
CITIES = {
    "Bologna": "Bologna", "Padova": "Padova", 
}
# Municipalities kept out of every rural ring (the training city included)
EXCLUDE_FROM_RURAL = list(CITIES.values()) + ["Milano"]

RING_KM = (5.0, 15.0)      # rural ring: (inner, outer] distance from the boundary
DZ_MAX_M = 50.0            # rural pixels within ±DZ_MAX_M of the city's mean elevation
MIN_VALID_FRAC = 0.9       # pixel must be valid in this share of the test timesteps
MIN_RURAL_PX = 5           # fewer rural pixels -> city flagged with a dagger in the figure

# Validated categorical pair (dataviz palette slots 1-2): rural = blue, urban = orange
RURAL_COLOR, URBAN_COLOR = "#2a78d6", "#eb6834"
LINK_COLOR, GRID_COLOR = "#b5b4ad", "#e4e3df"
TEXT_PRIMARY, TEXT_SECONDARY = "#0b0b0b", "#52514e"
RURAL_MARKER = dict(marker="o", ls="none", ms=11, mfc="white", mec=RURAL_COLOR, mew=2.2)
URBAN_MARKER = dict(marker="o", ls="none", ms=7.5, mfc=URBAN_COLOR, mec=URBAN_COLOR, mew=0)


# ─────────────────────────────────────────────────────────────────────────────
# Masks
# ─────────────────────────────────────────────────────────────────────────────
def pixel_elevation(lats, lons, dem_path=DEM_PATH):
    """Elevation (m) of the 0.1° DEM cell containing each 0.05° pixel centre."""
    dem = xr.open_dataset(dem_path)["elevation"]
    dem = dem.rename({d: n for d, n in (("y", "latitude"), ("x", "longitude")) if d in dem.dims})
    z = dem.sel(latitude=xr.DataArray(lats, dims="latitude"),
                longitude=xr.DataArray(lons, dims="longitude"), method="nearest")
    # Pixels beyond the DEM extent (> half a DEM cell away) get NaN
    half = 0.5 * float(np.abs(np.diff(dem["latitude"].values)).max()) + 1e-6
    far_lat = np.abs(z["latitude"].values - np.asarray(lats)) > half
    far_lon = np.abs(z["longitude"].values - np.asarray(lons)) > half
    out = z.values.astype(float)
    out[far_lat, :] = np.nan
    out[:, far_lon] = np.nan
    return out


def city_masks(lats, lons, valid2d, water2d=None, cities=CITIES,
               shp_path=CITY_SHP, dem_path=DEM_PATH,
               ring_km=RING_KM, dz_max=DZ_MAX_M):
    """
    Urban and rural pixel masks per city.

    valid2d : (H, W) bool, pixels usable for the statistics
    water2d : (H, W) bool or None, pixels to keep out of the rural rings (sea)

    Returns {label: dict(urban=(H, W) bool, rural=(H, W) bool,
                          z_urban=float, z_rural=float)}; cities without any
    valid urban or rural pixel are left out (with a printed note).
    """
    import geopandas as gpd

    gdf = gpd.read_file(shp_path)
    if gdf.crs is None or gdf.crs.is_geographic:
        gdf = gdf.to_crs(32632)            # distances in metres
    lat2d, lon2d = np.meshgrid(lats, lons, indexing="ij")
    centres = gpd.GeoSeries(gpd.points_from_xy(lon2d.ravel(), lat2d.ravel()),
                            crs="EPSG:4326").to_crs(gdf.crs)

    excluded = np.zeros(lat2d.shape, bool)
    for name in EXCLUDE_FROM_RURAL:
        geom = gdf.loc[gdf["COMUNE"] == name, "geometry"]
        if len(geom):
            excluded |= centres.within(geom.iloc[0]).to_numpy().reshape(lat2d.shape)

    z = pixel_elevation(lats, lons, dem_path)
    water = np.zeros(lat2d.shape, bool) if water2d is None else np.asarray(water2d, bool)
    out = {}
    for label, comune in cities.items():
        geom = gdf.loc[gdf["COMUNE"] == comune, "geometry"]
        if not len(geom):
            print(f"  [UHI] {label}: municipality '{comune}' not in {os.path.basename(shp_path)} — skipped")
            continue
        dist_km = centres.distance(geom.iloc[0]).to_numpy().reshape(lat2d.shape) / 1000.0
        urban = valid2d & (dist_km == 0.0)
        if not urban.any():
            print(f"  [UHI] {label}: no valid pixel inside the municipality — outside the domain, skipped")
            continue
        z_u = float(np.nanmean(z[urban]))
        rural = (valid2d & ~water & ~excluded & (dist_km > ring_km[0]) & (dist_km <= ring_km[1])
                 & np.isfinite(z) & (np.abs(z - z_u) <= dz_max))
        if not rural.any():
            print(f"  [UHI] {label}: no rural pixel within ±{dz_max:.0f} m in the "
                  f"{ring_km[0]:.0f}–{ring_km[1]:.0f} km ring — skipped")
            continue
        out[label] = dict(urban=urban, rural=rural, z_urban=z_u,
                          z_rural=float(np.nanmean(z[rural])))
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Statistics
# ─────────────────────────────────────────────────────────────────────────────
def city_uhi_table(obs, pred, masks, valid3d=None):
    """
    Per-city urban/rural mean temperature and UHI (K) for obs and pred.

    obs, pred : (N, H, W) temperature in K (NaN = invalid)
    valid3d   : optional (N, H, W) bool; pixels outside it are treated as NaN
    """
    obs = np.asarray(obs, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    if valid3d is not None:
        obs = np.where(valid3d, obs, np.nan)
        pred = np.where(valid3d, pred, np.nan)
    # Same pixels and timesteps for both fields
    both = np.isfinite(obs) & np.isfinite(pred)
    obs = np.where(both, obs, np.nan)
    pred = np.where(both, pred, np.nan)

    rows = []
    for label, m in masks.items():
        row = dict(city=label, n_urban_px=int(m["urban"].sum()), n_rural_px=int(m["rural"].sum()),
                   z_urban_m=m["z_urban"], z_rural_m=m["z_rural"])
        u_o = np.nanmean(obs[:, m["urban"]], axis=1)
        r_o = np.nanmean(obs[:, m["rural"]], axis=1)
        u_p = np.nanmean(pred[:, m["urban"]], axis=1)
        r_p = np.nanmean(pred[:, m["rural"]], axis=1)
        t_ok = np.isfinite(u_o) & np.isfinite(r_o) & np.isfinite(u_p) & np.isfinite(r_p)
        row["n_timesteps"] = int(t_ok.sum())
        for tag, u, r in (("obs", u_o, r_o), ("pred", u_p, r_p)):
            row[f"T_urban_{tag}_K"] = float(u[t_ok].mean())
            row[f"T_rural_{tag}_K"] = float(r[t_ok].mean())
            row[f"UHI_{tag}_K"] = float((u[t_ok] - r[t_ok]).mean())
        row["UHI_error_K"] = row["UHI_pred_K"] - row["UHI_obs_K"]
        rows.append(row)
    return pd.DataFrame(rows).sort_values("UHI_obs_K", ascending=False).reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# Figure
# ─────────────────────────────────────────────────────────────────────────────
def plot_uhi_dumbbell(table, out_path, pred_label="SRDRN MC-Dropout mean",
                      obs_label="Ground truth (MERIDA)", period_text=""):
    """Two-panel dumbbell: (a) observed, (b) predicted urban vs rural mean T (°C)."""
    t = table.iloc[::-1].reset_index(drop=True)          # largest observed UHI on top
    y = np.arange(len(t))
    k2c = 273.15
    cols = [c for c in t.columns if c.startswith(("T_urban", "T_rural"))]
    lo = min(t[c].min() for c in cols) - k2c
    hi = max(t[c].max() for c in cols) - k2c
    pad = 0.08 * (hi - lo)

    fig, axes = plt.subplots(1, 2, figsize=(11, 0.55 * len(t) + 2.0), sharey=True, sharex=True)
    fig.patch.set_facecolor("white")
    for ax, tag, title in ((axes[0], "obs", f"(a) {obs_label}"), (axes[1], "pred", f"(b) {pred_label}")):
        ax.set_facecolor("white")
        rural = t[f"T_rural_{tag}_K"].to_numpy() - k2c
        urban = t[f"T_urban_{tag}_K"].to_numpy() - k2c
        uhi = t[f"UHI_{tag}_K"].to_numpy()
        ax.hlines(y, np.minimum(rural, urban), np.maximum(rural, urban),
                  color=LINK_COLOR, linewidth=2.5, zorder=1)
        # Rural = open ring, urban = smaller filled dot drawn on top: when the
        # two coincide (UHI ~ 0) the urban dot sits inside the rural ring.
        ax.plot(rural, y, **RURAL_MARKER, zorder=3)
        ax.plot(urban, y, **URBAN_MARKER, zorder=4)
        for yi, xr_, xu, d in zip(y, rural, urban, uhi):
            ax.text(max(xr_, xu) + 0.25 * pad, yi, f"{d:+.2f} K".replace("-", "−"),
                    va="center", ha="left", fontsize=9.5, color=TEXT_SECONDARY)
        ax.set_title(title, fontsize=12, color=TEXT_PRIMARY, loc="left")
        ax.set_xlim(lo - pad, hi + 2.2 * pad)            # room for the ΔT labels
        ax.set_xlabel("Mean 2 m temperature (°C)", fontsize=10.5, color=TEXT_SECONDARY)
        ax.grid(axis="x", color=GRID_COLOR, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID_COLOR)
        ax.tick_params(axis="y", length=0, labelsize=10.5, labelcolor=TEXT_PRIMARY)
        ax.tick_params(axis="x", labelsize=9.5, colors=TEXT_SECONDARY)
    few = t["n_rural_px"] < MIN_RURAL_PX
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([f"{c} †" if f else c for c, f in zip(t["city"], few)])
    if few.any():
        fig.text(0.01, -0.01, f"† fewer than {MIN_RURAL_PX} rural reference pixels: "
                 f"interpret with caution.", fontsize=9, color=TEXT_SECONDARY, ha="left", va="top")
    axes[0].set_ylim(-0.6, len(t) - 0.4)

    handles = [
        Line2D([], [], **RURAL_MARKER,
               label=f"Rural ({RING_KM[0]:.0f}–{RING_KM[1]:.0f} km ring, ±{DZ_MAX_M:.0f} m elevation)"),
        Line2D([], [], **URBAN_MARKER, label="Urban (municipality)"),
        Line2D([], [], color=LINK_COLOR, lw=2.5, label="UHI = urban − rural"),
    ]
    fig.tight_layout(rect=(0, 0, 1, 0.84))
    fig.suptitle("Nocturnal urban heat island in the Po Valley cities",
                 fontsize=13, color=TEXT_PRIMARY, y=1.05)
    if period_text:
        fig.text(0.5, 0.945, period_text, ha="center", fontsize=10, color=TEXT_SECONDARY)
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=10,
               bbox_to_anchor=(0.5, 0.905))
    fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white",
                edgecolor="white", transparent=False)
    plt.close(fig)
    return out_path


def plot_uhi_zones(masks, lats, lons, valid2d, out_path, water2d=None):
    """Map of the urban (orange) and rural (blue) pixels of every city, to check the masks."""
    from matplotlib.colors import ListedColormap

    zone = np.full(valid2d.shape, np.nan)
    zone[valid2d] = 0
    if water2d is not None:
        zone[valid2d & water2d] = 1
    for m in masks.values():
        zone[m["rural"]] = 2
        zone[m["urban"]] = 3
    cmap = ListedColormap(["#f0efec", "#9ec5f4", RURAL_COLOR, URBAN_COLOR])
    dlat, dlon = abs(lats[1] - lats[0]) / 2, abs(lons[1] - lons[0]) / 2
    extent = (lons.min() - dlon, lons.max() + dlon, lats.min() - dlat, lats.max() + dlat)

    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.imshow(zone, cmap=cmap, vmin=-0.5, vmax=3.5, extent=extent, interpolation="nearest",
              origin="upper" if lats[0] > lats[-1] else "lower", aspect=1 / np.cos(np.radians(45)))
    for label, m in masks.items():
        i, j = np.nonzero(m["urban"])
        ax.text(lons[j].mean(), lats[i].mean() + 0.09, label, ha="center", va="bottom",
                fontsize=9, color=TEXT_PRIMARY)
    handles = [Line2D([], [], marker="s", ls="", ms=9, color=c, label=l) for c, l in (
        (URBAN_COLOR, "Urban (municipality)"),
        (RURAL_COLOR, f"Rural ({RING_KM[0]:.0f}–{RING_KM[1]:.0f} km, ±{DZ_MAX_M:.0f} m)"),
        ("#9ec5f4", "Sea (excluded)"), ("#f0efec", "Other valid pixels"))]
    ax.legend(handles=handles, loc="lower left", fontsize=8.5, frameon=False, ncol=2)
    ax.set_xlabel("Longitude (°E)", color=TEXT_SECONDARY)
    ax.set_ylabel("Latitude (°N)", color=TEXT_SECONDARY)
    ax.set_title("Pixels used for the city UHI", loc="left", fontsize=12, color=TEXT_PRIMARY)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _hour_ranges(hours):
    """[0,1,2,19,20] -> '00–02 & 19–20'"""
    runs, start = [], hours[0]
    for a, b in zip(hours, hours[1:] + [None]):
        if b != a + 1:
            runs.append(f"{start:02d}–{a:02d}" if a != start else f"{a:02d}")
            start = b
    return " & ".join(runs)


def period_text_from_times(times):
    t = pd.DatetimeIndex(times)
    months = sorted(set(t.month))
    season = "JJA " if months == [6, 7, 8] else ""
    return (f"Test period {season}{t.min().year}–{t.max().year}, "
            f"{_hour_ranges(sorted(set(t.hour)))} UTC, time-mean")


def city_uhi_figure(obs, pred, times, lats, lons, out_dir, valid3d=None, water2d=None,
                    dropped2d=None,
                    pred_label="SRDRN MC-Dropout mean", tag="mc_mean"):
    """Masks + table (CSV) + figure (PNG) in one call. Returns the table."""
    valid = np.ones(np.shape(obs), dtype=bool) if valid3d is None else np.array(valid3d, dtype=bool, copy=True)
    if dropped2d is not None:
        dropped2d = np.asarray(dropped2d, dtype=bool)
        if dropped2d.shape != np.shape(obs)[1:]:
            raise ValueError(f"dropped-pixel mask shape {dropped2d.shape} does not match data grid {np.shape(obs)[1:]}")
        valid &= ~dropped2d[None, :, :]
    finite = valid & np.isfinite(obs)
    valid2d = finite.mean(axis=0) >= MIN_VALID_FRAC
    masks = city_masks(lats, lons, valid2d, water2d=water2d)
    if not masks:
        print("  [UHI] No city inside the valid domain — figure skipped")
        return None
    table = city_uhi_table(obs, pred, masks, valid)
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, f"city_uhi_{tag}.csv")
    table.to_csv(csv_path, index=False, float_format="%.4f")
    png_path = plot_uhi_dumbbell(table, os.path.join(out_dir, f"city_uhi_dumbbell_{tag}.png"),
                                 pred_label=pred_label, period_text=period_text_from_times(times))
    zones_path = plot_uhi_zones(masks, np.asarray(lats), np.asarray(lons), valid2d,
                                os.path.join(out_dir, "city_uhi_zones.png"), water2d=water2d)

    print(f"  {'City':<8} {'urb px':>6} {'rur px':>6} {'z urb':>6} {'z rur':>6} "
          f"{'UHI obs':>8} {'UHI pred':>8} {'error':>7}")
    for _, r in table.iterrows():
        print(f"  {r.city:<8} {r.n_urban_px:>6d} {r.n_rural_px:>6d} {r.z_urban_m:>6.0f} {r.z_rural_m:>6.0f} "
              f"{r.UHI_obs_K:>+8.2f} {r.UHI_pred_K:>+8.2f} {r.UHI_error_K:>+7.2f}")
    print(f"  UHI table saved → {csv_path}")
    print(f"  UHI dumbbell saved → {png_path}")
    print(f"  UHI pixel map saved → {zones_path}")
    return table


# ─────────────────────────────────────────────────────────────────────────────
# Standalone: from the saved transfer outputs
# ─────────────────────────────────────────────────────────────────────────────
def _sea_mask_from_lst(merida_path, times):
    """Pixels whose fine LST is never valid over `times` (sea: the LST product is land-only)."""
    with xr.open_dataset(merida_path) as m:
        lst = m["LST"].sel(valid_time=pd.DatetimeIndex(times)).values
    return ~np.isfinite(lst).any(axis=0)


def _dropped_mask_from_csv(path, lats, lons):
    """Map dropped-pixel CSV coordinates onto the matching cells of this grid."""
    dropped = pd.read_csv(path)
    required = {"latitude", "longitude"}
    if not required.issubset(dropped.columns):
        raise ValueError(f"{path} must contain latitude and longitude columns")
    lat_values = dropped["latitude"].to_numpy(dtype=float)
    lon_values = dropped["longitude"].to_numpy(dtype=float)
    if not np.isfinite(lat_values).all() or not np.isfinite(lon_values).all():
        raise ValueError(f"{path} contains non-finite pixel coordinates")

    lats, lons = np.asarray(lats), np.asarray(lons)
    i = np.abs(lats[:, None] - lat_values[None, :]).argmin(axis=0)
    j = np.abs(lons[:, None] - lon_values[None, :]).argmin(axis=0)
    matches = ((np.abs(lats[i] - lat_values) < 1e-3)
               & (np.abs(lons[j] - lon_values) < 1e-3))
    mask = np.zeros((lats.size, lons.size), dtype=bool)
    mask[i[matches], j[matches]] = True
    return mask


def main():
    # Default: the sliding-window run of the Milan model (tile_transfer_valley.py, or the Zenodo archive
    # valley_tiles_2014_2020.zip unzipped in transfer_from_milan/)
    out_default = os.path.join(HERE, "transfer_from_milan", "valley_tiles_2014_2020")
    ap = argparse.ArgumentParser(description="City UHI dumbbell from saved transfer outputs")
    ap.add_argument("--obs", default=os.path.join(out_default, "obs.nc"))
    ap.add_argument("--pred", default=os.path.join(out_default, "pred_tile_mc.nc"))
    ap.add_argument("--pred_label", default="SRDRN MC-Dropout mean")
    ap.add_argument("--tag", default="mc_mean")
    ap.add_argument("--merida", default=os.path.join(
        HERE, "MER_HRES_t2m_lst_1986_2020_clipped_Po_valley.nc"),
        help="MERIDA file with fine LST, used only to find sea pixels (skipped if missing)")
    ap.add_argument("--dropped", default=DROPPED_PIXELS_PATH,
                    help="CSV of pixels excluded from the headline analysis ('' = keep them)")
    ap.add_argument("--out_dir", default=os.path.join(out_default, "plots"))
    args = ap.parse_args()

    obs = xr.open_dataset(args.obs)["t2m"]
    pred = xr.open_dataset(args.pred)["t2m"]
    if not (np.array_equal(obs["valid_time"].values, pred["valid_time"].values)
            and np.allclose(obs["latitude"], pred["latitude"])
            and np.allclose(obs["longitude"], pred["longitude"])):
        raise ValueError("obs and pred are not on the same time axis / grid")
    times = obs["valid_time"].values
    water = _sea_mask_from_lst(args.merida, times) if os.path.exists(args.merida) else None
    if water is None:
        print(f"  [UHI] {args.merida} not found — sea pixels beyond the dropped-pixel list cannot be identified")
    dropped = None
    if args.dropped:
        if not os.path.exists(args.dropped):
            raise FileNotFoundError(f"{args.dropped} not found; pass --dropped '' to keep all grid pixels")
        dropped = _dropped_mask_from_csv(args.dropped, obs["latitude"].values, obs["longitude"].values)
        print(f"  [UHI] Excluding {int(dropped.sum())} dropped pixels from the city analysis")
    city_uhi_figure(obs.values, pred.values, times, obs["latitude"].values, obs["longitude"].values,
                    args.out_dir, water2d=water, dropped2d=dropped,
                    pred_label=args.pred_label, tag=args.tag)


if __name__ == "__main__":
    main()
