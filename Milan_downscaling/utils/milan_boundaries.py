"""
milan_boundaries.py
====================
Overlay Milan municipality and province boundaries (from local shapefiles)
on any Cartopy GeoAxes.

Usage
-----
    from utils.milan_boundaries import add_milan_boundaries

    # inside any function that already has a Cartopy `ax`:
    add_milan_boundaries(ax)
"""

from __future__ import annotations

import os

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-GUI backend for headless environments
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import geopandas as gpd

_PROJ = ccrs.PlateCarree()

# ── paths ─────────────────────────────────────────────────────────────────────
# This project's own Shp_reprojected/ folder, resolved from this file's location
# so it works wherever the project is copied.
_SHP_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Shp_reprojected"
)
_MUNICIPALITY_SHP = os.path.join(_SHP_DIR, "Milan_municipality.shp")
_PROVINCE_SHP     = os.path.join(_SHP_DIR, "Province_MI.shp")

def add_milan_boundaries(
    ax:         plt.Axes,
    muni_color: str   = "#e63946",   # red   — municipality
    prov_color: str   = "#1d3557",   # navy  — province
    muni_lw:    float = 1.4,
    prov_lw:    float = 0.9,
    add_legend: bool  = True,
    legend_kwargs: dict | None = None,
) -> None:
    """
    Draw Milan municipality (solid) and province (dashed) boundaries
    on a Cartopy GeoAxes.

    Both shapefiles must be in EPSG:4326.

    Parameters
    ----------
    ax          : Cartopy GeoAxes to draw on
    muni_color  : line colour for the municipality boundary
    prov_color  : line colour for the province boundary
    muni_lw     : municipality line width
    prov_lw     : province line width
    add_legend  : whether to add a legend patch to the axis
    legend_kwargs : overrides for ax.legend (e.g. loc, bbox_to_anchor, ncol)
    """
    for shp_path, color, lw, ls in [
        (_PROVINCE_SHP,     prov_color, prov_lw, "--"),
        (_MUNICIPALITY_SHP, muni_color, muni_lw, "-"),
    ]:
        gdf = gpd.read_file(shp_path)   # already EPSG:4326, no reprojection needed

        for geom in gdf.geometry:
            parts = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
            for g in parts:
                x, y = g.exterior.xy
                ax.plot(x, y, color=color, linewidth=lw,
                        linestyle=ls, transform=_PROJ, zorder=5)

    if add_legend:
        handles = [
            mpatches.Patch(facecolor="none", edgecolor=muni_color,
                           linewidth=muni_lw, label="Milan municipality"),
            mpatches.Patch(facecolor="none", edgecolor=prov_color,
                           linewidth=prov_lw, linestyle="--",
                           label="Milan province"),
        ]
        kw = dict(loc="lower right", fontsize=7, framealpha=0.85)
        kw.update(legend_kwargs or {})
        ax.legend(handles=handles, **kw)


def milan_pixel_masks(lats, lons) -> tuple[np.ndarray, np.ndarray]:
    """
    Boolean (lat, lon) masks of the grid cells whose CENTRE lies inside the
    Milan municipality and inside the Milan province (same shapefiles as the
    overlay). *lats* / *lons* are 1-D cell-centre coordinates in the row /
    column order of the array the masks will be applied to.
    """
    lon2d, lat2d = np.meshgrid(lons, lats)
    centres = gpd.GeoSeries(gpd.points_from_xy(lon2d.ravel(), lat2d.ravel()),
                            crs="EPSG:4326")
    masks = []
    for shp_path in (_MUNICIPALITY_SHP, _PROVINCE_SHP):
        shape = gpd.read_file(shp_path).dissolve().geometry.iloc[0]
        masks.append(centres.within(shape).to_numpy().reshape(lat2d.shape))
    return masks[0], masks[1]