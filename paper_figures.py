"""
paper_figures.py -- the figures of the Campi Flegrei paper, in one consistent style.

Every figure function takes in-memory data (pandas DataFrames / numpy arrays, never file
paths) and returns a matplotlib Figure, so the notebook and the stand-alone driver
(make_paper_figures.py) draw exactly the same thing.

    import paper_figures as pf
    pf.paper_style()
    geom = pf.MapGeometry.from_geojson('campi_flegrei_map.geojson')
    fig = pf.fig_ablation_panels(pooled_marginal, pooled_conditional)
    pf.save(fig, 'results_paper/figures/fig_ablation_panels.pdf')

Conventions used in every figure
--------------------------------
* one colour per model family (Okabe-Ito): 1ds blue, 2ds vermillion, 3ds bluish green;
  solid line / filled marker = with the site amplification field (+r), dashed / open = without;
* data sources: stations black-and-white triangles, smartphones sky blue, felt reports
  reddish purple; epicentres orange stars;
* GMF prediction = ground-motion-field (regression-only, 'marginal' in the CSVs),
  ShakeMap prediction = conditioned on the earthquake's own records ('conditional');
* widths: single column 3.5 in, double column 7.2 in; 7-8 pt sans-serif text.
"""
from __future__ import annotations

import json

import re
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, to_rgb
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path as MplPath
from matplotlib.ticker import FuncFormatter, MultipleLocator, FixedLocator
from scipy import stats

# --------------------------------------------------------------------------- constants
SINGLE = 3.5          # in, single column
ONEHALF = 5.0         # in, 1.5 column
DOUBLE = 7.2          # in, double column

OKABE_ITO = {'black': '#000000', 'orange': '#E69F00', 'skyblue': '#56B4E9',
             'green': '#009E73', 'yellow': '#F0E442', 'blue': '#0072B2',
             'vermillion': '#D55E00', 'purple': '#CC79A7'}

FAMILY_COLOR = {'1ds': OKABE_ITO['blue'], '2ds': OKABE_ITO['vermillion'],
                '3ds': OKABE_ITO['green']}
MODEL_TAGS = ['1ds', '1ds+r', '2ds', '2ds+r', '3ds', '3ds+r']
FIELD_TAGS = ['1ds+r', '2ds+r', '3ds+r']
MODEL_MARKER = {'1ds': 'o', '2ds': 's', '3ds': 'D'}

SOURCE_COLOR = {'station': '#3a3a3a', 'smartphone': OKABE_ITO['skyblue'],
                'felt': OKABE_ITO['purple']}
EPI_COLOR = OKABE_ITO['orange']
NEUTRAL = '#4d4d4d'          # single-series charts (residual diagnostics)
GRID_GREY = '0.88'

GMF_LABEL = 'GMF prediction'
SHAKEMAP_LABEL = 'ShakeMap prediction'
SITE_LABEL = r'$\widehat{\delta\mathrm{S2S}}_S$ (log$_\mathrm{10}$ units)'
DB_LABEL = r'$\widehat{\delta\mathrm{B}}_E$ (log$_\mathrm{10}$ units)'
MAG_LABEL = r'Magnitude $M_E$'
RHYPO_LABEL = r'Hypocentral distance $R^h_{ES}$ (km)'
EQ_LABEL = r'Earthquake $E$ (chronological)'
RESID_LABEL = r'GMF residual (log$_\mathrm{10}$ units)'
RMSE_LABEL = r'Held-out RMSE (log$_\mathrm{10}$ PGA)'
RADIUS_LABEL = r'Exclusion radius $R$ (km)'
STRESS_SPAN = (1.25, 3.25)   # the 1.5 and 3 km radii are a stress test


def show_tag(tag):
    """Display name of a model: the data key '1ds+r' is shown as '1DS+S2S'. File names and
    CSV keys keep '1ds+r'; only what is printed in a figure changes."""
    return re.sub(r'^([123])ds', r'\1DS', str(tag)).replace('+r', '+S2S')


def family(tag):
    return tag.replace('+r', '')


def has_field(tag):
    return tag.endswith('+r')


def model_style(tag):
    """Line/marker style of a model, identical in every figure."""
    c = FAMILY_COLOR[family(tag)]
    f = has_field(tag)
    return dict(color=c, ls='-' if f else (0, (3.2, 1.6)), lw=1.4 if f else 1.1,
                marker=MODEL_MARKER[family(tag)], ms=4.2 if f else 3.8,
                mfc=c if f else 'white', mec=c, mew=1.0)


def tint(color, amount):
    """Mix a colour with white: amount=0 -> colour, 1 -> white."""
    r = np.array(to_rgb(color))
    return tuple(r + (1 - r) * amount)


# --------------------------------------------------------------------------- style
def paper_style():
    """rcParams for every figure: small sans-serif text, thin axes, vector PDF (Type 42)."""
    sans = ['Liberation Sans', 'Arimo', 'Arial', 'Helvetica', 'DejaVu Sans']
    mpl.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': sans, 'font.size': 9,
        'axes.titlesize': 9, 'axes.labelsize': 9, 'xtick.labelsize': 8,
        'ytick.labelsize': 8, 'legend.fontsize': 8, 'legend.title_fontsize': 8.5,
        'mathtext.fontset': 'custom', 'mathtext.rm': sans[0], 'mathtext.it': sans[0] + ':italic',
        'mathtext.bf': sans[0] + ':bold', 'mathtext.sf': sans[0], 'mathtext.default': 'it',
        'axes.linewidth': 0.6, 'axes.edgecolor': '0.15', 'axes.labelcolor': '0.1',
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.labelpad': 2.5,
        'axes.titlepad': 3.0, 'axes.axisbelow': True, 'axes.grid': False,
        'axes.prop_cycle': mpl.cycler(color=[FAMILY_COLOR['1ds'], FAMILY_COLOR['2ds'],
                                             FAMILY_COLOR['3ds'], OKABE_ITO['orange'],
                                             OKABE_ITO['skyblue'], OKABE_ITO['purple']]),
        'grid.color': GRID_GREY, 'grid.linewidth': 0.4,
        'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.minor.width': 0.4,
        'ytick.minor.width': 0.4, 'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
        'xtick.minor.size': 1.5, 'ytick.minor.size': 1.5, 'xtick.major.pad': 2.0,
        'ytick.major.pad': 2.0, 'xtick.color': '0.15', 'ytick.color': '0.15',
        'lines.linewidth': 1.2, 'lines.markersize': 4, 'patch.linewidth': 0.5,
        'legend.frameon': False, 'legend.handlelength': 1.8, 'legend.handletextpad': 0.5,
        'legend.borderaxespad': 0.3, 'legend.columnspacing': 1.0, 'legend.labelspacing': 0.3,
        'figure.dpi': 110, 'savefig.dpi': 300, 'figure.facecolor': 'white',
        'savefig.facecolor': 'white', 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.03,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
        'image.interpolation': 'bilinear', 'figure.constrained_layout.use': False,
    })


# Keys (legends) are drawn by default. The journal version of the paper describes them in the
# captions instead: make_paper_figures.py --no-keys sets KEYS = False.
KEYS = True


def save(fig, path, png_path=None, png_dpi=110):
    """Write a vector PDF (deterministic metadata) and optionally a PNG preview."""
    if not KEYS:
        for lg in list(fig.legends):
            lg.remove()
        for ax in fig.axes:
            if ax.get_legend() is not None:
                ax.get_legend().remove()
    fig.savefig(path, metadata={'CreationDate': None})
    if png_path is not None:
        fig.savefig(png_path, dpi=png_dpi)
    plt.close(fig)


def panel_label(ax, letter, x=None, y=1.0, fig=None):
    """Bold uppercase panel letter (A, B, ...) at the top-left corner, outside the axes."""
    t = mpl.transforms.offset_copy(ax.transAxes, fig=ax.figure, x=-24 if x is None else 0,
                                   y=4, units='points')
    ax.text(0 if x is None else x, y, letter.upper(), transform=t if x is None else ax.transAxes,
            fontsize=11, fontweight='bold', va='bottom', ha='left')


def _ygrid(ax):
    ax.grid(axis='y', color=GRID_GREY, lw=0.4)


def _eq_axis(ax, n, every=1):
    pos = np.arange(1, n + 1)
    ax.set_xticks(pos)
    ax.set_xticklabels([str(k) if (k == 1 or k % every == 0) else '' for k in pos])
    ax.set_xlim(0.3, n + 0.7)
    ax.tick_params(axis='x', length=1.5)


# --------------------------------------------------------------------------- maps
class MapGeometry:
    """Land polygon, coastline and municipal borders of the Campi Flegrei map.

    `land` is the (n, 2) lon/lat ring of the land polygon (its north, east and west sides are
    the straight edges of the map box, so the map extent is the ring's bounding box).
    `border_points` are the municipal boundaries as a dense point cloud; they are joined into
    short line segments so they draw as thin vector lines."""

    def __init__(self, land, border_points):
        self.land = np.asarray(land, float)
        self.path = MplPath(self.land)
        self.border_points = None if border_points is None else np.asarray(border_points, float)
        lo, hi = self.land.min(axis=0), self.land.max(axis=0)
        # a little sea below the southernmost coast; the other three sides are the box
        self.extent = (lo[0], hi[0], lo[1] - 0.003, hi[1])   # lon0, lon1, lat0, lat1
        self.aspect = 1.0 / np.cos(np.deg2rad(0.5 * (lo[1] + hi[1])))
        self.border_segments = self._segments()

    @classmethod
    def from_geojson(cls, gj):
        """`gj` is the parsed GeoJSON dict (or a path, for convenience)."""
        if not isinstance(gj, dict):
            gj = json.load(open(gj))
        land, borders = None, None
        for f in gj['features']:
            g = f['geometry']
            if f['properties']['name'] == 'land':
                rings = ([g['coordinates'][0]] if g['type'] == 'Polygon'
                         else [p[0] for p in g['coordinates']])
                land = max((np.asarray(r) for r in rings), key=len)
            elif f['properties']['name'] == 'borders':
                borders = np.asarray(g['coordinates'])
        return cls(land, borders)

    def _segments(self, coast_gap_m=160.0):
        """Municipal borders as thin vector segments.

        The border point cloud is a rasterised line drawing (a regular ~26 m grid, lines a
        few pixels wide). It is put back on its grid, thinned to one-pixel-wide lines
        (Zhang-Suen), the pixels lying on the coastline (drawn from the land ring) are
        dropped, and 8-connected neighbours are joined by segments."""
        if self.border_points is None or len(self.border_points) < 2:
            return None
        from scipy.spatial import cKDTree
        b = self.border_points
        # the drawing's columns are ~0.0006 deg apart, its rows ~0.00024: a ~50 m pixel
        # in both directions closes the gaps between them before thinning
        dx = 2 * np.median(np.diff(np.unique(np.round(b[:, 0], 6))))
        dy = 2 * np.median(np.diff(np.unique(np.round(b[:, 1], 6))))
        x0, y0 = b[:, 0].min(), b[:, 1].min()
        ix = np.round((b[:, 0] - x0) / dx).astype(int)
        iy = np.round((b[:, 1] - y0) / dy).astype(int)
        img = np.zeros((iy.max() + 3, ix.max() + 3), dtype=bool)
        img[iy + 1, ix + 1] = True
        from scipy.ndimage import binary_closing
        img = binary_closing(img, structure=np.ones((3, 3), bool)) | img
        img[0, :] = img[-1, :] = img[:, 0] = img[:, -1] = False
        img = _zhang_suen(img)
        jy, jx = np.nonzero(img)
        pts = np.column_stack([x0 + (jx - 1) * dx, y0 + (jy - 1) * dy])
        # drop what lies on the coast (the land ring minus the straight sides of the box)
        sc = np.array([111.19 / self.aspect, 111.19]) * 1000.0                 # deg -> m
        ring = self.land
        seg = np.diff(ring, axis=0)
        n_sub = np.maximum(1, np.ceil(np.hypot(*(seg * sc).T) / 10.0)).astype(int)
        dense = np.concatenate([ring[i] + np.outer(np.arange(k) / k, seg[i])
                                for i, k in enumerate(n_sub)])
        lo, hi = ring.min(axis=0), ring.max(axis=0)
        box = (np.isclose(dense[:, 0], lo[0]) | np.isclose(dense[:, 0], hi[0])
               | np.isclose(dense[:, 1], hi[1]))
        dc, _ = cKDTree(dense[~box] * sc).query(pts * sc)
        keep = dc > coast_gap_m
        img[jy[~keep], jx[~keep]] = False
        segs = []
        for ddy, ddx in ((0, 1), (1, 0), (1, 1), (1, -1)):
            a = img[1:-1, 1:-1] & np.roll(np.roll(img, -ddy, 0), -ddx, 1)[1:-1, 1:-1]
            if ddx and ddy:            # skip a diagonal when an L-shaped path exists
                a &= ~(np.roll(img, -ddy, 0)[1:-1, 1:-1] | np.roll(img, -ddx, 1)[1:-1, 1:-1])
            ay, ax_ = np.nonzero(a)
            p0 = np.column_stack([x0 + ax_ * dx, y0 + ay * dy])
            p1 = p0 + np.array([ddx * dx, ddy * dy])
            segs.append(np.stack([p0, p1], 1))
        segs = np.concatenate(segs)
        self.border_points = pts[keep]
        return segs if len(segs) else None

    def grid(self, step_km=0.1):
        """Regular lon/lat grid over the map box. Returns LON, LAT (2-D) and the (n, 2)
        lat/lon array of the points, ready for shakemap_predict."""
        lon0, lon1, lat0, lat1 = self.extent
        dlat = step_km / 111.19
        dlon = dlat * self.aspect
        lon = np.arange(lon0, lon1 + dlon, dlon)
        lat = np.arange(lat0, lat1 + dlat, dlat)
        LON, LAT = np.meshgrid(lon, lat)
        return LON, LAT, np.column_stack([LAT.ravel(), LON.ravel()])

    def on_land(self, lon, lat):
        return self.path.contains_points(np.column_stack([np.ravel(lon), np.ravel(lat)])
                                         ).reshape(np.shape(lon))


def _zhang_suen(img):
    """Zhang-Suen thinning of a boolean image (1-pixel border of False assumed)."""
    img = img.copy()
    while True:
        changed = False
        for step in (0, 1):
            P = [np.roll(np.roll(img, -dy, 0), -dx, 1) for dy, dx in
                 ((-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1))]
            P2, P3, P4, P5, P6, P7, P8, P9 = P
            B = sum(p.astype(int) for p in P)
            seq = P + [P2]
            A = sum(((~seq[k]) & seq[k + 1]).astype(int) for k in range(8))
            if step == 0:
                c = ~(P2 & P4 & P6) & ~(P4 & P6 & P8)
            else:
                c = ~(P2 & P4 & P8) & ~(P2 & P6 & P8)
            rm = img & (B >= 2) & (B <= 6) & (A == 1) & c
            if rm.any():
                img &= ~rm
                changed = True
        if not changed:
            return img


def _deg_fmt(decimals=2):
    return FuncFormatter(lambda v, _: f'{v:.{decimals}f}°')


# text and marker sizes shared by every map (larger than the chart defaults: maps are busy)
MAP_TICK, MAP_LABEL, MAP_LEGEND = 8, 9, 8
CB_TICK, CB_LABEL, CB_SECOND = 7.5, 8.5, 7
STATION_S, EPI_S = 30, 150
CB_BELOW_ONE, CB_BELOW_TWO = 0.45, 0.68     # inches between map bottom and colourbar


def map_axes(ax, geom, xlabel=True, ylabel=True, land_color='0.94', lon_step=0.05,
             lat_step=0.03):
    """Frame a map: extent, aspect, degree ticks, white sea; land underlay if land_color."""
    lon0, lon1, lat0, lat1 = geom.extent
    ax.set_xlim(lon0, lon1)
    ax.set_ylim(lat0, lat1)
    ax.set_aspect(geom.aspect)
    ax.set_facecolor('white')
    for s in ('top', 'right'):
        ax.spines[s].set_visible(True)
    ax.xaxis.set_major_locator(MultipleLocator(lon_step))
    ax.yaxis.set_major_locator(MultipleLocator(lat_step))
    ax.xaxis.set_major_formatter(_deg_fmt(2))
    ax.yaxis.set_major_formatter(_deg_fmt(2))
    ax.tick_params(direction='out', length=2.0, labelsize=MAP_TICK)
    ax.set_xlabel('Longitude' if xlabel else '', fontsize=MAP_LABEL)
    ax.set_ylabel('Latitude' if ylabel else '', fontsize=MAP_LABEL)
    if not xlabel:
        ax.tick_params(labelbottom=True)
    if land_color:
        ax.add_patch(PathPatch(geom.path, facecolor=land_color, edgecolor='none', zorder=0))
    return ax


def draw_outlines(ax, geom, borders=True, coast_lw=0.5, border_lw=0.3, border_color='0.55'):
    """Municipal borders (thin grey) and coastline (dark), on top of any field."""
    if borders and geom.border_segments is not None:
        ax.add_collection(LineCollection(geom.border_segments, colors=border_color,
                                         linewidths=border_lw, zorder=3, capstyle='round'))
    ax.add_patch(PathPatch(geom.path, facecolor='none', edgecolor='0.2', lw=coast_lw,
                           zorder=4))


def draw_field(ax, geom, LON, LAT, Z, cmap, norm):
    """A smooth continuous field, drawn on land only (clipped to the coastline)."""
    im = ax.imshow(Z, origin='lower', cmap=cmap, norm=norm, interpolation='bilinear',
                   extent=(LON[0, 0], LON[0, -1], LAT[0, 0], LAT[-1, 0]), zorder=1,
                   aspect='auto', resample=True)
    clip = PathPatch(geom.path, transform=ax.transData, facecolor='none', edgecolor='none')
    ax.add_patch(clip)
    im.set_clip_path(clip)
    ax.set_aspect(geom.aspect)
    return im


def draw_stations(ax, latlon, s=16, lw=0.6, zorder=6, **kw):
    """White triangles with dark edges."""
    ll = np.atleast_2d(latlon)
    return ax.scatter(ll[:, 1], ll[:, 0], marker='^', s=s, facecolors='white',
                      edgecolors='0.1', linewidths=lw, zorder=zorder, **kw)


def draw_epicentre(ax, lat, lon, s=70, zorder=7):
    return ax.scatter([lon], [lat], marker='*', s=s, facecolors=EPI_COLOR, edgecolors='0.1',
                      linewidths=0.5, zorder=zorder)


def bottom_colorbar(fig, mappable, ax, label, ticks=None, top_ticks=None, top_labels=None,
                    top_label=None, below_in=None, height_in=0.085, frac=0.62):
    """Horizontal colourbar centred under `ax` (or a list of axes), no pointed ends.

    The main scale (ticks, label) is drawn below the bar. When `top_ticks` is given, a second
    labelling of the SAME colours is drawn above the bar with its own label (`top_label`), so
    that each scale is next to its own name: e.g. log10 PGA below, PGA in % g above."""
    if below_in is None:                 # leave room for the axis label (and the top scale)
        below_in = CB_BELOW_TWO if top_ticks is not None else CB_BELOW_ONE
    axs = np.atleast_1d(ax).ravel()
    fig.canvas.draw_idle()
    boxes = [a.get_position() for a in axs]
    x0, x1 = min(b.x0 for b in boxes), max(b.x1 for b in boxes)
    y0 = min(b.y0 for b in boxes)
    W, H = fig.get_size_inches()
    w = (x1 - x0) * frac
    cax = fig.add_axes([x0 + (x1 - x0 - w) / 2, y0 - (below_in + height_in) / H, w, height_in / H])
    cb = fig.colorbar(mappable, cax=cax, orientation='horizontal', extend='neither', ticks=ticks)
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=CB_TICK, width=0.4, length=2.0, pad=1.5)
    cb.set_label(label, fontsize=CB_LABEL, labelpad=2)
    if top_ticks is not None:
        sec = cb.ax.secondary_xaxis('top')
        sec.set_xticks(top_ticks)
        sec.set_xticklabels(top_labels)
        sec.tick_params(labelsize=CB_TICK, width=0.4, length=2.0, pad=1.5)
        sec.set_xlabel(top_label, fontsize=CB_LABEL, labelpad=3)
    return cb


def _map_figure(ncols, width, geom, nrows=1, right=0.88, wspace=0.06, hspace=0.14,
                legend_in=0.0):
    """Figure with ncols x nrows map axes whose height follows the map aspect."""
    left = 0.085 if ncols > 1 else 0.13
    aw = (right - left - wspace * (ncols - 1)) / ncols * width          # in
    lon0, lon1, lat0, lat1 = geom.extent
    ah = aw * (lat1 - lat0) / ((lon1 - lon0) / geom.aspect)
    pad_b, pad_t = 0.36 + legend_in, 0.18                              # in
    height = nrows * ah + (nrows - 1) * hspace * width + pad_b + pad_t
    fig = plt.figure(figsize=(width, height))
    axes = []
    for r in range(nrows):
        row = []
        for c in range(ncols):
            x0 = left + c * (aw / width + wspace)
            y0 = (pad_b + (nrows - 1 - r) * (ah + hspace * width)) / height
            row.append(fig.add_axes([x0, y0, aw / width, ah / height]))
        axes.append(row)
    return fig, np.array(axes)


# --------------------------------------------------------------------------- catalogue
def fig_decay_curves(ref, R_min, R_max, mags=(3.0, 3.5, 4.0, 4.5)):
    """Estimated isotropic decay f_PGA as a function of the hypocentral distance: one panel per
    model (top row without, bottom row with the site amplification field), one curve per
    magnitude, over the central 98% of the distances of the station records."""
    cols = ['beta_pga a (intercept)', 'beta_pga b (magnitude)', 'beta_pga c (log10 R)',
            'beta_pga c2 (M*log10 R)', 'beta_pga c3 (R)']
    R = np.geomspace(R_min, R_max, 200)
    cmap = plt.get_cmap('viridis')
    mcol = {M: cmap(0.85 * k / max(1, len(mags) - 1)) for k, M in enumerate(mags)}
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.6), sharex=True, sharey=True)
    for r, field in enumerate(('', '+r')):
        for c, fam in enumerate(('1ds', '2ds', '3ds')):
            ax, tag = axes[r, c], fam + field
            b = ref.loc[tag, cols].to_numpy(float)
            for M in mags:
                f = b[0] + b[1] * M + (b[2] + b[3] * M) * np.log10(R) + b[4] * R
                ax.plot(R, f, color=mcol[M], lw=1.4, label=f'$M_E={M:g}$')
            ax.set_xscale('log')
            ax.set_xticks([2, 3, 5, 8])
            ax.set_xticklabels(['2', '3', '5', '8'])
            ax.minorticks_off()
            ax.set_title(show_tag(tag))
            _ygrid(ax)
            panel_label(ax, 'abcdef'[3 * r + c])
    for ax in axes[:, 0]:
        ax.set_ylabel(r'$\hat f_{\mathrm{PGA}}$  ($\log_{10}$ g)')
    fig.supxlabel('hypocentral distance (km)', y=0.065, fontsize=9)
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=len(mags), bbox_to_anchor=(0.5, -0.005))
    fig.subplots_adjust(wspace=0.22, hspace=0.32, bottom=0.15)
    return fig


def fig_catalogue_map(geom, stations, phone_cells, felt_cells, epicentres, n_labels=None):
    """Stations, smartphone cells, felt cells and epicentres (marker area ~ magnitude).

    stations, phone_cells, felt_cells : (n, 2) lat/lon arrays (unique sites)
    epicentres : DataFrame with columns epi_lat, epi_lon, M
    """
    fig, ax = _map_figure(1, SINGLE * 1.45, geom, right=0.97, legend_in=0.14)
    ax = ax[0, 0]
    map_axes(ax, geom)
    draw_outlines(ax, geom)
    ax.scatter(phone_cells[:, 1], phone_cells[:, 0], s=4.5, color=SOURCE_COLOR['smartphone'],
               lw=0, alpha=0.9, zorder=4.5, rasterized=False)
    ax.scatter(felt_cells[:, 1], felt_cells[:, 0], s=16, marker='s', facecolors='none',
               edgecolors=SOURCE_COLOR['felt'], lw=0.8, zorder=5)
    draw_stations(ax, stations, s=STATION_S)
    M = np.asarray(epicentres['M'], float)
    size = lambda m: 10 + 34 * (m - 2.5) ** 2
    ax.scatter(epicentres['epi_lon'], epicentres['epi_lat'], marker='*', s=size(M),
               facecolors=EPI_COLOR, edgecolors='0.1', lw=0.45, zorder=7, alpha=0.95)
    n = n_labels or {}
    h = [Line2D([], [], ls='', marker='^', ms=6.5, mfc='white', mec='0.1', mew=0.8,
                label=f"Seismic stations ({n.get('station', len(stations))})"),
         Line2D([], [], ls='', marker='o', ms=3.5, mfc=SOURCE_COLOR['smartphone'], mec='none',
                label=f"Smartphone cells ({n.get('phone', len(phone_cells))})"),
         Line2D([], [], ls='', marker='s', ms=5.5, mfc='none', mec=SOURCE_COLOR['felt'],
                mew=0.9, label=f"Felt-report cells ({n.get('felt', len(felt_cells))})")]
    for m in (3.0, 4.0):
        h.append(Line2D([], [], ls='', marker='*', ms=np.sqrt(size(m)), mfc=EPI_COLOR,
                        mec='0.1', mew=0.45,
                        label=(f'Epicentre, $M_E$ = {m:.0f}')))
    blank = Line2D([], [], ls='', label=' ')
    h = h[:3] + [blank] + h[3:]          # column-major: [stations, phones] [felt, -] [M3, M4]
    ax.legend(handles=h, loc='upper center', bbox_to_anchor=(0.5, -0.11), ncol=3,
              fontsize=MAP_LEGEND, handletextpad=0.35, columnspacing=1.6, labelspacing=0.6,
              title=f'{len(M)} earthquakes, epicentre size proportional to magnitude',
              title_fontsize=9)
    return fig


def fig_catalogue_station_pga(R, y, M):
    """log10 PGA [g] of the station records against hypocentral distance, colour = M."""
    fig, ax = plt.subplots(figsize=(SINGLE, 2.6))
    o = np.argsort(M)
    sc = ax.scatter(np.asarray(R)[o], np.asarray(y)[o], c=np.asarray(M)[o], s=6, cmap='viridis',
                    lw=0.15, edgecolors='white', alpha=0.95)
    ax.set_xscale('log')
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    ax.xaxis.set_minor_formatter(FuncFormatter(
        lambda v, _: f'{v:g}' if np.isclose(v, [2, 3, 5]).any() else ''))
    ax.set_xlabel(RHYPO_LABEL)
    ax.set_ylabel(r'$\log_\mathrm{10}$ PGA (g)')
    _ygrid(ax)
    cb = fig.colorbar(sc, ax=ax, fraction=0.05, pad=0.02, aspect=30)
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=8, width=0.4, length=2)
    cb.set_label(r'$M_E$', fontsize=8.5)
    ax.text(0.98, 0.97, f'{len(y)} records', transform=ax.transAxes, ha='right', va='top',
            fontsize=8, color='0.3')
    fig.tight_layout(pad=0.3)
    return fig


_COUNT_SPEC = {'stations': ('n_station', None, 'station', 'Records'),
               'smartphones': ('n_phone', 'n_phone_cells', 'smartphone', 'Records, used cells'),
               'felt': ('n_felt_raw', 'n_felt_cells', 'felt', 'Records, used cells')}


def _counts_bars(ax, cat, source, show_legend=True, cell_km=0.2, min_reports=5, log=False):
    raw, used, key, ylab = _COUNT_SPEC[source]
    x = np.arange(1, len(cat) + 1)
    c = SOURCE_COLOR[key]
    # smartphones: every measurement is used, only averaged into cells; felt reports: cells with
    # fewer than `min_reports` reports are discarded; stations: every record is used
    bar_lab = {'station': 'PGA records', 'smartphone': 'PSmA records',
               'felt': 'Felt-report records'}[key]
    ax.bar(x, cat[raw], width=0.72, color=tint(c, 0.0 if key == 'station' else 0.25),
           lw=0, label=bar_lab, zorder=2)
    if used:
        lab = 'Used cells'
        ax.plot(x, cat[used], ls='', marker='_', ms=5.5, mew=1.3, color='0.1', label=lab,
                zorder=3)
    ax.set_ylabel(ylab)
    if log:                    # felt reports: cells (tens) and reports (thousands) on one axis
        ax.set_yscale('log')
        lo = cat[used].min() if used else cat[raw].min()
        ax.set_ylim(10 ** np.floor(np.log10(lo * 0.8)), cat[raw].max() * 6)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    else:
        ax.set_ylim(0, cat[raw].max() * 1.22)
    _ygrid(ax)
    _eq_axis(ax, len(cat))
    tot = (f'{cat[raw].sum()} records' if used is None
           else f'{cat[raw].sum()} records; {cat[used].sum()} used cells')
    ax.text(0.995, 0.98, tot, transform=ax.transAxes, ha='right', va='top', fontsize=8,
            color='0.3')
    if show_legend:
        h, l = ax.get_legend_handles_labels()
        o = sorted(range(len(l)), key=lambda k: l[k] != bar_lab)
        ax.legend([h[k] for k in o], [l[k] for k in o], loc='upper left', ncol=2,
                  fontsize=8, handlelength=1.2, bbox_to_anchor=(0.0, 1.02))


def fig_catalogue_counts_vs_magnitude_sources(cat):
    """A-C: observations per earthquake against magnitude for stations, smartphones and felt
    reports, on a log axis (the correlation in each panel is with log10 of the count)."""
    fig, axs = plt.subplots(1, 3, figsize=(DOUBLE, 2.5))
    for k, (ax, src) in enumerate(zip(axs, ('stations', 'smartphones', 'felt'))):
        raw, _, key, _ = _COUNT_SPEC[src]
        ax.scatter(cat['M'], cat[raw], s=16, color=SOURCE_COLOR[key], edgecolors='white', lw=0.4,
                   zorder=3)
        ax.set_yscale('log')
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
        ax.yaxis.set_minor_formatter(FuncFormatter(
            lambda v, _: f'{v:g}' if f'{v:g}'[0] in '25' else ''))
        lo, hi = cat[raw].min(), cat[raw].max()
        ax.set_ylim(lo / 1.35, hi * 1.6)
        if src == 'stations':                    # narrow range: label every 10 records
            ax.yaxis.set_major_locator(FixedLocator([10, 20, 30, 40, 50]))
            ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ''))
        _ygrid(ax)
        ax.set_xlabel(MAG_LABEL)
        ax.set_ylabel({'stations': 'PGA records', 'smartphones': 'PSmA records',
                       'felt': 'Felt-report records'}[src])
        r, p = stats.pearsonr(cat['M'], np.log10(cat[raw]))
        ptxt = 'p < 0.001' if p < 0.001 else f'p = {p:.2f}'
        ax.text(0.03, 0.97, f'r = {r:.2f} ({ptxt})'.replace('-', '\u2212'), transform=ax.transAxes, ha='left', va='top',
                fontsize=8, color='0.25')
        panel_label(ax, 'abc'[k])
    fig.tight_layout(pad=0.3, w_pad=1.6)
    return fig


def fig_catalogue_counts_sources(cat):
    """Observations per earthquake for the three data sources, in the order of the text:
    a stations (all records used), b smartphone measurements and the cells they are averaged into,
    c felt reports and the cells with enough reports to enter the model (log axis)."""
    fig, axs = plt.subplots(3, 1, figsize=(DOUBLE * 0.8, 5.1), sharex=True)
    _counts_bars(axs[0], cat, 'stations')
    _counts_bars(axs[1], cat, 'smartphones')
    _counts_bars(axs[2], cat, 'felt', log=True)
    for k, ax in enumerate(axs):
        ax.set_xlabel(EQ_LABEL if k == 2 else '')
        ax.tick_params(labelbottom=True)
        panel_label(ax, 'abc'[k])
    fig.tight_layout(pad=0.3, h_pad=1.0)
    return fig


def _hist_m(ax, M):
    M = np.asarray(M, float)
    bins = np.arange(np.floor(M.min() * 10) / 10 - 0.05, M.max() + 0.25, 0.2)
    ax.hist(M, bins=bins, color=EPI_COLOR, edgecolor='white', lw=0.6, zorder=2)
    ax.set_xlabel(MAG_LABEL)
    ax.set_ylabel('Earthquakes')
    _ygrid(ax)


def _cum_m(ax, M):
    srt = np.sort(np.asarray(M, float))[::-1]
    ax.step(srt, np.arange(1, len(srt) + 1), where='post', color='0.2', lw=1.0)
    ax.set_yscale('log')
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v:g}'))
    ax.set_xlabel(MAG_LABEL)
    ax.set_ylabel(r'Earthquakes with $M \geq M_E$')
    ax.grid(axis='y', which='major', color=GRID_GREY, lw=0.4)


def fig_catalogue_magnitudes(M):
    """Magnitude histogram (a) and cumulative count, log scale (b)."""
    fig, axs = plt.subplots(1, 2, figsize=(SINGLE * 1.7, 2.3))
    _hist_m(axs[0], M)
    _cum_m(axs[1], M)
    panel_label(axs[0], 'a')
    panel_label(axs[1], 'b')
    fig.tight_layout(pad=0.3, w_pad=2.0)
    return fig


def _amplitudes(ax, y_station, y_phone):
    bins = np.linspace(min(np.min(y_station), np.min(y_phone)),
                       max(np.max(y_station), np.max(y_phone)), 41)
    ax.hist(y_phone, bins=bins, density=True, color=tint(SOURCE_COLOR['smartphone'], 0.25),
            lw=0, label=f'Smartphone cells ({len(y_phone)})', zorder=2)
    ax.hist(y_station, bins=bins, density=True, histtype='step', color=SOURCE_COLOR['station'],
            lw=1.0, label=f'Stations ({len(y_station)})', zorder=3)
    ax.set_xlabel(r'$\log_\mathrm{10}$ peak acceleration (g)')
    ax.set_ylabel('Density')
    ax.legend(loc='upper left', fontsize=8, handlelength=1.2)
    _ygrid(ax)


def fig_catalogue_amplitudes(y_station, y_phone):
    fig, ax = plt.subplots(figsize=(SINGLE, 2.2))
    _amplitudes(ax, y_station, y_phone)
    fig.tight_layout(pad=0.3)
    return fig


def _felt_hist(ax, Ibar):
    Ibar = np.asarray(Ibar, float)
    bins = np.arange(np.floor(Ibar.min() * 4) / 4, Ibar.max() + 0.25, 0.25)
    ax.hist(Ibar, bins=bins, color=SOURCE_COLOR['felt'], edgecolor='white', lw=0.6, zorder=2)
    ax.set_xlabel('Mean intensity of a felt-report cell')
    ax.set_ylabel('Cells')
    ax.text(0.98, 0.97, f'{len(Ibar)} cells', transform=ax.transAxes, ha='right', va='top',
            fontsize=8, color='0.3')
    _ygrid(ax)


def fig_catalogue_felt_intensity(Ibar):
    fig, ax = plt.subplots(figsize=(SINGLE, 2.2))
    _felt_hist(ax, Ibar)
    fig.tight_layout(pad=0.3)
    return fig


# --------------------------------------------------------------------------- site field
def site_field_limits(grids, step=0.1, q=0.999):
    """Symmetric colour limit shared by every site-field map: the q-quantile of |field| on
    land over all maps, rounded up to `step` (values beyond it saturate; the colourbar
    then carries an arrow)."""
    v = max(np.nanquantile(np.abs(Z), q) for Z in grids)
    return float(np.ceil(v / step - 1e-9) * step)


SITE_CMAP = 'RdBu_r'
SITE_FACTORS = (0.25, 0.5, 1, 2, 4)


def _site_colorbar(fig, im, ax, vlim, frac):
    f = [v for v in SITE_FACTORS if -vlim <= np.log10(v) <= vlim]
    ticks = [t for t in np.arange(-0.8, 0.81, 0.4) if abs(t) <= vlim + 1e-9]
    return bottom_colorbar(fig, im, ax,
                           r'Site-to-site term $\widehat{\delta\mathrm{S2S}}_S$ (log$_\mathrm{10}$ units)',
                           ticks=ticks, top_ticks=np.log10(f), top_labels=[f'{v:g}' for v in f],
                           top_label='Amplification factor relative to the area average',
                           frac=frac)


def _site_map(ax, geom, LON, LAT, Z, vlim, stations, xlabel=True, ylabel=True):
    map_axes(ax, geom, xlabel=xlabel, ylabel=ylabel, land_color=None)
    im = draw_field(ax, geom, LON, LAT, Z, SITE_CMAP, Normalize(-vlim, vlim))
    draw_outlines(ax, geom, border_color='0.45', border_lw=0.25)
    draw_stations(ax, stations, s=STATION_S * 0.8, lw=0.6)
    return im


def fig_site_field_panels(geom, LON, LAT, grids, stations, vlim, tags=FIELD_TAGS,
                          extend='neither'):
    """a, b, c: the site amplification field of 1ds+r, 2ds+r, 3ds+r on one colour scale."""
    fig, axs = _map_figure(len(tags), DOUBLE, geom, right=0.98, wspace=0.025, legend_in=0.93)
    for k, (ax, tag) in enumerate(zip(axs[0], tags)):
        im = _site_map(ax, geom, LON, LAT, grids[tag], vlim, stations, ylabel=(k == 0))
        if k:
            ax.tick_params(labelleft=False)
        ax.set_title(show_tag(tag), fontsize=MAP_LABEL, loc='center')
        panel_label(ax, 'abc'[k], x=0.0, y=1.02)
    _site_colorbar(fig, im, axs[0], vlim, frac=0.5)
    return fig


# --------------------------------------------------------------------------- validation
def _ci_lookup(pooled, L):
    q = pooled[np.isclose(pooled['buffer_km'], L)].set_index('model')
    return q


GAIN_LIGHT = 0.55            # how much lighter the GMF bar is than the ShakeMap bar


def _gain_bars(ax, cond, pooled_c, pooled_m, L, ylim):
    """For each model, two adjacent bars in the colour of its family (1DS, 2DS, 3DS): light =
    GMF, dark = ShakeMap, with 95% CIs. No hatching (it renders unevenly at this bar width):
    whether a model has the site amplification field is given by its name on the axis."""
    q = cond[np.isclose(cond['buffer_km'], L)].set_index('model').loc[MODEL_TAGS]
    cc, cm = _ci_lookup(pooled_c, L), _ci_lookup(pooled_m, L)
    gap = np.array([0, 0.9, 2.15, 3.05, 4.3, 5.2])         # models grouped by family
    w = 0.38
    for i, tag in enumerate(MODEL_TAGS):
        col = FAMILY_COLOR[family(tag)]
        for dx, val, ci, light in [(-w / 2, q.loc[tag, 'RMSE marginal'], cm, GAIN_LIGHT),
                                   (w / 2, q.loc[tag, 'RMSE conditional'], cc, 0.0)]:
            ax.bar(gap[i] + dx, val, w * 0.92, color=tint(col, light), lw=0, zorder=2)
            if tag in ci.index:
                lo, hi = ci.loc[tag, 'RMSE lo95'], ci.loc[tag, 'RMSE hi95']
                ax.plot([gap[i] + dx] * 2, [lo, hi], color='0.15', lw=0.7, zorder=3)
    ax.set_xticks(gap)
    ax.set_xticklabels([show_tag(t) for t in MODEL_TAGS], rotation=90)
    ax.tick_params(axis='x', length=0, pad=2)
    ax.set_xlim(gap[0] - 0.55, gap[-1] + 0.55)
    ax.set_ylim(*ylim)
    _ygrid(ax)


class _PairHandle:
    """Legend key made of three small bars, one per family colour, light or dark."""
    def __init__(self, light):
        self.light = light


class _PairHandler:
    def legend_artist(self, legend, orig, fontsize, hb):
        x0, y0, w, h = hb.xdescent, hb.ydescent, hb.width, hb.height
        bw = w / 3.4
        arts = []
        for k, fam in enumerate(('1ds', '2ds', '3ds')):
            r = mpl.patches.Rectangle((x0 + k * bw * 1.2, y0), bw, h, lw=0,
                                      facecolor=tint(FAMILY_COLOR[fam], orig.light),
                                      transform=hb.get_transform())
            hb.add_artist(r)
            arts.append(r)
        return arts[0]


def _gain_legend_handles():
    return [_PairHandle(GAIN_LIGHT), _PairHandle(0.0),
            Line2D([], [], color='0.15', lw=0.7)], \
           ['Light: GMF prediction', 'Dark: ShakeMap prediction', '95% confidence interval']


def _gain_ylim(cond, pooled_c, pooled_m):
    hi = max(cond['RMSE marginal'].max(), pooled_m['RMSE hi95'].max(),
             pooled_c['RMSE hi95'].max())
    return (0, np.ceil(hi * 1.04 / 0.1) * 0.1)


def fig_conditioning_gain_panels(cond, pooled_c, pooled_m, radii=None):
    """a-e: one panel per exclusion radius, shared y axis."""
    radii = sorted(cond['buffer_km'].unique()) if radii is None else radii
    fig, axs = plt.subplots(1, len(radii), figsize=(DOUBLE, 2.9), sharey=True)
    ylim = _gain_ylim(cond, pooled_c, pooled_m)
    for k, (ax, L) in enumerate(zip(axs, radii)):
        _gain_bars(ax, cond, pooled_c, pooled_m, L, ylim)
        # the radius as a centred title, the stress test on a second line; the panel letter
        # sits above the top-left corner of the axes, clear of both
        ttl = f'$R$ = {L:g} km' + ('\n(stress test)' if L >= STRESS_SPAN[0] else '\n')
        ax.set_title(ttl, fontsize=8.5, linespacing=1.1)
        panel_label(ax, 'abcde'[k], x=0.0, y=1.17)
        if k:
            ax.tick_params(axis='y', length=0)
    axs[0].set_ylabel(RMSE_LABEL)
    h, l = _gain_legend_handles()
    fig.legend(h, l, loc='upper center', ncol=3, fontsize=8, bbox_to_anchor=(0.5, 1.0),
               handlelength=2.4, columnspacing=2.0, handler_map={_PairHandle: _PairHandler()})
    fig.tight_layout(pad=0.3, w_pad=0.6, rect=(0, 0, 1, 0.88))
    return fig


def _ablation(ax, pooled, show_ci=False):
    ax.axvspan(*STRESS_SPAN, color='0.95', lw=0, zorder=0)
    for tag in MODEL_TAGS:
        q = pooled[pooled['model'] == tag].sort_values('buffer_km')
        st = model_style(tag)
        ax.plot(q['buffer_km'], q['RMSE'], label=show_tag(tag), zorder=3 if has_field(tag) else 2, **st)
    xs = sorted(pooled['buffer_km'].unique())
    ax.set_xticks(xs)
    ax.set_xticklabels([f'{v:g}' for v in xs])
    ax.set_xlim(-0.15, max(xs) + 0.15)
    ax.set_xlabel(RADIUS_LABEL)
    _ygrid(ax)


def fig_ablation_panels(pooled_marginal, pooled_conditional):
    """a: GMF prediction, b: ShakeMap prediction; shared y axis."""
    fig, axs = plt.subplots(1, 2, figsize=(DOUBLE * 0.82, 2.55), sharey=True)
    for k, (ax, pq, ttl) in enumerate([(axs[0], pooled_marginal, GMF_LABEL),
                                       (axs[1], pooled_conditional, SHAKEMAP_LABEL)]):
        _ablation(ax, pq)
        ax.set_title(ttl, fontsize=9)
        panel_label(ax, 'ab'[k], x=-0.13 if k == 0 else -0.04)
    axs[0].set_ylabel(RMSE_LABEL)
    axs[1].tick_params(axis='y', length=0)
    lo, hi = axs[0].get_ylim()
    for ax in axs:
        ax.text(np.mean(STRESS_SPAN), lo + 0.015 * (hi - lo), 'stress test', ha='center',
                va='bottom', fontsize=8, color='0.45')
    h = [Line2D([], [], label=show_tag(t), **model_style(t)) for t in MODEL_TAGS]
    fig.legend(handles=h, ncol=6, loc='upper center', bbox_to_anchor=(0.53, 1.0),
               fontsize=8, handlelength=2.6)
    fig.tight_layout(pad=0.3, w_pad=0.8, rect=(0, 0, 1, 0.9))
    return fig


# --------------------------------------------------------------------------- intensity
def fig_intensity_predicted_observed(cells):
    """Held-out felt cells: predicted vs observed mean intensity; size = reports, colour = M.
    `cells` has columns pred, Ibar, n_reports, M."""
    fig, ax = plt.subplots(figsize=(SINGLE, 2.9))
    o = np.argsort(cells['M'].to_numpy(), kind='stable')
    q = cells.iloc[o]
    sc = ax.scatter(q['pred'], q['Ibar'], s=2 + 0.9 * q['n_reports'] ** 0.85, c=q['M'],
                    cmap='viridis', alpha=0.7, lw=0.2, edgecolors='white')
    lim = [min(cells['pred'].min(), cells['Ibar'].min()) - 0.2,
           max(cells['pred'].max(), cells['Ibar'].max()) + 0.2]
    ax.plot(lim, lim, color='0.2', lw=0.7, ls=(0, (4, 2)), zorder=0)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect('equal')
    ax.set_xlabel('Predicted mean intensity')
    ax.set_ylabel('Observed mean intensity')
    rmse = np.sqrt(np.mean((cells['Ibar'] - cells['pred']) ** 2))
    ax.text(0.03, 0.97, f'{len(cells)} held-out cells\nRMSE = {rmse:.3f}',
            transform=ax.transAxes, ha='left', va='top', fontsize=8, color='0.25')
    cb = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.03, aspect=28)
    cb.solids.set_alpha(1)
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=8, width=0.4, length=2)
    cb.set_label(r'$M_E$', fontsize=8.5)
    sz = [5, 20, 50]
    h = [Line2D([], [], ls='', marker='o', ms=np.sqrt(2 + 0.9 * n ** 0.85), mfc='0.6',
                mec='white', mew=0.2, label=f'{n}') for n in sz]
    ax.legend(handles=h, title='Reports per cell', loc='lower right', ncol=3, fontsize=8,
              title_fontsize=8, handletextpad=0.1, columnspacing=0.6)
    fig.tight_layout(pad=0.3)
    return fig


def fig_intensity_by_earthquake(by_ev, pooled_rmse):
    """Per-earthquake intensity RMSE against magnitude; size = number of cells."""
    fig, ax = plt.subplots(figsize=(SINGLE, 2.4))
    ax.axhline(pooled_rmse, color='0.3', lw=0.8, ls=(0, (4, 2)), zorder=1)
    ax.scatter(by_ev['M'], by_ev['RMSE'], s=6 + 0.5 * by_ev['n_cells'],
               color=FAMILY_COLOR['3ds'], alpha=0.85, edgecolors='white', lw=0.4, zorder=3)
    ax.set_xlabel(MAG_LABEL)
    ax.set_ylabel('Intensity RMSE of earthquake $E$')
    _ygrid(ax)
    sz = [10, 50, 100]
    h = [Line2D([], [], ls='', marker='o', ms=np.sqrt(6 + 0.5 * n), mfc=FAMILY_COLOR['3ds'],
                mec='white', mew=0.4, alpha=0.85, label=f'{n}') for n in sz]
    leg = ax.legend(handles=h, title='Felt-report cells', loc='upper right', ncol=3,
                    fontsize=8, title_fontsize=8, handletextpad=0.1, columnspacing=0.6)
    ax.add_artist(leg)
    ax.legend(handles=[Line2D([], [], color='0.3', lw=0.8, ls=(0, (4, 2)),
                              label=f'Pooled RMSE = {pooled_rmse:.3f}')],
              loc='upper left', fontsize=8)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.12 * (hi - lo))
    fig.tight_layout(pad=0.3)
    return fig


# Published ground-motion-to-intensity conversion equations (GMICE) for PGA, with PGA in cm/s^2,
# as implemented in the USGS ShakeMap library (esi-shakelib, src/esi_shakelib/gmice/wgrw12.py
# and fm11.py): coefficients and standard deviation of intensity given PGA ('SMMI').
G_CMS2 = 981.0                 # the value used by ShakeMap to convert g to cm/s^2
GMICE_WORDEN = {'low': (1.71, 2.08, 0.14),     # below log10 PGA = 0.14: ShakeMap extension
                'mid': (1.78, 1.55, 1.57),     # Worden et al. (2012), lower segment
                'high': (-1.60, 3.70), 'sd': 0.66}
GMICE_FAENZA = {'c': (1.68, 2.58), 'sd': 0.18}  # Faenza & Michelini (2010)
GMICE_COLOR = {'worden': '0.35', 'faenza': OKABE_ITO['orange']}


# --------------------------------------------------------------------------- example earthquake
PGA_CMAP = 'magma_r'
INT_CMAP = 'YlOrRd'


def _pga_colorbar(fig, im, ax, frac):
    lo, hi = im.norm.vmin, im.norm.vmax
    vals = [v for v in (0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5) if lo <= np.log10(v) <= hi]
    ticks = [t for t in np.arange(-3.0, 0.01, 0.5) if lo - 1e-9 <= t <= hi + 1e-9]
    return bottom_colorbar(fig, im, ax, r'$\log_\mathrm{10}$ PGA (PGA in g)', ticks=ticks,
                           top_ticks=np.log10(vals), top_labels=[f'{100 * v:g}' for v in vals],
                           top_label='PGA (% of g)', frac=frac)


def _int_colorbar(fig, im, ax, frac):
    # aligned with the two-scale PGA bar of the companion panel
    return bottom_colorbar(fig, im, ax, 'Macroseismic intensity', below_in=CB_BELOW_TWO, frac=frac)


def fig_example_comparison(geom, LON, LAT, Z_gmf, Z_sm, Z_ingv, Z_int, phone_ll, felt_ll, felt_int,
                           station_ll, epi):
    """a: our GMF (no data of the earthquake), b: our ShakeMap (stations, smartphones and felt
    reports of the earthquake), c: the INGV ShakeMap (stations), one PGA scale; d: intensity of
    the ShakeMap in b, with the felt-report cells coloured by their observed mean intensity."""
    fig, axs = _map_figure(2, DOUBLE * 0.86, geom, nrows=2, right=0.99, wspace=0.03,
                           hspace=0.045, legend_in=1.2)
    (a, b), (c, d) = axs
    lo = np.floor(np.nanmin([np.nanmin(Z_gmf), np.nanmin(Z_sm), np.nanmin(Z_ingv)]) * 10) / 10
    hi = np.ceil(np.nanmax([np.nanmax(Z_gmf), np.nanmax(Z_sm), np.nanmax(Z_ingv)]) * 10) / 10
    norm = Normalize(lo, hi)
    inorm = Normalize(np.floor(min(np.nanmin(Z_int), np.min(felt_int)) * 4) / 4,
                      np.ceil(max(np.nanmax(Z_int), np.max(felt_int)) * 4) / 4)
    panels = [(a, Z_gmf, PGA_CMAP, norm, 'GMF (3DS+S2S)'),
              (b, Z_sm, PGA_CMAP, norm, 'ShakeMap (3DS+S2S)'),
              (c, Z_ingv, PGA_CMAP, norm, 'INGV ShakeMap'),
              (d, Z_int, INT_CMAP, inorm, 'Intensity map (3DS+S2S)')]
    for k, (ax, Z, cmap, nm, title) in enumerate(panels):
        map_axes(ax, geom, ylabel=(k % 2 == 0), land_color=None)
        if k % 2:
            ax.tick_params(labelleft=False)
        if k < 2:
            ax.tick_params(labelbottom=False)
            ax.set_xlabel('')
        im = draw_field(ax, geom, LON, LAT, Z, cmap, nm)
        if k == 2:
            im_pga = im
        draw_outlines(ax, geom, border_color='0.35', border_lw=0.25, coast_lw=0.5)
        if k in (1, 3):
            ax.scatter(phone_ll[:, 1], phone_ll[:, 0], s=6, facecolors='none', edgecolors='0.1',
                       lw=0.45, alpha=0.85 if k == 1 else 0.35, zorder=5)
        if k == 3:
            ax.scatter(felt_ll[:, 1], felt_ll[:, 0], s=30, marker='s', c=felt_int, cmap=cmap,
                       norm=nm, edgecolors='0.1', lw=0.7, zorder=6)
        draw_stations(ax, station_ll, s=STATION_S * 0.8, lw=0.6)
        draw_epicentre(ax, epi[0], epi[1], s=EPI_S)
        ax.set_title(title, fontsize=MAP_LABEL)
        panel_label(ax, 'abcd'[k], x=0.0, y=1.02)
    _pga_colorbar(fig, im_pga, c, frac=0.85).ax.set_xlabel(
        r'$\log_\mathrm{10}$ PGA (PGA in g), panels A$-$C', fontsize=CB_LABEL, labelpad=2)
    _int_colorbar(fig, im, d, frac=0.85)
    h = [Line2D([], [], ls='', marker='*', ms=np.sqrt(EPI_S), mfc=EPI_COLOR, mec='0.1', mew=0.5,
                label='Epicentre'),
         Line2D([], [], ls='', marker='o', ms=3.5, mfc='none', mec='0.1', mew=0.6,
                label=f'Smartphone cells ({len(phone_ll)})'),
         Line2D([], [], ls='', marker='s', ms=5.5, mfc='0.85', mec='0.1', mew=0.7,
                label=f'Felt-report cells ({len(felt_ll)}; observed intensity)'),
         Line2D([], [], ls='', marker='^', ms=np.sqrt(STATION_S), mfc='white', mec='0.1', mew=0.7,
                label=f'Stations ({len(station_ll)}; not used in A)')]
    fig.legend(handles=h, loc='lower center', bbox_to_anchor=(0.5, 0.005), ncol=2,
               fontsize=MAP_LEGEND, handletextpad=0.35, columnspacing=1.6)
    return fig


# --------------------------------------------------------------------------- residuals
def _event_term(ax, q, tau_B, x='M', color=NEUTRAL):
    ax.axhspan(-tau_B, tau_B, color='0.92', lw=0, zorder=0)
    ax.axhline(0, color='0.4', lw=0.6, zorder=1)
    ax.errorbar(q[x], q['b_hat'], yerr=1.96 * q['b_sd'], fmt='o', ms=3.2, color=color,
                mec='white', mew=0.3, elinewidth=0.6, capsize=0, zorder=3)
    ax.set_ylabel(DB_LABEL)
    _ygrid(ax)


def _event_handles(tau_B, color=NEUTRAL):
    return [Line2D([], [], ls='-', marker='o', ms=3.2, color=color, lw=0.6, mec='white',
                   mew=0.3, label=r'$\widehat{\delta\mathrm{B}}_E$ ± 1.96 sd'),
            Patch(color='0.92', label=r'± $\hat\tau$' + f' = ±{tau_B:.3f}')]


def fig_event_term_vs_magnitude_pair(evs, taus):
    """Between-event terms (±1.96 sd) against magnitude and ±tau band, one panel per model.
    `evs`: list of per-earthquake tables (residuals_by_earthquake rows of ONE model each);
    `taus`: the corresponding tau_B."""
    fig, axs = plt.subplots(1, len(evs), figsize=(SINGLE * 1.9, 2.7), sharey=True)
    for k, (ax, ev, tau_B) in enumerate(zip(axs, evs, taus)):
        _event_term(ax, ev.sort_values('eq_index'), tau_B)
        ax.set_xlabel(MAG_LABEL)
        if k > 0:
            ax.set_ylabel('')
        panel_label(ax, 'ab'[k], x=0.0, y=1.02)
    h = _event_handles(taus[0])
    h[1] = Patch(color='0.92', label=r'± $\hat\tau$')
    fig.legend(handles=h, loc='upper center', ncol=2, fontsize=8, bbox_to_anchor=(0.52, 1.0),
               handlelength=1.6)
    fig.tight_layout(pad=0.3, w_pad=1.5, rect=(0, 0, 1, 0.88))
    return fig


def _resid_box(ax, ev, st, color=NEUTRAL):
    q = ev.sort_values('eq_index')
    ax.axhline(0, color='0.4', lw=0.6, zorder=1)
    pos = q['eq_index'].to_numpy()
    data = [st.loc[st['event_id'] == eid, 'resid_reg'].to_numpy() for eid in q['event_id']]
    ax.boxplot(data, positions=pos, widths=0.6, patch_artist=True,
               boxprops=dict(facecolor=tint(color, 0.7), edgecolor=color, lw=0.6),
               whiskerprops=dict(color=color, lw=0.6), capprops=dict(color=color, lw=0.6),
               medianprops=dict(color='0.05', lw=1.0),
               flierprops=dict(marker='o', ms=1.8, mfc=color, mec='none', alpha=0.8))
    _eq_axis(ax, len(q))
    ax.set_ylabel(RESID_LABEL)
    _ygrid(ax)


def fig_residuals_vs_magnitude(ev, st):
    """Every station GMF residual at its earthquake's magnitude, and the earthquake means."""
    q = ev.sort_values('eq_index')
    fig, ax = plt.subplots(figsize=(SINGLE, 2.7))
    ax.axhline(0, color='0.4', lw=0.6, zorder=1)
    rng = np.random.default_rng(0)
    jit = rng.uniform(-0.012, 0.012, len(st))
    ax.scatter(st['M'] + jit, st['resid_reg'], s=3, color=tint(NEUTRAL, 0.45), lw=0, zorder=2)
    ax.scatter(q['M'], q['resid_mean'], s=16, color='white', edgecolors='0.05', lw=0.7,
               zorder=5)
    ax.set_xlabel(MAG_LABEL)
    ax.set_ylabel(RESID_LABEL)
    _ygrid(ax)
    h = [Line2D([], [], ls='', marker='o', ms=2.0, mfc=tint(NEUTRAL, 0.45), mec='none',
                label='Station residual'),
         Line2D([], [], ls='', marker='o', ms=4.2, mfc='white', mec='0.05', mew=0.7,
                label='Mean of earthquake $E$')]
    fig.legend(handles=h, loc='upper center', ncol=2, fontsize=8, bbox_to_anchor=(0.54, 1.0),
               handlelength=1.6)
    fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.88))
    return fig


def fig_event_terms_panels(ev, st, tau_B, times):
    """3ds+r: between-event terms vs magnitude (a) and vs origin time (b); GMF residuals
    earthquake by earthquake (c). `times`: Series of origin times indexed by event_id."""
    q = ev.sort_values('eq_index').copy()
    q['t'] = pd.to_datetime(q['event_id'].map(times)).to_numpy()
    fig = plt.figure(figsize=(DOUBLE, 4.3))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.35], height_ratios=[1, 0.95],
                          left=0.075, right=0.99, top=0.88, bottom=0.085, wspace=0.08,
                          hspace=0.42)
    a = fig.add_subplot(gs[0, 0])
    b = fig.add_subplot(gs[0, 1], sharey=a)
    c = fig.add_subplot(gs[1, :])
    _event_term(a, q, tau_B)
    a.set_xlabel(MAG_LABEL)
    # chronological order 1-34, as in panel c, the catalogue table and the time test in the
    # text; thin lines mark where each calendar year starts
    _event_term(b, q, tau_B, x='eq_index')
    b.set_ylabel('')
    b.tick_params(labelleft=False, axis='y', length=0)
    _eq_axis(b, len(q), every=5)
    b.set_xlabel(EQ_LABEL)
    years = pd.DatetimeIndex(q['t']).year.to_numpy()
    for k in range(1, len(q)):
        if years[k] != years[k - 1]:
            xb = q['eq_index'].iloc[k] - 0.5
            b.axvline(xb, color='0.55', lw=0.6, ls=(0, (2, 2)), zorder=0)
            b.text(xb + 0.3, 0.98, str(years[k]), transform=b.get_xaxis_transform(), ha='left',
                   va='top', fontsize=7.5, color='0.4')
    _resid_box(c, ev, st)
    c.set_xlabel(EQ_LABEL)
    if KEYS:
        c.text(0.995, 0.98, 'box = IQR, line = median, whiskers = 1.5 IQR',
               transform=c.transAxes, ha='right', va='top', fontsize=8, color='0.3')
    for ax, l, x in [(a, 'a', -0.2), (b, 'b', -0.03), (c, 'c', None)]:
        panel_label(ax, l, x=x)
    fig.legend(handles=_event_handles(tau_B), loc='upper center',
               ncol=2, fontsize=8, bbox_to_anchor=(0.5, 1.0), handlelength=1.6)
    return fig
