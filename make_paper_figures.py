"""
make_paper_figures.py -- redraw every paper figure from the SAVED results only.

Reads   results_paper/tables/*.csv, results_paper/events.pkl,
        results_paper/model/shakemap_model_{1ds+r,2ds+r,3ds+r}.pkl, campi_flegrei_map.geojson
Writes  results_paper/figures_new/*.pdf   (and PNG previews into --png-dir, if given)

    python make_paper_figures.py [--png-dir DIR] [--step-km 0.1]

Nothing in results_paper/ is modified except the figures_new/ folder. The numbers are those
of eq_paper.ipynb; only the presentation (paper_figures.py) changes.
"""
from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import logging
import matplotlib
if __name__ == '__main__':      # headless when run as a script; inline when imported
    matplotlib.use('Agg')
logging.getLogger('fontTools').setLevel(logging.ERROR)     # quiet font subsetting
logging.getLogger('matplotlib.mathtext').setLevel(logging.ERROR)

import paper_figures as pf
import shakemap_predict as sp

HERE = Path(__file__).resolve().parent
RES = HERE / 'results_paper'
TAB = RES / 'tables'

# constants of eq_paper.ipynb (section 0 / 4), needed to rebuild the catalogue arrays
PHONE_CELL_KM = 0.20
GRID_REF_LAT = 40.83
INT_MAX_KEEP, INT_MAX_DIST_KM, CELL_DEG, INT_MIN_REPORTS = 7, 30.0, 0.01, 5
EXAMPLE_EVENT = 45927482          # M4.4, 2026-05-21: the earthquake with most smartphones


# ----------------------------------------------------------------- catalogue arrays
def prep_phones(ev, cell_km=PHONE_CELL_KM):
    """Smartphone PSmA records averaged (in log10 g) into fixed square cells: as in the notebook."""
    ph = ev['smartphone_triggers']
    lat = np.asarray(ph['latitude'], float)
    lon = np.asarray(ph['longitude'], float)
    y = np.log10(np.asarray(ph['max_acc'], float))
    km_lat = 111.19
    km_lon = 111.19 * np.cos(np.radians(GRID_REF_LAT))
    gi = np.round(lat * km_lat / cell_km).astype(np.int64)
    gj = np.round(lon * km_lon / cell_km).astype(np.int64)
    keys, inv = np.unique(np.column_stack([gi, gj]), axis=0, return_inverse=True)
    inv = inv.ravel()
    n_c = np.bincount(inv).astype(float)
    ybar = np.bincount(inv, weights=y) / n_c
    latlon = np.column_stack([keys[:, 0] * cell_km / km_lat, keys[:, 1] * cell_km / km_lon])
    return latlon, ybar, n_c


def prep_felt(ev, min_reports=INT_MIN_REPORTS):
    fr = ev['felt_reports']
    la = np.asarray(fr['latitude'], float)
    lo = np.asarray(fr['longitude'], float)
    iv = np.asarray(fr['intensity'], float)
    d = sp.greatcircle_km(la, lo, ev['latitude'], ev['longitude'])
    keep = (iv <= INT_MAX_KEEP) & (d <= INT_MAX_DIST_KM)
    la, lo, iv = la[keep], lo[keep], iv[keep]
    if la.size == 0:
        return np.zeros((0, 2)), np.zeros(0), np.zeros(0)
    ci = np.round(la / CELL_DEG).astype(np.int64)
    cj = np.round(lo / CELL_DEG).astype(np.int64)
    uk, inv = np.unique(ci * 100000 + cj, return_inverse=True)
    n_c = np.bincount(inv).astype(float)
    Ibar = np.bincount(inv, weights=iv) / n_c
    ll = np.column_stack([(uk // 100000) * CELL_DEG, (uk % 100000) * CELL_DEG])
    k = n_c >= min_reports
    return ll[k], Ibar[k], n_c[k]


def catalogue_arrays(events, order):
    R, y, Ms, yph, Ib = [], [], [], [], []
    for eid in order:
        e = events[eid]
        st = e['station_triggers']
        ll = np.column_stack([np.asarray(st['latitude'], float),
                              np.asarray(st['longitude'], float)])
        R.append(sp.hypocentral_km(ll, e['latitude'], e['longitude'], e['depth']))
        y.append(np.log10(np.asarray(st['pga'], float)))
        Ms.append(np.full(len(ll), float(e['magnitude'])))
        yph.append(prep_phones(e)[1])
        Ib.append(prep_felt(e)[1])
    return tuple(np.concatenate(v) for v in (R, y, Ms, yph, Ib))


# ----------------------------------------------------------------- main

def write_catalogue_table(path):
    """LaTeX table of the 34 earthquakes for the appendix: identification, source parameters,
    records per data source (raw and as used by the model) and the between-event term of
    3ds+r. Built from the saved tables only."""
    pc = pd.read_csv(TAB / 'catalogue_paper.csv')
    cb = pd.read_csv(TAB / 'catalogue_by_earthquake.csv').set_index('event_id')
    rb = pd.read_csv(TAB / 'residuals_by_earthquake.csv')
    rb = rb[rb['model'] == '3ds+r'].set_index('event_id')
    rows = []
    for _, r in pc.iterrows():
        e = int(r['event id'])
        rows.append(
            f"{int(r['No.']):2d} & {e} & {r['origin time (UTC)']} & {r['latitude [deg N]']:.4f} & "
            f"{r['longitude [deg E]']:.4f} & {r['depth [km]']:.2f} & {r['M']:.1f} & "
            f"{int(r['stations'])} & {int(r['smartphone triggers'])} & {int(cb.loc[e, 'n_phone_cells'])} & "
            f"{int(r['felt reports'])} & {int(cb.loc[e, 'n_felt_cells'])} & "
            f"${rb.loc[e, 'b_hat']:+.2f}$ \\\\")
    head = r"""\begin{table}[htbp]
	\centering
	\caption{The 34 earthquakes, in chronological order. The number in the first column identifies the earthquake in the text and in the figures; the event ID is the INGV identifier. Origin times are UTC, and the magnitude is the one reported by INGV. For smartphones, all the PSmA records are used, and the table gives their number and the number of $0.20$~km cells into which they are averaged; for felt reports, it gives the number of reports received and the number of $0.01^\circ$ cells with at least five reports, which are the only ones that enter the model. The last column is the predicted between-event term $\widehat{\delta\mathrm{B}}_E$ under \mdl{3DS+S2S} ($\log_{10}$ units; Section~\ref{sec:eventterms}).}
	\label{tab:catalogue}
	\scriptsize
	\setlength{\tabcolsep}{2.6pt}
	\begin{tabular}{rrlrrrrrrrrrr}
		\toprule
		& & & & & & & Stations & \multicolumn{2}{c}{Smartphones} & \multicolumn{2}{c}{MI reports} & \\
		\cmidrule(lr){9-10}\cmidrule(lr){11-12}
		No. & Event ID & Origin time & Lat. & Lon. & Depth & $M_E$ & records & records & cells & reports & cells & $\widehat{\delta\mathrm{B}}_E$ \\
		& & (UTC) & ($^\circ$N) & ($^\circ$E) & (km) & & & & & & & \\
		\midrule
"""
    tail = """		\\bottomrule
	\\end{tabular}
\\end{table}
"""
    path.write_text(head + ''.join('\t\t' + x + '\n' for x in rows) + tail.replace('\\\\', '\\'),
                    encoding='utf-8')
    return path


def _round_half_up(v, nd):
    """Round as by hand (0.0095 -> 0.010), from the decimal text of the CSV value."""
    from decimal import Decimal, ROUND_HALF_UP
    return float(Decimal(str(v)).quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def _fmt_change(v):
    """Relative RMSE change in percent, one decimal, explicit sign (0.0 without sign)."""
    v = _round_half_up(v, 1)
    return '$0.0\\%$' if v == 0 else f'${v:+.1f}\\%$'


def _fmt_p(p):
    p = _round_half_up(p, 3)
    return '($<$0.001)' if p < 0.001 else f'({p:.3f})'


def _cmp_cell(df, A, B, L):
    r = df[(df['A'] == A) & (df['B'] == B) & np.isclose(df['buffer_km'], L)]
    assert len(r) == 1, (A, B, L, len(r))
    r = r.iloc[0]
    return f"{_fmt_change(r['change A vs B [%]'])} {_fmt_p(r['p (two-way)'])}"


CMP_ROWS = [('1ds+r', '1ds'), ('2ds+r', '1ds+r'), ('3ds+r', '1ds+r'), ('3ds+r', '2ds+r'),
            ('2ds', '1ds'), ('2ds+r', '2ds')]
RADII = [0, 0.5, 1, 1.5, 3]


def _mdl(tag):
    return '\\mdl{' + pf.show_tag(tag) + '}'


def write_comparison_tables(path_compare, path_sensitivity):
    """Tables of the paired model comparisons (primary arm, ShakeMap and GMF) and of their
    sensitivity to the fixed choices, from the saved paired-comparison tables."""
    sm = pd.read_csv(TAB / 'paired_comparisons_primary.csv')
    gmf = pd.read_csv(TAB / 'paired_comparisons_marginal_primary.csv')
    head = ('\t\t\\toprule\n\t\t& \\multicolumn{5}{c}{Exclusion radius $R$ (km)} \\\\\n'
            '\t\t\\cmidrule(l){2-6}\n\t\t$A$ vs $B$ & ' + ' & '.join(f'{L:g}' for L in RADII)
            + ' \\\\\n\t\t\\midrule\n')
    body = ''
    for k, (name, df) in enumerate([('ShakeMap', sm), ('GMF', gmf)]):
        if k:
            body += '\t\t\\midrule\n'
        body += f'\t\t\\multicolumn{{6}}{{l}}{{\\emph{{{name}}}}} \\\\\n'
        for A, B in CMP_ROWS:
            body += f'\t\t{_mdl(A)} vs {_mdl(B)} & ' + ' & '.join(
                _cmp_cell(df, A, B, L) for L in RADII) + ' \\\\\n'
    path_compare.write_text(
        '\\begin{table}[htbp]\n\t\\centering\n'
        '\t\\caption{Relative change in held-out RMSE of model $A$ with respect to model $B$, '
        'in percent (negative values favour $A$), for each exclusion radius $R$. Two-way '
        'cluster-robust $p$-values for the paired differences in squared errors are given in '
        'parentheses.}\n\t\\label{tab:compare}\n\t\\footnotesize\n\t\\setlength{\\tabcolsep}{3pt}\n'
        '\t\\begin{tabular}{lrrrrr}\n' + head + body +
        '\t\t\\bottomrule\n\t\\end{tabular}\n\\end{table}\n', encoding='utf-8')
    arms = {a: pd.read_csv(TAB / f'paired_comparisons_{a}.csv')
            for a in ('range-lo', 'primary', 'range-hi', 'cell-50')}
    label = {'range-lo': 'range $0.24$~km', 'primary': 'primary', 'range-hi': 'range $0.70$~km',
             'cell-50': 'cells $0.50$~km'}
    arms_gmf = {a: pd.read_csv(TAB / f'paired_comparisons_marginal_{a}.csv')
                for a in ('range-lo', 'primary', 'range-hi')}
    # (A, B, map, analyses): ShakeMap comparisons, plus the GMF one for the site amplification field
    blocks = [('1ds+r', '1ds', 'ShakeMap', ('range-lo', 'primary', 'range-hi')),
              ('1ds+r', '1ds', 'GMF', ('range-lo', 'primary', 'range-hi')),
              ('2ds+r', '1ds+r', 'ShakeMap', ('range-lo', 'primary', 'range-hi', 'cell-50')),
              ('3ds+r', '1ds+r', 'ShakeMap', ('range-lo', 'primary', 'range-hi', 'cell-50')),
              ('3ds+r', '2ds+r', 'ShakeMap', ('range-lo', 'primary', 'range-hi', 'cell-50'))]
    body = ''
    for k, (A, B, kind, which) in enumerate(blocks):
        if k:
            body += '\t\t\\midrule\n'
        src = arms if kind == 'ShakeMap' else arms_gmf
        # the comparison as a block heading, the analyses indented under it
        body += f'\t\t\\multicolumn{{6}}{{l}}{{{_mdl(A)} vs {_mdl(B)}, {kind}}} \\\\\n'
        for a in which:
            body += f'\t\t\\quad {label[a]} & ' + ' & '.join(
                _cmp_cell(src[a], A, B, L) for L in RADII) + ' \\\\\n'
    path_sensitivity.write_text(
        '\\begin{table}[htbp]\n\t\\centering\n'
        '\t\\caption{Sensitivity of the main model comparisons to the range of the site '
        'amplification field and to the smartphone cell size. Entries are relative changes in '
        'held-out RMSE, in percent, with two-way cluster-robust $p$-values in parentheses. The '
        'primary analysis uses a range of $0.45$~km and cells of $0.20$~km; each alternative '
        'changes one of these choices.}\n\t\\label{tab:sensitivity}\n\t\\footnotesize\n'
        '\t\\setlength{\\tabcolsep}{3pt}\n\t\\begin{tabular}{lrrrrr}\n'
        '\t\t\\toprule\n\t\t& \\multicolumn{5}{c}{Exclusion radius $R$ (km)} \\\\\n'
        '\t\t\\cmidrule(l){2-6}\n\t\tAnalysis & ' + ' & '.join(
            f'{L:g}' for L in RADII) + ' \\\\\n\t\t\\midrule\n' + body +
        '\t\t\\bottomrule\n\t\\end{tabular}\n\\end{table}\n', encoding='utf-8')
    return path_compare, path_sensitivity


def main(png_dir=None, step_km=0.1, out_dir=None):
    t0 = time.time()
    out = Path(out_dir) if out_dir else RES / 'figures_new'
    out.mkdir(parents=True, exist_ok=True)
    png = Path(png_dir) if png_dir else None
    if png:
        png.mkdir(parents=True, exist_ok=True)
    written = []

    def save(fig, name):
        pf.save(fig, out / name, None if png is None else png / name.replace('.pdf', '.png'))
        written.append(name)

    pf.paper_style()
    geom = pf.MapGeometry.from_geojson(json.load(open(HERE / 'campi_flegrei_map.geojson')))

    # ------------------------------------------------------------ inputs
    events = pickle.load(open(RES / 'events.pkl', 'rb'))
    cat = pd.read_csv(TAB / 'catalogue_by_earthquake.csv')
    order = cat['event_id'].tolist()                                  # chronological
    assert order == sorted(order, key=lambda k: events[k]['origin_time'])
    cond = pd.read_csv(TAB / 'conditioning_gain.csv')
    pooled_c = pd.read_csv(TAB / 'pooled_rmse_primary.csv')
    pooled_m = pd.read_csv(TAB / 'pooled_rmse_marginal_primary.csv')
    ref = pd.read_csv(TAB / 'reference_fits_primary.csv').set_index('model')
    res_ev = pd.read_csv(TAB / 'residuals_by_earthquake.csv')
    res_st = pd.read_csv(TAB / 'residuals_regression_stations.csv')
    int_cells = pd.read_csv(TAB / 'intensity_cell_predictions.csv')
    int_ev = pd.read_csv(TAB / 'intensity_by_event.csv')
    models = {t: sp.load_model(RES / 'model' / f'shakemap_model_{t}.pkl') for t in pf.FIELD_TAGS}

    # ------------------------------------------------------------ catalogue
    R, y_st, M_st, y_ph, Ibar = catalogue_arrays(events, order)
    assert len(y_st) == 901, len(y_st)
    assert len(y_ph) == cat['n_phone_cells'].sum() and len(Ibar) == cat['n_felt_cells'].sum()
    m3 = models['3ds+r']
    kind = np.asarray(m3['site_kind'])
    sites = {k: m3['sites'][kind == k] for k in ('station', 'phone', 'felt')}
    epi = pd.DataFrame({'epi_lat': [events[e]['latitude'] for e in order],
                        'epi_lon': [events[e]['longitude'] for e in order],
                        'M': [float(events[e]['magnitude']) for e in order]})
    save(pf.fig_catalogue_map(geom, sites['station'], sites['phone'], sites['felt'], epi),
         'fig_catalogue_map.pdf')
    save(pf.fig_catalogue_station_pga(R, y_st, M_st), 'fig_catalogue_station_pga.pdf')
    save(pf.fig_decay_curves(ref, *np.percentile(R, [1, 99])), 'fig_decay_curves.pdf')
    save(pf.fig_catalogue_counts_sources(cat), 'fig_catalogue_counts_sources.pdf')
    save(pf.fig_catalogue_counts_vs_magnitude_sources(cat), 'fig_catalogue_counts_vs_magnitude_sources.pdf')
    save(pf.fig_catalogue_magnitudes(cat['M']), 'fig_catalogue_magnitudes.pdf')
    save(pf.fig_catalogue_amplitudes(y_st, y_ph), 'fig_catalogue_amplitudes.pdf')
    save(pf.fig_catalogue_felt_intensity(Ibar), 'fig_catalogue_felt_intensity.pdf')

    # ------------------------------------------------------------ site amplification field
    LON, LAT, pts = geom.grid(step_km)
    land = geom.on_land(LON, LAT)
    # evaluate on land plus a 2-pixel margin (enough for the bilinear smoothing at the coast)
    from scipy.ndimage import binary_dilation
    near = binary_dilation(land, iterations=2).ravel()

    def on_grid(values_near):
        G = np.zeros(LON.size)
        G[near] = values_near
        return G.reshape(LON.shape)

    grids = {t: on_grid(sp.krige_r(models[t], pts[near])) for t in pf.FIELD_TAGS}
    on_land = [np.where(land, Z, np.nan) for Z in grids.values()]
    vlim = pf.site_field_limits(on_land)
    ext = 'both' if max(np.nanmax(np.abs(Z)) for Z in on_land) > vlim else 'neither'
    save(pf.fig_site_field_panels(geom, LON, LAT, grids, sites['station'], vlim, extend=ext),
         'fig_site_field_panels.pdf')

    # ------------------------------------------------------------ validation
    save(pf.fig_conditioning_gain_panels(cond, pooled_c, pooled_m),
         'fig_conditioning_gain_panels.pdf')
    save(pf.fig_ablation_panels(pooled_m, pooled_c), 'fig_ablation_panels.pdf')

    # ------------------------------------------------------------ intensity
    save(pf.fig_intensity_predicted_observed(int_cells), 'fig_intensity_predicted_observed.pdf')
    save(pf.fig_intensity_by_earthquake(int_ev, float(np.sqrt(int_cells['sq'].mean()))),
         'fig_intensity_by_earthquake.pdf')

    # ------------------------------------------------------------ the example earthquake
    ev = events[EXAMPLE_EVENT]
    assert EXAMPLE_EVENT == int(cat.sort_values('n_phone')['event_id'].iloc[-1])
    quake = {k: ev[k] for k in ('latitude', 'longitude', 'depth', 'magnitude')}
    ph_ll, ph_y, ph_n = prep_phones(ev)
    st = ev['station_triggers']
    st_ll = np.column_stack([np.asarray(st['latitude'], float),
                             np.asarray(st['longitude'], float)])
    epic = (ev['latitude'], ev['longitude'])

    # ------------------------------------------------------------ example of 21 May 2026
    # 3ds+r estimated on the 33 earthquakes before this one (fit_rolling.py 34), applied to it: GMF,
    # ShakeMap given its stations, smartphones and felt reports (PGA and intensity), and the INGV
    # ShakeMap (Figure 8 of the paper).
    loo_file = RES / 'model' / 'rolling' / f'rolling_34_{EXAMPLE_EVENT}.pkl'
    ingv_file = TAB / f'ingv_shakemap_grid_{EXAMPLE_EVENT}.npz'
    if loo_file.exists() and ingv_file.exists():
        m33 = sp.load_model(loo_file)
        fe_ll, fe_y, fe_n = prep_felt(ev)
        obs_all = {'station': (st_ll, np.log10(np.asarray(st['pga'], float))),
                   'phone': (ph_ll, ph_y, ph_n), 'felt': (fe_ll, fe_y, fe_n)}
        Zg = on_grid(sp.predict(m33, quake, pts[near])['y_pga'].to_numpy())
        sm = sp.predict(m33, quake, pts[near], obs=obs_all)
        Zs, Zi = on_grid(sm['y_pga'].to_numpy()), on_grid(sm['intensity'].to_numpy())
        ig = np.load(ingv_file)
        from scipy.interpolate import RegularGridInterpolator
        lons, lats = np.unique(ig['lon']), np.unique(ig['lat'])
        Zr = np.full((len(lats), len(lons)), np.nan)
        Zr[np.searchsorted(lats, ig['lat']), np.searchsorted(lons, ig['lon'])] = np.log10(ig['pga_pct_g'] / 100)
        Zn = on_grid(RegularGridInterpolator((lats, lons), Zr, bounds_error=False)(pts[near]))
        lim = lambda Z: _limited(Z, np.where(land, Z, np.nan))
        save(pf.fig_example_comparison(geom, LON, LAT, lim(Zg), lim(Zs), lim(Zn), lim(Zi), ph_ll,
                                       fe_ll, fe_y, st_ll, epic), 'fig_example_comparison.pdf')

    # ------------------------------------------------------------ residual diagnostics
    # supplementary figures: between-event terms of 1DS+S2S and 2DS+S2S, residuals of 3DS+S2S
    pair = ('1ds+r', '2ds+r')
    save(pf.fig_event_term_vs_magnitude_pair([res_ev[res_ev['model'] == t] for t in pair],
                                             [float(ref.loc[t, 'tau_B']) for t in pair]),
         'fig_event_term_vs_magnitude_s2s.pdf')
    t = '3ds+r'
    save(pf.fig_residuals_vs_magnitude(res_ev[res_ev['model'] == t], res_st[res_st['model'] == t]),
         f'fig_residuals_vs_magnitude_{t}.pdf')
    times = cat.set_index('event_id')['origin_time']
    t = '3ds+r'
    save(pf.fig_event_terms_panels(res_ev[res_ev['model'] == t], res_st[res_st['model'] == t],
                                   float(ref.loc[t, 'tau_B']), times),
         'fig_event_terms_panels.pdf')

    # ------------------------------------------------------------ LaTeX tables
    write_catalogue_table(TAB / 'catalogue_paper_appendix.tex')
    write_comparison_tables(TAB / 'comparisons_paper.tex', TAB / 'sensitivity_paper.tex')

    print(f'{len(written)} figures -> {out}  ({time.time() - t0:.1f} s)')
    print(f'  station records {len(y_st)}, smartphone cells {len(y_ph)}, felt cells {len(Ibar)}')
    print(f'  site-field colour limit ±{vlim:g}; grid {LON.shape[1]}x{LON.shape[0]} '
          f'({step_km} km)')
    print(f'  example earthquake {EXAMPLE_EVENT} (M{ev["magnitude"]}, {ev["origin_time"][:10]}):'
          f' {len(st_ll)} stations, {len(ph_y)} smartphone cells')
    return written


def _limited(Z, Z_land):
    """Colour limits come from the land values only (the field is computed on the whole
    box and clipped to the coastline when drawn)."""
    Z = Z.copy()
    lo, hi = np.nanmin(Z_land), np.nanmax(Z_land)
    return np.clip(Z, lo, hi)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('--png-dir', default=None, help='also write ~110 dpi PNG previews here')
    ap.add_argument('--step-km', type=float, default=0.1, help='map grid spacing [km]')
    ap.add_argument('--out-dir', default=None, help='default: results_paper/figures_new')
    ap.add_argument('--no-keys', action='store_true',
                    help='draw the figures without keys (legends), as in the journal version')
    a = ap.parse_args()
    pf.KEYS = not a.no_keys
    main(a.png_dir, a.step_km, a.out_dir)
