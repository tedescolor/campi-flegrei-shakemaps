"""
extra_numbers.py -- numbers quoted in the paper that are not written by the notebook.

Reads only the saved results (results_paper/) and writes results_paper/tables/extra_numbers.csv:

  * felt reports excluded by each rule (intensity above VII, beyond 30 km, cells with fewer
    than five reports) and the share retained                                   (Section 2)
  * correlation between magnitude and log10 of the number of observations       (Section 2)
  * smartphone coefficients beta_PSmA of 2DS and 3DS, and alpha_0 of 3DS, as the generalised
    least-squares estimates at the final covariance parameters (the notebook does not save
    them for models without the site amplification field); for 2DS+S2S and 3DS+S2S they are
    read from the saved models. beta_PGA is recomputed too, as a check      (Table 2)
  * mean intensity at selected PGA levels (fitted relation and published equations) (Table 3)
  * reduction of the mean squared error from the GMF to the ShakeMap at R = 0  (Section 6.1)
  * distance correlation test of independence of the predicted between-event terms from
    the magnitude and from the chronological order (Szekely et al., 2007), with
    permutation p-values                                              (Section 4.2.3)
  * exclusion radii: stations removed per fold (median, maximum over the 39 folds) and
    median distance from the target to the nearest retained station over the 901
    held-out records                                                  (Table 4)
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import shakemap_predict as sp
from make_paper_figures import (INT_MAX_DIST_KM, INT_MAX_KEEP, INT_MIN_REPORTS, CELL_DEG,
                                prep_felt, prep_phones)

RES = Path(__file__).resolve().parent / 'results_paper'
TAB = RES / 'tables'
rows = []


def add(section, quantity, value):
    rows.append({'section': section, 'quantity': quantity, 'value': value})
    print(f'{section:10s} {quantity:60s} {value}')


events = pickle.load(open(RES / 'events.pkl', 'rb'))

# ---------------------------------------------------------------- felt-report exclusions
tot = dict(raw=0, above_VII=0, beyond_30km=0, small_cells=0, kept=0)
for ev in events.values():
    fr = ev['felt_reports']
    la, lo = np.asarray(fr['latitude'], float), np.asarray(fr['longitude'], float)
    iv = np.asarray(fr['intensity'], float)
    d = sp.greatcircle_km(la, lo, ev['latitude'], ev['longitude'])
    hi, far = iv > INT_MAX_KEEP, (iv <= INT_MAX_KEEP) & (d > INT_MAX_DIST_KM)
    ok = ~hi & ~far
    key = np.round(la[ok] / CELL_DEG).astype(np.int64) * 100000 + np.round(lo[ok] / CELL_DEG).astype(np.int64)
    _, inv = np.unique(key, return_inverse=True)
    n = np.bincount(inv)
    tot['raw'] += len(iv); tot['above_VII'] += int(hi.sum()); tot['beyond_30km'] += int(far.sum())
    tot['small_cells'] += int(n[n < INT_MIN_REPORTS].sum()); tot['kept'] += int(n[n >= INT_MIN_REPORTS].sum())
for k, v in tot.items():
    add('Sec. 2', f'felt reports: {k}', f'{v} ({100 * v / tot["raw"]:.1f}%)')

# ---------------------------------------------------------------- counts vs magnitude
cat = pd.read_csv(TAB / 'catalogue_by_earthquake.csv')
for col, name in [('n_station', 'station records'), ('n_phone', 'smartphone triggers'),
                  ('n_felt_raw', 'felt reports')]:
    r, p = stats.pearsonr(cat['M'], np.log10(cat[col]))
    add('Sec. 2', f'corr(M, log10 number of {name})', f'{r:.2f} (p={p:.3g})')

# ---------------------------------------------------------------- Table 2: beta_PSmA, alpha_0
ref = pd.read_csv(TAB / 'reference_fits_primary.csv').set_index('model')


def gls(tag, n_ch):
    r = ref.loc[tag]
    g = lambda k, d=0.0: float(r[k]) if k in r and pd.notna(r[k]) else d
    m = {'psi': {'sigma_g': g('sigma_g'), 'sigma_s': g('sigma_s'), 'rho': g('rho'), 'lam_w': g('lam_w'),
                 'tau2_s': g('tau2_s'), 'tau2_int': g('tau2_int'), 'tau2_B': g('tau2_B'),
                 'gamma_b': g('gamma_b', 1.0), 'tau2_g': 1e-4},
         'alpha1': g('alpha1', None) if n_ch == 3 else None, 'gamma': 0.0}
    a1 = m['alpha1'] or 0.0
    p = {1: 5, 2: 10, 3: 11}[n_ch]
    A, b = np.zeros((p, p)), np.zeros(p)
    for ev in events.values():
        q = {k: ev[k] for k in ('latitude', 'longitude', 'depth', 'magnitude')}
        st = ev['station_triggers']
        ll = [np.column_stack([st['latitude'], st['longitude']])]
        y = [np.log10(np.asarray(st['pga'], float))]
        cnt = [np.ones(len(y[0]))]
        kind = ['station'] * len(y[0])
        if n_ch >= 2:
            pc = prep_phones(ev)
            ll.append(pc[0]); y.append(pc[1]); cnt.append(pc[2]); kind += ['phone'] * len(pc[1])
        if n_ch == 3:
            fc = prep_felt(ev)
            if len(fc[1]):
                ll.append(fc[0]); y.append(fc[1]); cnt.append(fc[2]); kind += ['felt'] * len(fc[1])
        ll, y, cnt, kind = np.vstack(ll), np.concatenate(y), np.concatenate(cnt), np.array(kind)
        x = sp.regressors(ll, q)
        X = np.zeros((len(y), p))
        X[kind == 'station', :5] = x[kind == 'station']
        if n_ch >= 2:                     # the code parameterisation: beta_PSmA = beta_PGA + eta
            X[kind == 'phone', :5] = x[kind == 'phone']; X[kind == 'phone', 5:10] = x[kind == 'phone']
        if n_ch == 3:
            X[kind == 'felt', :5] = a1 * x[kind == 'felt']; X[kind == 'felt', 10] = 1.0
        S, _ = sp._sigma_obs(m, ll, kind, cnt)
        Si = np.linalg.solve(S, np.column_stack([X, y]))
        A += X.T @ Si[:, :p]; b += X.T @ Si[:, p]
    return np.linalg.solve(A, b)


names = ['intercept', 'M', 'log10 R', 'M log10 R', 'R']
for tag, n_ch in [('2ds', 2), ('3ds', 3)]:
    th = gls(tag, n_ch)
    known = ref.loc[tag, [c for c in ref.columns if c.startswith('beta_pga')]].to_numpy(float)
    add('Table 2', f'{tag}: max |beta_PGA recomputed - saved| (check)', f'{np.max(np.abs(th[:5] - known)):.1e}')
    for k in range(5):
        add('Table 2', f'{tag}: beta_{k},PSmA ({names[k]})', f'{th[k] + th[5 + k]:.3f}')
    if n_ch == 3:
        add('Table 2', f'{tag}: alpha_0', f'{th[10]:.3f}')
        alpha0 = {tag: float(th[10])}
for tag in ('2ds+r', '3ds+r'):
    m = pickle.load(open(RES / 'model' / f'shakemap_model_{tag}.pkl', 'rb'))
    for k in range(5):
        add('Table 2', f'{tag}: beta_{k},PSmA ({names[k]})', f'{m["theta"][k] + m["theta"][5 + k]:.3f}')
    if m.get('alpha0') is not None:
        add('Table 2', f'{tag}: alpha_0', f'{m["alpha0"]:.3f}')
        alpha0[tag] = float(m['alpha0'])


# ---------------------------------------------------------------- Table 3: intensity at selected PGA levels
# alpha_0 + alpha_1 log10 PGA (PGA in g) for 3DS and 3DS+S2S, and the conversion equations of
# Worden et al. (2012, bilinear, PGA in cm/s^2) and Faenza and Michelini (2010, PGA in cm/s^2)
for pct in (0.5, 1, 2, 3, 4):
    g = pct / 100
    lg = np.log10(g * 980.665)
    worden = 1.78 + 1.55 * lg if lg <= 1.57 else -1.60 + 3.70 * lg
    faenza = 1.68 + 2.58 * lg
    for tag in ('3ds', '3ds+r'):
        add('Table 3', f'PGA {pct:g}% g: {tag}', round(alpha0[tag] + float(ref.loc[tag, 'alpha1']) * np.log10(g), 1))
    add('Table 3', f'PGA {pct:g}% g: Worden et al. (2012)', round(worden, 1))
    add('Table 3', f'PGA {pct:g}% g: Faenza and Michelini (2010)', round(faenza, 1))

# ---------------------------------------------------------------- MSE reduction GMF -> ShakeMap
cg = pd.read_csv(TAB / 'conditioning_gain.csv')
c0 = cg[cg['buffer_km'] == 0]
red = 1 - (c0['RMSE conditional'] / c0['RMSE marginal']) ** 2
add('Sec. 6.1', 'MSE reduction GMF -> ShakeMap at R = 0, range over models',
    f'{100 * red.min():.0f}% to {100 * red.max():.0f}%')


# ---------------------------------------------------------------- between-event terms: independence
def dcor(x, y):
    """Distance correlation of Szekely, Rizzo and Bakirov (2007)."""
    def centred(v):
        a = np.abs(v[:, None] - v[None, :])
        return a - a.mean(0) - a.mean(1)[:, None] + a.mean()
    A, B = centred(np.asarray(x, float)), centred(np.asarray(y, float))
    return float(np.sqrt(max((A * B).mean(), 0.0) / np.sqrt((A * A).mean() * (B * B).mean())))


def dcor_test(x, y, n_perm=20000, seed=1):
    rng = np.random.default_rng(seed)
    d0 = dcor(x, y)
    exceed = sum(dcor(x, rng.permutation(y)) >= d0 for _ in range(n_perm))
    return d0, (exceed + 1) / (n_perm + 1)


ev_terms = pd.read_csv(TAB / 'residuals_by_earthquake.csv')
for tag in ('1ds+r', '2ds+r', '3ds+r'):
    q = ev_terms[ev_terms['model'] == tag].sort_values('eq_index')
    for what, x in (('magnitude', q['M'].to_numpy()), ('chronological order', q['eq_index'].to_numpy())):
        d0, p = dcor_test(x, q['b_hat'].to_numpy())
        add('4.2.3', f'{tag}: distance correlation of b_hat with {what}', round(d0, 3))
        add('4.2.3', f'{tag}: permutation p-value, b_hat vs {what}', round(p, 3))


# ---------------------------------------------------------------- exclusion radii (Table 4)
loo = pd.read_csv(TAB / 'loo_predictions_primary.csv')
loo = loo[loo['model'] == '3ds+r']
for R, g in loo.groupby('buffer_km'):
    folds = g.drop_duplicates('station_site')
    add('Table 4', f'R = {R:g} km: stations removed per fold, median', int(folds['n_dropped'].median()))
    add('Table 4', f'R = {R:g} km: stations removed per fold, maximum', int(folds['n_dropped'].max()))
    add('Table 4', f'R = {R:g} km: median distance to nearest retained station [km]',
        round(float(g['dist_to_training_km'].median()), 2))

pd.DataFrame(rows).to_csv(TAB / 'extra_numbers.csv', index=False)
