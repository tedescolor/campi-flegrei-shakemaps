"""Fit of 3ds+r on the earthquakes that precede the target (argv[1] = position 1-34 in
chronological order), with the notebook's own code; saved in the shakemap_predict format.
`python fit_rolling.py 34` gives the model used for the maps of 21 May 2026 (Figure 8)."""
import json, pickle, sys

nb = json.load(open('eq_paper.ipynb'))
g = {'__name__': '__main__'}
for i in (2, 5, 7, 9, 10, 12, 14, 15, 17, 31, 45):
    src = ''.join(nb['cells'][i]['source'])
    src = '\n'.join(l for l in src.split('\n') if not l.strip().startswith(('%', '!')))
    exec(compile(src, f'cell{i}', 'exec'), g)

exec(r'''
import sys
K = int(sys.argv[1])
build_world(PRIMARY_CELL_KM, log=None); set_range(PRIMARY_RANGE_KM, log=None)
EX = order[K - 1]
ids = order[:K - 1]                      # only the earthquakes before the target
print(len(ids), 'earthquakes used', flush=True)
m = make_model('3ds+r', 3, True, ids, log=print, min_reports=INT_MIN_REPORTS)
m.fit(MAX_ITER_FULL, TOL)
key = mkey(3, INT_MIN_REPORTS)
sites = SITES[key]
print('r_hat', len(m.r_hat), 'sites', len(sites), flush=True)
assert len(m.r_hat) == len(sites)
n_st, n_ph = N_STATION_SITES, len(SITES[mkey(2, 0)])
kind = np.array(['station'] * n_st + ['phone'] * (n_ph - n_st) + ['felt'] * (len(sites) - n_ph))
bundle = {
    'created': stamp(), 'notebook': 'eq_paper.ipynb (fit33.py)', 'model': '3ds+r',
    'settings': {'range_r_km': PRIMARY_RANGE_KM, 'phone_cell_km': PRIMARY_CELL_KM,
                 'int_min_reports': INT_MIN_REPORTS, 'matern_nu': 1.5,
                 'grid_ref_lat': GRID_REF_LAT, 'n_earthquakes': len(ids),
                 'left_out': EX, 'target_position': K},
    'theta': m.theta.copy(),
    'theta_names': ['beta_g:const', 'beta_g:M', 'beta_g:log10R', 'beta_g:M*log10R', 'beta_g:R',
                    'eta:const', 'eta:M', 'eta:log10R', 'eta:M*log10R', 'eta:R', 'alpha0'],
    'psi': {**{f: float(m.p(f)) for f in m.fields}, 'tau2_g': float(TAU2_G_FIXED)},
    'gamma': float(m.gamma), 'alpha1': float(m.alpha1), 'alpha0': float(m.theta[10]),
    'sigma2_r': float(m.sigma2_r), 'lambda_r': float(LAMBDA_R), 'jitter': float(JITTER),
    'sites': sites.copy(), 'site_kind': kind, 'r_hat': m.r_hat.copy(),
    'loglik': float(m.hist[-1]['loglik'])}
(OUT / 'model' / 'rolling').mkdir(parents=True, exist_ok=True)
with open(OUT / 'model' / 'rolling' / f'rolling_{K:02d}_{EX}.pkl', 'wb') as f:
    pickle.dump(bundle, f, protocol=4)
print('SAVED', 'loglik', bundle['loglik'], 'alpha1', bundle['alpha1'], flush=True)
''', g)
