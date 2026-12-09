"""
shakemap_predict.py — use a fitted geoshake model to map a NEW earthquake.

Self-contained: needs only numpy / scipy / pandas. It does not import the notebook.

WHAT TO PASS -- read this first
-------------------------------
Accelerations go in, and come out, as LOG10 values, not as raw accelerations:

    PGA = 0.02 g   ->  pass  np.log10(0.02) = -1.70      (NOT 0.02)
    y_pga = -1.70  ->  PGA = 10 ** -1.70 = 0.02 g

By default the unit under the log10 is g, in and out. If your data are in m/s^2 or cm/s^2,
still pass their log10 and say so with unit_in='m/s2' or 'cm/s2' (one unit for stations and
phones together); unit_out picks the unit under the log10 of the returned y_pga and trend.
Felt intensities are passed as they are (mean intensity per cell, no log). Passing raw
accelerations instead of their log10 raises no error -- it silently gives a wrong map.

    import shakemap_predict as sp
    m = sp.load_model('results_paper/model/shakemap_model_3ds+r.pkl')
    out = sp.predict(m,
                     quake={'latitude': 40.83, 'longitude': 14.14,
                            'depth': 2.0, 'magnitude': 3.6},
                     obs={'station': (latlon_st, log10_pga_st),
                          'phone':   (latlon_ph, log10_acc_ph, n_triggers),
                          'felt':    (latlon_fc, mean_intensity, n_reports)},
                     points=grid_latlon,        # omit for the model's own full-map grid
                     unit_in='g', unit_out='g')  # or 'm/s2' / 'cm/s2'; accelerations are log10
    out.columns  ->  lat, lon, y_pga, intensity, trend, r_hat, correction

    Z = out.y_pga.to_numpy().reshape(m['default_shape'])   # when the default grid was used

WHAT THE MODEL SAYS, and therefore what this function computes
--------------------------------------------------------------
A seismometer at site s during earthquake t reads

    y^pga = x_t(s)' beta^g + r(s) + b_t + w_t(s) + eps ,

and a smartphone cell reads the same ground motion rescaled,

    y^ph  = x_t(s)'(beta^g + eta) + gamma r(s) + gamma_b b_t + w^ph_t(s) + eps^s .

r(s) is PERSISTENT: it was estimated from the whole catalogue and is carried in the model
file. b_t and w_t belong to the new earthquake and are unknown until it is recorded — which
is what the observations are for. Given them, the prediction at a target point is the
conditional mean

    y^pga(s*) = x(s*)'beta^g + r_hat(s*)
                + Sigma[s*, obs] Sigma[obs, obs]^-1 ( y_obs - mean_obs - loading * r_hat_obs )

The bracket is the residual of the instruments AFTER the trend and the site field have been
taken out, so what is left in it is exactly b_t + w_t + noise: the two pieces the map cannot
know in advance. Subtracting `loading * r_hat_obs` is what keeps it honest — without it the
part of a neighbour's reading that the site field already explains would be counted twice.

With no observations at all the correction is zero and you get the prior map: trend plus
site field, which is the best that can be said before the earthquake is recorded.

INTENSITY comes for free. In this model intensity is a transformation of the same shaking,
I = alpha0 + alpha1 * (shaking), and every term of the cross-covariance scales by alpha1, so

    intensity(s*) = alpha0 + alpha1 * y_pga(s*)     EXACTLY.

The intensity map is therefore a monotone rescaling of the PGA map, by construction and not
by approximation. It is returned as a column for convenience, not as independent information.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.linalg as sla

R_EARTH = 6371.0


# ----------------------------------------------------------------- geometry and kernels
def greatcircle_km(lat1, lon1, lat2, lon2):
    la1, lo1, la2, lo2 = map(np.radians, (lat1, lon1, lat2, lon2))
    d = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * R_EARTH * np.arcsin(np.sqrt(np.clip(d, 0, 1)))


def pairwise_km(a, b):
    a, b = np.atleast_2d(a), np.atleast_2d(b)
    return greatcircle_km(a[:, 0][:, None], a[:, 1][:, None], b[:, 0][None, :], b[:, 1][None, :])


def hypocentral_km(latlon, epi_lat, epi_lon, depth):
    """Exact hypocentral distance: the CHORD through the Earth from the hypocentre to the
    surface point, not the flat sqrt(surface^2 + depth^2). The notebook fits with this
    formula, so the module must use it too or the trend is evaluated at the wrong distance."""
    latlon = np.atleast_2d(latlon)
    d = float(depth)
    delta = greatcircle_km(latlon[:, 0], latlon[:, 1], epi_lat, epi_lon)   # surface arc
    return np.sqrt(d ** 2 + 4.0 * R_EARTH * (R_EARTH - d)
                   * np.sin(delta / (2.0 * R_EARTH)) ** 2)


def matern32(d, lam):
    """Matern-3/2 correlation, in the notebook's parameterisation: (1 + lam*d) exp(-lam*d).

    NOTE the absence of the sqrt(3) that the textbook form carries. The model was fitted with
    this convention and `lam = 1 / range`, so the module must match it exactly."""
    x = lam * np.asarray(d, dtype=float)
    return (1.0 + x) * np.exp(-x)


def regressors(latlon, quake):
    """x(s)' = [1, M, log10 R, M log10 R, R] -- the five columns beta^g multiplies."""
    R = hypocentral_km(latlon, quake['latitude'], quake['longitude'], quake['depth'])
    ell = np.log10(R)
    M = float(quake['magnitude'])
    return np.column_stack([np.ones_like(R), np.full_like(R, M), ell, M * ell, R])


# ----------------------------------------------------------------- the model file
def load_model(path):
    """Read a bundle written by eq_paper.ipynb and rebuild what is cheap to rebuild."""
    with open(path, 'rb') as f:
        m = pickle.load(f)
    C = matern32(pairwise_km(m['sites'], m['sites']), m['lambda_r'])
    C[np.diag_indices_from(C)] += m['jitter']
    L = sla.cholesky(C, lower=True)
    m['_Cr_inv_r_hat'] = sla.cho_solve((L, True), m['r_hat'])   # all kriging needs
    return m


def krige_r(model, points):
    """Posterior mean of the site field at arbitrary points: C_r(*, S) C_r(S,S)^-1 r_hat."""
    K = matern32(pairwise_km(points, model['sites']), model['lambda_r'])
    return K @ model['_Cr_inv_r_hat']


# ----------------------------------------------------------------- covariance pieces
CHANNELS = ('station', 'phone', 'felt')


def _channel_arrays(model, obs):
    """Stack whatever data sources were supplied into (latlon, value, kind, count).

    `felt` values are the MEAN reported intensity of a cell and its count is the number of
    reports behind that mean -- the same convention the model was fitted with, since the
    intensity nugget is tau2_int / n_c."""
    ll, y, kind, cnt = [], [], [], []
    for name in CHANNELS:
        if not obs or name not in obs or obs[name] is None:
            continue
        if name != 'station' and model.get('alpha1') is None and name == 'felt':
            raise ValueError('this model has no intensity data source, so felt reports '
                             'cannot be used as observations')
        a = obs[name]
        coords, vals = np.atleast_2d(a[0]), np.asarray(a[1], float).ravel()
        n = np.asarray(a[2], float).ravel() if len(a) > 2 else np.ones(len(vals))
        if len(coords) != len(vals):
            raise ValueError(f"{name}: {len(coords)} coordinates but {len(vals)} values")
        ll.append(coords); y.append(vals); cnt.append(np.broadcast_to(n, vals.shape).copy())
        kind += [name] * len(vals)
    if not ll:
        return (np.zeros((0, 2)), np.zeros(0), np.array([], dtype='<U7'), np.zeros(0))
    return np.vstack(ll), np.concatenate(y), np.array(kind), np.concatenate(cnt)


def _loadings(model, kind):
    """Each row's loading on the two within-event fields, on b_t, and on the site field.

    Stations and felt cells look at the SAME within-event field w^pga (the cell with factor
    alpha1); smartphones have their own w^ph, correlated rho with it. Writing a row's
    within-event part as u * w^pga + v * w^ph makes one formula cover every pair:

        Cov = [ u_i u_j sigma_g^2 + v_i v_j sigma_s^2
                + (u_i v_j + v_i u_j) rho sigma_g sigma_s ] * Matern(d)
    """
    a1 = model.get('alpha1') or 0.0
    p = model['psi']
    u = np.where(kind == 'station', 1.0, np.where(kind == 'felt', a1, 0.0))
    v = np.where(kind == 'phone', 1.0, 0.0)
    gb = np.where(kind == 'station', 1.0,
                  np.where(kind == 'felt', a1, p.get('gamma_b', 1.0)))
    lam_r = np.where(kind == 'station', 1.0,
                     np.where(kind == 'felt', a1, model['gamma']))
    return u, v, gb, lam_r


def _sigma_obs(model, latlon, kind, cnt):
    """Sigma[obs, obs]: coregionalised within-event field, nuggets, and the rank-one b_t."""
    p = model['psi']
    sg, ss, rho, lam = p['sigma_g'], p.get('sigma_s', 0.0), p.get('rho', 0.0), p['lam_w']
    u, v, gb, _ = _loadings(model, kind)
    amp = (np.outer(u, u) * sg * sg + np.outer(v, v) * ss * ss
           + (np.outer(u, v) + np.outer(v, u)) * rho * sg * ss)
    S = amp * matern32(pairwise_km(latlon, latlon), lam)
    n = np.maximum(cnt, 1.0)
    nug = np.where(kind == 'station', p['tau2_g'],
                   np.where(kind == 'felt', p.get('tau2_int', 0.0) / n,
                            p.get('tau2_s', 0.0) / n))
    S[np.diag_indices_from(S)] += nug
    return S + p['tau2_B'] * np.outer(gb, gb), gb


def _cross_cov(model, points, latlon, kind, gb):
    """Sigma[target (station data source), obs]. No nugget: the target is a different instrument
    from every observed row, even one at identical coordinates."""
    p = model['psi']
    sg, ss, rho, lam = p['sigma_g'], p.get('sigma_s', 0.0), p.get('rho', 0.0), p['lam_w']
    u, v, _, _ = _loadings(model, kind)          # the target is a station: u = 1, v = 0
    amp = (u * sg * sg + v * rho * sg * ss)[None, :]
    return amp * matern32(pairwise_km(points, latlon), lam) + p['tau2_B'] * gb[None, :]


# ----------------------------------------------------------------- the prediction
# log10 of the factor that turns an acceleration in each unit into g
_TO_G_LOG10 = {'g': 0.0,
               'm/s2': -np.log10(9.80665),
               'cm/s2': -np.log10(980.665)}


def _unit_shift(unit, what):
    if unit not in _TO_G_LOG10:
        raise ValueError(f"{what}={unit!r}: must be one of {sorted(_TO_G_LOG10)}")
    return _TO_G_LOG10[unit]


def predict(model, quake, points=None, obs=None, return_parts=True, unit_in='g', unit_out='g'):
    """Map log10 PGA [g] (and intensity) for one earthquake at the given points.

    Every acceleration, in and out, is a log10: by default log10 of g, the unit both notebooks
    convert to on reading. `unit_in` is the unit under the log10 of the station and phone
    values in `obs` (one unit for both), `unit_out` the unit under the log10 of the returned
    `y_pga` and `trend`; each is 'g' (default), 'm/s2' or 'cm/s2'. Intensity, `r_hat` and
    `correction` do not depend on the unit.

    quake  : dict with latitude, longitude, depth [km], magnitude
    points : (m, 2) array of target lat/lon. If omitted, the model's own default grid is
             used -- the land grid the notebook draws its maps on -- so `predict(m, quake)`
             returns the whole map. `model['default_shape']` reshapes a column back to 2-D.
    obs    : any subset of
                 'station': (latlon, log10_pga)          -- LOG10 of PGA, in unit_in
                 'phone'  : (latlon, log10_acc[, n_triggers_in_the_cell])  -- LOG10, in unit_in
                 'felt'   : (latlon, mean_intensity[, n_reports_in_the_cell])  -- no log
             e.g. a station that recorded 0.02 g is passed as np.log10(0.02), not 0.02.
             including none at all, which returns the prior map. Counts default to 1 and
             only matter through the nugget, which shrinks as tau^2 / n.
    """
    if points is None:
        points = model.get('default_points')
        if points is None:                    # no grid travelled with the model: make one
            lo = model['sites'].min(axis=0) - 0.02
            hi = model['sites'].max(axis=0) + 0.02
            points, _ = grid((lo[0], hi[0]), (lo[1], hi[1]), step_km=0.2,
                             ref_lat=model.get('settings', {}).get('grid_ref_lat'))
    points = np.atleast_2d(np.asarray(points, float))
    th = model['theta']
    X = regressors(points, quake)
    r_star = krige_r(model, points)
    base = X @ th[:5] + r_star                                   # trend + site field

    shift_in, shift_out = _unit_shift(unit_in, 'unit_in'), _unit_shift(unit_out, 'unit_out')
    if obs and shift_in:                      # bring the accelerations to g; intensity untouched
        obs = {k: ((v[0], np.asarray(v[1], float) + shift_in) + tuple(v[2:])
                   if k in ('station', 'phone') else v) for k, v in obs.items()}
    corr = np.zeros(len(points))
    n_obs = 0
    if obs:
        ll, y, kind, cnt = _channel_arrays(model, obs)
        n_obs = len(y)
        if n_obs:
            S, gb = _sigma_obs(model, ll, kind, cnt)
            Xo = regressors(ll, quake)
            _, _, _, load = _loadings(model, kind)
            trend_g = Xo @ th[:5]
            mean_o = np.where(
                kind == 'station', trend_g,
                np.where(kind == 'felt',
                         (model['alpha0'] or 0.0) + (model['alpha1'] or 0.0) * trend_g,
                         Xo @ (th[:5] + th[5:10]) if len(th) >= 10 else trend_g))
            u = y - mean_o - load * krige_r(model, ll)
            corr = _cross_cov(model, points, ll, kind, gb) @ sla.solve(S, u, assume_a='pos')

    y_pga = base + corr                                          # in g
    out = pd.DataFrame({'lat': points[:, 0], 'lon': points[:, 1], 'y_pga': y_pga - shift_out})
    if model.get('alpha1') is not None and len(th) >= 11:
        out['intensity'] = model['alpha0'] + model['alpha1'] * y_pga   # the link is in g
    if return_parts:
        out['trend'] = X @ th[:5] - shift_out
        out['r_hat'] = r_star
        out['correction'] = corr
    out.attrs['n_observations_used'] = n_obs
    return out


def grid(lat_range, lon_range, step_km=0.2, ref_lat=None):
    """A regular lat/lon grid with roughly `step_km` spacing, for drawing maps."""
    ref = float(np.mean(lat_range)) if ref_lat is None else ref_lat
    dlat = step_km / 111.19
    dlon = step_km / (111.19 * np.cos(np.radians(ref)))
    la = np.arange(min(lat_range), max(lat_range) + dlat, dlat)
    lo = np.arange(min(lon_range), max(lon_range) + dlon, dlon)
    LO, LA = np.meshgrid(lo, la)
    return np.column_stack([LA.ravel(), LO.ravel()]), LA.shape
