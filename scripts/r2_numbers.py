"""
Recomputes the numbers added in the second revision of the paper (AAS81928R1, reviewer report
of 2026 December 3): the HI column at the wing edge, the pre-shock density it requires and the
cooling time at that density (Sections 4.1 and 5.5, Table 3); the wing-model tests of Section 4.2
(rms against p, the sigma-p degeneracy, the temperature of the cooled gas, an exponential
distribution of shock velocities, two-parameter empirical curves, the noise of the spectra);
and a moving-block bootstrap of the fit residuals that gives the range of p and tests fixed
values of p against p free (Section 4.2).

Inputs (this repository): data/observed_spectrum.dat (position A), data/spectrum_near_B.dat,
data/spectrum_NE.dat, data/cooling/m-00.cie and the CLOUDY grid in cloudy_inputs/grid_Tobs10000.
Usage:  python r2_numbers.py            (about 3 minutes; the bootstrap is seeded)
"""
import csv
from pathlib import Path
import numpy as np
from scipy.optimize import brentq, least_squares
from bridge import jump, cloudy_parameters, KB, MH, N_PRE, T_PRE, PC

REPO = Path(__file__).resolve().parent.parent
V_SYS, YR, XC = -4.0, 3.156e7, 1.823e18
AGE_MIN = 4.0e3                                            # yr, lowest age estimate (Troja et al. 2008)
def head(s): print(f'\n==== {s}')

def load(name):
    d = np.genfromtxt(REPO / 'data' / name, comments='#'); d = d[np.argsort(d[:, 0])]
    return d[:, 0], d[:, 1], d[:, 2]
SPEC = {'A': load('observed_spectrum.dat'), 'B': load('spectrum_near_B.dat'), 'NE': load('spectrum_NE.dat')}
# edge (3 sigma, ten channels; Section 2.3) and r/R of each position
POS = {'A': (-69.1, 0.70), 'B': (-82.3, 0.39), 'NE': (-51.8, 0.75)}

def v_ad(off): return brentq(lambda x: jump(x)[1] - off, 15, 900)
def vpost_cool(x, t=1e4): return x * (1 - N_PRE * KB * t / jump(x)[2])
def v_cool(off, t=1e4): return brentq(lambda x: vpost_cool(x, t) - off, 15, 900)

tab = np.loadtxt(REPO / 'data' / 'cooling' / 'm-00.cie', skiprows=4)
lT, xe_t, xt_t, lnet = tab[:, 0], tab[:, 1], tab[:, 3], tab[:, 4]
lam = lambda T: 10**np.interp(np.log10(T), lT, lnet)
ntot = lambda T: np.interp(np.log10(T), lT, xt_t) + np.interp(np.log10(T), lT, xe_t)
Ts = lambda vs, mu=0.6: 3 / 16 * mu * MH * (vs * 1e5)**2 / KB
integrate = getattr(np, 'trapezoid', None) or np.trapz
def t_cool(vs, n0, t_end=1.2e4):
    """Isobaric cooling time (yr) from T_s to t_end, as in revision_numbers.py (Section 5.5)."""
    T0 = Ts(vs); P = ntot(T0) * 4 * n0 * KB * T0
    Tg = np.logspace(np.log10(t_end), np.log10(T0), 400); nH = P / (ntot(Tg) * KB * Tg)
    return integrate(2.5 * ntot(Tg) * KB / (nH * lam(Tg)), Tg) / YR

head('Sections 4.1, 5.5, Table 3: the gas at the wing edge')
print('The column in the outermost 10 km/s of the wing, swept up over a depth R (planar shock, no geometric\n'
      'dilution; R for 1.9 kpc, the largest), sets a lower limit on the pre-shock density of the edge gas.')
R = {dk: np.radians(22.5 / 60) * dk * 1e3 * PC for dk in (1.5, 1.9)}
for k, (v, raw, sm) in SPEC.items():
    good = np.isfinite(raw); dv = np.median(np.diff(v)); noise = np.std(raw[good & (v >= 40) & (v <= 85)])
    edge, rR = POS[k]; off = abs(edge - V_SYS); c = np.sqrt(1 - rR**2)
    s = good & (v >= edge) & (v <= edge + 10.0)
    W, eW = raw[s].sum() * dv, noise * dv * np.sqrt(s.sum()); N = XC * W
    n19, n15 = N * c / R[1.9], N * c / R[1.5]
    vc, va = v_cool(off), v_ad(off)
    nc_c = brentq(lambda n: t_cool(vc, n) - AGE_MIN, 1e-4, 1e3)
    nc_a = brentq(lambda n: t_cool(va, n) - AGE_MIN, 1e-4, 1e3)
    print(f'{k}: edge {edge}, offset {off:.1f} km/s, r/R {rR}; limits: v_shock >= offset {off:.1f}, cooled gas {vc:.1f}, '
          f'adiabatic / entrained in an uncooled flow {va:.1f} km/s')
    print(f'    noise {noise:.2f} K; W({edge}, {edge+10:.1f}) = {W:.1f} +/- {eW:.1f} K km/s ({s.sum()} channels), '
          f'N_HI = {N:.1e} cm^-2; n0 >= {n19:.1f} (1.9 kpc) / {n15:.1f} (1.5 kpc) cm^-3')
    print(f'    t_cool at n0 = {n19:.1f}: {t_cool(vc, n19):.0f} yr (v_shock {vc:.1f}), {t_cool(va, n19):.0f} yr (v_shock {va:.1f}); '
          f't_cool = {AGE_MIN:.0f} yr at n0 = {nc_c:.2f} / {nc_a:.2f} cm^-3, which could supply at most '
          f'{100*nc_c/n19:.0f} / {100*nc_a/n19:.0f}% of the edge column')

head('Section 4.2: wing-model tests (position A, cooled-gas mapping unless stated)')
v, raw, smf = SPEC['A']; good = np.isfinite(raw)
print(f'noise in 40-85 km/s: unsmoothed {np.std(raw[good & (v >= 40) & (v <= 85)]):.2f} K, '
      f'five-channel smoothed {np.std(smf[good & (v >= 40) & (v <= 85)]):.2f} K')
with open(REPO / 'cloudy_inputs' / 'grid_Tobs10000' / 'tb21.csv') as fh:
    gr = sorted((float(q['v_shock_kms']), float(q['TB21_K'])) for q in csv.DictReader(fh))
vg0 = np.array([q[0] for q in gr])
emis0 = np.array([q[1] for q in gr]) / 10**np.array([cloudy_parameters(q[0])[1] for q in gr])
SEL = good & (v >= -70) & (v <= -25); vo, To = v[SEL], smf[SEL]
def comps(t=1e4):
    vmax = round(brentq(lambda x: vpost_cool(x, t) - 65.1, 20, 200), 1)
    vg = np.concatenate([vg0[vg0 <= vmax + 1e-6], [vmax]])
    return vg, np.interp(vg, vg0, emis0) * np.gradient(vg), V_SYS - np.array([vpost_cool(x, t) for x in vg]), vmax
GRIDS = {t: comps(t) for t in (1e4, 5e3, 8e3, 1.2e4)}
def model(q, t=1e4, p=None, form='pow'):
    vg, b, vc, _ = GRIDS[t]
    w = np.exp(q[1]) * b * (vg**(-(q[2] if p is None else p)) if form == 'pow' else np.exp(-vg / q[2]))
    return (w[None, :] * np.exp(-0.5 * ((vo[:, None] - vc[None, :]) / q[0])**2)).sum(1)
def fit(p=3.0, free=False, y=None, t=1e4, form='pow', sig=None, s0s=(6, 10, 15, 20, 25, 35), p0s=(2.5, 4, 6)):
    vg, b, vc, _ = GRIDS[t]; y = To if y is None else y; best = None
    if form == 'exp': p0s = (10, 20, 40)
    for s0 in ((sig,) if sig is not None else s0s):
        for p0 in (p0s if (free or form == 'exp') else (p,)):
            shape = vg**(-p0) if form == 'pow' else np.exp(-vg / p0)
            x0 = [s0, np.log(15 / (b * shape).max())] + ([p0] if (free or form == 'exp') else [])
            lo = [1, -300] + ([0] if free else [1] if form == 'exp' else [])
            hi = [80, 300] + ([12] if free else [500] if form == 'exp' else [])
            pf = None if (free or form == 'exp') else p
            if sig is None:
                rr = least_squares(lambda q: model(q, t, pf, form) - y, x0, bounds=(lo, hi)); x = rr.x
            else:
                rr = least_squares(lambda q: model(np.r_[sig, q], t, pf, form) - y, x0[1:], bounds=(lo[1:], hi[1:]))
                x = np.r_[sig, rr.x]
            rms = np.sqrt(np.mean(rr.fun**2))
            if best is None or rms < best[1]: best = (x, rms, rr.fun)
    return best
free = fit(free=True)
print(f'p free: p = {free[0][2]:.1f}, sigma = {free[0][0]:.1f} km/s, rms = {free[1]:.2f} K')
print('rms (sigma) for fixed p: ' + '; '.join(f'p = {p}: {fit(p)[1]:.2f} K ({fit(p)[0][0]:.1f})'
                                             for p in (1.5, 2, 2.2, 2.5, 3, 4, 5, 6, 8)))
print('p free with sigma held fixed: ' + '; '.join(f'sigma = {sg}: p = {fit(free=True, sig=sg)[0][2]:.1f} '
                                                  f'(rms {fit(free=True, sig=sg)[1]:.2f} K)' for sg in (10, 12, 15.9, 20)))
for t in (5e3, 8e3, 1.2e4):
    r3, rf = fit(3, t=t), fit(free=True, t=t)
    print(f'cooled gas at {t:.0f} K (edge component {GRIDS[t][3]} km/s): p = 3 rms {r3[1]:.2f} K (sigma {r3[0][0]:.1f}); '
          f'p free {rf[0][2]:.1f} (rms {rf[1]:.2f} K)')
re = fit(form='exp')
print(f'exponential distribution dN/dv ~ exp(-v/v0): v0 = {re[0][2]:.1f} km/s, sigma = {re[0][0]:.1f} km/s, rms = {re[1]:.2f} K')
def emp(fun, x0):
    rr = least_squares(lambda q: fun(q, vo) - To, x0); return rr.x, np.sqrt(np.mean(rr.fun**2))
for lab, fun, x0 in (('straight line a + b v', lambda q, x: q[0] + q[1] * x, [20, 0.3]),
                     ('Gaussian centred on v_sys, A exp(-(v - v_sys)^2 / 2 w^2)', lambda q, x: q[0] * np.exp(-0.5 * ((x - V_SYS) / q[1])**2), [20, 30]),
                     ('exponential A exp((v + 25) / w)', lambda q, x: q[0] * np.exp((x + 25) / q[1]), [15, 20])):
    x, rms = emp(fun, x0); print(f'empirical, two parameters: {lab}: rms = {rms:.2f} K')

head('Section 4.2: moving-block bootstrap of the residuals (seeded)')
print('Resampled blocks of L channels (circular) of the fit residuals are added to a model, and the model is\n'
      'refitted. (i) Range of p: model = best fit with p free. (ii) Test of a fixed p: model = best fit with\n'
      'that p plus its own residuals; statistic = rms(fixed p) - rms(p free); the fraction of resamples whose\n'
      'statistic reaches the observed value is the probability of so poor a fit if that p were true.')
rng = np.random.default_rng(20261204)
def blocks(res, L):
    n = len(res); out = np.empty(n); i = 0
    while i < n:
        s = rng.integers(0, n); seg = np.take(res, np.arange(s, s + L), mode='wrap'); out[i:i + L] = seg[:n - i]; i += L
    return out
fast_free = lambda y: fit(free=True, y=y, s0s=(15, 22), p0s=(3, 6))
fast_fix = lambda y, p: fit(p, y=y, s0s=(10, 16, 22))
NB = 500
base = model(free[0]); pst = np.array([fast_free(base + blocks(free[2], 10))[0][2] for _ in range(NB)])
print(f'(i) L = 10 channels, {NB} resamples: p median {np.median(pst):.1f}; 68% range {np.percentile(pst, 16):.1f}-'
      f'{np.percentile(pst, 84):.1f}; 95% range {np.percentile(pst, 2.5):.1f}-{np.percentile(pst, 97.5):.1f} '
      f'(12 is the bound of the fit; {100*np.mean(pst >= 11.9):.0f}% of resamples reach it); p <= 2 in {100*np.mean(pst <= 2):.1f}%')
for L in (10, 5, 20):
    for p0 in (2, 2.2, 3):
        if L != 10 and p0 == 3: continue
        r0 = fit(p0); b0 = model(r0[0], p=p0); d_obs = r0[1] - free[1]
        ds = np.array([(lambda y: fast_fix(y, p0)[1] - fast_free(y)[1])(b0 + blocks(r0[2], L)) for _ in range(NB)])
        print(f'(ii) L = {L:2d}, p = {p0}: observed {d_obs:.2f} K; 95th percentile under this p {np.percentile(ds, 95):.2f} K; '
              f'fraction of resamples >= observed {np.mean(ds >= d_obs):.3f}')
