# -*- coding: utf-8 -*-
"""
Module II, Experiment A (v2): supernova quadrupole locked to the Cold Spot axis, with every check quoted in v9.2

    pip install numpy pandas scipy astropy
    python v9_expA_cold_spot_axis_quadrupole-v2.py          # about a minute; downloads its own data

    delta mu = A * P2(cos angle to l = 207.8, b = -56.3)
New against v1: robustness table, isotropic simulated skies (not only random axes), and the DES 5-year
supernovae that are not already in Pantheon+. Results go to results_v9.2/expA.json.
"""
import json
import os
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd
from astropy.io import fits
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize_scalar
from scipy.stats import chi2, norm

GH = "https://raw.githubusercontent.com/"
PP = GH + "PantheonPlusSH0ES/DataRelease/main/Pantheon+_Data/4_DISTANCES_AND_COVAR/"
DES = GH + "des-science/DES-SN5YR/main/"
AXIS = (207.8, -56.3)
R_GAL = np.array([[-0.0548755604, -0.8734370902, -0.4838350155], [0.4941094279, -0.4448296300, 0.7469822445],
                  [-0.8676661490, -0.1980763734, 0.4559837762]])


def get(base, name):
    os.makedirs("review_data", exist_ok=True)
    path = os.path.join("review_data", os.path.basename(name))
    if not os.path.exists(path):
        urllib.request.urlretrieve(base + urllib.parse.quote(name), path)
    return path


def unit(lon, lat):
    lon, lat = np.radians(lon), np.radians(lat)
    return np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


ZG = np.linspace(0, 2.6, 8001)


def distance(zcmb, zhel, om):
    f = 1 / np.sqrt(om * (1 + ZG) ** 3 + 1 - om)
    dc = np.r_[0, np.cumsum(.5 * (f[1:] + f[:-1]) * np.diff(ZG))]
    return 5 * np.log10((1 + zhel) * 299792.458 / 70 * np.interp(zcmb, ZG, dc)) + 25


def gls(X, y, C):
    Z = np.linalg.solve(C, X)
    V = np.linalg.inv(X.T @ Z)
    b = V @ (Z.T @ y)
    r = y - X @ b
    return b, np.sqrt(np.diag(V)), r @ np.linalg.solve(C, r)


out = {}


def show(name, b, e, n):
    out[name] = [float(b), float(e), int(n)]
    print(f"  {name:46s} {b:+.4f} +- {e:.4f}   {abs(b) / e:4.2f} sigma   N = {n}")


# ---- Pantheon+, Hubble flow, no Cepheid calibrators
t = pd.read_csv(get(PP, "Pantheon+SH0ES.dat"), sep=r"\s+")
with open(get(PP, "Pantheon+SH0ES_STAT+SYS.cov")) as f:
    m = int(f.readline())
    cov = np.loadtxt(f).reshape(m, m)
use = ((t.zHD > .01) & (t.IS_CALIBRATOR == 0)).values
s, C = t[use].reset_index(drop=True), cov[np.ix_(use, use)]
z, zh, N = s.zHD.values, s.zHEL.values, len(s)
one = np.ones(N)
om = minimize_scalar(lambda o: gls(one[:, None], s.m_b_corr.values - distance(z, zh, o), C)[2], bounds=(.1, .6), method="bounded").x
y = s.m_b_corr.values - distance(z, zh, om)
d_om = (distance(z, zh, om + .01) - distance(z, zh, om - .01)) / .02
v = R_GAL @ unit(s.RA.values, s.DEC.values)
P2 = lambda axis, n=v: .5 * (3 * (axis @ n) ** 2 - 1)
cs = unit(*AXIS)
base = gls(one[:, None], y, C)[2]
print(f"{N} supernovae, best-fit Omega_m = {om:.4f}, chi2 = {base:.2f}")

x, yy, w = v
modes = np.column_stack([one, .5 * (3 * w ** 2 - 1), np.sqrt(3) * w * x, np.sqrt(3) * w * yy, np.sqrt(3) / 2 * (x ** 2 - yy ** 2), np.sqrt(3) * x * yy])
g5 = base - gls(modes, y, C)[2]
out["five_modes"] = [float(g5), float(chi2.sf(g5, 5))]
print(f"any quadrupole (5 numbers): chi2 gain {g5:.2f}, p = {chi2.sf(g5, 5):.4f}\n\nquadrupole on the Cold Spot axis [mag]")


def axis_fit(name, extra=(), sel=None):
    sel = np.ones(N, bool) if sel is None else sel
    X = np.column_stack([P2(cs)] + list(extra))[sel]
    b, e, _ = gls(X, y[sel], C[np.ix_(sel, sel)])
    show(name, b[0], e[0], sel.sum())
    return b[0] / e[0]


sig = abs(axis_fit("main fit", [one]))
print(f"  {'':46s} p = {2 * norm.sf(sig):.4f} for this one axis")
ids = s.IDSURVEY.values
offsets = [(ids == k).astype(float) for k in np.unique(ids)]
axis_fit("Omega_m free", [one, d_om])
axis_fit("dipole added", [one, d_om, x, yy, w])
axis_fit("one offset per survey", offsets + [d_om])
axis_fit("Milky Way dust term", [one, d_om, s.MWEBV.values])
axis_fit("colour and stretch terms", [one, d_om, s.c.values, s.x1.values])
axis_fit("host mass step", [one, d_om, (s.HOST_LOGMASS.values > 10).astype(float)])
axis_fit("without Pan-STARRS", [one], ids != 15)
axis_fit("z < 0.1", [one], z < .1)
axis_fit("z > 0.1", [one], z >= .1)

# ---- how often does chance do as well?
cf, L = cho_factor(C), np.linalg.cholesky(C)
rng = np.random.default_rng(42)
u = rng.normal(size=(2000, 3))
u /= np.linalg.norm(u, axis=1)[:, None]
T = np.array([P2(k) for k in u]).T
c1 = cho_solve(cf, one)
T = T - (c1 @ T) / (c1 @ one)
CT = cho_solve(cf, T)
scale = np.sqrt(np.einsum("ij,ij->j", T, CT))
same = np.mean(np.abs(CT.T @ y) / scale >= sig)
sims = np.abs(CT.T @ (L @ rng.standard_normal((N, 3000)))) / scale[:, None]
skies = np.mean(sims.max(0) >= sig)
out["random_axes"], out["isotropic_skies"] = float(same), float(skies)
print(f"\n{same:.1%} of random axes on the real data reach {sig:.2f} sigma; {skies:.0%} of simulated isotropic skies have some axis that does")

# ---- DES 5-year supernovae that are not in Pantheon+
rows = [r.split() for r in open(get(DES, "4_DISTANCES_COVMAT/DES-Dovekie_HD.csv")) if r.strip() and not r.startswith("#")]
h = pd.DataFrame([r[1:] for r in rows[1:]], columns=rows[0][1:])
h[["IDSURVEY", "zHD", "zHEL", "MU"]] = h[["IDSURVEY", "zHD", "zHEL", "MU"]].astype(float)
q = np.load(get(DES, "4_DISTANCES_COVMAT/STAT+SYS.npz"))
n = int(q[q.files[0]][0])
I = np.zeros((n, n))
I[np.triu_indices(n)] = q[q.files[1]]
CD = np.linalg.inv(np.triu(I) + np.triu(I, 1).T)
head = fits.open(get(DES, "0_DATA/DES-SN5YR_DES/DES-SN5YR_DES_HEAD.FITS.gz"))[1].data
dec = "DEC" if "DEC" in head.names else "DECL"
pos = {str(a).strip(): (float(b), float(c)) for a, b, c in zip(head["SNID"], head["RA"], head[dec])}
new = ((h.IDSURVEY == 10) & ~h.CID.isin(set(t.CID.astype(str))) & h.CID.isin(pos)).values
hd = h[new]
vd = R_GAL @ unit(*np.array([pos[c] for c in hd.CID]).T)
yd = hd.MU.values - distance(hd.zHD.values, hd.zHEL.values, .33)
dd = (distance(hd.zHD.values, hd.zHEL.values, .34) - distance(hd.zHD.values, hd.zHEL.values, .32)) / .02
b, e, _ = gls(np.column_stack([P2(cs, vd), np.ones(new.sum()), dd]), yd, CD[np.ix_(new, new)])
print("\nindependent supernovae")
show("DES 5-year, not in Pantheon+", b[0], e[0], new.sum())
sep = np.degrees(np.arccos(cs @ vd))
print(f"  DES fields lie {sep.min():.0f} to {sep.max():.0f} deg from the Cold Spot, too few directions for a decisive test")

os.makedirs("results_v9.2", exist_ok=True)
json.dump(out, open("results_v9.2/expA.json", "w"), indent=1)
