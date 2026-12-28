# -*- coding: utf-8 -*-
"""
Experiment F: if the supernova quadrupole is a real stretch of space, what does the CMB have to show?

    pip install numpy pandas scipy
    python v9_expF_stretch_history_vs_cmb.py

Space that expands at slightly different rates along the Cold Spot axis (Bianchi I, axisymmetric):
    rate along the axis H + dH, across it H - dH/2, so the accumulated strain is beta(t), d beta / d ln a = dH/H.
With D(z) = beta(today) - beta(z) and P2 the quadrupole pattern about the axis, to first order:
    redshift      1 + z = (1/a) (1 + D P2)
    supernovae    delta mu = A(z) P2,  A(z) = 5/ln10 [ 3/2 D - 2 S/chi - (1+z) D / (H chi) ],  S = integral of D d chi
    CMB           delta T / T = -D(z = 1090) P2
The CMB sees the whole strain since last scattering, however late it happened. A late start therefore
does not hide it. Only a strain that has relaxed back to its starting value does.
--check compares A(z) with direct integration of light rays.
"""
import argparse
import json
import os
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

BASE = "https://raw.githubusercontent.com/PantheonPlusSH0ES/DataRelease/main/Pantheon+_Data/4_DISTANCES_AND_COVAR/"
AXIS, OM, OR, T0 = (207.8, -56.3), 0.3326, 9.1e-5, 2.7255e6
R_GAL = np.array([[-0.0548755604, -0.8734370902, -0.4838350155], [0.4941094279, -0.4448296300, 0.7469822445],
                  [-0.8676661490, -0.1980763734, 0.4559837762]])
E = lambda z: np.sqrt(OM * (1 + z) ** 3 + OR * (1 + z) ** 4 + 1 - OM - OR)
ZG = np.linspace(0, 2.4, 24001)
CHI = np.r_[0, np.cumsum(.5 * (1 / E(ZG[1:]) + 1 / E(ZG[:-1])) * np.diff(ZG))]


def unit(lon, lat):
    lon, lat = np.radians(lon), np.radians(lat)
    return np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


def amplitude(strain, z):
    """A(z) in magnitudes for a strain history D(z)."""
    q, c = ZG[1:], CHI[1:]
    D = strain(q)
    f = np.r_[0, D] / E(ZG)
    S = np.cumsum(.5 * (f[1:] + f[:-1]) * np.diff(ZG))
    return np.interp(z, q, 5 / np.log(10) * (1.5 * D - 2 * S / c - (1 + q) * D / (E(q) * c)))


def load():
    os.makedirs("review_data", exist_ok=True)
    paths = []
    for n in ("Pantheon+SH0ES.dat", "Pantheon+SH0ES_STAT+SYS.cov"):
        p = os.path.join("review_data", n)
        if not os.path.exists(p):
            urllib.request.urlretrieve(BASE + urllib.parse.quote(n), p)
        paths.append(p)
    t = pd.read_csv(paths[0], sep=r"\s+")
    use = ((t.zHD > .01) & (t.IS_CALIBRATOR == 0)).values
    with open(paths[1]) as f:
        n = int(f.readline())
        C = np.loadtxt(f).reshape(n, n)
    t = t[use]
    mu = 5 * np.log10((1 + t.zHEL) * np.interp(t.zHD, ZG, CHI))
    P2 = .5 * (3 * (unit(*AXIS) @ (R_GAL @ unit(t.RA.values, t.DEC.values))) ** 2 - 1)
    return t.zHD.values, (t.m_b_corr - mu).values, P2, np.linalg.inv(C[np.ix_(use, use)])


def fit(y, Ci, x=None):
    X = np.column_stack([np.ones(len(y))] + ([] if x is None else [x]))
    V = np.linalg.inv(X.T @ Ci @ X)
    b = V @ X.T @ Ci @ y
    r = y - X @ b
    return b[-1], V[-1, -1] ** .5, r @ Ci @ r


def check():
    """A(z) from two neighbouring light rays followed through the stretching space, against the formula."""
    def ray(th, Ne, b):
        g = np.linspace(Ne, 0, 20001)
        w = np.exp(-g) * np.sqrt(np.cos(th) ** 2 * np.exp(-2 * b(g)) + np.sin(th) ** 2 * np.exp(b(g)))
        f = np.exp(-2 * g) / w / E(np.exp(-g) - 1)
        tr = lambda v: np.sum(.5 * (v[1:] + v[:-1]) * np.diff(g))
        return np.array([tr(np.sin(th) * np.exp(b(g)) * f), tr(np.cos(th) * np.exp(-2 * b(g)) * f)])

    def dl(s, zon, cth, z, e=1e-4):
        b = lambda N: s * np.maximum(N, -np.log(1 + zon))
        th, N = np.arccos(cth), np.linspace(0, -np.log(1 + z) * 1.05, 40001)
        Ne = np.interp(1 + z, np.exp(-N) * np.sqrt(cth ** 2 * np.exp(-2 * b(N)) + (1 - cth ** 2) * np.exp(b(N))), N)
        scale = np.exp(Ne) * np.array([np.exp(-b(Ne) / 2), np.exp(b(Ne))])
        d = (ray(th + e, Ne, b) - ray(th - e, Ne, b)) / (2 * e) * scale
        p = np.array([np.sin(th) * np.exp(b(Ne) / 2), cth * np.exp(-b(Ne))])
        p /= np.hypot(*p)
        return (1 + z) ** 2 * np.sqrt(np.hypot(*(d - p * (p @ d))) * ray(th, Ne, b)[0] * scale[0] / np.sin(th))

    P = lambda c: .5 * (3 * c * c - 1)
    for zon, z in ((2., .05), (2., .5), (.3, .2), (.3, 1.), (1., 1.5)):
        a = 5 * np.log10(dl(1e-3, zon, .9, z) / dl(1e-3, zon, .2, z)) / (P(.9) - P(.2)) / 1e-3
        b = amplitude(lambda q: np.log(1 + np.minimum(q, zon)), np.array([z]))[0]
        print(f"onset z = {zon}, source z = {z}: light rays {a:.4f}, formula {b:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    if ap.parse_args().check:
        check()
        raise SystemExit
    z, y, P2, Ci = load()
    base = fit(y, Ci)[2]
    a = fit(y, Ci, P2)
    print(f"{len(z)} supernovae. Constant amplitude: {a[0]:+.4f} +- {a[1]:.4f} mag, chi2 gain {base - a[2]:.1f}")
    print("\n1. Stretch that starts at redshift z_on and stays")
    print("  z_on    dH/H along the axis    chi2 gain    CMB quadrupole it causes (observed: about 10 uK)")
    out = dict(constant=[float(v) for v in a[:2]], late=[], relaxing=[])
    for zon in (.02, .05, .1, .2, .3, .5, 1., 2.):
        s, e, c = fit(y, Ci, amplitude(lambda q: np.log(1 + np.minimum(q, zon)), z) * P2)
        print(f"  {zon:4.2f}    {s:+.4f} +- {e:.4f}       {base - c:4.1f}         {abs(T0 * s * np.log(1 + zon)):8,.0f} uK")
        out["late"].append([zon, s, e, base - c, abs(T0 * s * np.log(1 + zon)), T0 * e * np.log(1 + zon)])
    print("\n2. Stretch that grows and then relaxes back exactly (greatest strain at z1): no CMB quadrupole")
    print("  z1      dH/H today             chi2 gain    predicted A at z = 0.05, 0.5, 1.0, 1.5 [mag]   cancellation needed")
    for z1 in (.1, .2, .3, .5, 1.):
        L = np.log(1 + z1)
        D = lambda q: np.maximum(0, np.minimum(np.log(1 + q), 2 * L - np.log(1 + q)))
        s, e, c = fit(y, Ci, amplitude(D, z) * P2)
        p = s * amplitude(D, np.array([.05, .5, 1., 1.5]))
        print(f"  {z1:4.2f}    {s:+.4f} +- {e:.4f}       {base - c:4.1f}         " + "  ".join(f"{v:+.4f}" for v in p)
              + f"             1 part in {T0 * abs(s) * L / 10:,.0f}")
        q = np.linspace(.02, 2., 100)
        out["relaxing"].append(dict(z1=z1, s=s, err=e, gain=base - c, z=q.tolist(), A=(s * amplitude(D, q)).tolist()))
    os.makedirs("results_v9.2", exist_ok=True)
    json.dump(out, open("results_v9.2/expF.json", "w"), indent=1)
