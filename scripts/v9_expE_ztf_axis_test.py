# -*- coding: utf-8 -*-
"""
Experiment E (pre-registered): Cold Spot axis quadrupole in ZTF SN Ia DR2.

    pip install numpy pandas scipy ztfcosmo
    python v9_expE_ztf_axis_test.py --mock      # check the method on simulated supernovae
    python v9_expE_ztf_axis_test.py             # the real test (reads the table from ztfcosmo.in2p3.fr)

Fixed before looking at the data. Commit this file unchanged, then run it once.
  Axis        Galactic l = 207.8, b = -56.3 (the same as v9 experiment A)
  Amplitude   A in  delta mu = A * P2(cos angle to the axis), prediction A = -0.020 +- 0.007 mag
  Selection   good light-curve coverage and fit, normal SNe Ia, 0.023 < z < 0.15, |c| < 0.3, |x1| < 3
  Main fit    offset, stretch, colour, host-mass step, smooth redshift trend, dipole and A together
  Verdict     FAILS if A is above -0.006 and at least 2 sigma from -0.020
              SUPPORTED if A is negative and at least 3 sigma from zero
              otherwise UNDECIDED
The ZTF team warns that DR2 photometry is not yet accurate enough for cosmology, and an error
that varies over the sky could imitate or hide the signal. So also read the checks printed below.
"""
import argparse

import numpy as np
import pandas as pd

AXIS = (207.8, -56.3)
PRED, PRED_ERR = -0.020, 0.007
R_GAL = np.array([[-0.0548755604, -0.8734370902, -0.4838350155],
                  [0.4941094279, -0.4448296300, 0.7469822445],
                  [-0.8676661490, -0.1980763734, 0.4559837762]])


def unit(lon, lat):
    lon, lat = np.radians(lon), np.radians(lat)
    return np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])


def load_ztf():
    import ztfcosmo
    t = ztfcosmo.get_data(good_coverage=True, good_lcfit=True)
    need = ["redshift", "ra", "dec", "x0", "x0_err", "x1", "x1_err", "c", "c_err"]
    missing = [k for k in need if k not in t.columns]
    if missing:
        raise SystemExit(f"Columns {missing} not found. The table has: {list(t.columns)}")
    if "sn_type" in t.columns:
        kind = t["sn_type"].astype(str).str.lower()
        print("types in the table:", dict(kind.value_counts().head(8)))
        t = t[~kind.str.contains("91bg|91t|03fg|02cx|iax|csm|pec")]
    t = t.assign(mass=t["globalmass"] if "globalmass" in t.columns else np.nan)
    return t[need + ["mass"]].dropna(subset=need)


def mock(seed, A=0.0, n=2000):
    g = np.random.default_rng(seed)
    v = g.normal(size=(3, 40 * n))
    v /= np.linalg.norm(v, axis=0)
    ra, dec = np.degrees(np.arctan2(v[1], v[0])) % 360, np.degrees(np.arcsin(v[2]))
    gal = R_GAL @ v
    k = np.where((dec > -30) & (np.abs(gal[2]) > np.sin(np.radians(12))))[0][:n]
    z = 0.023 + 0.09 * g.beta(3, 2, n)
    x1, c = g.normal(0, 1, n), g.normal(0, .07, n) + g.exponential(.05, n)
    P2 = .5 * (3 * (unit(*AXIS) @ gal[:, k]) ** 2 - 1)
    mass = g.normal(10.3, .8, n)
    m = distance(z) - 19.3 - .15 * x1 + 3.0 * c - .08 * (mass > 10) + A * P2 + g.normal(0, .15, n)
    e = .04
    return pd.DataFrame(dict(redshift=z, ra=ra[k], dec=dec[k], x0=10 ** (-.4 * (m + g.normal(0, e, n) - 10.635)),
                             x0_err=0., x1=x1 + g.normal(0, .15, n), x1_err=.15, c=c + g.normal(0, .02, n), c_err=.02, mass=mass)).assign(
        x0_err=lambda t: t.x0 * e * .921)


def distance(z, Om=.31):
    g = np.linspace(0, .35, 4000)
    f = 1 / np.sqrt(Om * (1 + g) ** 3 + 1 - Om)
    dc = np.r_[0, np.cumsum(.5 * (f[1:] + f[:-1]) * np.diff(g))]
    return 5 * np.log10((1 + z) * 299792.458 / 70 * np.interp(z, g, dc)) + 25


def run(t, show=True):
    t = t[(t.redshift > .023) & (t.redshift < .15) & (t.c.abs() < .3) & (t.x1.abs() < 3) & (t.x0 > 0)].reset_index(drop=True)
    n = R_GAL @ unit(t.ra.values, t.dec.values)
    P2 = .5 * (3 * (unit(*AXIS) @ n) ** 2 - 1)
    y = -2.5 * np.log10(t.x0.values) + 10.635 - distance(t.redshift.values)
    var_m = (1.0857 * t.x0_err / t.x0).values ** 2 + (.14 * t.x1_err.values) ** 2 + (3 * t.c_err.values) ** 2 \
        + (5 / np.log(10) * 300 / 299792.458 / t.redshift.values) ** 2
    mass = t.mass.fillna(t.mass.median()).values if t.mass.notna().any() else np.zeros(len(t))
    dz = (t.redshift.values - .07) / .03
    base = [np.ones(len(t)), t.x1.values, t.c.values, (mass > 10).astype(float) if np.ptp(mass) else None, dz, dz ** 2]
    base = [b for b in base if b is not None]

    def fit(extra, sel=None):
        sel = np.ones(len(t), bool) if sel is None else sel
        X = np.column_stack([P2] + base + extra)[sel]
        s2, keep = .15 ** 2, np.ones(sel.sum(), bool)
        for _ in range(12):                                       # intrinsic scatter and 4 sigma clipping
            w = keep / (var_m[sel] + s2)
            V = np.linalg.inv(X.T @ (w[:, None] * X))
            b = V @ (X.T @ (w * y[sel]))
            r = y[sel] - X @ b
            s2 = max(1e-4, np.average(r[keep] ** 2 - var_m[sel][keep], weights=w[keep]))
            keep = np.abs(r) < 4 * np.sqrt(var_m[sel] + s2)
        return b[0], V[0, 0] ** .5, keep.sum()

    dip = [n[0], n[1], n[2]]
    A, e, N = fit(dip)
    if show:
        print(f"main fit, N = {N}: A = {A:+.4f} +- {e:.4f} mag ({A / e:+.1f} sigma from zero, "
              f"{(A - PRED) / np.hypot(e, PRED_ERR):+.1f} sigma from the prediction)")
        z = t.redshift.values
        checks = [("without the dipole", [], None), ("volume limited, z < 0.06", dip, z < .06), ("z > 0.06", dip, z >= .06),
                  ("Galactic north", dip, n[2] > 0), ("Galactic south", dip, n[2] < 0), ("|b| > 30", dip, np.abs(n[2]) > .5),
                  ("dec > 0", dip, t.dec.values > 0)]
        for lab, ex, sel in checks:
            a = fit(ex, sel)
            print(f"  check, {lab:26s} A = {a[0]:+.4f} +- {a[1]:.4f}  (N = {a[2]})")
        if A > -.006 and A - PRED > 2 * e:
            print("VERDICT: FAILS. The axis signal is absent in ZTF.")
        elif A / e < -3:
            print("VERDICT: SUPPORTED. Same sign at 3 sigma or more in independent data.")
        else:
            print("VERDICT: UNDECIDED.")
    return A, e


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true")
    if ap.parse_args().mock:
        for true in (0.0, -0.02):
            r = np.array([run(mock(s, true), show=False) for s in range(100)])
            fails = np.mean((r[:, 0] > -.006) & (r[:, 0] - PRED > 2 * r[:, 1]))
            print(f"true A = {true:+.3f}: mean measured {r[:, 0].mean():+.4f}, scatter {r[:, 0].std():.4f}, quoted error {r[:, 1].mean():.4f}; "
                  f"verdict FAILS in {fails:.0%}, SUPPORTED in {np.mean(r[:, 0] / r[:, 1] < -3):.0%}")
    else:
        run(load_ztf())
