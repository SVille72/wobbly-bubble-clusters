# -*- coding: utf-8 -*-
"""
Module I, Experiment B (v5): limit on the elastic law, and the kill test against free dark energy (w0, wa)

    pip install numpy pandas scipy camb
    python v9_expB_elastic_vs_w0wa-v5.py          # several minutes; downloads its own data

Data, identical for every model
  supernovae  Pantheon+ (z > 0.01, no Cepheid calibrators), then DES 5-year with the Dovekie calibration;
              full covariance, free zero point
  DESI DR2    the 13 official numbers, each used once, with their official covariance
  CMB         theta_*, omega_b, omega_b + omega_c with covariance (DESI DR2 paper, appendix A)
Kill rule set in v9.1: the elastic law fails if free (w0, wa) beats it by delta chi2 > 12.
New against v4: no DESI number is used twice, S8 is evaluated at each model's own best fit, distances and
sound horizon come from CAMB, and the kill rule is computed. Results go to results_v9.2/expB.json.
"""
import json
import os
import urllib.parse
import urllib.request

import camb
import numpy as np
import pandas as pd
from camb.dark_energy import DarkEnergyPPF
from scipy.optimize import minimize

C = 299792.458
GH = "https://raw.githubusercontent.com/"
P = GH + "PantheonPlusSH0ES/DataRelease/main/Pantheon+_Data/4_DISTANCES_AND_COVAR/"
D = GH + "des-science/DES-SN5YR/main/4_DISTANCES_COVMAT/"
B = GH + "CobayaSampler/bao_data/master/desi_bao_dr2/"
MEAN, COV = "desi_gaussian_bao_ALL_GCcomb_mean.txt", "desi_gaussian_bao_ALL_GCcomb_cov.txt"
CMB = np.array([0.0104110, 0.02223, 0.14208])
CMB_I = np.linalg.inv(1e-9 * np.array([[.006621, .12444, -1.1929], [.12444, 21.344, -94.001], [-1.1929, -94.001, 1488.4]]))
AG, ZS = np.geomspace(1e-4, 1, 400), np.linspace(.005, 2.4, 600)
GRID = np.array([0, .02, .04, .06, .08, .1, .12, .14, .16, .18])


def get(base, name):
    os.makedirs("review_data", exist_ok=True)
    path = os.path.join("review_data", name)
    if not os.path.exists(path):
        urllib.request.urlretrieve(base + urllib.parse.quote(name), path)
    return path


class Data:
    def __init__(self, sn):
        if sn == "Pantheon+":
            t = pd.read_csv(get(P, "Pantheon+SH0ES.dat"), sep=r"\s+")
            use = ((t.zHD > .01) & (t.IS_CALIBRATOR == 0)).values
            with open(get(P, "Pantheon+SH0ES_STAT+SYS.cov")) as f:
                n = int(f.readline())
                cov = np.loadtxt(f).reshape(n, n)
            self.I, self.y = np.linalg.inv(cov[np.ix_(use, use)]), t.m_b_corr.values[use]
        else:
            t = pd.read_csv(get(D, "DES-Dovekie_HD.csv"), comment="#", sep=r"\s+")
            f = np.load(get(D, "STAT+SYS.npz"))                  # inverse covariance, upper triangle
            n = int(f[f.files[0]][0])
            I = np.zeros((n, n))
            I[np.triu_indices(n)] = f[f.files[1]]
            self.I, use, self.y = I + np.triu(I, 1).T, np.ones(n, bool), t.MU.values
        self.z, self.zh = t.zHD.values[use], t.zHEL.values[use]
        self.i1 = self.I.sum(0)
        rows = [r.split() for r in open(get(B, MEAN)) if not r.startswith("#")]
        self.bz, self.bv = np.array([float(r[0]) for r in rows]), np.array([float(r[1]) for r in rows])
        self.bk, self.bi = [r[2][:2] for r in rows], np.linalg.inv(np.loadtxt(get(B, COV)))
        print(f"\n=== {sn}: {len(self.z)} supernovae, {len(rows)} DESI numbers")


def cosmology(H0, om, ob, de):
    p = camb.CAMBparams()
    p.set_cosmology(H0=H0, ombh2=ob, omch2=om - ob, mnu=.06, tau=.0544)
    if de[0] == "elastic" and de[1] > 0:
        d = DarkEnergyPPF()
        d.set_w_a_table(AG, -1 + (2 / 3) * AG / (1 / de[1] - AG))
        p.DarkEnergy = d
    if de[0] == "w0wa":
        p.set_dark_energy(w=de[1], wa=de[2], dark_energy_model="ppf")
    return p


def chi2(x, de, d):
    H0, om, ob = x
    if not (50 < H0 < 90 and .1 < om < .2 and .019 < ob < .026):
        return 1e9
    r = camb.get_background(cosmology(H0, om, ob, de))
    q = r.get_derived_params()
    th = []
    for z, k in zip(d.bz, d.bk):
        M, H = r.comoving_radial_distance(z), C / r.hubble_parameter(z)
        th.append({"DM": M, "DH": H, "DV": (z * M * M * H) ** (1 / 3)}[k] / q["rdrag"])
    e, c = d.bv - th, np.array([q["thetastar"] / 100, ob, om]) - CMB
    y = d.y - 5 * np.log10((1 + d.zh) * np.interp(d.z, ZS, r.comoving_radial_distance(ZS))) - 25
    return e @ d.bi @ e + c @ CMB_I @ c + y @ d.I @ y - (d.i1 @ y) ** 2 / d.i1.sum()


def best(f, x0):
    return minimize(f, x0, method="Nelder-Mead", options=dict(xatol=1e-5, fatol=5e-3, maxiter=1500, adaptive=True))


def fit(model, d):
    start = [67.6, .1405, .0223]
    if model == "LCDM":
        return best(lambda x: chi2(x, ("elastic", 0), d), start)
    if model == "elastic":
        return best(lambda x: chi2(x[:3], ("elastic", x[3]), d) if 0 <= x[3] < .5 else 1e9, start + [.07])
    return best(lambda x: chi2(x[:3], ("w0wa", x[3], x[4]), d) if -2 < x[3] < 0 and -3 < x[4] < 2 and x[3] + x[4] < 0 else 1e9,
                start + [-.85, -.5])


def s8(x, de):
    p = cosmology(*x[:3], de)
    p.InitPower.set_params(As=2.1e-9, ns=.9649)
    p.set_matter_power(redshifts=[0.], kmax=3.)
    r = camb.get_results(p)
    return float(r.get_sigma8_0() * ((r.get_Omega("cdm") + r.get_Omega("baryon") + r.get_Omega("nu")) / .3) ** .5)


if __name__ == "__main__":
    out = {}
    for sn in ("Pantheon+", "DES 5-year"):
        d, o = Data(sn), {}
        for m in ("LCDM", "elastic", "w0wa"):
            r = fit(m, d)
            de = {"LCDM": ("elastic", 0), "elastic": ("elastic", r.x[-1]), "w0wa": ("w0wa", *r.x[-2:])}[m]
            o[m] = dict(chi2=float(r.fun), x=[float(v) for v in r.x], H0=float(r.x[0]), S8=s8(r.x, de))
            extra = {"LCDM": "", "elastic": f"1/a0 = {r.x[-1]:.3f} (a0 = {1 / max(r.x[-1], 1e-9):.1f})",
                     "w0wa": f"w0 = {r.x[-2]:.2f}, wa = {r.x[-1]:.2f}"}[m]
            print(f"{m:8s} chi2 = {r.fun:8.2f} ({r.fun - o['LCDM']['chi2']:+.2f})  H0 = {r.x[0]:.2f}  S8 = {o[m]['S8']:.3f}  {extra}")
        prof = np.array([best(lambda x: chi2(x, ("elastic", g), d), o["elastic"]["x"][:3]).fun for g in GRID]) - o["elastic"]["chi2"]
        fine = np.linspace(0, GRID[-1], 3601)
        p = np.interp(fine, GRID, prof) if len(GRID) < 4 else np.polyval(np.polyfit(GRID, prof, 5), fine)
        up = fine[np.where((fine > o["elastic"]["x"][3]) & (p < 2.71))[0][-1]]
        gap = o["elastic"]["chi2"] - o["w0wa"]["chi2"]
        o.update(grid=GRID.tolist(), profile=prof.tolist(), a0_limit=float(1 / up), gap=float(gap))
        print("profile, chi2 above the best fit:", " ".join(f"{g:.2f}:{v:.2f}" for g, v in zip(GRID, prof)))
        print(f"95% limit (one-sided, delta chi2 = 2.71): 1/a0 < {up:.4f}, a0 > {1 / up:.1f}")
        print(f"KILL RULE: free (w0, wa) beats the elastic law by {gap:.1f}; threshold 12 -> "
              + ("the elastic law FAILS" if gap > 12 else "the elastic law survives"))
        out[sn] = o
    os.makedirs("results_v9.2", exist_ok=True)
    json.dump(out, open("results_v9.2/expB.json", "w"), indent=1)
