# -*- coding: utf-8 -*-
"""
Wobbly-Bubble-Clusters: Experiment 2c
Elastic Tension Formula Fit to Pantheon+ SH0ES (N=1590) Without Dark Energy Lambda
"""

import os
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.integrate import quad
from scipy.optimize import minimize

repo_url = "https://github.com/PantheonPlusSH0ES/DataRelease.git"
if not os.path.exists("DataRelease"):
    os.system(f"git clone --depth 1 {repo_url}")

file_path = "DataRelease/Pantheon+_Data/4_DISTANCES_AND_COVAR/Pantheon+SH0ES.dat"
cov_path = "DataRelease/Pantheon+_Data/4_DISTANCES_AND_COVAR/Pantheon+SH0ES_STAT+SYS.cov"

df_full = pd.read_csv(file_path, sep=r'\s+')
with open(cov_path, 'r') as f:
    n_tot = int(f.readline().strip())
    cov_full = np.loadtxt(f).reshape((n_tot, n_tot))

mask = (df_full['zHD'] > 0.01).values
sub = df_full[mask]
cov_sub = cov_full[np.ix_(mask, mask)]

z_obs = sub['zHD'].values
mu_obs = sub['MU_SH0ES'].values
c_fac = cho_factor(cov_sub)
c = 299792.458

def wobbly_mu(z_arr, H0, Omega_el, a0):
    Omega_m = 0.30
    d_L = []
    for z_val in z_arr:
        def integrand(zp):
            a = 1.0 / (1.0 + zp)
            el_term = Omega_el * ((a - a0) / (1.0 - a0))**2
            E2 = Omega_m * (1.0 + zp)**3 + el_term
            return 1.0 / np.sqrt(max(E2, 1e-6))
        integral, _ = quad(integrand, 0, z_val, limit=50)
        d_L.append((c / H0) * (1.0 + z_val) * integral)
    return 5.0 * np.log10(np.array(d_L)) + 25.0

def chi2_wobbly(params):
    H0, Omega_el, a0 = params
    if not (65 < H0 < 80 and 0.1 < Omega_el < 1.5 and 1.05 < a0 < 10.0):
        return 1e12
    mu_model = wobbly_mu(z_obs, H0, Omega_el, a0)
    diff = mu_obs - mu_model
    return diff.T @ cho_solve(c_fac, diff)

def chi2_lcdm(params):
    H0, Omega_L = params
    if not (65 < H0 < 80 and 0.1 < Omega_L < 1.2):
        return 1e12
    d_L = [
        ((c / H0) * (1.0 + zv) * quad(lambda zp: 1.0 / np.sqrt(0.3*(1+zp)**3 + Omega_L), 0, zv)[0])
        for zv in z_obs
    ]
    diff = mu_obs - (5.0 * np.log10(np.array(d_L)) + 25.0)
    return diff.T @ cho_solve(c_fac, diff)

print("Optimizing classical Lambda-CDM model...")
res_lcdm = minimize(chi2_lcdm, [73.0, 0.70], method='Nelder-Mead')

print("Optimizing Wobbly-Bubble elasticity model (may take ~10-15 seconds)...")
res_wobbly = minimize(chi2_wobbly, [73.2, 0.68, 2.5], method='Nelder-Mead', options={'maxiter': 200})

H0_w, Oel_w, a0_w = res_wobbly.x
print("\n--- FIT RESULTS (1590 SUPERNOVAE, STAT+SYS) ---")
print(f"Classical Lambda-CDM:     Chi2 = {res_lcdm.fun:.2f} | H0 = {res_lcdm.x[0]:.2f}, Omega_Lambda = {res_lcdm.x[1]:.3f}")
print(f"Wobbly-Bubble Elasticity: Chi2 = {res_wobbly.fun:.2f} | H0 = {H0_w:.2f}, Omega_el = {Oel_w:.3f}, Equilibrium Radius a0 = {a0_w:.2f}x current size")
print(f"Difference in goodness-of-fit (Delta Chi2): {res_wobbly.fun - res_lcdm.fun:+.2f}")
