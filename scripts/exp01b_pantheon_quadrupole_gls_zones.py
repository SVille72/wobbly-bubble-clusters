# -*- coding: utf-8 -*-
"""
Wobbly-Bubble-Clusters: Experiment 1b
Pantheon+ SH0ES Quadrupole Fit (Full STAT+SYS Covariance Matrix GLS) & Redshift Zone Stability
"""

import os
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import curve_fit

# 1. Fetch official Pantheon+ SH0ES dataset if not already present
repo_url = "https://github.com/PantheonPlusSH0ES/DataRelease.git"
if not os.path.exists("DataRelease"):
    os.system(f"git clone --depth 1 {repo_url}")

file_path = "DataRelease/Pantheon+_Data/4_DISTANCES_AND_COVAR/Pantheon+SH0ES.dat"
cov_path = "DataRelease/Pantheon+_Data/4_DISTANCES_AND_COVAR/Pantheon+SH0ES_STAT+SYS.cov"

df_full = pd.read_csv(file_path, sep=r'\s+')
mask = (df_full['zHD'] > 0.01).values
df_sub = df_full[mask].copy()

# 2. Load the 1701x1701 covariance matrix of systematic and statistical errors
with open(cov_path, 'r') as f:
    n_tot = int(f.readline().strip())
    cov_flat = np.loadtxt(f)

cov_full = cov_flat.reshape((n_tot, n_tot))
cov_sub = cov_full[np.ix_(mask, mask)]

# 3. Calculate distance residual from flat baseline model
c = 299792.458
H0, q0 = 70.0, -0.55
z = df_sub['zHD'].values
d_L = (c * z / H0) * (1 + 0.5 * (1 - q0) * z)
residual = df_sub['MU_SH0ES'].values - (5 * np.log10(d_L) + 25)
df_sub['residual'] = residual

# 4. Build the spherical harmonics matrix X (Monopole + l=2 quadrupoles)
ra = np.radians(df_sub['RA'].values)
dec = np.radians(df_sub['DEC'].values)
th = np.pi / 2 - dec
ph = ra

X = np.column_stack([
    np.ones_like(th),
    0.5 * (3 * np.cos(th)**2 - 1),
    np.sin(th) * np.cos(th) * np.cos(ph),
    np.sin(th) * np.cos(th) * np.sin(ph),
    np.sin(th)**2 * np.cos(2 * ph),
    np.sin(th)**2 * np.sin(2 * ph)
])

# 5. Generalized Least Squares fit (GLS) using covariance matrix
c_fac = cho_factor(cov_sub)
C_inv_X = cho_solve(c_fac, X)
C_inv_y = cho_solve(c_fac, residual)

param_cov = np.linalg.inv(X.T @ C_inv_X)
popt_gls = param_cov @ (X.T @ C_inv_y)
perr_gls = np.sqrt(np.diag(param_cov))

print("--- RIGOROUS FIT: STAT+SYS COVARIANCE MATRIX (l=2) ---")
names = [
    'Monopole (A0)', 'Quadrupole Y20', 'Quadrupole Y21c',
    'Quadrupole Y21s', 'Quadrupole Y22c', 'Quadrupole Y22s'
]
for name, val, err in zip(names, popt_gls, perr_gls):
    sigma = abs(val) / err
    print(f"{name:20s}: {val:+.4f} +/- {err:.4f} (Sigma: {sigma:.2f} sigma)")

# 6. Test mid-universe (z = 0.1 - 0.5) with rigorous GLS fit
mask_mid = ((df_full['zHD'] >= 0.1) & (df_full['zHD'] < 0.5)).values
cov_mid = cov_full[np.ix_(mask_mid, mask_mid)]
res_mid = residual[df_sub['zHD'].between(0.1, 0.5, inclusive='left').values]
X_mid = X[df_sub['zHD'].between(0.1, 0.5, inclusive='left').values]

c_fac_mid = cho_factor(cov_mid)
param_cov_mid = np.linalg.inv(X_mid.T @ cho_solve(c_fac_mid, X_mid))
popt_mid = param_cov_mid @ (X_mid.T @ cho_solve(c_fac_mid, res_mid))
perr_mid = np.sqrt(np.diag(param_cov_mid))

print(f"\nMid Universe (z = 0.1 - 0.5) Y21c with rigorous fit: {popt_mid[2]:+.4f} +/- {perr_mid[2]:.4f} ({abs(popt_mid[2])/perr_mid[2]:.2f} sigma)")

# 7. Test stability across distance zones (WLS diagnostic)
def wobble_model(coords, A0, A20, A21c, A21s, A22c, A22s):
    th_m, ph_m = coords
    Y20 = 0.5 * (3 * np.cos(th_m)**2 - 1)
    Y21c = np.sin(th_m) * np.cos(th_m) * np.cos(ph_m)
    Y21s = np.sin(th_m) * np.cos(th_m) * np.sin(ph_m)
    Y22c = np.sin(th_m)**2 * np.cos(2 * ph_m)
    Y22s = np.sin(th_m)**2 * np.sin(2 * ph_m)
    return A0 + A20*Y20 + A21c*Y21c + A21s*Y21s + A22c*Y22c + A22s*Y22s

zones = [
    (0.01, 0.1, "Near Universe (z = 0.01 - 0.1)"),
    (0.1, 0.5,  "Mid Universe (z = 0.1 - 0.5)"),
    (0.5, 2.5,  "Distant Universe / Bubble Boundary (z > 0.5)")
]

print("\n--- DISTANCE TEST: DOES BUBBLE OSCILLATION (Y21c) PERSIST? ---")
for z_min, z_max, desc in zones:
    subset = df_sub[(df_sub['zHD'] >= z_min) & (df_sub['zHD'] < z_max)]
    ra_sub = np.radians(subset['RA'].values)
    dec_sub = np.radians(subset['DEC'].values)
    th_sub = np.pi / 2 - dec_sub

    popt_sub, pcov_sub = curve_fit(
        wobble_model, (th_sub, ra_sub), subset['residual'].values,
        sigma=subset['MU_SH0ES_ERR_DIAG'].values
    )
    perr_sub = np.sqrt(np.diag(pcov_sub))
    y21c_val, y21c_err = popt_sub[2], perr_sub[2]
    print(f"{desc:42s} | N = {len(subset):4d} | Y21c = {y21c_val:+.4f} +/- {y21c_err:.4f} ({abs(y21c_val)/y21c_err:.2f} sigma)")
