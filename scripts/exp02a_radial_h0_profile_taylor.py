# -*- coding: utf-8 -*-
"""
Wobbly-Bubble-Clusters: Experiment 2a
Preliminary Radial H0(z) Profile Using Second-Order Taylor Approximation
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.linalg import cho_factor, cho_solve

repo_url = "https://github.com/PantheonPlusSH0ES/DataRelease.git"
if not os.path.exists("DataRelease"):
    os.system(f"git clone --depth 1 {repo_url}")

file_path = "DataRelease/Pantheon+_Data/4_DISTANCES_AND_COVAR/Pantheon+SH0ES.dat"
cov_path = "DataRelease/Pantheon+_Data/4_DISTANCES_AND_COVAR/Pantheon+SH0ES_STAT+SYS.cov"

df_full = pd.read_csv(file_path, sep=r'\s+')
with open(cov_path, 'r') as f:
    n_tot = int(f.readline().strip())
    cov_full = np.loadtxt(f).reshape((n_tot, n_tot))

zones = [
    (0.01, 0.035),
    (0.035, 0.08),
    (0.08, 0.20),
    (0.20, 0.45),
    (0.45, 2.30)
]

c = 299792.458
q0 = -0.55

z_means, H0_values, H0_errors = [], [], []

print("--- RADIAL TENSION PROFILE OF THE BUBBLE (Taylor Approximation) ---")
for z_min, z_max in zones:
    mask = ((df_full['zHD'] >= z_min) & (df_full['zHD'] < z_max)).values
    sub = df_full[mask]
    cov_sub = cov_full[np.ix_(mask, mask)]

    z = sub['zHD'].values
    mu_obs = sub['MU_SH0ES'].values

    d_L_70 = (c * z / 70.0) * (1 + 0.5 * (1 - q0) * z)
    mu_70 = 5 * np.log10(d_L_70) + 25
    delta_mu = mu_obs - mu_70

    ones = np.ones((len(z), 1))
    c_fac = cho_factor(cov_sub)
    C_inv_1 = cho_solve(c_fac, ones)
    var_mean = 1.0 / (ones.T @ C_inv_1)[0, 0]
    mean_dmu = var_mean * (ones.T @ cho_solve(c_fac, delta_mu))[0]
    err_dmu = np.sqrt(var_mean)

    H0_eff = 70.0 * (10 ** (-mean_dmu / 5.0))
    H0_err = H0_eff * (np.log(10) / 5.0) * err_dmu

    z_means.append(np.median(z))
    H0_values.append(H0_eff)
    H0_errors.append(H0_err)

    print(f"z = {z_min:5.3f} - {z_max:5.3f} (N={len(z):3d}, median z={np.median(z):.3f}) -> H0_eff = {H0_eff:.2f} +/- {H0_err:.2f} km/s/Mpc")

plt.figure(figsize=(10, 5))
plt.errorbar(z_means, H0_values, yerr=H0_errors, fmt='o-', color='crimson', ecolor='black',
             capsize=5, linewidth=2, markersize=8, label='Measured local H0(z) (Pantheon+ STAT+SYS)')
plt.axhline(73.04, color='gray', linestyle='--', label='SH0ES average (73.04)')
plt.axhline(67.4, color='navy', linestyle=':', label='Planck CMB value (67.4)')

plt.xscale('log')
plt.xlabel('Redshift z (Distance from bubble center toward boundary, log scale)')
plt.ylabel('Effective expansion rate H0(z) [km/s/Mpc]')
plt.title('Wobbly-Bubble Test: Does the expansion rate vary with distance?')
plt.grid(True, which="both", linestyle='--', alpha=0.5)
plt.legend()
plt.show()
