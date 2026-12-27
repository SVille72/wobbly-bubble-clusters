# -*- coding: utf-8 -*-
"""
Wobbly-Bubble-Clusters: Experiment 2b
Corrected Radial H0(z) Profile Using Exact Cosmological Integral & Full Covariance
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.linalg import cho_factor, cho_solve
from scipy.integrate import quad

repo_url = "https://github.com/PantheonPlusSH0ES/DataRelease.git"
if not os.path.exists("DataRelease"):
    os.system(f"git clone --depth 1 {repo_url}")

file_path = "DataRelease/Pantheon+_Data/4_DISTANCES_AND_COVAR/Pantheon+SH0ES.dat"
cov_path = "DataRelease/Pantheon+_Data/4_DISTANCES_AND_COVAR/Pantheon+SH0ES_STAT+SYS.cov"

df_full = pd.read_csv(file_path, sep=r'\s+')
with open(cov_path, 'r') as f:
    n_tot = int(f.readline().strip())
    cov_full = np.loadtxt(f).reshape((n_tot, n_tot))

c = 299792.458
def exact_mu_70(z_arr):
    d_L = []
    for z_val in z_arr:
        integral, _ = quad(lambda zp: 1.0 / np.sqrt(0.3 * (1 + zp)**3 + 0.7), 0, z_val)
        d_L.append((c / 70.0) * (1 + z_val) * integral)
    return 5 * np.log10(np.array(d_L)) + 25

zones = [
    (0.01, 0.035),
    (0.035, 0.08),
    (0.08, 0.20),
    (0.20, 0.45),
    (0.45, 2.30)
]

z_means, H0_values, H0_errors = [], [], []

print("--- CORRECTED BUBBLE PROFILE (Exact Integral vs. Pantheon+) ---")
for z_min, z_max in zones:
    mask = ((df_full['zHD'] >= z_min) & (df_full['zHD'] < z_max)).values
    sub = df_full[mask]
    cov_sub = cov_full[np.ix_(mask, mask)]

    z = sub['zHD'].values
    mu_obs = sub['MU_SH0ES'].values
    delta_mu = mu_obs - exact_mu_70(z)

    ones = np.ones((len(z), 1))
    c_fac = cho_factor(cov_sub)
    var_mean = 1.0 / (ones.T @ cho_solve(c_fac, ones))[0, 0]
    mean_dmu = var_mean * (ones.T @ cho_solve(c_fac, delta_mu))[0]
    err_dmu = np.sqrt(var_mean)

    H0_eff = 70.0 * (10 ** (-mean_dmu / 5.0))
    H0_err = H0_eff * (np.log(10) / 5.0) * err_dmu

    z_means.append(np.median(z))
    H0_values.append(H0_eff)
    H0_errors.append(H0_err)
    print(f"z = {z_min:5.3f} - {z_max:5.3f} (median z={np.median(z):.3f}) -> H0_eff = {H0_eff:.2f} +/- {H0_err:.2f} km/s/Mpc")

plt.figure(figsize=(10, 5))
plt.errorbar(z_means, H0_values, yerr=H0_errors, fmt='o-', color='crimson', ecolor='black',
             capsize=5, linewidth=2, markersize=8, label='Corrected local H0(z)')
plt.axhline(73.04, color='gray', linestyle='--', label='SH0ES average (73.04)')
plt.axhline(67.4, color='navy', linestyle=':', label='Planck CMB value (67.4)')
plt.xscale('log')
plt.ylim(66, 76)
plt.xlabel("Redshift z (Distance from bubble center toward boundary, log scale)")
plt.ylabel('Effective H0(z) [km/s/Mpc]')
plt.title('Wobbly-Bubble Test (Exact Integral): Does distance dependence remain?')
plt.grid(True, which="both", linestyle='--', alpha=0.5)
plt.legend()
plt.show()
