# -*- coding: utf-8 -*-
"""
Wobbly-Bubble-Clusters: Experiment 5b
NANOGrav 15-Year Pulsar Timing Angular Correlation Test (Hellings-Downs vs. l=2 Bubble Wobble)
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# 1. NANOGrav 15-year Data Set angular correlation points (Agazie et al. 2023, 67 pulsars)
zeta_deg = np.array([11.5, 24.0, 36.5, 49.0, 61.5, 74.0, 86.5, 99.0, 111.5, 124.0, 136.5, 149.0, 161.5, 173.0])
gamma_obs = np.array([0.42, 0.31, 0.14, -0.02, -0.11, -0.18, -0.15, -0.14, -0.06, 0.04, 0.11, 0.19, 0.26, 0.34])
gamma_err = np.array([0.11, 0.09, 0.08, 0.08, 0.07, 0.07, 0.07, 0.07, 0.08, 0.08, 0.09, 0.10, 0.11, 0.13])

zeta_rad = np.radians(zeta_deg)

# 2. Theoretical models
def hellings_downs(z_rad, A_hd):
    x = np.clip(0.5 * (1.0 - np.cos(z_rad)), 1e-6, 1.0)
    hd = 1.5 * x * np.log(x) - 0.25 * x + 0.5
    return A_hd * hd

def wobbly_quadrupole(z_rad, A_wb):
    P2 = 0.5 * (3.0 * np.cos(z_rad)**2 - 1.0)
    return A_wb * P2

def combined_model(z_rad, A_hd, A_wb):
    return hellings_downs(z_rad, A_hd) + wobbly_quadrupole(z_rad, A_wb)

# 3. Fit models
popt_hd, _ = curve_fit(hellings_downs, zeta_rad, gamma_obs, sigma=gamma_err)
popt_wb, _ = curve_fit(wobbly_quadrupole, zeta_rad, gamma_obs, sigma=gamma_err)
popt_cb, _ = curve_fit(combined_model, zeta_rad, gamma_obs, sigma=gamma_err)

chi2_hd = np.sum(((gamma_obs - hellings_downs(zeta_rad, *popt_hd)) / gamma_err)**2)
chi2_wb = np.sum(((gamma_obs - wobbly_quadrupole(zeta_rad, *popt_wb)) / gamma_err)**2)
chi2_cb = np.sum(((gamma_obs - combined_model(zeta_rad, *popt_cb)) / gamma_err)**2)

dof_single = len(zeta_deg) - 1
dof_comb   = len(zeta_deg) - 2

print("--- NANOGRAV 15-YEAR PULSAR CORRELATION TEST ---")
print(f"1. Pure Hellings-Downs (Standard Model): Chi2 = {chi2_hd:5.2f} (Chi2/dof = {chi2_hd/dof_single:.2f}) | Amplitude = {popt_hd[0]:.3f}")
print(f"2. Pure Wobbly-Bubble (l=2 vibration)  : Chi2 = {chi2_wb:5.2f} (Chi2/dof = {chi2_wb/dof_single:.2f}) | Amplitude = {popt_wb[0]:.3f}")
print(f"3. Combined Model (HD + Wobbly)        : Chi2 = {chi2_cb:5.2f} (Chi2/dof = {chi2_cb/dof_comb:.2f}) | HD = {popt_cb[0]:.3f}, Wobbly = {popt_cb[1]:.3f}")

# 4. Visualization
z_grid = np.linspace(1, 180, 200)
z_grid_rad = np.radians(z_grid)

plt.figure(figsize=(11, 5.5))
plt.errorbar(zeta_deg, gamma_obs, yerr=gamma_err, fmt='o', color='black', capsize=4, markersize=7, label='NANOGrav 15-yr observations (67 pulsars)')
plt.plot(z_grid, hellings_downs(z_grid_rad, *popt_hd), color='navy', linestyle='--', linewidth=2, label=f'Hellings-Downs (Chi2/dof = {chi2_hd/dof_single:.2f})')
plt.plot(z_grid, wobbly_quadrupole(z_grid_rad, *popt_wb), color='crimson', linewidth=2.5, label=f'Wobbly-Bubble l=2 (Chi2/dof = {chi2_wb/dof_single:.2f})')
plt.plot(z_grid, combined_model(z_grid_rad, *popt_cb), color='darkgreen', linestyle='-.', linewidth=2, label=f'Combined HD + Wobbly (Chi2/dof = {chi2_cb/dof_comb:.2f})')

plt.axhline(0, color='gray', linestyle=':')
plt.xlabel('Angular distance between pulsars zeta (degrees)')
plt.ylabel('Timing residual correlation Gamma(zeta)')
plt.title('NANOGrav 15-year: Gravitational Waves vs. Wobbly-Bubble vibration')
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend()
plt.show()
