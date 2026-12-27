# -*- coding: utf-8 -*-
"""
Wobbly-Bubble-Clusters: Experiment 11a (Initial Version)
Baryon Acoustic Oscillations (BAO) & CMB Acoustic Horizon Scale Test
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad

c_km_s = 299792.458
T_cmb = 2.7255  # K

# Standard Planck 2018 LCDM benchmark
H0_lcdm = 67.4
Om_lcdm = 0.315
Ob_lcdm = 0.0493
Or_lcdm = 9.15e-5
Ol_lcdm = 1.0 - Om_lcdm - Or_lcdm

# Wobbly-Bubble-Clusters parameters (from Experiment 2: Pantheon+ SH0ES fit)
H0_wb = 73.59
Om_wb = 0.300
Ob_wb = 0.0465
Or_wb = 7.68e-5
Oel_wb = 0.687
a0 = 9.08

z_star = 1089.92  # Redshift of last scattering (recombination)
z_drag = 1059.94  # Redshift of baryon drag epoch

def E_lcdm(z):
    return np.sqrt(Or_lcdm * (1.0 + z)**4 + Om_lcdm * (1.0 + z)**3 + Ol_lcdm)

def E_wb(z):
    a = 1.0 / (1.0 + z)
    el_term = Oel_wb * (((a - a0) / (1.0 - a0))**2)
    return np.sqrt(Or_wb * (1.0 + z)**4 + Om_wb * (1.0 + z)**3 + el_term)

def sound_horizon(z_eval, H0, Ob, E_func):
    h = H0 / 100.0
    omega_b = Ob * (h**2)
    def integrand(z):
        R_b = 31500.0 * omega_b * ((T_cmb / 2.7)**(-4)) / (1.0 + z)
        c_s = 1.0 / np.sqrt(3.0 * (1.0 + R_b))
        return c_s / E_func(z)
    val, _ = quad(integrand, z_eval, 1e6, limit=200)
    return (c_km_s / H0) * val

def comoving_distance(z_eval, H0, E_func):
    val, _ = quad(lambda z: 1.0 / E_func(z), 0.0, z_eval, limit=200)
    return (c_km_s / H0) * val

rs_lcdm = sound_horizon(z_star, H0_lcdm, Ob_lcdm, E_lcdm)
DM_star_lcdm = comoving_distance(z_star, H0_lcdm, E_lcdm)
theta_star_lcdm = np.degrees(rs_lcdm / DM_star_lcdm)

rs_wb = sound_horizon(z_star, H0_wb, Ob_wb, E_wb)
DM_star_wb = comoving_distance(z_star, H0_wb, E_wb)
theta_star_wb = np.degrees(rs_wb / DM_star_wb)

rd_lcdm = sound_horizon(z_drag, H0_lcdm, Ob_lcdm, E_lcdm)
rd_wb = sound_horizon(z_drag, H0_wb, Ob_wb, E_wb)

desi_bao_data = [
    {"tracer": "BGS",        "z_eff": 0.295, "DV_rd": 7.93,  "err": 0.15},
    {"tracer": "LRG1",       "z_eff": 0.510, "DV_rd": 12.57, "err": 0.15},
    {"tracer": "LRG2",       "z_eff": 0.706, "DV_rd": 15.90, "err": 0.20},
    {"tracer": "LRG3+ELG1",  "z_eff": 0.930, "DV_rd": 19.86, "err": 0.17},
    {"tracer": "ELG2",       "z_eff": 1.317, "DV_rd": 24.13, "err": 0.36},
    {"tracer": "QSO",        "z_eff": 1.491, "DV_rd": 26.07, "err": 0.67},
    {"tracer": "Lya QSO",    "z_eff": 2.330, "DV_rd": 31.51, "err": 0.53},
]

def DV_over_rd(z, H0, rd, E_func):
    DM = comoving_distance(z, H0, E_func)
    DH = (c_km_s / H0) / E_func(z)
    DV = (z * (DM**2) * DH)**(1.0 / 3.0)
    return DV / rd

chi2_lcdm, chi2_wb = 0.0, 0.0
print("=== Experiment 11a: CMB Acoustic Scale & DESI DR1 BAO Test ===")
print(f"Standard LCDM Prediction:                theta_* = {theta_star_lcdm:.4f} deg (r_s = {rs_lcdm:.2f} Mpc)")
print(f"Wobbly-Bubble Elastic Prediction:        theta_* = {theta_star_wb:.4f} deg (r_s = {rs_wb:.2f} Mpc)\n")

print(f"{'DESI Tracer':<12} | {'z_eff':>5} | {'DESI DV/rd':>10} | {'LCDM DV/rd':>10} | {'WB DV/rd':>10} | {'WB Diff':>8}")
print("-" * 70)
for row in desi_bao_data:
    z = row["z_eff"]
    obs, err = row["DV_rd"], row["err"]
    pred_l = DV_over_rd(z, H0_lcdm, rd_lcdm, E_lcdm)
    pred_w = DV_over_rd(z, H0_wb, rd_wb, E_wb)
    chi2_lcdm += ((obs - pred_l) / err)**2
    chi2_wb += ((obs - pred_w) / err)**2
    print(f"{row['tracer']:<12} | {z:5.3f} | {obs:10.2f} | {pred_l:10.2f} | {pred_w:10.2f} | {pred_w - obs:+8.2f}")

print("-" * 70)
print(f"DESI DR1 BAO Goodness-of-Fit (7 bins): LCDM chi2 = {chi2_lcdm:.2f} | Wobbly-Bubble chi2 = {chi2_wb:.2f}")

z_grid = np.linspace(0.05, 2.5, 200)
dv_lcdm_arr = np.array([DV_over_rd(z, H0_lcdm, rd_lcdm, E_lcdm) for z in z_grid])
dv_wb_arr   = np.array([DV_over_rd(z, H0_wb, rd_wb, E_wb) for z in z_grid])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=150)

z_obs_arr = np.array([r["z_eff"] for r in desi_bao_data])
dv_obs_arr = np.array([r["DV_rd"] for r in desi_bao_data])
err_obs_arr = np.array([r["err"] for r in desi_bao_data])

ax1.plot(z_grid, dv_lcdm_arr, '--', color='#1e3a8a', linewidth=2.2,
         label=rf'Standard $\Lambda$CDM ($H_0=67.4$, $\chi^2={chi2_lcdm:.1f}$)')
ax1.plot(z_grid, dv_wb_arr, '-', color='#dc2626', linewidth=2.4,
         label=rf'Wobbly-Bubble Elastic ($H_0=73.59$, $\chi^2={chi2_wb:.1f}$)')
ax1.errorbar(z_obs_arr, dv_obs_arr, yerr=err_obs_arr, fmt='o', color='#111827',
             markersize=6, capsize=3.5, zorder=5, label='DESI DR1 BAO Measurements')

ax1.set_title("Baryon Acoustic Oscillation (BAO) Distance Scale", fontsize=11, fontweight='bold')
ax1.set_xlabel(r"Effective Redshift ($z_{\mathrm{eff}}$)", fontsize=10)
ax1.set_ylabel(r"Angle-Averaged BAO Distance Ratio $D_V(z) / r_d$", fontsize=10)
ax1.set_xlim(0, 2.5)
ax1.set_ylim(0, 35)
ax1.grid(True, linestyle=':', alpha=0.6)
ax1.legend(loc='upper left', fontsize=8.5)

pred_l_pts = np.array([DV_over_rd(z, H0_lcdm, rd_lcdm, E_lcdm) for z in z_obs_arr])

ax2.axhline(1.0, color='#111827', linestyle=':', linewidth=1.2, label='DESI DR1 Observed Baseline')
ax2.plot(z_grid, dv_wb_arr / dv_lcdm_arr, '-', color='#dc2626', linewidth=2.3,
         label=r'Wobbly-Bubble / $\Lambda$CDM Theoretical Ratio')
ax2.errorbar(z_obs_arr, dv_obs_arr / pred_l_pts, yerr=err_obs_arr / pred_l_pts,
             fmt='o', color='#1e3a8a', markersize=6, capsize=3.5, label=r'DESI Data / $\Lambda$CDM')

ax2.set_title("Hubble Tension Imprint on BAO Sound Horizon Ratio", fontsize=11, fontweight='bold')
ax2.set_xlabel(r"Effective Redshift ($z_{\mathrm{eff}}$)", fontsize=10)
ax2.set_ylabel(r"Normalized Distance Ratio $(D_V / r_d) / (D_V / r_d)_{\Lambda\mathrm{CDM}}$", fontsize=10)
ax2.set_xlim(0, 2.5)
ax2.set_ylim(0.85, 1.10)
ax2.grid(True, linestyle=':', alpha=0.6)
ax2.legend(loc='lower right', fontsize=8.5)

plt.tight_layout()
plt.savefig("wobbly_bubble_bao_cmb_exp11.png", dpi=150)
plt.show()
