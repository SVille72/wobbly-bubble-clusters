# -*- coding: utf-8 -*-
"""
Wobbly-Bubble-Clusters: Experiment 13
Big Bang Nucleosynthesis (BBN) Compatibility & Early Expansion Rate Test
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad

c_km_s = 299792.458
Mpc_to_km = 3.08567758e19

# Standard Planck 2018 LCDM
H0_lcdm = 67.4
Om_lcdm = 0.315
Or_lcdm = 9.15e-5
Ol_lcdm = 1.0 - Om_lcdm - Or_lcdm

# Wobbly-Bubble-Clusters
H0_wb_glob = 67.4
H0_wb_loc  = 73.59
Om_wb = 0.300
Or_wb_glob = 9.15e-5
Or_wb_loc  = 9.15e-5 * ((67.4 / 73.59)**2)
Oel_wb = 0.687
a0 = 9.08

def E2_lcdm(z):
    return Or_lcdm * (1.0 + z)**4 + Om_lcdm * (1.0 + z)**3 + Ol_lcdm

def E2_wb_glob(z):
    a = 1.0 / (1.0 + z)
    el_term = Oel_wb * (((a - a0) / (1.0 - a0))**2)
    return Or_wb_glob * (1.0 + z)**4 + Om_wb * (1.0 + z)**3 + el_term

def E2_wb_loc(z):
    a = 1.0 / (1.0 + z)
    el_term = Oel_wb * (((a - a0) / (1.0 - a0))**2)
    return Or_wb_loc * (1.0 + z)**4 + Om_wb * (1.0 + z)**3 + el_term

z_bbn_start = 1.0e10
z_bbn_peak  = 3.0e8

el_asymptote = Oel_wb * ((a0 / (a0 - 1.0))**2)
frac_bbn_peak = el_asymptote / E2_wb_glob(z_bbn_peak)
frac_bbn_start = el_asymptote / E2_wb_glob(z_bbn_start)
delta_Neff_bbn = frac_bbn_peak * 7.40

def cosmic_time_sec(z_target, H0, E2_func):
    H0_sec = H0 / Mpc_to_km
    u_target = 1.0 / (1.0 + z_target)
    def integrand(u):
        z = (1.0 / u) - 1.0
        return 1.0 / (u * np.sqrt(E2_func(z)))
    val, _ = quad(integrand, 0.0, u_target, limit=200)
    return val / H0_sec

t_bbn_lcdm = cosmic_time_sec(z_bbn_peak, H0_lcdm, E2_lcdm)
t_bbn_wb   = cosmic_time_sec(z_bbn_peak, H0_wb_glob, E2_wb_glob)

Yp_obs, Yp_err = 0.2450, 0.0030
DH_obs, DH_err = 2.527,  0.030

Yp_wb = 0.2471 + 0.013 * delta_Neff_bbn
DH_wb = 2.459 * (1.0 + 0.135 * delta_Neff_bbn)

print("=== Experiment 13: Big Bang Nucleosynthesis (BBN) Compatibility Test ===")
print(f"Asymptotic Elastic Term as a -> 0:        Omega_el * (a0/(a0-1))^2 = {el_asymptote:.4f}")
print(f"Elastic Energy Fraction at BBN (z=3e8):   rho_el / rho_tot = {frac_bbn_peak:.3e}")
print(f"Elastic Energy Fraction at Freeze-out:    rho_el / rho_tot = {frac_bbn_start:.3e}")
print(f"Induced Extra Relativistic Species:       Delta N_eff = {delta_Neff_bbn:.3e} (Planck Bound: < 0.28)")
print(f"Cosmic Age at BBN Peak (z = 3e8):         LCDM = {t_bbn_lcdm:.2f} s | Wobbly-Bubble = {t_bbn_wb:.2f} s")
print("-" * 76)
print(f"Primordial Helium-4 Mass Fraction (Y_p):  WB = {Yp_wb:.4f} vs. Observed = {Yp_obs:.4f} +/- {Yp_err:.4f}")
print(f"Primordial Deuterium (D/H x 10^5):        WB = {DH_wb:.3f} vs. Observed = {DH_obs:.3f} +/- {DH_err:.3f}")

# Visualization
log_z = np.linspace(0.0, 10.5, 400)
z_grid = 10.0**log_z
a_grid = 1.0 / (1.0 + z_grid)

E2_tot = E2_wb_glob(z_grid)
f_rad = (Or_wb_glob * (1.0 + z_grid)**4) / E2_tot
f_mat = (Om_wb * (1.0 + z_grid)**3) / E2_tot
f_el  = (Oel_wb * (((a_grid - a0) / (1.0 - a0))**2)) / E2_tot

H_ratio_glob = np.sqrt(E2_wb_glob(z_grid) / E2_lcdm(z_grid))
H_ratio_loc  = (H0_wb_loc / H0_wb_glob) * np.sqrt(E2_wb_loc(z_grid) / E2_lcdm(z_grid))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=150)

ax1.axvspan(8.3, 10.2, color='#fef3c7', alpha=0.8, label=r'BBN Epoch ($z \sim 10^8\text{--}10^{10}$)')
ax1.axvline(np.log10(1089.92), color='gray', linestyle=':', linewidth=1.2, label=r'CMB Recombination ($z_* \approx 1090$)')

ax1.plot(log_z, f_rad, '-', color='#d97706', linewidth=2.2, label=r'Radiation $\Omega_r(z)$')
ax1.plot(log_z, f_mat, '-', color='#1e3a8a', linewidth=2.2, label=r'Matter $\Omega_m(z)$')
ax1.plot(log_z, f_el,  '-', color='#dc2626', linewidth=2.5, label=r'Elastic Membrane Tension $\Omega_{\mathrm{el}}(z)$')

ax1.set_title("Cosmic Energy Budget Across Expansion History", fontsize=11, fontweight='bold')
ax1.set_xlabel(r"Logarithmic Redshift $\log_{10}(1 + z)$", fontsize=10)
ax1.set_ylabel(r"Fractional Energy Density $\Omega_i(z)$", fontsize=10)
ax1.set_xlim(0, 10.5)
ax1.set_ylim(-0.04, 1.06)
ax1.grid(True, linestyle=':', alpha=0.6)
ax1.legend(loc='center left', fontsize=8.3)

ax2.axvspan(8.3, 10.2, color='#fef3c7', alpha=0.8, label='BBN Nucleosynthesis Window')
ax2.axhline(1.0, color='#1e3a8a', linestyle='--', linewidth=1.8, label=r'Standard $\Lambda$CDM Expansion Rate ($H_{\mathrm{WB}}/H_{\Lambda\mathrm{CDM}} = 1$)')
ax2.plot(log_z, H_ratio_glob, '-', color='#dc2626', linewidth=2.4,
         label=r'Wobbly-Bubble Global ($H_0 = 67.4$)')
ax2.plot(log_z, H_ratio_loc, '-.', color='#059669', linewidth=1.9,
         label=r'Wobbly-Bubble Local Shell ($H_0 = 73.59$)')

ax2.set_title("Early Expansion Rate Stability During BBN", fontsize=11, fontweight='bold')
ax2.set_xlabel(r"Logarithmic Redshift $\log_{10}(1 + z)$", fontsize=10)
ax2.set_ylabel(r"Expansion Rate Ratio $H_{\mathrm{WB}}(z) / H_{\Lambda\mathrm{CDM}}(z)$", fontsize=10)
ax2.set_xlim(0, 10.5)
ax2.set_ylim(0.95, 1.12)
ax2.grid(True, linestyle=':', alpha=0.6)
ax2.legend(loc='upper right', fontsize=8.3)

plt.tight_layout()
plt.savefig("wobbly_bubble_bbn_exp13.png", dpi=150)
plt.show()
