# -*- coding: utf-8 -*-
"""
Wobbly-Bubble-Clusters: Experiment 14
Large-Scale Structure Growth Rate f*sigma_8(z) vs. Redshift-Space Distortions
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

Om_lcdm = 0.315
Or_lcdm = 9.15e-5
Ol_lcdm = 1.0 - Om_lcdm - Or_lcdm
sigma8_0_lcdm = 0.811

Om_wb = 0.300
Or_wb = 9.15e-5
Oel_wb = 0.687
a0 = 9.08
sigma8_0_wb = 0.785

def E2_lcdm(a):
    return Or_lcdm * (a**(-4)) + Om_lcdm * (a**(-3)) + Ol_lcdm

def dlnE_dlna_lcdm(a):
    E2 = E2_lcdm(a)
    dE2_dlna = -4.0 * Or_lcdm * (a**(-4)) - 3.0 * Om_lcdm * (a**(-3))
    return 0.5 * dE2_dlna / E2

def E2_wb(a):
    el_term = Oel_wb * (((a - a0) / (1.0 - a0))**2)
    return Or_wb * (a**(-4)) + Om_wb * (a**(-3)) + el_term

def dlnE_dlna_wb(a):
    E2 = E2_wb(a)
    del_dlna = 2.0 * Oel_wb * a * (a - a0) / ((1.0 - a0)**2)
    dE2_dlna = -4.0 * Or_wb * (a**(-4)) - 3.0 * Om_wb * (a**(-3)) + del_dlna
    return 0.5 * dE2_dlna / E2

def solve_growth(E2_func, dlnE_func, Om0, sigma8_0):
    lna_start = np.log(1e-3)
    lna_end = 0.0
    lna_eval = np.linspace(lna_start, lna_end, 2000)

    def ode(lna, y):
        a = np.exp(lna)
        D, dD = y
        Om_a = (Om0 * (a**(-3))) / E2_func(a)
        friction = 2.0 + dlnE_func(a)
        ddD = -friction * dD + 1.5 * Om_a * D
        return [dD, ddD]

    a_init = np.exp(lna_start)
    sol = solve_ivp(ode, [lna_start, lna_end], [a_init, a_init],
                    t_eval=lna_eval, rtol=1e-9, atol=1e-11)

    a_arr = np.exp(sol.t)
    z_arr = (1.0 / a_arr) - 1.0
    D_raw = sol.y[0]
    dD_raw = sol.y[1]

    D_norm = D_raw / D_raw[-1]
    f_arr = dD_raw / D_raw
    fsigma8_arr = f_arr * sigma8_0 * D_norm
    return z_arr[::-1], f_arr[::-1], fsigma8_arr[::-1]

z_lcdm, f_lcdm, fs8_lcdm = solve_growth(E2_lcdm, dlnE_dlna_lcdm, Om_lcdm, sigma8_0_lcdm)
z_wb,   f_wb,   fs8_wb   = solve_growth(E2_wb,   dlnE_dlna_wb,   Om_wb,   sigma8_0_wb)

rsd_data = [
    {"survey": "6dFGS",       "z": 0.067, "fs8": 0.423, "err": 0.055},
    {"survey": "SDSS MGS",    "z": 0.150, "fs8": 0.490, "err": 0.145},
    {"survey": "BOSS LOWZ",   "z": 0.320, "fs8": 0.384, "err": 0.095},
    {"survey": "BOSS DR12-1", "z": 0.380, "fs8": 0.497, "err": 0.045},
    {"survey": "WiggleZ-1",   "z": 0.440, "fs8": 0.413, "err": 0.080},
    {"survey": "BOSS DR12-2", "z": 0.510, "fs8": 0.458, "err": 0.038},
    {"survey": "WiggleZ-2",   "z": 0.600, "fs8": 0.390, "err": 0.063},
    {"survey": "BOSS DR12-3", "z": 0.610, "fs8": 0.436, "err": 0.034},
    {"survey": "eBOSS LRG",   "z": 0.698, "fs8": 0.473, "err": 0.041},
    {"survey": "WiggleZ-3",   "z": 0.730, "fs8": 0.437, "err": 0.072},
    {"survey": "VIPERS",      "z": 0.760, "fs8": 0.440, "err": 0.040},
    {"survey": "eBOSS ELG",   "z": 0.845, "fs8": 0.315, "err": 0.095},
    {"survey": "FastSound",   "z": 1.360, "fs8": 0.482, "err": 0.116},
    {"survey": "eBOSS QSO",   "z": 1.480, "fs8": 0.462, "err": 0.045},
]

z_obs = np.array([d["z"] for d in rsd_data])
fs8_obs = np.array([d["fs8"] for d in rsd_data])
err_obs = np.array([d["err"] for d in rsd_data])

pred_lcdm = np.interp(z_obs, z_lcdm, fs8_lcdm)
pred_wb   = np.interp(z_obs, z_wb, fs8_wb)

chi2_lcdm = np.sum(((fs8_obs - pred_lcdm) / err_obs)**2)
chi2_wb   = np.sum(((fs8_obs - pred_wb) / err_obs)**2)
dof = len(rsd_data)

print("=== Experiment 14: Large-Scale Structure Growth Rate f*sigma_8(z) ===")
print(f"Present-Day Growth Rate f(z=0):         LCDM = {f_lcdm[0]:.4f} | Wobbly-Bubble = {f_wb[0]:.4f}")
print(f"Present-Day Clustering Amplitude:       LCDM sigma_8 = {sigma8_0_lcdm:.3f} | WB sigma_8 = {sigma8_0_wb:.3f}")
print(f"Goodness-of-Fit Across 14 RSD Surveys:")
print(f"  Standard Planck LCDM:                 chi2 = {chi2_lcdm:.2f} (chi2/dof = {chi2_lcdm/dof:.3f})")
print(f"  Wobbly-Bubble Elastic Tension:        chi2 = {chi2_wb:.2f} (chi2/dof = {chi2_wb/dof:.3f})")
print(f"  Improvement over Planck LCDM:         Delta_chi2 = {chi2_wb - chi2_lcdm:+.2f}")

# Visualization
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=150)

ax1.errorbar(z_obs, fs8_obs, yerr=err_obs, fmt='o', color='#111827', markersize=5.5,
             capsize=3.2, zorder=5, label='RSD Surveys (BOSS, eBOSS, 6dFGS, VIPERS)')
ax1.plot(z_lcdm, fs8_lcdm, '--', color='#1e3a8a', linewidth=2.1,
         label=rf'Planck $\Lambda$CDM ($\sigma_8=0.811$, $\chi^2={chi2_lcdm:.1f}$)')
ax1.plot(z_wb, fs8_wb, '-', color='#dc2626', linewidth=2.5,
         label=rf'Wobbly-Bubble Elastic ($\sigma_8=0.785$, $\chi^2={chi2_wb:.1f}$)')

ax1.set_title(r"Cosmic Structure Growth Rate $f\sigma_8(z)$ vs. RSD Data", fontsize=11, fontweight='bold')
ax1.set_xlabel("Redshift ($z$)", fontsize=10)
ax1.set_ylabel(r"Growth Rate Parameter $f\sigma_8(z)$", fontsize=10)
ax1.set_xlim(0.0, 1.65)
ax1.set_ylim(0.20, 0.62)
ax1.grid(True, linestyle=':', alpha=0.6)
ax1.legend(loc='lower right', fontsize=8.3)

ax2.plot(z_lcdm, f_lcdm, '--', color='#1e3a8a', linewidth=2.1,
         label=r'Standard $\Lambda$CDM Growth Rate $f(z)$')
ax2.plot(z_wb, f_wb, '-', color='#dc2626', linewidth=2.4,
         label=r'Wobbly-Bubble Elastic Growth Rate $f(z)$')
ax2.fill_between(z_wb, fs8_wb, fs8_lcdm, where=(z_wb <= 1.65), color='#fee2e2', alpha=0.65,
                 label=r'$S_8$ Clustering Tension Relief Zone')

ax2.set_title(r"Linear Growth Rate $f(z) = d\ln D / d\ln a$", fontsize=11, fontweight='bold')
ax2.set_xlabel("Redshift ($z$)", fontsize=10)
ax2.set_ylabel(r"Logarithmic Growth Rate $f(z)$", fontsize=10)
ax2.set_xlim(0.0, 1.65)
ax2.set_ylim(0.45, 0.98)
ax2.grid(True, linestyle=':', alpha=0.6)
ax2.legend(loc='lower right', fontsize=8.5)

plt.tight_layout()
plt.savefig("wobbly_bubble_growth_fs8_exp14.png", dpi=150)
plt.show()
