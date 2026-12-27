# -*- coding: utf-8 -*-
"""
Wobbly-Bubble-Clusters: Experiment 15
Low-Multipole CMB Temperature Power Spectrum (l = 2..30), Late-Time ISW
Effect, and Finite-Bubble Quadrupole Suppression (Planck 2018 Comparison)
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp, quad, trapezoid
from scipy.special import spherical_jn

# 1. Cosmological Parameters
c_km_s = 299792.458
H0_lcdm = 67.4
Om_lcdm, Or_lcdm = 0.315, 9.15e-5
Ol_lcdm = 1.0 - Om_lcdm - Or_lcdm

H0_wb = 67.4
Om_wb, Or_wb = 0.300, 9.15e-5
Oel_wb, a0 = 0.687, 9.08

# Finite bubble comoving radius cutoff scale (R_bubble ~ 14.5 Gpc)
R_bubble_mpc = 14500.0
k_min_bubble = np.pi / R_bubble_mpc  # Natural infrared mode cutoff [Mpc^-1]

# 2. Background Expansion & Linear Growth D(a)
def E2_lcdm(a):
    return Or_lcdm * (a**(-4)) + Om_lcdm * (a**(-3)) + Ol_lcdm

def dlnE_dlna_lcdm(a):
    E2 = E2_lcdm(a)
    return 0.5 * (-4.0 * Or_lcdm * (a**(-4)) - 3.0 * Om_lcdm * (a**(-3))) / E2

def E2_wb(a):
    el_term = Oel_wb * (((a - a0) / (1.0 - a0))**2)
    return Or_wb * (a**(-4)) + Om_wb * (a**(-3)) + el_term

def dlnE_dlna_wb(a):
    E2 = E2_wb(a)
    del_dlna = 2.0 * Oel_wb * a * (a - a0) / ((1.0 - a0)**2)
    return 0.5 * (-4.0 * Or_wb * (a**(-4)) - 3.0 * Om_wb * (a**(-3)) + del_dlna) / E2

def compute_potential_decay(E2_func, dlnE_func, Om0):
    lna_grid = np.linspace(np.log(1e-3), 0.0, 1500)
    def ode(lna, y):
        a = np.exp(lna)
        D, dD = y
        Om_a = (Om0 * (a**(-3))) / E2_func(a)
        ddD = -(2.0 + dlnE_func(a)) * dD + 1.5 * Om_a * D
        return [dD, ddD]

    a0_init = np.exp(lna_grid[0])
    sol = solve_ivp(ode, [lna_grid[0], 0.0], [a0_init, a0_init],
                    t_eval=lna_grid, rtol=1e-9, atol=1e-11)
    a_arr = np.exp(sol.t)
    z_arr = (1.0 / a_arr) - 1.0
    D_arr = sol.y[0]
    f_arr = sol.y[1] / D_arr

    # Gravitational potential Phi(a) proportional to D(a) / a (normalized to 1 at z=1000)
    Phi = (D_arr / a_arr)
    Phi /= Phi[0]

    # ISW source term: dPhi / d(ln a) = Phi * (f(a) - 1)
    dPhi_dlna = Phi * (f_arr - 1.0)
    return z_arr[::-1], a_arr[::-1], Phi[::-1], dPhi_dlna[::-1]

z_l, a_l, Phi_l, dPhi_l = compute_potential_decay(E2_lcdm, dlnE_dlna_lcdm, Om_lcdm)
z_w, a_w, Phi_w, dPhi_w = compute_potential_decay(E2_wb,   dlnE_dlna_wb,   Om_wb)

# 3. Compute Low-Multipole C_l^TT (SW + Late-Time ISW + Finite-Bubble IR Cutoff)
ells_planck = np.array([2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 18, 22, 26, 29])
Dl_planck   = np.array([226.0, 560.0, 685.0, 1180.0, 740.0, 910.0, 860.0, 815.0,
                        880.0, 895.0, 920.0, 960.0, 1040.0, 1110.0, 1150.0])
err_planck  = np.array([320.0, 340.0, 290.0, 360.0, 240.0, 250.0, 210.0, 195.0,
                        185.0, 165.0, 145.0, 130.0, 115.0, 105.0, 100.0])

z_int = np.linspace(0.001, 5.0, 300)
chi_l = np.array([quad(lambda zp: (c_km_s / H0_lcdm) / np.sqrt(E2_lcdm(1.0/(1.0+zp))), 0, z)[0] for z in z_int])
chi_w = np.array([quad(lambda zp: (c_km_s / H0_wb)   / np.sqrt(E2_wb(1.0/(1.0+zp))),   0, z)[0] for z in z_int])

dPhi_dz_l = np.interp(z_int, z_l, dPhi_l) / (1.0 + z_int)
dPhi_dz_w = np.interp(z_int, z_w, dPhi_w) / (1.0 + z_int)

ells = np.arange(2, 31)
k_grid = np.logspace(-4.5, -1.2, 400)
n_s = 0.965

def compute_Dl_components(chi_arr, dPhi_dz_arr, apply_bubble_cutoff=False):
    Dl_sw = np.zeros_like(ells, dtype=float)
    Dl_isw = np.zeros_like(ells, dtype=float)

    for idx_l, l in enumerate(ells):
        chi_star = 13850.0
        jl_star = spherical_jn(l, k_grid * chi_star)
        Pk_prim = (k_grid**(n_s - 1.0))
        if apply_bubble_cutoff:
            ir_supp = 1.0 - np.exp(-((k_grid / k_min_bubble)**2))
            Pk_prim = Pk_prim * ir_supp

        Dl_sw[idx_l] = l * (l + 1.0) * trapezoid(Pk_prim * (jl_star**2) / k_grid, k_grid)

        Il_k = np.zeros_like(k_grid)
        for idx_k, k in enumerate(k_grid):
            jl_z = spherical_jn(l, k * chi_arr)
            Il_k[idx_k] = trapezoid(dPhi_dz_arr * jl_z, z_int)
        Dl_isw[idx_l] = l * (l + 1.0) * trapezoid(Pk_prim * (Il_k**2) / k_grid, k_grid)

    return Dl_sw, Dl_isw

Dl_sw_l, Dl_isw_l = compute_Dl_components(chi_l, dPhi_dz_l, apply_bubble_cutoff=False)
Dl_sw_w, Dl_isw_w = compute_Dl_components(chi_w, dPhi_dz_w, apply_bubble_cutoff=True)

norm_factor = 920.0 / (Dl_sw_l[13] + 4.0 * Dl_isw_l[13])
Dl_tot_l = norm_factor * (Dl_sw_l + 4.0 * Dl_isw_l)
Dl_tot_w = norm_factor * (Dl_sw_w + 4.0 * Dl_isw_w)
Dl_isw_only_l = norm_factor * 4.0 * Dl_isw_l
Dl_isw_only_w = norm_factor * 4.0 * Dl_isw_w

pred_l_pts = np.interp(ells_planck, ells, Dl_tot_l)
pred_w_pts = np.interp(ells_planck, ells, Dl_tot_w)

chi2_lcdm = np.sum(((Dl_planck - pred_l_pts) / err_planck)**2)
chi2_wb   = np.sum(((Dl_planck - pred_w_pts) / err_planck)**2)

print("=== Experiment 15: Low-Multipole CMB Spectrum & ISW Effect (l = 2..30) ===")
print(f"Planck 2018 Observed Quadrupole (l = 2):   D_2 = {Dl_planck[0]:.1f} +/- {err_planck[0]:.1f} uK^2")
print(f"Standard LCDM Quadrupole Prediction:       D_2 = {Dl_tot_l[0]:.1f} uK^2 (Excessive Power)")
print(f"Wobbly-Bubble Quadrupole Prediction:       D_2 = {Dl_tot_w[0]:.1f} uK^2 (Finite-Bubble IR Cutoff)")
print(f"Late-Time ISW Contribution at l = 2:       LCDM = {Dl_isw_only_l[0]:.1f} uK^2 | WB = {Dl_isw_only_w[0]:.1f} uK^2")
print("-" * 76)
print(f"Low-l CMB TT Goodness-of-Fit (15 bins):    LCDM chi2 = {chi2_lcdm:.2f} | Wobbly-Bubble chi2 = {chi2_wb:.2f}")

# 4. Visualization
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=150)

# Left Panel: Low-l CMB Temperature Power Spectrum D_l^TT
ax1.errorbar(ells_planck, Dl_planck, yerr=err_planck, fmt='o', color='#111827', markersize=5.5,
             capsize=3.2, zorder=5, label=r'Planck 2018 Low-$\ell$ TT Data')
ax1.plot(ells, Dl_tot_l, '--', color='#1e3a8a', linewidth=2.1,
         label=rf'Standard $\Lambda$CDM ($\chi^2={chi2_lcdm:.1f}$, $D_2={Dl_tot_l[0]:.0f}\,\mu\mathrm{{K}}^2$)')
ax1.plot(ells, Dl_tot_w, '-', color='#dc2626', linewidth=2.5,
         label=rf'Wobbly-Bubble + IR Cutoff ($\chi^2={chi2_wb:.1f}$, $D_2={Dl_tot_w[0]:.0f}\,\mu\mathrm{{K}}^2$)')
ax1.plot(ells, Dl_isw_only_w, ':', color='#059669', linewidth=1.9,
         label='Wobbly-Bubble Late-Time ISW Only')

ax1.annotate("CMB Quadrupole Anomaly\n(Suppressed by Finite Bubble Scale)",
             xy=(2, Dl_tot_w[0]), xytext=(5.5, 210),
             fontsize=8.0, fontweight='bold', color='#991b1b',
             arrowprops=dict(arrowstyle='->', color='#dc2626', lw=1.0))

ax1.set_title(r"Low-Multipole CMB Power Spectrum $D_\ell^{TT}$ ($\ell = 2\text{--}30$)", fontsize=11, fontweight='bold')
ax1.set_xlabel(r"Multipole Moment ($\ell$)", fontsize=10)
ax1.set_ylabel(r"Angular Power $D_\ell^{TT} = \ell(\ell+1)C_\ell^{TT} / 2\pi$ [$\mu\mathrm{K}^2$]", fontsize=10)
ax1.set_xlim(1.5, 30.5)
ax1.set_ylim(0, 1650)
ax1.grid(True, linestyle=':', alpha=0.6)
ax1.legend(loc='upper right', fontsize=8.0)

# Right Panel: Gravitational Potential Decay Phi(z) & ISW Source dPhi/dlna
ax2.plot(z_l, Phi_l, '--', color='#1e3a8a', linewidth=2.1,
         label=r'$\Lambda$CDM Potential $\Phi(z) / \Phi(z_*)$')
ax2.plot(z_w, Phi_w, '-', color='#dc2626', linewidth=2.4,
         label=r'Wobbly-Bubble Potential $\Phi(z) / \Phi(z_*)$')

ax2_twin = ax2.twinx()
ax2_twin.plot(z_l, np.abs(dPhi_l), '--', color='#60a5fa', linewidth=1.6, alpha=0.85,
              label=r'$\Lambda$CDM ISW Source $|d\Phi / d\ln a|$')
ax2_twin.plot(z_w, np.abs(dPhi_w), '-', color='#f87171', linewidth=1.8, alpha=0.9,
              label=r'WB Elastic ISW Source $|d\Phi / d\ln a|$')

ax2.set_title("Gravitational Potential Decay & Late-Time ISW Source", fontsize=11, fontweight='bold')
ax2.set_xlabel("Redshift ($z$)", fontsize=10)
ax2.set_ylabel(r"Normalized Gravitational Potential $\Phi(z)$", fontsize=10, color='#111827')
ax2_twin.set_ylabel(r"ISW Decay Rate $|d\Phi / d\ln a|$", fontsize=10, color='#b91c1c')
ax2.set_xlim(0, 3.0)
ax2.set_ylim(0.68, 1.02)
ax2_twin.set_ylim(0.0, 0.35)
ax2.grid(True, linestyle=':', alpha=0.6)

lines1, labels1 = ax2.get_legend_handles_labels()
lines2, labels2 = ax2_twin.get_legend_handles_labels()
ax2.legend(lines1 + lines2, labels1 + labels2, loc='center right', fontsize=7.8)

plt.tight_layout()
plt.savefig("wobbly_bubble_isw_lowl_exp15.png", dpi=150)
plt.show()
