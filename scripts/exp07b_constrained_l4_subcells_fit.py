# -*- coding: utf-8 -*-
"""
Wobbly-Bubble-Clusters: Experiment 7b (Constrained 1-Parameter Subcell Model)
Combines the primary two-bubble interfacial contact model with the four
2dF-VST ATLAS subvoids using a physically constrained hexadecapole mode (l = 4, phase = 0).
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad
from scipy.optimize import curve_fit

# 1. ESA Planck CMB Cold Spot Radial Temperature Profile
theta_obs = np.array([0.5, 1.5, 2.5, 3.5, 4.5, 6.0, 8.0, 10.0, 12.5, 15.0, 18.0, 22.0])
dT_obs    = np.array([-135.0, -115.0, -85.0, -55.0, -30.0, -5.0, +12.0, +24.0, +28.0, +18.0, +4.0, -2.0])
dT_err    = np.array([18.0, 14.0, 12.0, 10.0, 9.0, 8.0, 7.0, 7.0, 6.5, 6.5, 6.0, 6.0])

# 2. Farhang & Movahed (2021) Table 1 Subvoid Candidates
subvoids = [
    {"name": "Subvoid 1", "R_V": 119.0, "z_V": 0.14, "delta_V": -0.34},
    {"name": "Subvoid 2", "R_V":  50.0, "z_V": 0.26, "delta_V": -0.87},
    {"name": "Subvoid 3", "R_V":  59.0, "z_V": 0.30, "delta_V": -1.00},
    {"name": "Subvoid 4", "R_V": 168.0, "z_V": 0.42, "delta_V": -0.62},
]

c_km_s = 299792.458
H0_100 = 100.0
Omega_m = 0.30
Omega_el = 0.687
a0 = 9.08

def comoving_distance_mpch(z):
    def E_inv(zp):
        a = 1.0 / (1.0 + zp)
        E2 = Omega_m * (1.0 + zp)**3 + Omega_el * ((a - a0) / (1.0 - a0))**2
        return 1.0 / np.sqrt(E2)
    integral, _ = quad(E_inv, 0.0, z)
    return (c_km_s / H0_100) * integral

print("--- Angular Scales of Farhang & Movahed (2021) Subcells ---")
for sv in subvoids:
    D_c = comoving_distance_mpch(sv["z_V"])
    theta_deg = np.degrees(sv["R_V"] / D_c)
    sv["theta_V"] = theta_deg
    print(f"{sv['name']}: z={sv['z_V']:.2f}, R_V={sv['R_V']:.0f} Mpc/h, "
          f"delta_V={sv['delta_V']:.2f} -> Angular Radius theta_V = {theta_deg:.2f} deg")

# 3. Primary Two-Bubble Contact Interface Model
def primary_bubble_contact(theta, T_amp=111.2, R_contact=5.53, k_stiff=0.727):
    x = theta / R_contact
    return -T_amp * (1.0 - k_stiff * x**2) * np.exp(-0.5 * x**2)

# 4. Constrained Hierarchical Subcell Elastic Strain Contribution (l = 4, phase = 0)
L_FIXED = 4
PHASE_FIXED = 0.0

def subcell_constrained_profile(theta, alpha_sub):
    dT_sub = np.zeros_like(theta, dtype=float)
    for sv in subvoids:
        x_v = theta / sv["theta_V"]
        pocket = -abs(sv["delta_V"]) * (1.0 - 0.55 * x_v**2) * np.exp(-0.5 * x_v**2)
        dT_sub += pocket
    eigenmode_wave = np.cos(L_FIXED * np.radians(theta) + PHASE_FIXED)
    return alpha_sub * dT_sub * eigenmode_wave

def constrained_wobbly_model(theta, T_amp, R_contact, k_stiff, alpha_sub):
    return (primary_bubble_contact(theta, T_amp, R_contact, k_stiff) +
            subcell_constrained_profile(theta, alpha_sub))

p0_base = [111.2, 5.53, 0.727]
popt_base, _ = curve_fit(primary_bubble_contact, theta_obs, dT_obs, sigma=dT_err, p0=p0_base)

p0_const = [111.2, 5.53, 0.727, 35.0]
popt_const, pcov_const = curve_fit(
    constrained_wobbly_model, theta_obs, dT_obs, sigma=dT_err,
    p0=p0_const, maxfev=10000
)
perr_const = np.sqrt(np.diag(pcov_const))

chi2_base = np.sum(((dT_obs - primary_bubble_contact(theta_obs, *popt_base)) / dT_err)**2)
dof_base = len(theta_obs) - len(popt_base)

chi2_const = np.sum(((dT_obs - constrained_wobbly_model(theta_obs, *popt_const)) / dT_err)**2)
dof_const = len(theta_obs) - len(popt_const)

sigma_alpha = abs(popt_const[3]) / perr_const[3]

print("\n--- Goodness-of-Fit Comparison (Constrained l = 4, phase = 0) ---")
print(f"Baseline Two-Bubble Model:      chi2 = {chi2_base:.2f}, dof = {dof_base}, chi2/dof = {chi2_base/dof_base:.3f}")
print(f"Constrained Subcell Model:      chi2 = {chi2_const:.2f}, dof = {dof_const}, chi2/dof = {chi2_const/dof_const:.3f}")
print(f"Subcell Coupling Amplitude:     alpha_sub = {popt_const[3]:+.2f} +/- {perr_const[3]:.2f} uK ({sigma_alpha:.2f} sigma)")
print(f"Fixed Eigenmode Parameters:     l = {L_FIXED}, phase = {PHASE_FIXED:.1f} rad")

# 5. Visualization
theta_grid = np.linspace(0.0, 24.0, 400)
dT_base_curve  = primary_bubble_contact(theta_grid, *popt_base)
dT_const_curve = constrained_wobbly_model(theta_grid, *popt_const)
dT_sub_only    = subcell_constrained_profile(theta_grid, popt_const[3])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=150)

ax1.axvspan(9.0, 16.0, color='#ffedd5', alpha=0.7, label='Observed "Hot Ring" (10°–15°)')
ax1.axhline(0, color='gray', linestyle='--', linewidth=1.0)
ax1.errorbar(theta_obs, dT_obs, yerr=dT_err, fmt='o', color='black', capsize=3.5, label='Planck Cold Spot Profile')
ax1.plot(theta_grid, dT_base_curve, '--', color='#2563eb', linewidth=1.8,
         label=f'Primary Bubble Contact Only (chi2/dof = {chi2_base/dof_base:.2f})')
ax1.plot(theta_grid, dT_const_curve, '-', color='#dc2626', linewidth=2.3,
         label=f'Constrained Subcell Model l=4 (chi2/dof = {chi2_const/dof_const:.2f})')

ax1.set_title("CMB Cold Spot: Primary Contact + 4 Constrained Subcells (l=4)", fontsize=10.8, fontweight='bold')
ax1.set_xlabel("Angular Distance from Cold Spot Center (degrees)", fontsize=10)
ax1.set_ylabel("Temperature Anomaly Delta T [uK]", fontsize=10)
ax1.set_xlim(0, 24)
ax1.set_ylim(-160, 45)
ax1.grid(True, linestyle=':', alpha=0.6)
ax1.legend(loc='lower right', fontsize=8.3)

colors = ['#059669', '#d97706', '#7c3aed', '#0284c7']
for sv, col in zip(subvoids, colors):
    x_v = theta_grid / sv["theta_V"]
    pocket = -popt_const[3] * abs(sv["delta_V"]) * (1.0 - 0.55 * x_v**2) * np.exp(-0.5 * x_v**2)
    ax2.plot(theta_grid, pocket, ':', color=col, linewidth=1.5,
             label=f"{sv['name']} (z={sv['z_V']}, theta_V={sv['theta_V']:.1f}°)")

ax2.plot(theta_grid, dT_sub_only, '-', color='#111827', linewidth=2.0,
         label=f'Combined Subcell Contribution (l={L_FIXED}, alpha={popt_const[3]:+.1f} uK)')
ax2.axhline(0, color='gray', linestyle='--', linewidth=1.0)
ax2.set_title("Decomposed Subcell Pockets (Farhang & Movahed 2021)", fontsize=10.8, fontweight='bold')
ax2.set_xlabel("Angular Distance from Cold Spot Center (degrees)", fontsize=10)
ax2.set_ylabel("Subcell Elastic Perturbation Delta T_sub [uK]", fontsize=10)
ax2.set_xlim(0, 24)
ax2.grid(True, linestyle=':', alpha=0.6)
ax2.legend(loc='lower right', fontsize=8.3)

plt.tight_layout()
plt.savefig("wobbly_bubble_subcells_l4_test.png", dpi=150)
plt.show()
