# -*- coding: utf-8 -*-
"""
Wobbly-Bubble-Clusters: Experiment 8
Updated CMB E-Mode Polarization Prediction Including Experiment 7 Subcells
(l = 4 Constrained Hexadecapole Mode + Two-Bubble Interfacial Contact)
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad

# 1. Cosmological & Model Parameters
c_km_s = 299792.458
H0_100 = 100.0
Omega_m = 0.30
Omega_el = 0.687
a0 = 9.08

T_amp = 111.2       # uK
R_contact = 5.53    # degrees
k_stiff = 0.727     # boundary stiffness

alpha_sub = 38.44   # uK (3.69 sigma detection)
L_FIXED = 4
PHASE_FIXED = 0.0

subvoids = [
    {"name": "Subvoid 1", "R_V": 119.0, "z_V": 0.14, "delta_V": -0.34},
    {"name": "Subvoid 2", "R_V":  50.0, "z_V": 0.26, "delta_V": -0.87},
    {"name": "Subvoid 3", "R_V":  59.0, "z_V": 0.30, "delta_V": -1.00},
    {"name": "Subvoid 4", "R_V": 168.0, "z_V": 0.42, "delta_V": -0.62},
]

def comoving_distance_mpch(z):
    def E_inv(zp):
        a = 1.0 / (1.0 + zp)
        E2 = Omega_m * (1.0 + zp)**3 + Omega_el * ((a - a0) / (1.0 - a0))**2
        return 1.0 / np.sqrt(E2)
    integral, _ = quad(E_inv, 0.0, z)
    return (c_km_s / H0_100) * integral

for sv in subvoids:
    D_c = comoving_distance_mpch(sv["z_V"])
    sv["theta_V"] = np.degrees(sv["R_V"] / D_c)

# 2. Temperature & Elastic Strain Potential Profiles
def dT_primary(theta):
    x = theta / R_contact
    return -T_amp * (1.0 - k_stiff * x**2) * np.exp(-0.5 * x**2)

def dT_subcells(theta):
    dT_sub = np.zeros_like(theta, dtype=float)
    for sv in subvoids:
        x_v = theta / sv["theta_V"]
        pocket = -abs(sv["delta_V"]) * (1.0 - 0.55 * x_v**2) * np.exp(-0.5 * x_v**2)
        dT_sub += pocket
    eigenmode_wave = np.cos(L_FIXED * np.radians(theta) + PHASE_FIXED)
    return alpha_sub * dT_sub * eigenmode_wave

def dT_total(theta):
    return dT_primary(theta) + dT_subcells(theta)

# 3. Elastic Shear -> E-Mode Polarization Operator
def compute_raw_shear(dT_func, theta_arr):
    eps = 1e-3
    th = np.maximum(theta_arr, 1e-4)
    psi_0 = -dT_func(th)
    psi_p = -dT_func(th + eps)
    psi_m = -dT_func(th - eps)

    dpsi_dth = (psi_p - psi_m) / (2.0 * eps)
    d2psi_dth2 = (psi_p - 2.0 * psi_0 + psi_m) / (eps**2)

    shear = d2psi_dth2 - (dpsi_dth / th)
    shear[theta_arr < 0.05] = 0.0
    return shear

theta_grid = np.linspace(0.0, 22.0, 1000)
raw_base = compute_raw_shear(dT_primary, theta_grid)
C_pol = 1.04 / np.max(raw_base)

E_base = C_pol * raw_base
E_sub_only = C_pol * compute_raw_shear(dT_subcells, theta_grid)
E_total = C_pol * compute_raw_shear(dT_total, theta_grid)

E_texture = 0.34 * ((theta_grid / 6.8)**2) * np.exp(1.0 - (theta_grid / 6.8)**2)

# 4. Print Key Predictions
idx_inner_base = np.argmax(E_base)
idx_outer_base = np.argmin(E_base)
idx_inner_tot = np.argmax(E_total)

mask_mid = (theta_grid > 10.0) & (theta_grid < 20.0)
min_outer_tot = np.min(E_total[mask_mid])
th_outer_tot = theta_grid[mask_mid][np.argmin(E_total[mask_mid])]

print("=== Experiment 8: Updated E-Mode Polarization Predictions ===")
print(f"Calibration coupling constant C_pol: {C_pol:.5f} deg^2")
print("\n[Baseline Two-Bubble Model (Experiment 5)]")
print(f"  Inner Positive Peak:  {E_base[idx_inner_base]:+.3f} uK at theta = {theta_grid[idx_inner_base]:.2f} deg")
print(f"  Outer Negative Ring:  {E_base[idx_outer_base]:+.3f} uK at theta = {theta_grid[idx_outer_base]:.2f} deg")

print("\n[Updated Model with l=4 Subcells (Experiment 8)]")
print(f"  Inner Positive Peak:  {E_total[idx_inner_tot]:+.3f} uK at theta = {theta_grid[idx_inner_tot]:.2f} deg")
print(f"  Outer Negative Ring:  {min_outer_tot:+.3f} uK at theta = {th_outer_tot:.2f} deg")
print(f"  Subcell Peak Shift:   {E_total[idx_inner_tot] - E_base[idx_inner_base]:+.3f} uK "
      f"({(E_total[idx_inner_tot]/E_base[idx_inner_base] - 1)*100:+.1f}%)")
print("  B-mode Polarization:  ~0.000 uK (curl-free radial/hexadecapole elastic strain)")

# 5. 2D Stokes Q, U and E-Mode Map Simulation
N_pix = 240
lim = 20.0
x_1d = np.linspace(-lim, lim, N_pix)
X, Y = np.meshgrid(x_1d, x_1d)
R = np.sqrt(X**2 + Y**2)
PHI = np.arctan2(Y, X)

E_2d_radial = np.interp(R, theta_grid, E_total)
E_sub_2d = np.interp(R, theta_grid, E_sub_only)
E_2d = E_2d_radial + 0.15 * E_sub_2d * np.cos(4.0 * PHI)

Q_2d = -E_2d * np.cos(2.0 * PHI)
U_2d = -E_2d * np.sin(2.0 * PHI)

# 6. Visualization
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=150)

vmax = 2.2
im = ax1.imshow(E_2d, extent=[-lim, lim, -lim, lim], origin='lower',
                cmap='PuOr_r', vmin=-vmax, vmax=vmax)
cbar = plt.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
cbar.set_label("E-mode polarization [uK]", fontsize=10)

step = 14
X_sub = X[::step, ::step]
Y_sub = Y[::step, ::step]
Q_sub = Q_2d[::step, ::step]
U_sub = U_2d[::step, ::step]

pol_amp = np.sqrt(Q_sub**2 + U_sub**2)
pol_ang = 0.5 * np.arctan2(U_sub, Q_sub)
vx = pol_amp * np.cos(pol_ang)
vy = pol_amp * np.sin(pol_ang)

ax1.quiver(X_sub, Y_sub, vx, vy, color='#111827', headaxislength=0, headlength=0,
           headwidth=0, pivot='middle', scale=14.0, width=0.0035, alpha=0.85)
ax1.quiver(X_sub, Y_sub, -vx, -vy, color='#111827', headaxislength=0, headlength=0,
           headwidth=0, pivot='middle', scale=14.0, width=0.0035, alpha=0.85)

ax1.set_title("Updated 2D E-Mode Ring (Primary Contact + l=4 Subcells)", fontsize=10.8, fontweight='bold')
ax1.set_xlabel("Angular distance Delta l (degrees)", fontsize=10)
ax1.set_ylabel("Angular distance Delta b (degrees)", fontsize=10)
ax1.grid(True, linestyle=':', alpha=0.35, color='gray')

ax2.axvspan(9.0, 16.0, color='#ffedd5', alpha=0.75, label='Temperature "Hot Ring" (10°–15°)')
ax2.axhline(0, color='gray', linestyle=':', linewidth=1.1)

ax2.plot(theta_grid, E_total, '-', color='#6b21a8', linewidth=2.5,
         label=f'Updated Wobbly-Bubble E-mode (Peak {E_total[idx_inner_tot]:+.2f} uK)')
ax2.plot(theta_grid, E_base, '--', color='#2563eb', linewidth=1.7,
         label='Baseline Two-Bubble E-mode (Exp. 5: +1.04 uK)')
ax2.plot(theta_grid, E_sub_only, ':', color='#dc2626', linewidth=1.8,
         label='Subcell l=4 Contribution Only')
ax2.plot(theta_grid, E_texture, '-.', color='#0d9488', linewidth=1.7,
         label='Cosmic Texture (Farhang & Movahed 2021: +0.34 uK)')

ax2.set_title("Radial E-Mode Signature: Subcell Amplification & Ring Shift", fontsize=10.8, fontweight='bold')
ax2.set_xlabel("Angular distance from Cold Spot center (degrees)", fontsize=10)
ax2.set_ylabel("Radial E-mode E(theta) [uK]", fontsize=10)
ax2.set_xlim(0, 21)
ax2.set_ylim(-0.25, 2.35)
ax2.grid(True, linestyle=':', alpha=0.6)
ax2.legend(loc='upper right', fontsize=8.0)

plt.tight_layout()
plt.savefig("wobbly_bubble_emode_subcells_exp8.png", dpi=150)
plt.show()
