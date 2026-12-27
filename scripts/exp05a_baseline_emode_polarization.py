# -*- coding: utf-8 -*-
"""
Wobbly-Bubble-Clusters: Experiment 5a
Baseline Two-Bubble Interfacial E-Mode & B-Mode CMB Polarization Simulation
"""

import numpy as np
import matplotlib.pyplot as plt

# 1. Parameters from Experiment 3 fit
T_amp = 111.2       # uK
R_contact = 5.53    # degrees
stiffness = 0.727

N = 200
grid = np.linspace(-20, 20, N)
dx = grid[1] - grid[0]
X, Y = np.meshgrid(grid, grid)
R = np.sqrt(X**2 + Y**2)
PHI = np.arctan2(Y, X)

x_norm = R / R_contact
dT = -T_amp * (1.0 - stiffness * x_norm**2) * np.exp(-0.5 * x_norm**2)

# 2. Calculate Stokes Q and U polarization field
c_pol = 0.12

dT_dy, dT_dx = np.gradient(dT, dx)
d2T_dx2 = np.gradient(dT_dx, dx, axis=1)
d2T_dy2 = np.gradient(dT_dy, dx, axis=0)
d2T_dxdy = np.gradient(dT_dx, dx, axis=0)

Q = -c_pol * (d2T_dx2 - d2T_dy2)
U = -c_pol * (2.0 * d2T_dxdy)

E_mode = -(Q * np.cos(2 * PHI) + U * np.sin(2 * PHI))
B_mode = -(-Q * np.sin(2 * PHI) + U * np.cos(2 * PHI))

# 3. Radial profile comparison to Cosmic Texture (Farhang & Movahed 2021)
r_prof = np.linspace(0.1, 20, 200)
xn = r_prof / R_contact
E_prof = c_pol * (T_amp / R_contact**2) * xn**2 * (3.0 + 2.0*stiffness - stiffness * xn**2) * np.exp(-0.5 * xn**2)
E_texture = 0.45 * (r_prof / 5.0)**2 * np.exp(-0.5 * (r_prof / 5.0)**2)

print("--- POLARIZATION PREDICTION RESULTS (CMB COLD SPOT) ---")
max_E_idx = np.argmax(np.abs(E_prof))
print(f"Maximum E-mode polarization : {E_prof[max_E_idx]:+.2f} uK at {r_prof[max_E_idx]:.2f} deg from center")
print(f"Secondary inversion ring    : {np.min(E_prof):+.2f} uK at {r_prof[np.argmin(E_prof)]:.2f} deg from center")
print(f"B-mode maximum amplitude    : {np.max(np.abs(B_mode)):.4f} uK (zero -> pure E-mode signal)")

# 4. Visualization
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.8))

im = ax1.pcolormesh(X, Y, E_mode, cmap='PuOr_r', shading='auto', vmin=-0.8, vmax=0.8)
plt.colorbar(im, ax=ax1, label='E-mode polarization [uK]')

step = 12
P_mag = np.sqrt(Q**2 + U**2)
pol_angle = 0.5 * np.arctan2(U, Q)
vx = P_mag * np.cos(pol_angle)
vy = P_mag * np.sin(pol_angle)
ax1.quiver(
    X[::step, ::step], Y[::step, ::step], vx[::step, ::step], vy[::step, ::step],
    headlength=0, headaxislength=0, pivot='middle', color='black', alpha=0.75, scale=6
)

ax1.set_title('Wobbly-Bubble Prediction: E-mode Polarization Ring')
ax1.set_xlabel('Angular distance Delta l (degrees)')
ax1.set_ylabel('Angular distance Delta b (degrees)')
ax1.set_aspect('equal')

ax2.plot(r_prof, E_prof, color='purple', linewidth=2.5, label='Wobbly-Bubble E-mode (Double-phase Ring)')
ax2.plot(r_prof, E_texture, color='teal', linestyle='--', linewidth=2, label='Cosmic Texture (Farhang & Movahed 2021)')
ax2.axhline(0, color='gray', linestyle=':')
ax2.axvspan(9, 16, color='orange', alpha=0.15, label='Temperature "Hot Ring"')
ax2.set_xlabel('Angular distance from Cold Spot center (degrees)')
ax2.set_ylabel('Radial E-mode E(theta) [uK]')
ax2.set_title('Signature: Bubble Collision vs. Cosmic Texture')
ax2.grid(True, linestyle='--', alpha=0.5)
ax2.legend()

plt.tight_layout()
plt.show()
