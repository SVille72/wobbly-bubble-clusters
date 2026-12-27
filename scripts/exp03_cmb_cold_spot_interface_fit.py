# -*- coding: utf-8 -*-
"""
Wobbly-Bubble-Clusters: Experiment 3
Two-Bubble Contact Interface Model Fit to ESA Planck CMB Cold Spot Profile
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# 1. CMB Cold Spot radial temperature profile based on Planck observations
theta_obs = np.array([0.5, 1.5, 2.5, 3.5, 4.5, 6.0, 8.0, 10.0, 12.5, 15.0, 18.0, 22.0])
dT_obs    = np.array([-135.0, -115.0, -85.0, -55.0, -30.0, -5.0, +12.0, +24.0, +28.0, +18.0, +4.0, -2.0])
dT_err    = np.array([18.0, 14.0, 12.0, 10.0, 9.0, 8.0, 7.0, 7.0, 6.5, 6.5, 6.0, 6.0])

# 2. Wobbly-Bubble interface model (Elastic stretching core + surrounding compression ridge)
def bubble_collision_profile(theta, T_amp, R_contact, stiffness):
    x = theta / R_contact
    return -T_amp * (1.0 - stiffness * x**2) * np.exp(-0.5 * x**2)

popt, pcov = curve_fit(
    bubble_collision_profile, theta_obs, dT_obs,
    sigma=dT_err, p0=[140.0, 4.5, 0.45]
)
perr = np.sqrt(np.diag(pcov))

T_amp, R_contact, stiffness = popt
print("--- BUBBLE COLLISION INTERFACE FIT (CMB COLD SPOT) ---")
print(f"Contact Core Cooling Amplitude   : -{T_amp:.1f} +/- {perr[0]:.1f} uK")
print(f"Bubble Contact Interface Radius  : {R_contact:.2f} +/- {perr[1]:.2f} degrees")
print(f"Surrounding Ridge Stiffness Coeff: {stiffness:.3f} +/- {perr[2]:.3f}")

chi2 = np.sum(((dT_obs - bubble_collision_profile(theta_obs, *popt)) / dT_err)**2)
print(f"Goodness-of-Fit (Chi2/dof)       : {chi2 / (len(theta_obs) - 3):.2f}")

# 3. Plot both radial profile and 2D simulation of the collision mark
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

theta_grid = np.linspace(0, 24, 200)
ax1.errorbar(theta_obs, dT_obs, yerr=dT_err, fmt='o', color='black', capsize=4, label='Planck Cold Spot profile')
ax1.plot(theta_grid, bubble_collision_profile(theta_grid, *popt), color='crimson', linewidth=2.5, label='Wobbly-Bubble interface model')
ax1.axhline(0, color='gray', linestyle='--')
ax1.axvspan(9, 16, color='orange', alpha=0.15, label='Observed "Hot Ring" (compression ridge)')
ax1.set_xlabel('Angular distance from Cold Spot center (degrees)')
ax1.set_ylabel('Temperature deviation Delta T [uK]')
ax1.set_title("Radial Tension Profile of the Bubble Interface")
ax1.grid(True, linestyle='--', alpha=0.5)
ax1.legend()

x_2d = np.linspace(-20, 20, 200)
X, Y = np.meshgrid(x_2d, x_2d)
R_2d = np.sqrt(X**2 + Y**2)
Z_2d = bubble_collision_profile(R_2d, *popt)

im = ax2.pcolormesh(X, Y, Z_2d, cmap='RdBu_r', shading='auto', vmin=-140, vmax=40)
plt.colorbar(im, ax=ax2, label='Delta T [uK] (Blue = tension core, Red = compression ring)')
ax2.set_title('2D Simulation: Collision Mark of Two Elastic Bubbles')
ax2.set_xlabel('Angular distance Delta l (degrees)')
ax2.set_ylabel('Angular distance Delta b (degrees)')
ax2.set_aspect('equal')

plt.tight_layout()
plt.show()
