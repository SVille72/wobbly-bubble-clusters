# -*- coding: utf-8 -*-
"""
Wobbly-Bubble-Clusters: Experiment 1a
Pantheon+ SH0ES Quadrupole Fit (Diagonal Uncertainties / WLS) & Sky Map
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# 1. Fetch official Pantheon+ SH0ES dataset if not already present
repo_url = "https://github.com/PantheonPlusSH0ES/DataRelease.git"
if not os.path.exists("DataRelease"):
    os.system(f"git clone --depth 1 {repo_url}")

file_path = "DataRelease/Pantheon+_Data/4_DISTANCES_AND_COVAR/Pantheon+SH0ES.dat"
df = pd.read_csv(file_path, sep=r'\s+')

# Filter for cosmologically relevant supernovae (z > 0.01)
df = df[df['zHD'] > 0.01].copy()
print(f"Successfully loaded {len(df)} supernovae for analysis.")

# 2. Calculate baseline model (uniform expansion, H0 = 70)
c = 299792.458  # speed of light in km/s
H0 = 70.0
q0 = -0.55      # traditional deceleration parameter

z = df['zHD'].values
d_L = (c * z / H0) * (1 + 0.5 * (1 - q0) * z)
mu_theory = 5 * np.log10(d_L) + 25

# Distance residual (deviation from uniform model)
df['residual'] = df['MU_SH0ES'] - mu_theory

# 3. Convert sky coordinates (RA, DEC) to radians
ra = np.radians(df['RA'].values)
dec = np.radians(df['DEC'].values)
theta = np.pi / 2 - dec  # polar angle (0 ... pi)
phi = ra                 # azimuthal angle (0 ... 2*pi)

# 4. Define the bubble vibration model (Wobble: l=2 quadrupole modes + monopole)
def wobble_model(coords, A0, A20, A21c, A21s, A22c, A22s):
    th, ph = coords
    Y20 = 0.5 * (3 * np.cos(th)**2 - 1)
    Y21c = np.sin(th) * np.cos(th) * np.cos(ph)
    Y21s = np.sin(th) * np.cos(th) * np.sin(ph)
    Y22c = np.sin(th)**2 * np.cos(2 * ph)
    Y22s = np.sin(th)**2 * np.sin(2 * ph)
    return A0 + A20*Y20 + A21c*Y21c + A21s*Y21s + A22c*Y22c + A22s*Y22s

popt, pcov = curve_fit(
    wobble_model, (theta, phi), df['residual'].values,
    sigma=df['MU_SH0ES_ERR_DIAG'].values
)
perr = np.sqrt(np.diag(pcov))

print("\n--- WOBBLY-BUBBLE QUADRUPOLE FIT (l=2, WLS) ---")
names = [
    'Monopole (A0)', 'Quadrupole Y20 (polar-equatorial)',
    'Quadrupole Y21c', 'Quadrupole Y21s',
    'Quadrupole Y22c', 'Quadrupole Y22s'
]
for name, val, err in zip(names, popt, perr):
    significance = abs(val) / err
    print(f"{name:36s}: {val:+.4f} +/- {err:.4f} (Sigma: {significance:.2f} sigma)")

# 5. Plot the sky map (Mollweide projection)
fig = plt.figure(figsize=(12, 6))
ax = fig.add_subplot(111, projection="mollweide")

grid_ra = np.linspace(-np.pi, np.pi, 100)
grid_dec = np.linspace(-np.pi/2, np.pi/2, 50)
RA_grid, DEC_grid = np.meshgrid(grid_ra, grid_dec)
TH_grid = np.pi/2 - DEC_grid
PH_grid = np.mod(RA_grid, 2*np.pi)

Z_grid = wobble_model((TH_grid, PH_grid), *popt)
mesh = ax.pcolormesh(RA_grid, DEC_grid, Z_grid, cmap='RdBu_r', shading='auto', alpha=0.6)

ra_plot = np.remainder(df['RA'].values + 360, 360)
ra_plot[ra_plot > 180] -= 360
sc = ax.scatter(
    np.radians(ra_plot), dec, c=df['residual'], cmap='RdBu_r',
    s=15, edgecolors='k', linewidth=0.3, vmin=-0.5, vmax=0.5
)

plt.colorbar(mesh, label='Distance Residual Delta mu (Red = faster expansion)', pad=0.08)
ax.set_title("Pantheon+ Supernovae and Wobbly-Bubble Quadrupole Model (l=2)", pad=20)
ax.grid(True, linestyle='--', alpha=0.5)
plt.show()
