# -*- coding: utf-8 -*-
"""
Wobbly-Bubble-Clusters: Experiment 4
Geometric Alignment Test: Pantheon+ Supernova Strain Poles vs. CMB Cold Spot
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.linalg import cho_factor, cho_solve

# 1. Fetch Pantheon+ SH0ES data if not already present
repo_url = "https://github.com/PantheonPlusSH0ES/DataRelease.git"
if not os.path.exists("DataRelease"):
    os.system(f"git clone --depth 1 {repo_url}")

file_path = "DataRelease/Pantheon+_Data/4_DISTANCES_AND_COVAR/Pantheon+SH0ES.dat"
cov_path = "DataRelease/Pantheon+_Data/4_DISTANCES_AND_COVAR/Pantheon+SH0ES_STAT+SYS.cov"

df_full = pd.read_csv(file_path, sep=r'\s+')
with open(cov_path, 'r') as f:
    n_tot = int(f.readline().strip())
    cov_full = np.loadtxt(f).reshape((n_tot, n_tot))

mask = (df_full['zHD'] > 0.01).values
sub = df_full[mask]
cov_sub = cov_full[np.ix_(mask, mask)]

# Calculate distance residual (H0 = 73.59, q0 = -0.55)
c = 299792.458
z = sub['zHD'].values
d_L = (c * z / 73.59) * (1 + 0.5 * (1 - (-0.55)) * z)
residual = sub['MU_SH0ES'].values - (5 * np.log10(d_L) + 25)

ra = np.radians(sub['RA'].values)
dec = np.radians(sub['DEC'].values)
th = np.pi / 2 - dec
ph = ra

X = np.column_stack([
    np.ones_like(th),
    0.5 * (3 * np.cos(th)**2 - 1),
    np.sin(th) * np.cos(th) * np.cos(ph),
    np.sin(th) * np.cos(th) * np.sin(ph),
    np.sin(th)**2 * np.cos(2 * ph),
    np.sin(th)**2 * np.sin(2 * ph)
])

c_fac = cho_factor(cov_sub)
popt_gls = np.linalg.inv(X.T @ cho_solve(c_fac, X)) @ (X.T @ cho_solve(c_fac, residual))

# 2. Find direction of maximum strain of fitted quadrupole field on sky
grid_ra = np.linspace(0, 2*np.pi, 360)
grid_dec = np.linspace(-np.pi/2, np.pi/2, 180)
RA_g, DEC_g = np.meshgrid(grid_ra, grid_dec)
TH_g = np.pi/2 - DEC_g
PH_g = RA_g

Z_g = (
    popt_gls[0] +
    popt_gls[1] * 0.5 * (3 * np.cos(TH_g)**2 - 1) +
    popt_gls[2] * np.sin(TH_g) * np.cos(TH_g) * np.cos(PH_g) +
    popt_gls[3] * np.sin(TH_g) * np.cos(TH_g) * np.sin(PH_g) +
    popt_gls[4] * np.sin(TH_g)**2 * np.cos(2 * PH_g) +
    popt_gls[5] * np.sin(TH_g)**2 * np.sin(2 * PH_g)
)

max_idx = np.unravel_index(np.argmax(Z_g), Z_g.shape)
min_idx = np.unravel_index(np.argmin(Z_g), Z_g.shape)

max_ra, max_dec = np.degrees(RA_g[max_idx]), np.degrees(DEC_g[max_idx])
min_ra, min_dec = np.degrees(RA_g[min_idx]), np.degrees(DEC_g[min_idx])

cs_ra, cs_dec = 48.0, -20.5

def angular_sep(ra1, dec1, ra2, dec2):
    r1, d1, r2, d2 = map(np.radians, [ra1, dec1, ra2, dec2])
    cos_a = np.sin(d1)*np.sin(d2) + np.cos(d1)*np.cos(d2)*np.cos(r1 - r2)
    return np.degrees(np.arccos(np.clip(cos_a, -1.0, 1.0)))

angle_compression = angular_sep(cs_ra, cs_dec, min_ra, min_dec)
angle_tension     = angular_sep(cs_ra, cs_dec, max_ra, max_dec)

print("--- DIRECTIONAL ANALYSIS: SUPERNOVAE VS. CMB COLD SPOT ---")
print(f"CMB Cold Spot (Collision Point)      : RA = {cs_ra:6.1f} deg, DEC = {cs_dec:6.1f} deg")
print(f"Supernovae max compression (minimum) : RA = {min_ra:6.1f} deg, DEC = {min_dec:6.1f} deg (Distance to Cold Spot: {angle_compression:.1f} deg)")
print(f"Supernovae max tension (maximum)     : RA = {max_ra:6.1f} deg, DEC = {max_dec:6.1f} deg (Distance to Cold Spot: {angle_tension:.1f} deg)")

# 3. Plot joint sky map
fig = plt.figure(figsize=(12, 6))
ax = fig.add_subplot(111, projection="mollweide")

RA_plot = np.where(RA_g > np.pi, RA_g - 2*np.pi, RA_g)
mesh = ax.pcolormesh(RA_plot, DEC_g, Z_g, cmap='RdBu_r', shading='auto', alpha=0.7)

def to_moll(r_deg, d_deg):
    r = r_deg - 360 if r_deg > 180 else r_deg
    return np.radians(r), np.radians(d_deg)

ax.plot(*to_moll(cs_ra, cs_dec), 'c*', markersize=18, markeredgecolor='black', label='CMB Cold Spot (Neighboring bubble contact)')
ax.plot(*to_moll(min_ra, min_dec), 'bv', markersize=12, markeredgecolor='white', label='SN Max Compression (Blue Pole)')
ax.plot(*to_moll(max_ra, max_dec), 'r^', markersize=12, markeredgecolor='white', label='SN Max Tension (Red Pole)')

plt.colorbar(mesh, label='Quadrupole Deviation Delta mu', pad=0.08)
ax.set_title("Wobbly-Bubble Geometric Test: Supernova Strain Axis vs. CMB Cold Spot", pad=20)
ax.grid(True, linestyle='--', alpha=0.5)
ax.legend(loc='lower left')
plt.show()
