# -*- coding: utf-8 -*-
"""
Wobbly-Bubble-Clusters: Experiment 6
James Webb Space Telescope (JWST) Early Galaxy Age Crisis & Elastic Redshift Decomposition
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad

# 1. Spectroscopically confirmed high-z JWST galaxies
jwst_galaxies = [
    ("GN-z11",           10.60),
    ("GHZ2 / GLASS-z12", 12.34),
    ("JADES-GS-z13-0",   13.20),
    ("JADES-GS-z14-0",   14.32)
]

H0_lcdm = 67.4
H0_wb   = 73.59
Mpc_to_km = 3.08567758e19
sec_to_Gyr = 3.15576e16
t_H_lcdm = (Mpc_to_km / H0_lcdm) / sec_to_Gyr
t_H_wb   = (Mpc_to_km / H0_wb)   / sec_to_Gyr

# 2. Classical Lambda-CDM age formula
def age_lcdm(z):
    val, _ = quad(lambda zp: 1.0 / ((1 + zp) * np.sqrt(0.315 * (1 + zp)**3 + 0.685)), z, np.inf)
    return t_H_lcdm * val

# 3. Wobbly-Bubble elastic redshift decomposition
def decompose_redshift_wb(z_obs, kappa_el=0.22):
    z_grid = np.linspace(0, z_obs, 5000)
    z_el = kappa_el * (z_grid ** 1.35)
    lhs = (1.0 + z_grid) * (1.0 + z_el)
    idx = np.argmin(np.abs(lhs - (1.0 + z_obs)))
    return z_grid[idx], z_el[idx]

def age_wobbly_bubble(z_obs, a0=9.08, Omega_el=0.687):
    z_kin, z_el = decompose_redshift_wb(z_obs)
    def integrand(zp):
        a = 1.0 / (1.0 + zp)
        el_term = Omega_el * ((a - a0) / (1.0 - a0))**2
        E = np.sqrt(0.30 * (1.0 + zp)**3 + el_term)
        return 1.0 / ((1.0 + zp) * E)
    dt_develop, _ = quad(integrand, z_kin, 25.0)
    return t_H_wb * dt_develop, z_kin, z_el

print("--- JAMES WEBB (JWST) GALAXIES AGE COMPARISON ---")
print(f"{'Galaxy':18s} | {'z_obs':6s} | {'LCDM Age':10s} | {'WB z_kin':8s} | {'WB z_el':7s} | {'WB Dev Time':14s}")
print("-" * 78)

for name, z_o in jwst_galaxies:
    t_l = age_lcdm(z_o)
    t_w, zk, ze = age_wobbly_bubble(z_o)
    print(f"{name:18s} | {z_o:6.2f} | {t_l*1000:6.0f} Myr | {zk:8.2f} | {ze:7.2f} | {t_w:6.2f} Gyr ({t_w*1000:.0f} Myr)")

# 4. Visualization
z_range = np.linspace(2, 16, 100)
ages_l = [age_lcdm(zv) for zv in z_range]
ages_w = [age_wobbly_bubble(zv)[0] for zv in z_range]
z_kins = [decompose_redshift_wb(zv)[0] for zv in z_range]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))

ax1.plot(z_range, ages_l, color='navy', linestyle='--', linewidth=2.5, label='Standard LCDM (time since Big Bang)')
ax1.plot(z_range, ages_w, color='crimson', linewidth=2.5, label='Wobbly-Bubble (elastic stress relief)')
ax1.axhspan(0, 0.5, color='red', alpha=0.12, label='Crisis Zone (< 500 Myr: insufficient galaxy growth time)')

for name, z_o in jwst_galaxies:
    ax1.plot(z_o, age_lcdm(z_o), 'bo', markersize=7)
    ax1.plot(z_o, age_wobbly_bubble(z_o)[0], 'ro', markersize=7)
    ax1.annotate(name, (z_o, age_wobbly_bubble(z_o)[0] + 0.18), fontsize=8.5, ha='center')

ax1.set_xlabel('Observed redshift (z_obs)')
ax1.set_ylabel('Galaxy development time [Gyr]')
ax1.set_title('Resolving the JWST Crisis: How much time did galaxies have to grow?')
ax1.grid(True, linestyle='--', alpha=0.5)
ax1.legend()

ax2.plot(z_range, z_range, color='gray', linestyle=':', label='Total Redshift (z_obs)')
ax2.plot(z_range, z_kins, color='darkgreen', linewidth=2.5, label='Kinematic Expansion Redshift (z_kin)')
ax2.fill_between(z_range, z_kins, z_range, color='orange', alpha=0.25, label='Elastic Strain Redshift (Bubble edge)')

ax2.set_xlabel('Observed redshift (z_obs)')
ax2.set_ylabel('Redshift Components')
ax2.set_title('Redshift Decomposition in Wobbly-Bubble')
ax2.grid(True, linestyle='--', alpha=0.5)
ax2.legend()

plt.tight_layout()
plt.show()
