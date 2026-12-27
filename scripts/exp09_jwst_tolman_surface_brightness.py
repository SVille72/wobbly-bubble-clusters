# -*- coding: utf-8 -*-
"""
Wobbly-Bubble-Clusters: Experiment 9
Tolman Surface Brightness Test Prediction for High-Redshift JWST Galaxies
"""

import numpy as np
import matplotlib.pyplot as plt

kappa_el = 0.22
alpha_el = 1.35

jwst_galaxies = [
    {"name": "GN-z11",           "z_obs": 10.60},
    {"name": "GHZ2 / GLASS-z12", "z_obs": 12.34},
    {"name": "JADES-GS-z13-0",   "z_obs": 13.20},
    {"name": "JADES-GS-z14-0",   "z_obs": 14.32},
]

def decompose_redshift_wb(z_obs):
    z_grid = np.linspace(0.0, z_obs, 20000)
    z_el = kappa_el * (z_grid ** alpha_el)
    idx = np.argmin(np.abs((1.0 + z_grid) * (1.0 + z_el) - (1.0 + z_obs)))
    return z_grid[idx], z_el[idx]

z_arr = np.linspace(0.1, 16.0, 300)
z_kin_arr = np.zeros_like(z_arr)
z_el_arr = np.zeros_like(z_arr)

for i, zo in enumerate(z_arr):
    zk, ze = decompose_redshift_wb(zo)
    z_kin_arr[i] = zk
    z_el_arr[i] = ze

dimming_lcdm = 10.0 * np.log10(1.0 + z_arr)
dimming_wb   = 7.5 * np.log10(1.0 + z_kin_arr) + 2.5 * np.log10(1.0 + z_arr)
dimming_tl   = 2.5 * np.log10(1.0 + z_arr)
delta_mu_wb  = dimming_wb - dimming_lcdm

print("=== Experiment 9: Tolman Surface Brightness Predictions for JWST ===")
print(f"{'Galaxy':<18} | {'z_obs':>6} | {'z_kin':>6} | {'z_el':>6} | {'Delta_mu_SB [mag]':>17} | {'SB Boost (WB/LCDM)':>18}")
print("-" * 82)

jwst_results = []
for g in jwst_galaxies:
    zo = g["z_obs"]
    zk, ze = decompose_redshift_wb(zo)
    dmu = -7.5 * np.log10(1.0 + ze)
    boost = (1.0 + ze)**3
    jwst_results.append((g["name"], zo, zk, ze, dmu, boost))
    print(f"{g['name']:<18} | {zo:6.2f} | {zk:6.2f} | {ze:6.2f} | {dmu:+17.2f} | {boost:17.1f}x")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=150)

# Left Panel: Total Tolman Dimming
ax1.plot(z_arr, dimming_lcdm, '--', color='#1e3a8a', linewidth=2.2,
         label=r'Standard $\Lambda$CDM: $(1+z_{\mathrm{obs}})^{-4}$')
ax1.plot(z_arr, dimming_wb, '-', color='#dc2626', linewidth=2.5,
         label=r'Wobbly-Bubble: $(1+z_{\mathrm{kin}})^{-3}(1+z_{\mathrm{obs}})^{-1}$')
ax1.plot(z_arr, dimming_tl, ':', color='#059669', linewidth=2.0,
         label=r'Static Tired Light (Ruled Out): $(1+z_{\mathrm{obs}})^{-1}$')

for name, zo, zk, ze, dmu, boost in jwst_results:
    dim_g = 7.5 * np.log10(1.0 + zk) + 2.5 * np.log10(1.0 + zo)
    ax1.scatter(zo, dim_g, color='#dc2626', edgecolor='black', zorder=5, s=45)

ax1.set_title("Tolman Surface Brightness Dimming vs. Redshift", fontsize=11, fontweight='bold')
ax1.set_xlabel(r"Observed Redshift ($z_{\mathrm{obs}}$)", fontsize=10)
ax1.set_ylabel(r"Surface Brightness Dimming $\Delta\mu_{\mathrm{Tolman}}$ [mag / arcsec$^2$]", fontsize=10)
ax1.set_xlim(0, 16)
ax1.set_ylim(0, 13.5)
ax1.grid(True, linestyle=':', alpha=0.6)
ax1.legend(loc='upper left', fontsize=8.8)

# Right Panel: Predicted Surface Brightness Excess
ax2.axhline(0, color='#1e3a8a', linestyle='--', linewidth=1.5, label=r'Standard $\Lambda$CDM Baseline ($\Delta\mu_{\mathrm{SB}} = 0$)')
ax2.fill_between(z_arr, delta_mu_wb, 0, color='#fee2e2', alpha=0.65, label='Elastic Tension Brightness Relief Zone')
ax2.plot(z_arr, delta_mu_wb, '-', color='#dc2626', linewidth=2.5,
         label=r'Wobbly-Bubble Excess: $-7.5 \log_{10}(1 + z_{\mathrm{el}})$')

staggered_offsets = [
    (-75, -26),  # GN-z11
    (-35,  36),  # GHZ2 / GLASS-z12
    (-30, -34),  # JADES-GS-z13-0
    (-55,  18),  # JADES-GS-z14-0
]

for (name, zo, zk, ze, dmu, boost), (dx, dy) in zip(jwst_results, staggered_offsets):
    ax2.scatter(zo, dmu, color='#dc2626', edgecolor='black', zorder=5, s=50)
    ax2.annotate(f"{name}\n({dmu:+.2f} mag / {boost:.1f}x)",
                 xy=(zo, dmu), xytext=(dx, dy), textcoords='offset points',
                 fontsize=7.6, fontweight='bold', color='#111827',
                 bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='#cbd5e1', alpha=0.9),
                 arrowprops=dict(arrowstyle='->', color='#475569', lw=0.9))

ax2.set_title(r"Predicted JWST Surface Brightness Excess Relative to $\Lambda$CDM", fontsize=11, fontweight='bold')
ax2.set_xlabel(r"Observed Redshift ($z_{\mathrm{obs}}$)", fontsize=10)
ax2.set_ylabel(r"Surface Brightness Residual $\Delta\mu_{\mathrm{SB}} = \mu_{\mathrm{WB}} - \mu_{\Lambda\mathrm{CDM}}$ [mag]", fontsize=10)
ax2.set_xlim(0, 16)
ax2.set_ylim(-4.3, 0.6)
ax2.grid(True, linestyle=':', alpha=0.6)
ax2.legend(loc='lower left', fontsize=8.4)

plt.tight_layout()
plt.savefig("wobbly_bubble_tolman_jwst_exp9_v2.png", dpi=150)
plt.show()
