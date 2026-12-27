import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad

# ==============================================================================
# Wobbly-Bubble-Clusters: Experiment 11c (DESI DR2 BAO Extension)
# Evaluates Planck 2018 CMB acoustic scale theta_* and DESI DR2 (2025) BAO
# angle-averaged distance ratios D_V(z) / r_d (arXiv:2503.14738, Table IV)
# against Wobbly-Bubble-Clusters Global (H0 = 67.4) vs. Local Shell (H0 = 73.59).
# ==============================================================================

c_km_s = 299792.458
T_cmb = 2.7255
theta_planck_deg = np.degrees(0.010411)  # 0.5965 deg (Planck 2018)

# 1. Standard Planck 2018 LCDM
H0_lcdm, Om_lcdm, Ob_lcdm, Or_lcdm = 67.4, 0.315, 0.0493, 9.15e-5
Ol_lcdm = 1.0 - Om_lcdm - Or_lcdm

# 2. Wobbly-Bubble Global Background (H0 = 67.4, Elastic Tension Omega_el = 0.687)
H0_wb_glob, Om_wb, Ob_wb, Or_wb = 67.4, 0.300, 0.0493, 9.15e-5
Oel_wb, a0 = 0.687, 9.08

# 3. Wobbly-Bubble Local Shell (H0 = 73.59, Elastic Tension Omega_el = 0.687)
H0_wb_loc = 73.59

z_star, z_drag = 1089.92, 1059.94

def E_lcdm(z):
    return np.sqrt(Or_lcdm * (1.0 + z)**4 + Om_lcdm * (1.0 + z)**3 + Ol_lcdm)

def E_wb(z):
    a = 1.0 / (1.0 + z)
    el_term = Oel_wb * (((a - a0) / (1.0 - a0))**2)
    return np.sqrt(Or_wb * (1.0 + z)**4 + Om_wb * (1.0 + z)**3 + el_term)

def sound_horizon(z_eval, H0, Ob, E_func):
    omega_b = Ob * ((H0 / 100.0)**2)
    def integrand(z):
        R_b = 31500.0 * omega_b * ((T_cmb / 2.7)**(-4)) / (1.0 + z)
        c_s = 1.0 / np.sqrt(3.0 * (1.0 + R_b))
        return c_s / E_func(z)
    val, _ = quad(integrand, z_eval, 1e6, limit=200)
    return (c_km_s / H0) * val

def comoving_distance(z_eval, H0, E_func):
    val, _ = quad(lambda z: 1.0 / E_func(z), 0.0, z_eval, limit=200)
    return (c_km_s / H0) * val

# Acoustic angles at recombination
theta_lcdm = np.degrees(sound_horizon(z_star, H0_lcdm, Ob_lcdm, E_lcdm) / comoving_distance(z_star, H0_lcdm, E_lcdm))
theta_wb_glob = np.degrees(sound_horizon(z_star, H0_wb_glob, Ob_wb, E_wb) / comoving_distance(z_star, H0_wb_glob, E_wb))
theta_wb_loc = np.degrees(sound_horizon(z_star, H0_wb_loc, Ob_wb, E_wb) / comoving_distance(z_star, H0_wb_loc, E_wb))

# Sound horizon at baryon drag epoch
rd_lcdm = sound_horizon(z_drag, H0_lcdm, Ob_lcdm, E_lcdm)
rd_wb_glob = sound_horizon(z_drag, H0_wb_glob, Ob_wb, E_wb)
rd_wb_loc = sound_horizon(z_drag, H0_wb_loc, Ob_wb, E_wb)

# DESI DR2 (2025) Isotropic Angle-Averaged BAO Measurements (arXiv:2503.14738, Table IV)
desi_dr2_bao_data = [
    {"tracer": "BGS",        "z_eff": 0.295, "DV_rd": 7.942,  "err": 0.075},
    {"tracer": "LRG1",       "z_eff": 0.510, "DV_rd": 12.720, "err": 0.099},
    {"tracer": "LRG2",       "z_eff": 0.706, "DV_rd": 16.050, "err": 0.110},
    {"tracer": "LRG3+ELG1",  "z_eff": 0.934, "DV_rd": 19.721, "err": 0.091},
    {"tracer": "ELG2",       "z_eff": 1.321, "DV_rd": 24.252, "err": 0.174},
    {"tracer": "QSO",        "z_eff": 1.484, "DV_rd": 26.055, "err": 0.398},
    {"tracer": "Lya QSO",    "z_eff": 2.330, "DV_rd": 31.267, "err": 0.256},
]

def DV_over_rd(z, H0, rd, E_func):
    DM = comoving_distance(z, H0, E_func)
    DH = (c_km_s / H0) / E_func(z)
    return ((z * (DM**2) * DH)**(1.0 / 3.0)) / rd

print("=== Experiment 11c: CMB Acoustic Scale & DESI DR2 (2025) BAO Test ===")
print(f"Planck 2018 Observed Acoustic Angle:    theta_* = {theta_planck_deg:.4f} deg (100*theta_* = 1.0411 rad)")
print(f"Standard LCDM (H0 = 67.4):              theta_* = {theta_lcdm:.4f} deg ({(theta_lcdm-theta_planck_deg)/theta_planck_deg*100:+.2f}%)")
print(f"Wobbly-Bubble Global (H0 = 67.4):       theta_* = {theta_wb_glob:.4f} deg ({(theta_wb_glob-theta_planck_deg)/theta_planck_deg*100:+.2f}%)")
print(f"Wobbly-Bubble Local Shell (H0 = 73.59): theta_* = {theta_wb_loc:.4f} deg ({(theta_wb_loc-theta_planck_deg)/theta_planck_deg*100:+.2f}%)")
print()

print(f"{'DESI Tracer':<12} | {'z_eff':>5} | {'DR2 DV/rd':>10} | {'LCDM':>8} | {'WB Glob':>8} | {'WB Loc':>8}")
print("-" * 66)

chi2_l, chi2_wg, chi2_wl = 0.0, 0.0, 0.0
for row in desi_dr2_bao_data:
    z, obs, err = row["z_eff"], row["DV_rd"], row["err"]
    pred_l  = DV_over_rd(z, H0_lcdm, rd_lcdm, E_lcdm)
    pred_wg = DV_over_rd(z, H0_wb_glob, rd_wb_glob, E_wb)
    pred_wl = DV_over_rd(z, H0_wb_loc, rd_wb_loc, E_wb)

    chi2_l  += ((obs - pred_l) / err)**2
    chi2_wg += ((obs - pred_wg) / err)**2
    chi2_wl += ((obs - pred_wl) / err)**2

    print(f"{row['tracer']:<12} | {z:5.3f} | {obs:10.3f} | {pred_l:8.3f} | {pred_wg:8.3f} | {pred_wl:8.3f}")

print("-" * 66)
print("DESI DR2 BAO Goodness-of-Fit (7 isotropic distance bins):")
print(f"  Standard LCDM (H0 = 67.4):              chi2 = {chi2_l:.2f}")
print(f"  Wobbly-Bubble Global (H0 = 67.4):       chi2 = {chi2_wg:.2f} (Delta_chi2 = {chi2_wg - chi2_l:+.2f})")
print(f"  Wobbly-Bubble Local Shell (H0 = 73.59): chi2 = {chi2_wl:.2f}")

# Visualization
z_grid = np.linspace(0.05, 2.5, 200)
dv_l_arr  = np.array([DV_over_rd(z, H0_lcdm, rd_lcdm, E_lcdm) for z in z_grid])
dv_wg_arr = np.array([DV_over_rd(z, H0_wb_glob, rd_wb_glob, E_wb) for z in z_grid])
dv_wl_arr = np.array([DV_over_rd(z, H0_wb_loc, rd_wb_loc, E_wb) for z in z_grid])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=150)

z_obs_arr = np.array([r["z_eff"] for r in desi_dr2_bao_data])
dv_obs_arr = np.array([r["DV_rd"] for r in desi_dr2_bao_data])
err_obs_arr = np.array([r["err"] for r in desi_dr2_bao_data])
pred_l_pts = np.array([DV_over_rd(z, H0_lcdm, rd_lcdm, E_lcdm) for z in z_obs_arr])

# Left Panel: Angle-Averaged BAO Distance Ratio
ax1.plot(z_grid, dv_l_arr, '--', color='#1e3a8a', linewidth=2.0,
         label=rf'Standard $\Lambda$CDM ($H_0=67.4$, $\chi^2={chi2_l:.1f}$)')
ax1.plot(z_grid, dv_wg_arr, '-', color='#dc2626', linewidth=2.4,
         label=rf'Wobbly-Bubble Global ($H_0=67.4$, $\chi^2={chi2_wg:.1f}$)')
ax1.plot(z_grid, dv_wl_arr, '-.', color='#d97706', linewidth=1.9,
         label=rf'Wobbly-Bubble Local ($H_0=73.59$, $\chi^2={chi2_wl:.1f}$)')
ax1.errorbar(z_obs_arr, dv_obs_arr, yerr=err_obs_arr, fmt='o', color='#111827',
             markersize=6, capsize=3.5, zorder=5, label='DESI DR2 BAO Measurements (2025)')

ax1.set_title("DESI DR2 Baryon Acoustic Oscillation (BAO) Distance Scale", fontsize=10.8, fontweight='bold')
ax1.set_xlabel(r"Effective Redshift ($z_{\mathrm{eff}}$)", fontsize=10)
ax1.set_ylabel(r"Angle-Averaged BAO Distance Ratio $D_V(z) / r_d$", fontsize=10)
ax1.set_xlim(0, 2.5)
ax1.set_ylim(0, 35)
ax1.grid(True, linestyle=':', alpha=0.6)
ax1.legend(loc='upper left', fontsize=8.2)

# Right Panel: Normalized Distance Ratio Relative to Planck LCDM
ax2.axhline(1.0, color='#111827', linestyle=':', linewidth=1.2, label=r'Planck $\Lambda$CDM Baseline')
ax2.plot(z_grid, dv_wg_arr / dv_l_arr, '-', color='#dc2626', linewidth=2.3,
         label=r'WB Global ($H_0=67.4$) / $\Lambda$CDM')
ax2.plot(z_grid, dv_wl_arr / dv_l_arr, '-.', color='#d97706', linewidth=1.9,
         label=r'WB Local ($H_0=73.59$) / $\Lambda$CDM')
ax2.errorbar(z_obs_arr, dv_obs_arr / pred_l_pts, yerr=err_obs_arr / pred_l_pts,
             fmt='o', color='#1e3a8a', markersize=6, capsize=3.5, label=r'DESI DR2 Data / $\Lambda$CDM')

ax2.set_title("Global vs. Local Bubble Expansion in DESI DR2 BAO", fontsize=10.8, fontweight='bold')
ax2.set_xlabel(r"Effective Redshift ($z_{\mathrm{eff}}$)", fontsize=10)
ax2.set_ylabel(r"Normalized Distance Ratio $(D_V / r_d) / (D_V / r_d)_{\Lambda\mathrm{CDM}}$", fontsize=10)
ax2.set_xlim(0, 2.5)
ax2.set_ylim(0.95, 1.04)
ax2.grid(True, linestyle=':', alpha=0.6)
ax2.legend(loc='lower right', fontsize=8.2)

plt.tight_layout()
plt.savefig("wobbly_bubble_desi_dr2_bao_exp11c.png", dpi=150)
plt.show()
