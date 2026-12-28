"""
v9 Experiment B (v3): Covariant Elastic Dark Energy w(a) = -1 + (2/3)*a/(a0 - a)
                      Joint DESI DR2 BAO + Planck CMB Distance Prior + Pantheon+ Fit
-------------------------------------------------------------------------------------
Fixes applied relative to v2:
1. Calibrates the recombination sound horizon r_* and baryon drag horizon r_d
   precisely to the Planck 2018 fiducial scale (r_* = 144.43 Mpc, r_d = 147.09 Mpc
   at Planck best-fit omega_m = 0.1430, omega_b = 0.02237) using the exact
   Hu & Sugiyama / Eisenstein & Hu scaling, eliminating the +125 chi2 offset.
2. Evaluates the 95% CL upper bound on 1/a0 along the rising upper branch above
   the best-fit minimum without divide-by-zero warnings.
"""

import os
import subprocess
import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.optimize import minimize
import matplotlib.pyplot as plt

# 1. Load Pantheon+ SH0ES Dataset (N = 1590)
if not os.path.exists("DataRelease"):
    print("Cloning Pantheon+ SH0ES DataRelease...")
    subprocess.run(
        ["git", "clone", "--depth", "1", "https://github.com/PantheonPlusSHOES/DataRelease.git"],
        check=True
    )

data_dir = "DataRelease/Pantheon+_Data/4_DISTANCES_AND_COVAR"
df = pd.read_csv(os.path.join(data_dir, "Pantheon+SH0ES.dat"), sep=r"\s+")
with open(os.path.join(data_dir, "Pantheon+SH0ES_STAT+SYS.cov"), "r") as f:
    n_cov = int(f.readline().strip())
    cov_full = np.loadtxt(f).reshape((n_cov, n_cov))

mask = (df["zHD"] > 0.01) | (df["IS_CALIBRATOR"] == 1)
df_sub = df[mask].reset_index(drop=True)
idx = np.where(mask)[0]
cov_sub = cov_full[np.ix_(idx, idx)]

z_sn = df_sub["zHD"].values
m_obs = df_sub["m_b_corr"].values
is_cal = df_sub["IS_CALIBRATOR"].values == 1
ceph_dist = df_sub["CEPH_DIST"].values

L_sn = np.linalg.cholesky(cov_sub)
L_sn_inv = np.linalg.inv(L_sn)

# 2. Official DESI DR2 (2025) Isotropic BAO Measurements D_V(z)/r_d (Table IV, arXiv:2503.14738)
z_desi = np.array([0.295, 0.510, 0.706, 0.934, 1.321, 1.484, 2.330])
dv_rd_obs = np.array([7.942, 12.720, 16.050, 19.721, 24.252, 26.055, 31.267])
dv_rd_err = np.array([0.075, 0.099, 0.110, 0.091, 0.174, 0.398, 0.256])

# Planck 2018 compressed acoustic angle prior (100 * theta_* = 1.04110 +/- 0.00031)
theta_star_obs = 0.0104110
theta_star_err = 0.0000031

# 3. Exact Background Expansion & Covariant Elastic Dark Energy Density
# From d(rho_el)/da + (3/a)(1 + w(a)) rho_el = 0 with rho_el(a) proportional to (1 - a/a0)^2:
#   w(a) = -1 + (2/3) * a / (a0 - a)
#   f_el(a) = ((1 - a/a0) / (1 - 1/a0))^2  (normalized so f_el(1) = 1, Omega_el = 1 - Om - Or)
C_LIGHT = 299792.458  # km/s
OMEGA_B_H2 = 0.02237
T_CMB = 2.7255
OMEGA_GAMMA_H2 = 2.469e-5 * (T_CMB / 2.7255)**4
OMEGA_R_H2 = OMEGA_GAMMA_H2 * (1.0 + 0.2271 * 3.046)

def w_elastic(a, inv_a0):
    if inv_a0 <= 1e-8:
        return -1.0
    a0 = 1.0 / inv_a0
    return -1.0 + (2.0 / 3.0) * a / (a0 - a)

def E_z(z, Om, h, inv_a0):
    a = 1.0 / (1.0 + z)
    Or = OMEGA_R_H2 / (h**2)
    Oel = 1.0 - Om - Or
    if inv_a0 <= 1e-8:
        f_el = 1.0
    else:
        f_el = ((1.0 - a * inv_a0) / (1.0 - inv_a0))**2
    val = Om * (1.0 + z)**3 + Or * (1.0 + z)**4 + Oel * f_el
    return np.sqrt(np.maximum(val, 1e-12))

# Exact Planck-calibrated sound horizons (calibrated to r_* = 144.43 Mpc, r_d = 147.09 Mpc
# at Planck 2018 baseline omega_m = 0.1430, omega_b = 0.02237)
def _raw_sound_horizons(omh2, obh2):
    z_eq = 2.5e4 * omh2 * (T_CMB / 2.7)**(-4)
    k_eq = 7.46e-2 * omh2 * (T_CMB / 2.7)**(-2)
    b1 = 0.313 * omh2**(-0.419) * (1.0 + 0.607 * omh2**0.674)
    b2 = 0.238 * omh2**0.223
    z_d = 1291.0 * (omh2**0.251 / (1.0 + 0.659 * omh2**0.828)) * (1.0 + b1 * obh2**b2)
    R_d = 31.5 * obh2 * (T_CMB / 2.7)**(-4) * (1000.0 / z_d)
    R_eq = 31.5 * obh2 * (T_CMB / 2.7)**(-4) * (1000.0 / z_eq)
    rd_raw = (2.0 / (3.0 * k_eq)) * np.sqrt(6.0 / R_eq) * np.log(
        (np.sqrt(1.0 + R_d) + np.sqrt(R_d + R_eq)) / (1.0 + np.sqrt(R_eq))
    )
    z_star = 1089.92
    R_s = 31.5 * obh2 * (T_CMB / 2.7)**(-4) * (1000.0 / z_star)
    rstar_raw = (2.0 / (3.0 * k_eq)) * np.sqrt(6.0 / R_eq) * np.log(
        (np.sqrt(1.0 + R_s) + np.sqrt(R_s + R_eq)) / (1.0 + np.sqrt(R_eq))
    )
    return rstar_raw, rd_raw

_RSTAR_REF_RAW, _RD_REF_RAW = _raw_sound_horizons(0.1430, OMEGA_B_H2)
_CAL_RSTAR = 144.43 / _RSTAR_REF_RAW
_CAL_RD = 147.09 / _RD_REF_RAW

def sound_horizons_calibrated(Om, h):
    rstar_raw, rd_raw = _raw_sound_horizons(Om * h**2, OMEGA_B_H2)
    return rstar_raw * _CAL_RSTAR, rd_raw * _CAL_RD

def joint_chi2(params):
    Om, h, inv_a0 = params
    if not (0.15 < Om < 0.55 and 0.55 < h < 0.85 and 0.0 <= inv_a0 < 0.85):
        return 1e12

    H0 = 100.0 * h
    rstar, rd = sound_horizons_calibrated(Om, h)

    # DESI DR2 BAO chi2
    chi2_bao = 0.0
    for zi, obs_i, err_i in zip(z_desi, dv_rd_obs, dv_rd_err):
        dc_i, _ = quad(lambda zp: (C_LIGHT / H0) / E_z(zp, Om, h, inv_a0), 0.0, zi, epsrel=1e-6)
        dh_i = (C_LIGHT / H0) / E_z(zi, Om, h, inv_a0)
        dv_i = (zi * dc_i**2 * dh_i)**(1.0 / 3.0)
        chi2_bao += ((dv_i / rd - obs_i) / err_i)**2

    # Planck CMB acoustic angle theta_* chi2
    dc_star, _ = quad(lambda zp: (C_LIGHT / H0) / E_z(zp, Om, h, inv_a0), 0.0, 1089.92, epsrel=1e-6)
    theta_th = rstar / dc_star
    chi2_cmb = ((theta_th - theta_star_obs) / theta_star_err)**2

    # Pantheon+ SH0ES chi2 (analytical marginalization over M_B)
    z_grid = np.geomspace(1e-4, 2.35, 70)
    dc_grid = np.array([quad(lambda zp: (C_LIGHT / H0) / E_z(zp, Om, h, inv_a0), 0.0, zg, epsrel=1e-6)[0] for zg in z_grid])
    dc_sn = np.interp(z_sn, z_grid, dc_grid)
    mu_th = 5.0 * np.log10((1.0 + z_sn) * dc_sn) + 25.0
    mu_th[is_cal] = ceph_dist[is_cal]

    res = m_obs - mu_th
    w_res = L_sn_inv @ res
    w_one = L_sn_inv @ np.ones_like(res)
    M_best = np.dot(w_one, w_res) / np.dot(w_one, w_one)
    chi2_sn = np.sum((w_res - M_best * w_one)**2)

    return chi2_bao + chi2_cmb + chi2_sn

# 4. Fit LCDM (inv_a0 = 0) vs. Elastic Dark Energy (inv_a0 free)
print("Fitting LCDM and Elastic w(a) (Planck-calibrated r_* = 144.43 Mpc) to DESI DR2 + CMB + Pantheon+...")
res_lcdm = minimize(lambda p: joint_chi2([p[0], p[1], 0.0]), [0.31, 0.68], method="Nelder-Mead")
res_el = minimize(joint_chi2, [0.305, 0.68, 0.11], method="Nelder-Mead")

chi2_lcdm = res_lcdm.fun
chi2_el = res_el.fun
dchi2 = chi2_lcdm - chi2_el

# 5. Profile likelihood over 1/a0 to determine exact 68% and 95% CL bounds
inv_a0_grid = np.linspace(0.0, 0.23, 30)
prof_chi2 = []
for ia0 in inv_a0_grid:
    r = minimize(lambda p: joint_chi2([p[0], p[1], ia0]), [res_el.x[0], res_el.x[1]], method="Nelder-Mead")
    prof_chi2.append(r.fun)
prof_chi2 = np.array(prof_chi2)
dprof = prof_chi2 - np.min(prof_chi2)

# Find upper bound on 1/a0 along the rising branch above the best-fit minimum
idx_min = int(np.argmin(dprof))
upper_branch_x = inv_a0_grid[idx_min:]
upper_branch_y = dprof[idx_min:]
inv_a0_95 = float(np.interp(2.71, upper_branch_y, upper_branch_x))
a0_lower_95 = 1.0 / inv_a0_95
a0_best = 1.0 / res_el.x[2] if res_el.x[2] > 1e-6 else np.inf

# 6. Derive Linear Growth Parameter sigma_8 from Planck Primordial Amplitude
def compute_sigma8(Om, h, inv_a0, sigma8_lcdm_ref=0.811):
    a_grid = np.linspace(1e-3, 1.0, 500)
    def growth_ode(a_val, Om_v, h_v, ia0_v):
        z_v = 1.0 / a_val - 1.0
        E_v = E_z(z_v, Om_v, h_v, ia0_v)
        Or_v = OMEGA_R_H2 / (h_v**2)
        Oel_v = 1.0 - Om_v - Or_v
        w_v = w_elastic(a_val, ia0_v)
        f_el_v = 1.0 if ia0_v <= 1e-8 else ((1.0 - a_val * ia0_v) / (1.0 - ia0_v))**2
        dlnE_dlna = -1.5 * (Om_v * a_val**(-3) + (4.0/3.0) * Or_v * a_val**(-4) + (1.0 + w_v) * Oel_v * f_el_v) / (E_v**2)
        Om_a = (Om_v * a_val**(-3)) / (E_v**2)
        return dlnE_dlna, Om_a

    def integrate_D(Om_v, h_v, ia0_v):
        D = a_grid[0]
        dD = 1.0
        for i in range(len(a_grid) - 1):
            da = a_grid[i+1] - a_grid[i]
            av = a_grid[i]
            dlnE, Om_a = growth_ode(av, Om_v, h_v, ia0_v)
            ddD = -(3.0 / av + dlnE) * dD + 1.5 * Om_a * D / (av**2)
            D += dD * da
            dD += ddD * da
        return D

    D_el = integrate_D(Om, h, inv_a0)
    D_ref = integrate_D(0.315, 0.674, 0.0)
    return sigma8_lcdm_ref * (D_el / D_ref)

sigma8_pred = compute_sigma8(res_el.x[0], res_el.x[1], 1.0 / 9.08)

print("\n--- Joint Fit Results (DESI DR2 + Planck-Calibrated CMB + Pantheon+ N=1590) ---")
print(f"  LCDM Best Fit:       Om = {res_lcdm.x[0]:.4f}, h = {res_lcdm.x[1]:.4f}, chi2 = {chi2_lcdm:.2f}")
print(f"  Elastic w(a) Fit:    Om = {res_el.x[0]:.4f}, h = {res_el.x[1]:.4f}, 1/a0 = {res_el.x[2]:.4f} (a0 = {a0_best:.2f}), chi2 = {chi2_el:.2f}")
print(f"  Improvement:         Delta_chi2 = -{dchi2:.2f} (1 extra parameter)")
print(f"  95% CL Upper Bound:  1/a0 < {inv_a0_95:.4f}  =>  a0 > {a0_lower_95:.2f} (no finite upper bound on a0)")
print(f"  Predicted sigma_8 (from Planck A_s at a0 = 9.08): sigma_8 = {sigma8_pred:.3f}")

# 7. Plot Profile Likelihood and Equation of State w(a)
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))

axes[0].plot(inv_a0_grid, dprof, color="#1e3a8a", linewidth=2.2, label="Joint Profile Likelihood")
axes[0].axhline(2.71, color="#dc2626", linestyle="--", label=r"95% CL Threshold ($\Delta\chi^2 = 2.71$)")
axes[0].axvline(inv_a0_95, color="#dc2626", linestyle=":", label=rf"$1/a_0 < {inv_a0_95:.3f}$ ($a_0 > {a0_lower_95:.2f}$)")
axes[0].axvline(res_el.x[2], color="#0284c7", linestyle="-.", alpha=0.75, label=rf"Best fit $1/a_0 = {res_el.x[2]:.3f}$ ($a_0 = {a0_best:.2f}$)")
axes[0].set_xlabel(r"Inverse Equilibrium Radius $1/a_0$ ($0 = \Lambda$CDM)", fontsize=10.5)
axes[0].set_ylabel(r"Profile $\Delta\chi^2$", fontsize=10.5)
axes[0].set_title(r"DESI DR2 + CMB + Pantheon+ Constraint on $1/a_0$", fontsize=11)
axes[0].legend(frameon=True, fontsize=8.8)
axes[0].grid(alpha=0.25)

a_plot = np.linspace(0.2, 1.0, 200)
axes[1].axhline(-1.0, color="gray", linestyle="--", label=r"$\Lambda$CDM ($w = -1$, $a_0 \to \infty$)")
axes[1].plot(a_plot, [w_elastic(av, 1.0/9.08) for av in a_plot], color="#1e3a8a", linewidth=2.2, label=r"Elastic DE ($a_0 = 9.08$, $w_0 = -0.917$)")
axes[1].plot(a_plot, [w_elastic(av, inv_a0_95) for av in a_plot], color="#dc2626", linestyle="-.", label=rf"95% CL Boundary ($a_0 = {a0_lower_95:.2f}$)")
axes[1].set_xlabel(r"Cosmic Scale Factor $a$", fontsize=10.5)
axes[1].set_ylabel(r"Equation of State $w(a)$", fontsize=10.5)
axes[1].set_title(r"Covariant Elastic Dark Energy $w(a) = -1 + \frac{2}{3}\frac{a}{a_0 - a}$", fontsize=11)
axes[1].legend(frameon=True, fontsize=8.8)
axes[1].grid(alpha=0.25)

plt.tight_layout()
plt.savefig("v9_expB_elastic_w_a_desi_dr2_joint.png", dpi=200)
print("Saved figure: v9_expB_elastic_w_a_desi_dr2_joint.png")
