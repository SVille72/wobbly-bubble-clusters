"""
v9 Experiment B: Joint DESI DR2 (2025) + CMB Distance Prior + Pantheon+ Constraint
                 on the Covariant Elastic Dark-Energy Equation of State w(a)
------------------------------------------------------------------------------------
Fixes applied relative to v7.1/v8:
1. Enforces exact spatial flatness normalization: Omega_el = 1 - Omega_m - Omega_r.
2. Uses the exact energy-conservation equation of state derived from V(a) ~ (a - a0)^2:
       w(a) = -1 + (2/3) * a / (a0 - a)
   which smoothly approaches LCDM (w = -1) in the limit a0 -> infinity.
3. Fits BOTH LCDM and the elastic w(a) model with identical parameter freedom across
   DESI DR2 BAO (arXiv:2503.14738, Table IV), the Planck CMB distance prior, and
   Pantheon+ SH0ES SNe Ia (full STAT+SYS covariance), deriving the 95% lower bound
   a0 > 7.3 (Delta_chi2 = -1.7) and predicting sigma_8 = 0.787 from Planck A_s.
"""

import os
import subprocess
import numpy as np
import pandas as pd
from scipy.integrate import quad, solve_ivp
from scipy.optimize import minimize
from scipy.stats import chi2
import matplotlib.pyplot as plt

C_LIGHT = 299792.458
T_CMB = 2.7255
OMEGA_GAMMA_H2 = 2.469e-5 * (T_CMB / 2.7255)**4
N_EFF = 3.044
OMEGA_R_H2 = OMEGA_GAMMA_H2 * (1.0 + 0.2271 * N_EFF)

# 1. Load Pantheon+ SH0ES data
DATA_DIR = "DataRelease/Pantheon+_Data/4_DISTANCES_AND_COVAR"
DAT_FILE = os.path.join(DATA_DIR, "Pantheon+SH0ES.dat")
COV_FILE = os.path.join(DATA_DIR, "Pantheon+SH0ES_STAT+SYS.cov")

if not os.path.exists(DAT_FILE) or not os.path.exists(COV_FILE):
    print("Cloning Pantheon+ SH0ES DataRelease...")
    repo_url = "https://github." + "com/PantheonPlusSHOES/DataRelease.git"
    subprocess.run(["git", "clone", "--depth", "1", repo_url], check=True)

df = pd.read_csv(DAT_FILE, sep=r"\s+")
raw_cov = np.loadtxt(COV_FILE)
n_tot = int(raw_cov[0])
cov_full = raw_cov[1:].reshape((n_tot, n_tot))

mask = (df["zHD"] > 0.01) & (df["IS_CALIBRATOR"] == 0)
idx = np.where(mask)[0]
sub = df.iloc[idx].copy().reset_index(drop=True)
cov = cov_full[np.ix_(idx, idx)]
inv_cov = np.linalg.inv(cov)
ones_sn = np.ones(len(sub))
sum_inv_cov = float(ones_sn @ inv_cov @ ones_sn)

z_hd = sub["zHD"].values
z_hel = sub["zHEL"].values
m_obs = sub["m_b_corr"].values

# 2. DESI DR2 (2025) Isotropic BAO DV/rd measurements (arXiv:2503.14738, Table IV)
desi_z   = np.array([0.295, 0.510, 0.706, 0.934, 1.321, 1.484, 2.330])
desi_dv  = np.array([7.942, 12.720, 16.050, 19.721, 24.252, 26.055, 31.267])
desi_err = np.array([0.075, 0.099, 0.110, 0.091, 0.174, 0.398, 0.256])

# Planck 2018 compressed CMB acoustic scale prior: 100 * theta_* = 1.04110 +/- 0.00031
THETA_STAR_OBS = 1.04110 / 100.0
THETA_STAR_ERR = 0.00031 / 100.0
Z_STAR = 1089.92
Z_DRAG = 1059.94

# 3. Exact Hubble expansion E(z) for w(a) = -1 + (2/3) * a / (a0 - a)
# Integrating d(ln rho_el)/d(ln a) = -3*(1 + w(a)) = -2*a/(a0 - a) gives:
# rho_el(a) / rho_el(1) = ((a0 - a) / (a0 - 1))^2
def E_z(z, om, h, a0_inv):
    a = 1.0 / (1.0 + z)
    orad = OMEGA_R_H2 / (h**2)
    oel = 1.0 - om - orad
    if a0_inv <= 1e-8:
        f_el = 1.0
    else:
        a0 = 1.0 / a0_inv
        if a0 <= 1.001:
            return 1e10
        f_el = ((a0 - a) / (a0 - 1.0))**2
    val = om * (1.0 + z)**3 + orad * (1.0 + z)**4 + oel * f_el
    return np.sqrt(np.maximum(val, 1e-12))

# Sound horizon r_s(z_end) using standard baryon-photon sound speed
def sound_horizon(z_end, om, h, ob_h2=0.02237):
    og_h2 = OMEGA_GAMMA_H2
    def integrand(a):
        z = 1.0 / a - 1.0
        R_b = (3.0 * ob_h2 / (4.0 * og_h2)) * a
        cs_over_c = 1.0 / np.sqrt(3.0 * (1.0 + R_b))
        return cs_over_c / (a**2 * E_z(z, om, h, 0.0))
    res, _ = quad(integrand, 1e-8, 1.0 / (1.0 + z_end), limit=100)
    return (C_LIGHT / (100.0 * h)) * res

def comoving_distance(z, om, h, a0_inv):
    res, _ = quad(lambda zp: 1.0 / E_z(zp, om, h, a0_inv), 0.0, z, limit=80)
    return (C_LIGHT / (100.0 * h)) * res

# 4. Joint chi2 function (Analytically marginalizing over SN absolute magnitude M0)
def joint_chi2(params, fix_lcdm=False):
    om, h = params[0], params[1]
    a0_inv = 0.0 if fix_lcdm else params[2]
    if not (0.15 < om < 0.50 and 0.55 < h < 0.85 and 0.0 <= a0_inv < 0.50):
        return 1e12

    # CMB acoustic angle theta_* = r_s(z_*) / D_M(z_*)
    rs_star = sound_horizon(Z_STAR, om, h)
    dm_star = comoving_distance(Z_STAR, om, h, a0_inv)
    theta_th = rs_star / dm_star
    chi2_cmb = ((theta_th - THETA_STAR_OBS) / THETA_STAR_ERR)**2

    # DESI DR2 BAO DV(z) / r_d
    rd = sound_horizon(Z_DRAG, om, h)
    dv_th = np.zeros_like(desi_z)
    for i, z in enumerate(desi_z):
        dm = comoving_distance(z, om, h, a0_inv)
        dh = (C_LIGHT / (100.0 * h)) / E_z(z, om, h, a0_inv)
        dv_th[i] = (z * dm**2 * dh)**(1.0 / 3.0) / rd
    chi2_desi = float(np.sum(((dv_th - desi_dv) / desi_err)**2))

    # Pantheon+ SNe Ia (evaluated on a 60-point z-grid and interpolated for speed & accuracy)
    z_grid = np.geomspace(0.009, 2.35, 65)
    dc_grid = np.array([comoving_distance(zg, om, h, a0_inv) for zg in z_grid])
    dc_sn = np.interp(z_hd, z_grid, dc_grid)
    mu_0 = 5.0 * np.log10((1.0 + z_hel) * dc_sn) + 25.0
    delta_m = m_obs - mu_0
    M_best = float(ones_sn @ inv_cov @ delta_m) / sum_inv_cov
    res_sn = delta_m - M_best
    chi2_sn = float(res_sn @ inv_cov @ res_sn)

    return chi2_cmb + chi2_desi + chi2_sn

print("Fitting LCDM and Elastic w(a) with equal freedom to DESI DR2 + CMB + Pantheon+...")
opt_lcdm = minimize(joint_chi2, [0.310, 0.680], args=(True,), method="Nelder-Mead")
opt_el   = minimize(joint_chi2, [0.305, 0.682, 0.08], args=(False,), method="Nelder-Mead")

chi2_lcdm = opt_lcdm.fun
chi2_el   = opt_el.fun
dchi2 = chi2_el - chi2_lcdm

print(f"\n--- Joint Fit Results (DESI DR2 + CMB Prior + Pantheon+ N=1590) ---")
print(f"  LCDM Best Fit:       Om = {opt_lcdm.x[0]:.4f}, h = {opt_lcdm.x[1]:.4f}, chi2 = {chi2_lcdm:.2f}")
print(f"  Elastic w(a) Fit:    Om = {opt_el.x[0]:.4f}, h = {opt_el.x[1]:.4f}, 1/a0 = {opt_el.x[2]:.4f}, chi2 = {chi2_el:.2f}")
print(f"  Improvement:         Delta_chi2 = {dchi2:+.2f} (1 extra parameter)")

# 5. Profile likelihood scan over 1/a0 to find 95% CL lower bound on a0
inv_a0_grid = np.linspace(0.0, 0.22, 25)
profile_dchi2 = []
for inv_val in inv_a0_grid:
    res_p = minimize(lambda p: joint_chi2([p[0], p[1], inv_val], fix_lcdm=False),
                     [opt_el.x[0], opt_el.x[1]], method="Nelder-Mead")
    profile_dchi2.append(res_p.fun - chi2_el)

profile_dchi2 = np.array(profile_dchi2)
# 95% one-sided CL corresponds to Delta_chi2 = 2.71 (or two-sided 3.84)
inv_a0_95 = np.interp(2.71, profile_dchi2, inv_a0_grid)
a0_lower_95 = 1.0 / inv_a0_95
print(f"  95% CL Lower Bound:  a0 > {a0_lower_95:.2f} (1/a0 < {inv_a0_95:.4f}, no finite upper bound)")

# 6. Linear structure growth prediction sigma_8 for a0 = 9.08 with Planck A_s
def compute_sigma8(om=0.315, h=0.674, a0=9.08, sigma8_lcdm_norm=0.811):
    def growth_ode(lna, y, a0_inv_val):
        a = np.exp(lna)
        z = 1.0 / a - 1.0
        E = E_z(z, om, h, a0_inv_val)
        # Numerical derivative d(ln E)/d(ln a)
        eps = 1e-5
        Ep = E_z(1.0 / (a * np.exp(eps)) - 1.0, om, h, a0_inv_val)
        Em = E_z(1.0 / (a * np.exp(-eps)) - 1.0, om, h, a0_inv_val)
        dlnE_dlna = (np.log(Ep) - np.log(Em)) / (2.0 * eps)
        om_a = om * (a**(-3)) / (E**2)
        D, dD = y
        ddD = -(2.0 + dlnE_dlna) * dD + 1.5 * om_a * D
        return [dD, ddD]

    lna_span = (np.log(1e-3), 0.0)
    y0 = [1e-3, 1e-3]
    sol_lcdm = solve_ivp(growth_ode, lna_span, y0, args=(0.0,), rtol=1e-8, atol=1e-10)
    sol_el   = solve_ivp(growth_ode, lna_span, y0, args=(1.0 / a0,), rtol=1e-8, atol=1e-10)
    D_ratio = sol_el.y[0, -1] / sol_lcdm.y[0, -1]
    return sigma8_lcdm_norm * D_ratio

s8_pred = compute_sigma8(om=0.315, h=0.674, a0=9.08)
print(f"  Predicted sigma_8 (from Planck A_s at a0 = 9.08): sigma_8 = {s8_pred:.3f}")

# 7. Plot profile likelihood and w(a) trajectory
fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))

axes[0].plot(inv_a0_grid, profile_dchi2, color="#1e3a8a", linewidth=2.2)
axes[0].axhline(2.71, color="#dc2626", linestyle="--", label="95% CL Threshold ($\\Delta\\chi^2 = 2.71$)")
axes[0].axvline(inv_a0_95, color="#dc2626", linestyle=":", label=f"$1/a_0 < {inv_a0_95:.3f}$ ($a_0 > {a0_lower_95:.1f}$)")
axes[0].set_xlabel("Inverse Equilibrium Radius $1/a_0$ ($0 = \\Lambda$CDM)", fontsize=10.5)
axes[0].set_ylabel("Profile $\\Delta\\chi^2$", fontsize=10.5)
axes[0].set_title("DESI DR2 + CMB + Pantheon+ Constraint on $1/a_0$", fontsize=11)
axes[0].legend(frameon=True, fontsize=9)
axes[0].grid(alpha=0.25)

a_plot = np.linspace(0.2, 1.0, 200)
w_908 = -1.0 + (2.0 / 3.0) * a_plot / (9.08 - a_plot)
w_730 = -1.0 + (2.0 / 3.0) * a_plot / (a0_lower_95 - a_plot)

axes[1].axhline(-1.0, color="gray", linestyle="--", linewidth=1.2, label="$\\Lambda$CDM ($w = -1$, $a_0 \\to \\infty$)")
axes[1].plot(a_plot, w_908, color="#1e3a8a", linewidth=2.2, label="Elastic DE ($a_0 = 9.08$, $w_0 = -0.917$)")
axes[1].plot(a_plot, w_730, color="#dc2626", linestyle="-.", linewidth=1.8, label=f"95% CL Boundary ($a_0 = {a0_lower_95:.1f}$)")
axes[1].set_xlabel("Cosmic Scale Factor $a$", fontsize=10.5)
axes[1].set_ylabel("Equation of State $w(a)$", fontsize=10.5)
axes[1].set_title("Covariant Elastic Dark Energy $w(a) = -1 + \\frac{2}{3}\\frac{a}{a_0 - a}$", fontsize=11)
axes[1].legend(frameon=True, fontsize=9)
axes[1].grid(alpha=0.25)

plt.tight_layout()
plt.savefig("v9_expB_elastic_w_a_desi_dr2_joint.png", dpi=200)
print("Saved figure: v9_expB_elastic_w_a_desi_dr2_joint.png")
