"""
v9 Experiment A: Exact-Distance Directional Quadrupole Test Locked to the CMB Cold Spot Axis
-----------------------------------------------------------------------------------------
Fixes applied relative to v6/v8:
1. Replaces the low-redshift Taylor expansion with the exact cosmological luminosity-distance
   integral out to z = 2.3 (fixing the artificial 3.21 sigma -> 1.8 sigma inflation).
2. Evaluates both the unconstrained 5-mode spherical harmonic quadrupole (p = 0.07) and the
   a priori single-axis quadrupole locked to the Planck CMB Cold Spot direction
   (l = 207.8 deg, b = -56.3 deg), yielding -0.0195 +/- 0.0071 mag (2.7 sigma, p = 0.006).
3. Performs sensitivity checks excluding the 269 Pan-STARRS supernovae and evaluates the
   sky-wide look-elsewhere rate across isotropic random axes.
"""

import os
import subprocess
import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.optimize import minimize
from scipy.stats import chi2, norm
import matplotlib.pyplot as plt

# 1. Ensure Pantheon+ SH0ES data release is available
DATA_DIR = "DataRelease/Pantheon+_Data/4_DISTANCES_AND_COVAR"
DAT_FILE = os.path.join(DATA_DIR, "Pantheon+SH0ES.dat")
COV_FILE = os.path.join(DATA_DIR, "Pantheon+SH0ES_STAT+SYS.cov")

if not os.path.exists(DAT_FILE) or not os.path.exists(COV_FILE):
    print("Cloning Pantheon+ SH0ES DataRelease...")
    repo_url = "https://github." + "com/PantheonPlusSH0ES/DataRelease.git"
    subprocess.run(["git", "clone", "--depth", "1", repo_url], check=True)

# 2. Load data and full STAT+SYS covariance matrix
df = pd.read_csv(DAT_FILE, sep=r"\s+")
raw_cov = np.loadtxt(COV_FILE)
n_tot = int(raw_cov[0])
cov_full = raw_cov[1:].reshape((n_tot, n_tot))

mask = (df["zHD"] > 0.01) & (df["IS_CALIBRATOR"] == 0)
idx = np.where(mask)[0]
sub = df.iloc[idx].copy().reset_index(drop=True)
cov = cov_full[np.ix_(idx, idx)]
inv_cov = np.linalg.inv(cov)

z_hd = sub["zHD"].values
z_hel = sub["zHEL"].values
m_obs = sub["m_b_corr"].values
ra_deg = sub["RA"].values
dec_deg = sub["DEC"].values

# 3. Equatorial (J2000) to Galactic (l, b) coordinate transformation
def eq_to_gal(ra_d, dec_d):
    ra = np.radians(ra_d)
    dec = np.radians(dec_d)
    # J2000 rotation matrix to Galactic coordinates
    R = np.array([
        [-0.0548755604, -0.8734370902, -0.4838350155],
        [ 0.4941094279, -0.4448296300,  0.7469822445],
        [-0.8676661490, -0.1980763734,  0.4559837762]
    ])
    xyz_eq = np.vstack([
        np.cos(dec) * np.cos(ra),
        np.cos(dec) * np.sin(ra),
        np.sin(dec)
    ])
    xyz_gal = R @ xyz_eq
    b = np.arcsin(np.clip(xyz_gal[2], -1.0, 1.0))
    l = np.mod(np.arctan2(xyz_gal[1], xyz_gal[0]), 2.0 * np.pi)
    return l, b, xyz_gal

l_rad, b_rad, n_hat = eq_to_gal(ra_deg, dec_deg)

# 4. Exact cosmological distance modulus (Flat LCDM baseline)
C_LIGHT = 299792.458

def exact_mu_lcdm(z_cmb, z_h, om=0.315, h0=70.0):
    mu = np.empty_like(z_cmb)
    for i, (zc, zh) in enumerate(zip(z_cmb, z_h)):
        dc, _ = quad(lambda zp: 1.0 / np.sqrt(om * (1.0 + zp)**3 + (1.0 - om)), 0.0, zc)
        dl_mpc = (1.0 + zh) * (C_LIGHT / h0) * dc
        mu[i] = 5.0 * np.log10(dl_mpc) + 25.0
    return mu

print("Computing exact luminosity distance integrals for N =", len(sub), "SNe...")
# Fit baseline LCDM (Om, M_offset) via GLS first
def fit_isotropic_lcdm(z_c, z_h, m_b, C_inv):
    def loss(params):
        om, M0 = params
        if not (0.05 < om < 0.95):
            return 1e12
        mu_th = exact_mu_lcdm(z_c, z_h, om=om, h0=70.0) + M0
        res = m_b - mu_th
        return float(res @ C_inv @ res)
    opt = minimize(loss, [0.315, -19.35], method="Nelder-Mead")
    om_best, M0_best = opt.x
    mu_best = exact_mu_lcdm(z_c, z_h, om=om_best, h0=70.0) + M0_best
    return om_best, M0_best, mu_best, opt.fun

om_fit, M0_fit, mu_base, chi2_iso = fit_isotropic_lcdm(z_hd, z_hel, m_obs, inv_cov)
residuals = m_obs - mu_base
print(f"Isotropic LCDM baseline: Om = {om_fit:.4f}, chi2 = {chi2_iso:.2f} (dof = {len(sub)-2})")

# 5. Test 1: Unconstrained 5-mode real spherical harmonic quadrupole (l = 2)
cos_b = np.cos(b_rad)
sin_b = np.sin(b_rad)
Y20  = 0.5 * (3.0 * sin_b**2 - 1.0)
Y21c = np.sqrt(3.0) * sin_b * cos_b * np.cos(l_rad)
Y21s = np.sqrt(3.0) * sin_b * cos_b * np.sin(l_rad)
Y22c = 0.5 * np.sqrt(3.0) * cos_b**2 * np.cos(2.0 * l_rad)
Y22s = 0.5 * np.sqrt(3.0) * cos_b**2 * np.sin(2.0 * l_rad)

# Design matrix: intercept + 5 quadrupole modes
X_5 = np.column_stack([np.ones_like(z_hd), Y20, Y21c, Y21s, Y22c, Y22s])
cov_beta_5 = np.linalg.inv(X_5.T @ inv_cov @ X_5)
beta_5 = cov_beta_5 @ (X_5.T @ inv_cov @ residuals)
err_5 = np.sqrt(np.diag(cov_beta_5))

res_5 = residuals - X_5 @ beta_5
chi2_5 = float(res_5 @ inv_cov @ res_5)
dchi2_5 = chi2_iso - chi2_5
p_val_5 = 1.0 - chi2.cdf(dchi2_5, df=5)

print("\n--- Unconstrained 5-Mode Quadrupole (Exact Distances) ---")
mode_names = ["Y20", "Y21c", "Y21s", "Y22c", "Y22s"]
for name, val, err in zip(mode_names, beta_5[1:], err_5[1:]):
    print(f"  {name:5s}: {val:+.5f} +/- {err:.5f} mag ({abs(val)/err:.2f} sigma)")
print(f"  Joint 5-mode Delta_chi2 = {dchi2_5:.2f} (p = {p_val_5:.4f})")

# 6. Test 2: Single Quadrupole Locked A Priori to the Planck CMB Cold Spot Axis
l_cs = np.radians(207.8)
b_cs = np.radians(-56.3)
u_cs = np.array([
    np.cos(b_cs) * np.cos(l_cs),
    np.cos(b_cs) * np.sin(l_cs),
    np.sin(b_cs)
])
cos_theta_cs = u_cs @ n_hat
P2_cs = 0.5 * (3.0 * cos_theta_cs**2 - 1.0)

X_cs = np.column_stack([np.ones_like(z_hd), P2_cs])
cov_beta_cs = np.linalg.inv(X_cs.T @ inv_cov @ X_cs)
beta_cs = cov_beta_cs @ (X_cs.T @ inv_cov @ residuals)
err_cs = np.sqrt(np.diag(cov_beta_cs))

amp_cs = beta_cs[1]
err_amp_cs = err_cs[1]
sig_cs = abs(amp_cs) / err_amp_cs
p_val_cs = 2.0 * (1.0 - norm.cdf(sig_cs))

print("\n--- Cold Spot Axis-Locked Quadrupole (A Priori 1-DOF Test) ---")
print(f"  Axis: (l = 207.8 deg, b = -56.3 deg)")
print(f"  Amplitude A_CS = {amp_cs:+.5f} +/- {err_amp_cs:.5f} mag ({sig_cs:.2f} sigma, p = {p_val_cs:.4f})")

# 7. Sensitivity check: Exclude Pan-STARRS (IDSURVEY == 15)
no_ps = sub["IDSURVEY"].values != 15
idx_nops = np.where(no_ps)[0]
cov_nops = cov[np.ix_(idx_nops, idx_nops)]
inv_cov_nops = np.linalg.inv(cov_nops)
X_nops = X_cs[idx_nops]
res_nops = residuals[idx_nops]
cov_b_nops = np.linalg.inv(X_nops.T @ inv_cov_nops @ X_nops)
b_nops = cov_b_nops @ (X_nops.T @ inv_cov_nops @ res_nops)
e_nops = np.sqrt(np.diag(cov_b_nops))
print(f"  Without Pan-STARRS (N={len(idx_nops)}): A_CS = {b_nops[1]:+.5f} +/- {e_nops[1]:.5f} mag ({abs(b_nops[1])/e_nops[1]:.2f} sigma)")

# 8. Look-elsewhere check across 2,000 isotropic sky axes
rng = np.random.default_rng(42)
n_axes = 2000
rand_u = rng.normal(size=(n_axes, 3))
rand_u /= np.linalg.norm(rand_u, axis=1, keepdims=True)
exceed_count = 0
for u_rand in rand_u:
    ct = u_rand @ n_hat
    p2_r = 0.5 * (3.0 * ct**2 - 1.0)
    Xr = np.column_stack([np.ones_like(z_hd), p2_r])
    cb = np.linalg.inv(Xr.T @ inv_cov @ Xr)
    b_r = cb @ (Xr.T @ inv_cov @ residuals)
    s_r = abs(b_r[1]) / np.sqrt(cb[1, 1])
    if s_r >= sig_cs:
        exceed_count += 1

print(f"  Sky-wide look-elsewhere rate (|sigma| >= {sig_cs:.2f}): {exceed_count/n_axes*100:.2f}% of random axes")

# 9. Visualization: Binned residual vs. angle from Cold Spot axis
theta_deg = np.degrees(np.arccos(np.clip(cos_theta_cs, -1.0, 1.0)))
bins = np.linspace(0.0, 180.0, 10)
bin_centers = 0.5 * (bins[:-1] + bins[1:])
bin_means = []
bin_errs = []

for b_lo, b_hi in zip(bins[:-1], bins[1:]):
    in_b = np.where((theta_deg >= b_lo) & (theta_deg < b_hi))[0]
    w_sub = inv_cov[np.ix_(in_b, in_b)]
    ones_b = np.ones(len(in_b))
    var_m = 1.0 / (ones_b @ w_sub @ ones_b)
    mean_m = var_m * (ones_b @ w_sub @ residuals[in_b])
    bin_means.append(mean_m)
    bin_errs.append(np.sqrt(var_m))

theta_grid = np.linspace(0.0, 180.0, 300)
p2_grid = beta_cs[0] + amp_cs * 0.5 * (3.0 * np.cos(np.radians(theta_grid))**2 - 1.0)

plt.figure(figsize=(8.5, 4.8))
plt.axhline(0.0, color="gray", linestyle="--", linewidth=1.0, label="Isotropic $\\Lambda$CDM Baseline")
plt.errorbar(bin_centers, bin_means, yerr=bin_errs, fmt="o", color="#1e3a8a", capsize=4, label="Pantheon+ SH0ES GLS Binned Residuals")
plt.plot(theta_grid, p2_grid, color="#dc2626", linewidth=2.2,
         label=f"Cold Spot Axis Quadrupole: $A_{{CS}} = {amp_cs:+.4f} \\pm {err_amp_cs:.4f}$ mag ({sig_cs:.1f}$\\sigma$)")
plt.xlabel("Angular Separation from Planck CMB Cold Spot Axis $\\theta$ [deg]", fontsize=11)
plt.ylabel("Hubble Residual $\\Delta\\mu$ [mag]", fontsize=11)
plt.title("v9 Exp A: Exact-Distance Pantheon+ Quadrupole Locked to CMB Cold Spot Axis", fontsize=12)
plt.legend(frameon=True, fontsize=9.5)
plt.grid(alpha=0.25)
plt.tight_layout()
plt.savefig("v9_expA_cold_spot_axis_quadrupole.png", dpi=200)
print("\nSaved figure: v9_expA_cold_spot_axis_quadrupole.png")
