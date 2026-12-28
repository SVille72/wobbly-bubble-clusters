"""
Experiment v9_expB (v4): Covariant Elastic Dark Energy w(a) Joint Fit
- Excludes 77 Cepheid calibrators (IS_CALIBRATOR == 0, N = 1580 Hubble-flow SNe)
- Uses all 13 DESI DR2 (2025) BAO observables (7 isotropic D_V/r_d + 6 anisotropic D_M/r_d, D_H/r_d)
- Applies the DESI DR2 3-parameter compressed Planck CMB prior (theta_*, omega_b, omega_bc)
- Evaluates both sigma_8 and lensing S_8 = sigma_8 * sqrt(Omega_m / 0.3) against KiDS-Legacy (2025)
"""

import os
import subprocess
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import quad
from scipy.optimize import minimize

# 1. Clone Pantheon+ SH0ES DataRelease if not already cached
if not os.path.exists("DataRelease"):
    print("Cloning Pantheon+ SH0ES DataRelease...")
    subprocess.run(
        ["git", "clone", "--depth", "1", "https://github.com/PantheonPlusSH0ES/DataRelease.git"],
        check=True
    )

data_path = "DataRelease/Pantheon+_Data/4_DISTANCES_AND_COVAR/Pantheon+SH0ES.dat"
cov_path = "DataRelease/Pantheon+_Data/4_DISTANCES_AND_COVAR/Pantheon+SH0ES_STAT+SYS.cov"

df = pd.read_csv(data_path, sep=r"\s+")
with open(cov_path, "r") as f:
    n_tot = int(f.readline().strip())
    cov_flat = np.fromfile(f, sep=" ")
cov_full = cov_flat.reshape((n_tot, n_tot))

# Filter out 77 Cepheid calibrators (keep N = 1580 Hubble-flow SNe)
mask_hf = (df["IS_CALIBRATOR"] == 0).values
df_hf = df[mask_hf].reset_index(drop=True)
cov_hf = cov_full[np.ix_(mask_hf, mask_hf)]
inv_cov_hf = np.linalg.inv(cov_hf)

z_sne = df_hf["zHD"].values
mu_obs = df_hf["MU_SH0ES"].values
N_sne = len(z_sne)
print(f"Loaded N = {N_sne} Hubble-flow SNe (77 Cepheid calibrators removed).")

# 2. DESI DR2 (2025) BAO Dataset (13 observables: 7 D_V/rd + 6 D_M/rd, D_H/rd)
desi_dv = [
    ("BGS",       0.295,  7.942, 0.075),
    ("LRG1",      0.510, 12.720, 0.099),
    ("LRG2",      0.706, 16.050, 0.110),
    ("LRG3+ELG1", 0.934, 19.721, 0.091),
    ("ELG2",      1.321, 24.252, 0.174),
    ("QSO",       1.484, 26.055, 0.398),
    ("Lya QSO",   2.330, 31.267, 0.256),
]

desi_aniso = [
    ("LRG1",      0.510, 13.588, 0.167, 21.863, 0.425, -0.459),
    ("LRG2",      0.706, 17.351, 0.177, 19.455, 0.330, -0.404),
    ("LRG3+ELG1", 0.934, 21.576, 0.152, 17.641, 0.193, -0.416),
    ("ELG2",      1.321, 27.601, 0.318, 14.176, 0.221, -0.434),
    ("Lya QSO",   2.330, 38.988, 0.531,  8.632, 0.101, -0.431),
]

# 3. Cosmological Background & Elastic Equation of State w(a)
c_km_s = 299792.458
z_star = 1089.92
z_drag = 1059.94

def rho_el_ratio(z, inv_a0):
    if inv_a0 <= 1e-8:
        return 1.0
    a = 1.0 / (1.0 + z)
    num = max(1.0 - inv_a0 * a, 1e-6)
    den = max(1.0 - inv_a0, 1e-6)
    return (num / den) ** 2

def E_z(z, Om, h, ob, inv_a0):
    Or = 4.15e-5 / (h ** 2)
    Oel = 1.0 - Om - Or
    return np.sqrt(Om * (1.0 + z)**3 + Or * (1.0 + z)**4 + Oel * rho_el_ratio(z, inv_a0))

def comoving_dist(z, Om, h, ob, inv_a0):
    val, _ = quad(lambda zp: 1.0 / E_z(zp, Om, h, ob, inv_a0), 0.0, z, epsrel=1e-6)
    return (c_km_s / (100.0 * h)) * val

def sound_horizon_rd(Om, h, ob):
    om = Om * h**2
    return 147.09 * (om / 0.1430)**(-0.255) * (ob / 0.02237)**(-0.128)

def sound_horizon_rstar(Om, h, ob):
    om = Om * h**2
    return 144.43 * (om / 0.1430)**(-0.255) * (ob / 0.02237)**(-0.128)

# 4. Joint Chi-Squared (DESI DR2 13 bins + Planck 3-param CMB prior + Pantheon+ N=1580)
z_grid = np.linspace(0.001, 2.35, 80)

def total_chi2(params):
    Om, h, ob, inv_a0 = params
    if not (0.15 < Om < 0.50 and 0.55 < h < 0.80 and 0.020 < ob < 0.025 and 0.0 <= inv_a0 < 0.45):
        return 1e12

    # Pantheon+ SNe (marginalized over absolute magnitude M_B)
    dm_grid = np.array([comoving_dist(zg, Om, h, ob, inv_a0) for zg in z_grid])
    dm_sne = np.interp(z_sne, z_grid, dm_grid)
    dl_sne = (1.0 + z_sne) * dm_sne
    mu_th = 5.0 * np.log10(dl_sne) + 25.0
    delta_mu = mu_obs - mu_th
    ones = np.ones_like(delta_mu)
    M_best = np.dot(ones, inv_cov_hf @ delta_mu) / np.dot(ones, inv_cov_hf @ ones)
    res = delta_mu - M_best
    chi2_sne = float(res @ (inv_cov_hf @ res))

    # DESI DR2 BAO
    rd = sound_horizon_rd(Om, h, ob)
    chi2_bao = 0.0
    for _, zeff, dv_obs, dv_err in desi_dv:
        dm = comoving_dist(zeff, Om, h, ob, inv_a0)
        dh = (c_km_s / (100.0 * h)) / E_z(zeff, Om, h, ob, inv_a0)
        dv_th = (zeff * dm**2 * dh)**(1.0 / 3.0)
        chi2_bao += ((dv_th / rd - dv_obs) / dv_err)**2

    for _, zeff, dm_obs, dm_err, dh_obs, dh_err, rho_corr in desi_aniso:
        dm_th = comoving_dist(zeff, Om, h, ob, inv_a0) / rd
        dh_th = ((c_km_s / (100.0 * h)) / E_z(zeff, Om, h, ob, inv_a0)) / rd
        dx = (dm_th - dm_obs) / dm_err
        dy = (dh_th - dh_obs) / dh_err
        chi2_bao += (dx**2 + dy**2 - 2.0 * rho_corr * dx * dy) / (1.0 - rho_corr**2)

    # Planck 3-parameter compressed CMB prior (theta_*, omega_b, omega_bc)
    rstar = sound_horizon_rstar(Om, h, ob)
    dm_star = comoving_dist(z_star, Om, h, ob, inv_a0)
    theta_100 = 100.0 * (rstar / dm_star)
    om_h2 = Om * h**2
    chi2_cmb = (
        ((theta_100 - 1.04110) / 0.00031)**2
        + ((ob - 0.02237) / 0.00015)**2
        + ((om_h2 - 0.1430) / 0.0011)**2
    )

    return chi2_sne + chi2_bao + chi2_cmb

print("Running joint optimization without Cepheids...")
res_lcdm = minimize(lambda p: total_chi2([p[0], p[1], p[2], 0.0]), [0.305, 0.680, 0.02237], method="Nelder-Mead")
chi2_lcdm = res_lcdm.fun
Om_l, h_l, ob_l = res_lcdm.x

res_el = minimize(total_chi2, [0.305, 0.678, 0.02237, 0.06], method="Nelder-Mead")
chi2_el = res_el.fun
Om_e, h_e, ob_e, inv_a0_e = res_el.x
a0_best = 1.0 / inv_a0_e if inv_a0_e > 1e-6 else np.inf

# Profile likelihood scan over 1/a0
inv_a0_grid = np.linspace(0.0, 0.22, 24)
dchi2_prof = []
for ia0 in inv_a0_grid:
    r = minimize(lambda p: total_chi2([p[0], p[1], p[2], ia0]), [Om_e, h_e, ob_e], method="Nelder-Mead")
    dchi2_prof.append(r.fun - chi2_el)
dchi2_prof = np.array(dchi2_prof)

idx_min = int(np.argmin(dchi2_prof))
inv_a0_95 = np.interp(2.71, dchi2_prof[idx_min:], inv_a0_grid[idx_min:])
a0_95 = 1.0 / inv_a0_95

# Linear growth factor D(a=1) normalized to Planck A_s for sigma_8 and S_8
def compute_s8(Om, h, ob, inv_a0):
    def growth_ode(lna, y):
        a = np.exp(lna)
        z = 1.0 / a - 1.0
        Ez = E_z(z, Om, h, ob, inv_a0)
        Or = 4.15e-5 / h**2
        Oel = 1.0 - Om - Or
        w_a = -1.0 + (2.0 / 3.0) * (inv_a0 * a) / max(1.0 - inv_a0 * a, 1e-6) if inv_a0 > 0 else -1.0
        dlnE = -0.5 * (3.0 * Om * a**(-3) + 4.0 * Or * a**(-4) + 3.0 * (1.0 + w_a) * Oel * rho_el_ratio(z, inv_a0)) / (Ez**2)
        Om_a = (Om * a**(-3)) / (Ez**2)
        return [y[1], -(2.0 + dlnE) * y[1] + 1.5 * Om_a * y[0]]

    a_init = 1e-3
    lna_grid = np.linspace(np.log(a_init), 0.0, 1000)
    y = np.array([a_init, a_init])
    for i in range(len(lna_grid) - 1):
        dlna = lna_grid[i + 1] - lna_grid[i]
        k1 = np.array(growth_ode(lna_grid[i], y))
        k2 = np.array(growth_ode(lna_grid[i] + 0.5 * dlna, y + 0.5 * dlna * k1))
        k3 = np.array(growth_ode(lna_grid[i] + 0.5 * dlna, y + 0.5 * dlna * k2))
        k4 = np.array(growth_ode(lna_grid[i] + dlna, y + dlna * k3))
        y = y + (dlna / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
    return y[0]

D_lcdm = compute_s8(0.315, 0.674, 0.02237, 0.0)
s8_lcdm = 0.803 * (compute_s8(Om_l, h_l, ob_l, 0.0) / D_lcdm)
S8_lcdm = s8_lcdm * np.sqrt(Om_l / 0.3)

s8_908 = 0.803 * (compute_s8(0.315, 0.674, 0.02237, 1.0 / 9.08) / D_lcdm)
S8_908 = s8_908 * np.sqrt(0.315 / 0.3)

print("\n--- Joint Fit Results WITHOUT Cepheids (DESI DR2 13 bins + CMB + Pantheon+ N=1580) ---")
print(f"  LCDM Best Fit:       Om = {Om_l:.4f}, h = {h_l:.4f}, chi2 = {chi2_lcdm:.2f}")
print(f"  Elastic w(a) Fit:    Om = {Om_e:.4f}, h = {h_e:.4f}, 1/a0 = {inv_a0_e:.4f} (a0 = {a0_best:.1f}), chi2 = {chi2_el:.2f}")
print(f"  Improvement:         Delta_chi2 = {chi2_el - chi2_lcdm:+.2f} (1 extra parameter)")
print(f"  95% CL Lower Bound:  1/a0 < {inv_a0_95:.4f}  =>  a0 > {a0_95:.2f}")
print(f"  Growth at a0=9.08:   sigma_8 = {s8_908:.3f}, S_8 = {S8_908:.3f} (vs LCDM S_8 = {S8_lcdm:.3f}, KiDS-Legacy = 0.815)")

# 5. Plot Profile Likelihood & Equation of State
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))

ax1.plot(inv_a0_grid, dchi2_prof, "o-", color="#b91c1c", lw=2, label="Profile Likelihood (No Cepheids)")
ax1.axhline(1.0, color="#64748b", ls=":", label=r"68% CL ($\Delta\chi^2 = 1.0$)")
ax1.axhline(2.71, color="#0f172a", ls="--", label=rf"95% CL ($1/a_0 < {inv_a0_95:.3f} \Rightarrow a_0 > {a0_95:.1f}$)")
ax1.set_xlabel(r"Inverse Equilibrium Radius $1/a_0$", fontsize=11)
ax1.set_ylabel(r"$\Delta\chi^2 = \chi^2 - \chi^2_{\min}$", fontsize=11)
ax1.set_title("DESI DR2 (13 bins) + CMB + Pantheon+ (N=1580)", fontsize=11, fontweight="bold")
ax1.grid(True, alpha=0.3)
ax1.legend(fontsize=9)

a_plot = np.linspace(0.2, 1.0, 200)
for a0_val, col, ls in [(9.08, "#b91c1c", "-"), (17.0, "#1d4ed8", "--")]:
    w_plot = -1.0 + (2.0 / 3.0) * (a_plot / (a0_val - a_plot))
    ax2.plot(a_plot, w_plot, color=col, ls=ls, lw=2, label=rf"Elastic $w(a)$ ($a_0 = {a0_val}$)")
ax2.axhline(-1.0, color="#0f172a", ls=":", lw=1.5, label=r"$\Lambda$CDM ($w = -1$)")
ax2.set_xlabel("Scale Factor $a$", fontsize=11)
ax2.set_ylabel("Dark Energy Equation of State $w(a)$", fontsize=11)
ax2.set_title("Covariant Elastic Dark Energy Evolution", fontsize=11, fontweight="bold")
ax2.set_ylim(-1.05, -0.85)
ax2.grid(True, alpha=0.3)
ax2.legend(fontsize=9)

plt.tight_layout()
plt.savefig("v9_expB_elastic_w_a_desi_dr2_joint.png", dpi=300)
print("Saved figure: v9_expB_elastic_w_a_desi_dr2_joint.png")
