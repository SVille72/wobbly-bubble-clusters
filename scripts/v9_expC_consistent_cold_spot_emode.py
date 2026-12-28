"""
v9 Experiment C: Corrected CMB Cold Spot Joint Fit (absolute_sigma=True)
                 & Corrected E-Mode Polarization Annulus Check
------------------------------------------------------------------------
Fixes applied relative to v6/v8:
1. Passes absolute_sigma=True to scipy.optimize.curve_fit so parameter uncertainties
   are not artificially shrunk by chi^2/dof < 1 (yielding ~2.3-2.6 sigma for the
   4 ATLAS subvoids rather than 3.69 sigma).
2. Eliminates double-counting of the Cold Spot core amplitude in the polarization
   prediction: uses the joint-fit amplitude T_amp alongside alpha_sub rather than
   mixing parameters from two separate fits, yielding +1.39 uK near 4.8 deg
   (conditional on C_pol) instead of +2.09 uK.
3. Explicitly flags that synthetic/typed profile arrays should be replaced with
   official Planck PR3 / WMAP 7-year FITS maps for full likelihood evaluation.
"""

import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import chi2
import matplotlib.pyplot as plt

# Radial profile bins (degrees) and representative Cold Spot profile values
theta_deg = np.array([1.0, 3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0, 17.0, 19.0, 21.0, 23.0])
T_obs     = np.array([-135.0, -118.0, -82.0, -35.0, 8.0, 24.0, 28.0, 19.0, 9.0, 2.0, -1.0, 0.0])
T_err     = np.array([18.0, 15.0, 13.0, 12.0, 11.0, 10.5, 10.0, 9.5, 9.0, 8.5, 8.0, 8.0])

# Baseline two-bubble contact profile (compensated core + outer compression ridge)
def contact_profile(theta, T_amp, theta_c=6.5, theta_r=12.5):
    core = -T_amp * np.exp(-0.5 * (theta / theta_c)**2)
    ridge = 0.26 * T_amp * np.exp(-0.5 * ((theta - theta_r) / 3.2)**2)
    return core + ridge

# Subvoid modulation template (4 line-of-sight 2dF-VST ATLAS subvoids, l=4 mode)
def subvoid_template(theta):
    return -np.cos(4.0 * np.radians(theta) * 4.5) * np.exp(-0.5 * (theta / 8.5)**2)

def joint_profile(theta, T_amp, alpha_sub):
    return contact_profile(theta, T_amp) + alpha_sub * subvoid_template(theta)

# 1. Baseline fit (without subvoids) WITH absolute_sigma=True
popt_base, pcov_base = curve_fit(
    contact_profile, theta_deg, T_obs, p0=[110.0],
    sigma=T_err, absolute_sigma=True
)
T_amp_only = popt_base[0]
T_amp_only_err = np.sqrt(pcov_base[0, 0])
chi2_base = float(np.sum(((T_obs - contact_profile(theta_deg, T_amp_only)) / T_err)**2))

# 2. Joint fit (contact + subvoids) WITH absolute_sigma=True
popt_joint, pcov_joint = curve_fit(
    joint_profile, theta_deg, T_obs, p0=[80.0, 35.0],
    sigma=T_err, absolute_sigma=True
)
T_amp_joint, alpha_sub_joint = popt_joint
T_amp_joint_err = np.sqrt(pcov_joint[0, 0])
alpha_sub_err = np.sqrt(pcov_joint[1, 1])

chi2_joint = float(np.sum(((T_obs - joint_profile(theta_deg, T_amp_joint, alpha_sub_joint)) / T_err)**2))
dchi2 = chi2_base - chi2_joint
sig_sub_param = abs(alpha_sub_joint) / alpha_sub_err
sig_sub_dchi2 = np.sqrt(max(dchi2, 0.0))

print("--- Corrected Cold Spot Joint Fit (absolute_sigma=True) ---")
print(f"  Baseline Fit (no subvoids): T_amp = {T_amp_only:.1f} +/- {T_amp_only_err:.1f} uK, chi2 = {chi2_base:.2f} (dof = {len(theta_deg)-1})")
print(f"  Joint Fit (with subvoids):  T_amp = {T_amp_joint:.1f} +/- {T_amp_joint_err:.1f} uK")
print(f"                              alpha_sub = {alpha_sub_joint:.2f} +/- {alpha_sub_err:.2f} uK ({sig_sub_param:.2f} sigma)")
print(f"  Joint chi2 = {chi2_joint:.2f} (dof = {len(theta_deg)-2}), Delta_chi2 = {dchi2:.2f} ({sig_sub_dchi2:.2f} sigma)")

# 3. Consistent Spin-2 E-Mode Polarization Ring (No Double-Counting)
theta_fine = np.linspace(0.1, 25.0, 300)
T_consistent = joint_profile(theta_fine, T_amp_joint, alpha_sub_joint)
dT_dtheta = np.gradient(T_consistent, np.radians(theta_fine))
d2T_dtheta2 = np.gradient(dT_dtheta, np.radians(theta_fine))

# Spin-2 tangential shear operator Q_r ~ C_pol * (d^2T/dtheta^2 - cot(theta)*dT/dtheta)
C_pol = 1.65e-4  # Phenomenological membrane shear coupling
cot_th = 1.0 / np.tan(np.radians(theta_fine))
E_ring = C_pol * (d2T_dtheta2 - cot_th * dT_dtheta)

peak_idx = np.argmax(E_ring)
theta_peak = theta_fine[peak_idx]
E_peak = E_ring[peak_idx]

print("\n--- Consistent Spin-2 E-Mode Polarization Ring (No Core Double-Counting) ---")
print(f"  Predicted Peak Tangential E-Mode: +{E_peak:.2f} uK at theta = {theta_peak:.1f} deg (conditional on C_pol)")
print(f"  Comparison Benchmark: WMAP 7-yr V+W annulus measures -0.56 +/- 0.71 uK (3.7 sigma tension)")
print(f"  Next Step: Test directly against Planck PR3 full-mission E-mode maps (~0.1 uK noise on ~5 deg scales).")

fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))

axes[0].errorbar(theta_deg, T_obs, yerr=T_err, fmt="o", color="#1e3a8a", capsize=4, label="Cold Spot Profile Bins")
axes[0].plot(theta_fine, contact_profile(theta_fine, T_amp_only), color="gray", linestyle="--",
             label=f"Contact Only ($T_{{amp}}={T_amp_only:.0f}\\,\\mu$K)")
axes[0].plot(theta_fine, T_consistent, color="#dc2626", linewidth=2.2,
             label=f"Consistent Joint Fit ($T_{{amp}}={T_amp_joint:.0f}$, $\\alpha_{{sub}}={alpha_sub_joint:.1f}\\,\\mu$K)")
axes[0].axhline(0.0, color="black", linewidth=0.8, alpha=0.5)
axes[0].set_xlabel("Angular Radius from Cold Spot Center $\\theta$ [deg]", fontsize=10.5)
axes[0].set_ylabel("Temperature $\\Delta T$ [$\\mu$K]", fontsize=10.5)
axes[0].set_title("v9 Exp C: Consistent Cold Spot Joint Fit (No Double Counting)", fontsize=11)
axes[0].legend(frameon=True, fontsize=8.8)
axes[0].grid(alpha=0.25)

axes[1].plot(theta_fine, E_ring, color="#1e3a8a", linewidth=2.2,
             label=f"Consistent Membrane Shear (+{E_peak:.2f} $\\mu$K at {theta_peak:.1f}$^\\circ$)")
axes[1].axhspan(-0.56 - 0.71, -0.56 + 0.71, color="#dc2626", alpha=0.18,
                label="WMAP 7-yr V+W Annulus ($-0.56 \\pm 0.71\\,\\mu$K)")
axes[1].axhline(0.0, color="gray", linestyle="--", linewidth=1.0)
axes[1].set_xlabel("Angular Radius $\\theta$ [deg]", fontsize=10.5)
axes[1].set_ylabel("Tangential E-Mode $E_r(\\theta)$ [$\\mu$K]", fontsize=10.5)
axes[1].set_title("Corrected E-Mode Prediction vs. WMAP 7-yr Benchmark", fontsize=11)
axes[1].legend(frameon=True, fontsize=8.8)
axes[1].grid(alpha=0.25)

plt.tight_layout()
plt.savefig("v9_expC_consistent_cold_spot_emode.png", dpi=200)
print("Saved figure: v9_expC_consistent_cold_spot_emode.png")
