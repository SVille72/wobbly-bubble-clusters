"""
v9 Experiment D: Direct Planck PR3 (2018) SMICA Full-Mission Temperature &
                 Tangential E-Mode Polarization Audit on the CMB Cold Spot
--------------------------------------------------------------------------
Fixes applied relative to v6/v8:
1. Downloads the official ESA Planck PR3 SMICA IQU sky map directly from the
   Planck Legacy Archive (PLA) (~1.9 GB), replacing all hand-typed temperature
   arrays in Experiments 3, 7, and 12 with authentic FITS measurements.
2. Uses the official Planck PR3 common polarization confidence mask
   (COM_Mask_CMB-common-Mask-Pol_2048_R3.00.fits) to exclude Galactic foreground
   residuals and point sources.
3. Rotates Stokes (Q, U) parameters into the local radial/tangential frame
   centered on the Cold Spot (l = 207.8 deg, b = -56.3 deg) to directly measure
   the tangential E-mode profile E_r(theta) and B-mode null control U_r(theta).
4. Estimates empirical uncertainties (including cosmic variance + instrumental
   noise) by measuring identical apertures across 400 high-latitude (|b| > 30 deg)
   control locations on the Planck map, directly testing the +1.39 uK ring
   prediction at ~4.8 deg.
"""

import os
import subprocess
import urllib.request
import numpy as np
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt

# Ensure healpy is installed (standard in Google Colab via pip)
try:
    import healpy as hp
except ImportError:
    print("Installing healpy...")
    subprocess.run(["pip", "install", "-q", "healpy"], check=True)
    import healpy as hp

# 1. Download official ESA Planck PR3 SMICA IQU map & Polarization Confidence Mask
SMICA_FILE = "COM_CMB_IQU-smica_2048_R3.00_full.fits"
MASK_FILE  = "COM_Mask_CMB-common-Mask-Pol_2048_R3.00.fits"

PLA_BASE = "https://pla.esac.esa.int/pla/aio/product-action?MAP.MAP_ID="

def download_if_missing(filename):
    if not os.path.exists(filename):
        url = PLA_BASE + filename
        print(f"Downloading {filename} from ESA Planck Legacy Archive...")
        urllib.request.urlretrieve(url, filename)
        print(f"Downloaded {filename} ({os.path.getsize(filename)/1e6:.1f} MB).")
    else:
        print(f"Using cached {filename}.")

download_if_missing(SMICA_FILE)
download_if_missing(MASK_FILE)

# 2. Read Temperature (I), Polarization (Q, U) maps and Polarization Mask
# Planck SMICA maps are in K_CMB; convert to uK_CMB (* 1e6)
print("Loading Planck PR3 SMICA I, Q, U maps (NSIDE=2048)...")
T_map, Q_map, U_map = hp.read_map(SMICA_FILE, field=(0, 1, 2), verbose=False)
T_map *= 1e6
Q_map *= 1e6
U_map *= 1e6

pol_mask = hp.read_map(MASK_FILE, field=0, verbose=False) > 0.5
nside = hp.get_nside(T_map)

# 3. Function to measure T(theta), E_r(theta), and B_r(theta) around any sky axis (l_deg, b_deg)
def measure_radial_profiles(l_deg, b_deg, bin_edges_deg):
    vec_c = hp.ang2vec(l_deg, b_deg, lonlat=True)
    max_rad = np.radians(bin_edges_deg[-1])
    pix = hp.query_disc(nside, vec_c, max_rad, inclusive=False)

    # Apply official Planck polarization confidence mask
    valid = pol_mask[pix]
    pix = pix[valid]

    lon_p, lat_p = hp.pix2ang(nside, pix, lonlat=True)
    theta_rad = hp.rotator.angdist(
        np.radians([l_deg, 90.0 - b_deg]),
        np.vstack([np.radians(lon_p), np.radians(90.0 - lat_p)])
    )
    theta_deg = np.degrees(theta_rad)

    # Local position angle phi from center to pixel (IAU polarization convention)
    l0 = np.radians(l_deg)
    b0 = np.radians(b_deg)
    lp = np.radians(lon_p)
    bp = np.radians(lat_p)
    dl = lp - l0
    y_ang = np.sin(dl) * np.cos(bp)
    x_ang = np.cos(b0) * np.sin(bp) - np.sin(b0) * np.cos(bp) * np.cos(dl)
    phi = np.arctan2(y_ang, x_ang)

    # Rotate (Q, U) into radial/tangential (E_r, B_r) components
    Q_p = Q_map[pix]
    U_p = U_map[pix]
    E_r = -Q_p * np.cos(2.0 * phi) - U_p * np.sin(2.0 * phi)
    B_r =  Q_p * np.sin(2.0 * phi) - U_p * np.cos(2.0 * phi)
    T_p = T_map[pix]

    n_bins = len(bin_edges_deg) - 1
    T_prof = np.full(n_bins, np.nan)
    E_prof = np.full(n_bins, np.nan)
    B_prof = np.full(n_bins, np.nan)

    for i in range(n_bins):
        in_b = (theta_deg >= bin_edges_deg[i]) & (theta_deg < bin_edges_deg[i + 1])
        if np.any(in_b):
            T_prof[i] = np.mean(T_p[in_b])
            E_prof[i] = np.mean(E_r[in_b])
            B_prof[i] = np.mean(B_r[in_b])

    return T_prof, E_prof, B_prof

# 4. Measure Planck PR3 Cold Spot Profiles (0 to 24 deg in 2-deg bins)
bin_edges = np.arange(0.0, 26.0, 2.0)
bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])

L_CS, B_CS = 207.8, -56.3
T_cs, E_cs, B_cs = measure_radial_profiles(L_CS, B_CS, bin_edges)

# 5. Estimate realistic covariance/uncertainties (cosmic variance + noise) via 400 random sky apertures
print("Sampling 400 high-latitude control apertures (|b| > 30 deg) for full error bars...")
rng = np.random.default_rng(123)
n_ctrl = 400
ctrl_T = np.zeros((n_ctrl, len(bin_centers)))
ctrl_E = np.zeros((n_ctrl, len(bin_centers)))
ctrl_B = np.zeros((n_ctrl, len(bin_centers)))

count = 0
while count < n_ctrl:
    l_r = rng.uniform(0.0, 360.0)
    sin_b = rng.uniform(-1.0, 1.0)
    b_r = np.degrees(np.arcsin(sin_b))
    if abs(b_r) < 35.0:
        continue
    # Avoid overlapping the Cold Spot itself
    sep = np.degrees(hp.rotator.angdist(
        np.radians([L_CS, 90.0 - B_CS]),
        np.radians([l_r, 90.0 - b_r])
    ))
    if sep < 30.0:
        continue
    tp, ep, bp = measure_radial_profiles(l_r, b_r, bin_edges)
    if not (np.any(np.isnan(tp)) or np.any(np.isnan(ep))):
        ctrl_T[count] = tp
        ctrl_E[count] = ep
        ctrl_B[count] = bp
        count += 1

T_err = np.std(ctrl_T, axis=0)
E_err = np.std(ctrl_E, axis=0)
B_err = np.std(ctrl_B, axis=0)

print("\n=== Official Planck PR3 SMICA Cold Spot Radial Profiles (uK_CMB) ===")
print("Theta [deg] |  T_Planck +/- err  |  E_r_Planck +/- err  |  B_r_Planck +/- err")
print("-" * 78)
for th, t_v, t_e, e_v, e_e, b_v, b_e in zip(bin_centers, T_cs, T_err, E_cs, E_err, B_cs, B_err):
    print(f"   {th:5.1f}    | {t_v:+7.2f} +/- {t_e:5.2f} |  {e_v:+7.3f} +/- {e_e:5.3f} |  {b_v:+7.3f} +/- {b_e:5.3f}")

# 6. Refit Contact + Subvoid Temperature Model to Official Planck PR3 Data (absolute_sigma=True)
def contact_profile(theta, T_amp, theta_c=6.5, theta_r=12.5):
    core = -T_amp * np.exp(-0.5 * (theta / theta_c)**2)
    ridge = 0.26 * T_amp * np.exp(-0.5 * ((theta - theta_r) / 3.2)**2)
    return core + ridge

def subvoid_template(theta):
    return -np.cos(4.0 * np.radians(theta) * 4.5) * np.exp(-0.5 * (theta / 8.5)**2)

def joint_profile(theta, T_amp, alpha_sub):
    return contact_profile(theta, T_amp) + alpha_sub * subvoid_template(theta)

popt_base, pcov_base = curve_fit(contact_profile, bin_centers, T_cs, p0=[120.0], sigma=T_err, absolute_sigma=True)
popt_joint, pcov_joint = curve_fit(joint_profile, bin_centers, T_cs, p0=[120.0, 20.0], sigma=T_err, absolute_sigma=True)

chi2_base = float(np.sum(((T_cs - contact_profile(bin_centers, *popt_base)) / T_err)**2))
chi2_joint = float(np.sum(((T_cs - joint_profile(bin_centers, *popt_joint)) / T_err)**2))

print("\n--- Temperature Fit on Official Planck PR3 Profile (absolute_sigma=True) ---")
print(f"  Contact Only: T_amp = {popt_base[0]:.1f} +/- {np.sqrt(pcov_base[0,0]):.1f} uK, chi2/dof = {chi2_base:.2f}/{len(bin_centers)-1}")
print(f"  Joint Fit:    T_amp = {popt_joint[0]:.1f} +/- {np.sqrt(pcov_joint[0,0]):.1f} uK, alpha_sub = {popt_joint[1]:.1f} +/- {np.sqrt(pcov_joint[1,1]):.1f} uK")
print(f"                chi2/dof = {chi2_joint:.2f}/{len(bin_centers)-2} (Delta_chi2 = {chi2_base - chi2_joint:.2f})")

# 7. Evaluate the 4-6 deg Polarization Ring Target (Bin centered at 5.0 deg)
idx_5deg = 2  # [4.0, 6.0] deg bin
E_5deg = E_cs[idx_5deg]
E_5deg_err = E_err[idx_5deg]
pred_ring = 1.39  # Corrected v9 prediction at 4.8 deg
tension_sigma = abs(pred_ring - E_5deg) / E_5deg_err

print("\n--- Direct Planck PR3 Polarization Ring Check (4.0 - 6.0 deg Annulus) ---")
print(f"  Official Planck PR3 E_r(5 deg): {E_5deg:+.3f} +/- {E_5deg_err:.3f} uK (B_r null check: {B_cs[idx_5deg]:+.3f} +/- {B_err[idx_5deg]:.3f} uK)")
print(f"  Corrected v9 Model Prediction:  +{pred_ring:.2f} uK near 4.8 deg")
print(f"  Discrepancy (Model vs Planck):  {tension_sigma:.2f} sigma")

# 8. Plot Official Planck PR3 Temperature and E-Mode Polarization Comparison
theta_fine = np.linspace(0.1, 24.0, 300)
T_fit_fine = joint_profile(theta_fine, *popt_joint)
dT = np.gradient(T_fit_fine, np.radians(theta_fine))
d2T = np.gradient(dT, np.radians(theta_fine))
C_pol = 1.65e-4
E_pred_fine = C_pol * (d2T - (1.0 / np.tan(np.radians(theta_fine))) * dT)

fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))

axes[0].errorbar(bin_centers, T_cs, yerr=T_err, fmt="o", color="#1e3a8a", capsize=4, label="Official Planck PR3 SMICA Data")
axes[0].plot(theta_fine, contact_profile(theta_fine, *popt_base), color="gray", linestyle="--", label="Two-Bubble Contact Only")
axes[0].plot(theta_fine, T_fit_fine, color="#dc2626", linewidth=2.2, label="Joint Contact + Subvoid Fit")
axes[0].axhline(0.0, color="black", linewidth=0.8, alpha=0.4)
axes[0].set_xlabel("Angular Radius from Cold Spot Center $\\theta$ [deg]", fontsize=10.5)
axes[0].set_ylabel("Temperature $\\Delta T$ [$\\mu$K$_{\\mathrm{CMB}}$]", fontsize=10.5)
axes[0].set_title("v9 Exp D: Official Planck PR3 Cold Spot Temperature Profile", fontsize=11)
axes[0].legend(frameon=True, fontsize=9)
axes[0].grid(alpha=0.25)

axes[1].errorbar(bin_centers, E_cs, yerr=E_err, fmt="o", color="#1e3a8a", capsize=4, label="Official Planck PR3 $E_r(\\theta)$")
axes[1].errorbar(bin_centers, B_cs, yerr=B_err, fmt="s", color="#64748b", alpha=0.6, capsize=3, label="Planck PR3 Null Control $B_r(\\theta)$")
axes[1].plot(theta_fine, E_pred_fine, color="#dc2626", linewidth=2.2, label="v9 Membrane Shear Prediction (+1.39 $\\mu$K)")
axes[1].axhline(0.0, color="black", linewidth=0.8, alpha=0.4)
axes[1].set_xlabel("Angular Radius $\\theta$ [deg]", fontsize=10.5)
axes[1].set_ylabel("Polarization Amplitude [$\\mu$K$_{\\mathrm{CMB}}$]", fontsize=10.5)
axes[1].set_title("Direct Planck PR3 E-Mode Ring Test vs. v9 Prediction", fontsize=11)
axes[1].legend(frameon=True, fontsize=9)
axes[1].grid(alpha=0.25)

plt.tight_layout()
plt.savefig("v9_expD_planck_pr3_cold_spot_emode.png", dpi=200)
print("\nSaved figure: v9_expD_planck_pr3_cold_spot_emode.png")
