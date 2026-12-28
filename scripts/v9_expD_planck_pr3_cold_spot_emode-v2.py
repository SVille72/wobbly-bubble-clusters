"""
Experiment v9_expD (v2): Direct ESA Planck PR3 SMICA Cold Spot Temperature & Polarization Test
- Fixes hp.rotator.angdist coordinate order to (colatitude, longitude) = (90 - b, l)
- Converts Planck Stokes U from COSMO convention to IAU convention (U_IAU = -U_COSMO)
- Includes synthetic ring injection self-test (+1.30 uK) before measuring real sky data
- Fits free shear coupling C_pol [deg^2] and tests null polarization (Vielva et al. 2010)
"""

import os
import urllib.request
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

try:
    import healpy as hp
except ImportError:
    import subprocess, sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "healpy"])
    import healpy as hp

SMICA_URL = "https://esa.int"
MASK_URL  = "https://esa.int"
SMICA_FILE = "COM_CMB_IQU-smica_2048_R3.00_full.fits"
MASK_FILE  = "COM_Mask_CMB-common-Mask-Pol_2048_R3.00.fits"

def download_if_needed(url, filename):
    if not os.path.exists(filename):
        print(f"Downloading {filename} from ESA Planck Legacy Archive...")
        urllib.request.urlretrieve(url, filename)
        size_mb = os.path.getsize(filename) / (1024 * 1024)
        print(f"Downloaded {filename} ({size_mb:.1f} MB).")

def contact_profile(theta_deg, T_amp):
    r_c = 5.0
    x = theta_deg / r_c
    return -T_amp * (1.0 - 0.55 * x**2) * np.exp(-0.5 * x**2)

def subvoid_mode(theta_deg, alpha_sub):
    r_c = 5.0
    x = theta_deg / r_c
    return -alpha_sub * np.cos(np.pi * theta_deg / 10.0) * np.exp(-0.35 * x**2)

def joint_profile(theta_deg, T_amp, alpha_sub):
    return contact_profile(theta_deg, T_amp) + subvoid_mode(theta_deg, alpha_sub)

def shear_emode_template(theta_deg, T_amp, c_pol):
    r_c = 5.0
    dtheta = 0.05
    th = np.clip(theta_deg, 0.1, 30.0)
    T_m = contact_profile(th - dtheta, T_amp)
    T_0 = contact_profile(th, T_amp)
    T_p = contact_profile(th + dtheta, T_amp)
    dT_dth = (T_p - T_m) / (2.0 * dtheta)
    d2T_dth2 = (T_p - 2.0 * T_0 + T_m) / (dtheta**2)
    return c_pol * (d2T_dth2 - dT_dth / th)

def measure_aperture(T_map, Q_map, U_map, mask, l0, b0, theta_bins):
    nside = hp.get_nside(T_map)
    vec0 = hp.ang2vec(l0, b0, lonlat=True)
    max_rad = np.radians(theta_bins[-1])
    pix = hp.query_disc(nside, vec0, max_rad, inclusive=False)

    valid = mask[pix] > 0.5
    pix = pix[valid]
    if len(pix) < 10:
        return None, None, None

    lon_p, lat_p = hp.pix2ang(nside, pix, lonlat=True)
    theta_rad = hp.rotator.angdist(
        np.radians([90.0 - b0, l0]),
        np.vstack([np.radians(90.0 - lat_p), np.radians(lon_p)])
    )
    theta_deg = np.degrees(theta_rad)

    dlon = np.radians(lon_p - l0) * np.cos(np.radians(b0))
    dlat = np.radians(lat_p - b0)
    phi = np.arctan2(dlat, dlon)

    T_p = T_map[pix] * 1e6
    Q_p = Q_map[pix] * 1e6
    U_p = -U_map[pix] * 1e6  # COSMO -> IAU sign flip

    E_r = -Q_p * np.cos(2.0 * phi) - U_p * np.sin(2.0 * phi)
    B_r =  Q_p * np.sin(2.0 * phi) - U_p * np.cos(2.0 * phi)

    n_bins = len(theta_bins) - 1
    T_prof = np.full(n_bins, np.nan)
    E_prof = np.full(n_bins, np.nan)
    B_prof = np.full(n_bins, np.nan)

    for i in range(n_bins):
        in_bin = (theta_deg >= theta_bins[i]) & (theta_deg < theta_bins[i + 1])
        if np.any(in_bin):
            T_prof[i] = np.mean(T_p[in_bin])
            E_prof[i] = np.mean(E_r[in_bin])
            B_prof[i] = np.mean(B_r[in_bin])

    return T_prof, E_prof, B_prof

def run_synthetic_selftest():
    print("=== Synthetic Ring Injection Self-Test (NSIDE=512) ===")
    nside = 512
    npix = hp.nside2npix(nside)
    l0, b0 = 207.8, -56.3
    lon_p, lat_p = hp.pix2ang(nside, np.arange(npix), lonlat=True)
    theta_deg = np.degrees(hp.rotator.angdist(
        np.radians([90.0 - b0, l0]),
        np.vstack([np.radians(90.0 - lat_p), np.radians(lon_p)])
    ))
    dlon = np.radians(lon_p - l0) * np.cos(np.radians(b0))
    dlat = np.radians(lat_p - b0)
    phi = np.arctan2(dlat, dlon)

    E_true = 1.30 * np.exp(-0.5 * ((theta_deg - 5.0) / 1.5)**2)
    Q_syn = -E_true * np.cos(2.0 * phi) * 1e-6
    U_syn =  E_true * np.sin(2.0 * phi) * 1e-6  # COSMO convention
    T_syn = np.zeros(npix)
    mask_syn = np.ones(npix)

    bins = np.arange(0.0, 26.0, 2.0)
    _, E_rec, B_rec = measure_aperture(T_syn, Q_syn, U_syn, mask_syn, l0, b0, bins)
    print(f"  Injected E_r peak at 5.0 deg: +1.300 uK")
    print(f"  Recovered E_r (4-6 deg bin):  {E_rec[2]:+.3f} uK (B_r null: {B_rec[2]:+.3f} uK)\n")

def main():
    run_synthetic_selftest()
    download_if_needed(SMICA_URL, SMICA_FILE)
    download_if_needed(MASK_URL, MASK_FILE)

    print("Loading Planck PR3 SMICA I, Q, U maps (NSIDE=2048)...")
    T_map, Q_map, U_map = hp.read_map(SMICA_FILE, field=(0, 1, 2))
    pol_mask = hp.read_map(MASK_FILE, field=0)

    l_cs, b_cs = 207.8, -56.3
    theta_bins = np.arange(0.0, 26.0, 2.0)
    theta_centers = 0.5 * (theta_bins[:-1] + theta_bins[1:])

    T_cs, E_cs, B_cs = measure_aperture(T_map, Q_map, U_map, pol_mask, l_cs, b_cs, theta_bins)

    print("Sampling 500 high-latitude control apertures (|b| > 30 deg) for full error bars...")
    rng = np.random.default_rng(42)
    T_ctrl, E_ctrl, B_ctrl = [], [], []
    while len(T_ctrl) < 500:
        l_rand = rng.uniform(0.0, 360.0)
        b_rand = np.degrees(np.arcsin(rng.uniform(-1.0, 1.0)))
        if abs(b_rand) < 30.0:
            continue
        sep = np.degrees(hp.rotator.angdist(
            np.radians([90.0 - b_cs, l_cs]),
            np.radians([90.0 - b_rand, l_rand])
        ))
        if sep < 30.0:
            continue
        t_r, e_r, b_r = measure_aperture(T_map, Q_map, U_map, pol_mask, l_rand, b_rand, theta_bins)
        if t_r is not None and not np.any(np.isnan(t_r)):
            T_ctrl.append(t_r)
            E_ctrl.append(e_r)
            B_ctrl.append(b_r)

    T_err = np.std(T_ctrl, axis=0)
    E_err = np.std(E_ctrl, axis=0)
    B_err = np.std(B_ctrl, axis=0)

    popt_c, pcov_c = curve_fit(contact_profile, theta_centers, T_cs, sigma=T_err, absolute_sigma=True, p0=[120.0])
    T_amp_fit = popt_c[0]
    T_amp_err = np.sqrt(pcov_c[0, 0])
    chi2_c = np.sum(((T_cs - contact_profile(theta_centers, T_amp_fit)) / T_err)**2)

    popt_j, pcov_j = curve_fit(joint_profile, theta_centers, T_cs, sigma=T_err, absolute_sigma=True, p0=[120.0, 0.0])
    T_amp_j, alpha_j = popt_j
    alpha_j_err = np.sqrt(pcov_j[1, 1])
    chi2_j = np.sum(((T_cs - joint_profile(theta_centers, T_amp_j, alpha_j)) / T_err)**2)

    popt_pol, pcov_pol = curve_fit(
        lambda th, cp: shear_emode_template(th, T_amp_fit, cp),
        theta_centers, E_cs, sigma=E_err, absolute_sigma=True, p0=[0.0]
    )
    c_pol_fit = popt_pol[0]
    c_pol_err = np.sqrt(pcov_pol[0, 0])
    chi2_null = np.sum((E_cs / E_err)**2)
    chi2_v6 = np.sum(((E_cs - shear_emode_template(theta_centers, T_amp_fit, 0.12)) / E_err)**2)
    sigma_v6 = np.sqrt(max(chi2_v6 - chi2_null, 0.0))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))
    th_fine = np.linspace(0.5, 24.0, 200)

    ax1.errorbar(theta_centers, T_cs, yerr=T_err, fmt="o", color="#0f172a", capsize=3, label="Planck PR3 SMICA (Corrected)")
    ax1.plot(th_fine, contact_profile(th_fine, T_amp_fit), "-", color="#b91c1c", lw=2,
             label=rf"Contact Fit ($T_{{amp}}={T_amp_fit:.1f}\,\mu$K, $\chi^2$/dof={chi2_c:.2f}/11)")
    ax1.plot(th_fine, joint_profile(th_fine, T_amp_j, alpha_j), "--", color="#1d4ed8", lw=1.8,
             label=rf"Joint + Subvoids ($\alpha_{{sub}}={alpha_j:+.1f}\,\mu$K)")
    ax1.axhline(0.0, color="#64748b", ls=":", lw=1)
    ax1.set_xlabel(r"Angular Radius $\theta$ [deg]", fontsize=11)
    ax1.set_ylabel(r"Temperature Profile $\Delta T(\theta)$ [$\mu\mathrm{K}_{\mathrm{CMB}}$]", fontsize=11)
    ax1.set_title("Official Planck PR3 Cold Spot Temperature Profile", fontsize=11, fontweight="bold")
    ax1.legend(fontsize=8.5)
    ax1.grid(True, alpha=0.25)

    ax2.errorbar(theta_centers, E_cs, yerr=E_err, fmt="o", color="#0f172a", capsize=3, label=r"Planck PR3 $E_r(\theta)$")
    ax2.errorbar(theta_centers + 0.25, B_cs, yerr=B_err, fmt="s", color="#94a3b8", capsize=2, alpha=0.8, label=r"Planck PR3 $B_r(\theta)$ (Null)")
    ax2.plot(th_fine, shear_emode_template(th_fine, T_amp_fit, c_pol_fit), "-", color="#1d4ed8", lw=2,
             label=rf"Best Shear Fit ($C_{{pol}}={c_pol_fit:+.4f}\pm{c_pol_err:.4f}$)")
    ax2.plot(th_fine, shear_emode_template(th_fine, T_amp_fit, 0.12), "--", color="#b91c1c", lw=1.8,
             label=rf"Heuristic $C_{{pol}}=0.12$ ({sigma_v6:.2f}$\sigma$ tension)")
    ax2.axhline(0.0, color="#64748b", ls=":", lw=1)
    ax2.set_xlabel(r"Angular Radius $\theta$ [deg]", fontsize=11)
    ax2.set_ylabel(r"Tangential Polarization $E_r(\theta), B_r(\theta)$ [$\mu\mathrm{K}_{\mathrm{CMB}}$]", fontsize=11)
    ax2.set_title("Official Planck PR3 Tangential Polarization Check", fontsize=11, fontweight="bold")
    ax2.legend(fontsize=8.5)
    ax2.grid(True, alpha=0.25)

    plt.tight_layout()
    out_fig = "v9_expD_planck_pr3_cold_spot_emode_v2.png"
    plt.savefig(out_fig, dpi=180)
    print(f"Saved figure: {out_fig}")

if __name__ == "__main__":
    main()
