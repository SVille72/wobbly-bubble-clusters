"""
Experiment v9_expD (v3): Direct ESA Planck PR3 SMICA Cold Spot Temperature & Polarization Test

Changes against v2 (v9.1):
- Position angle. v2 measured the angle from EAST on a flat map. Together with the U sign flip this turns a
  real tangential ring into cos(4 phi), which averages to zero. v3 uses the exact angle from NORTH through east
  at each pixel, which is what the IAU formula needs.
- Self-test. v2 built its test ring with the same angle that it then measured with, so any angle passed. v3 lets
  healpy build the ring as a pure E-mode, checks that it comes back, and stops if it does not.
- Template sign. A positive C_pol now gives a positive (tangential) ring, as in v6 and in the self-test.
- Temperature shape. The width and rim of the contact profile are fitted, not fixed at 5 deg and 0.55.
- Errors. The bins are correlated, so both fits use the full covariance of the control positions.
- The result is printed and saved, and the archive address is restored (v2 pointed at https://esa.int).
- --wmap runs the same measurement on the small public WMAP 7-year maps, for a check without the 2 GB Planck file.

    python v9_expD_planck_pr3_cold_spot_emode-v3.py            # Planck PR3 SMICA
    python v9_expD_planck_pr3_cold_spot_emode-v3.py --wmap     # WMAP 7-year, V and W bands
"""

import argparse
import json
import os
import urllib.request
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import least_squares
from scipy.stats import chi2 as chi2_dist

try:
    import healpy as hp
except ImportError:
    import subprocess, sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "healpy"])
    import healpy as hp

PLA_BASE = "https://pla.esac.esa.int/pla/aio/product-action?MAP.MAP_ID="
SMICA_FILE = "COM_CMB_IQU-smica_2048_R3.00_full.fits"
MASK_FILE  = "COM_Mask_CMB-common-Mask-Pol_2048_R3.00.fits"
SMICA_URL, MASK_URL = PLA_BASE + SMICA_FILE, PLA_BASE + MASK_FILE

def download_if_needed(url, filename):
    if not os.path.exists(filename):
        print(f"Downloading {filename}...")
        urllib.request.urlretrieve(url, filename)
        with open(filename, "rb") as f:
            if f.read(6) != b"SIMPLE":
                raise SystemExit(f"{filename} is not a FITS file (the archive sent a web page). Delete it and download it by hand.")
        size_mb = os.path.getsize(filename) / (1024 * 1024)
        print(f"Downloaded {filename} ({size_mb:.1f} MB).")

def contact_profile(theta_deg, T_amp, r_c, k):
    x = theta_deg / r_c
    return -T_amp * (1.0 - k * x**2) * np.exp(-0.5 * x**2)

def shear_ring(theta_deg, T_amp, r_c, k):
    """Tangential polarization for C_pol = 1 deg^2: -(T'' - T'/theta) of the contact profile."""
    x = theta_deg / r_c
    return T_amp / r_c**2 * x**2 * (1.0 + 4.0 * k - k * x**2) * np.exp(-0.5 * x**2)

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

    # position angle of the centre as seen from each pixel, from north through east (IAU)
    dl, b, bc = np.radians(l0 - lon_p), np.radians(lat_p), np.radians(b0)
    phi = np.arctan2(np.cos(bc) * np.sin(dl), np.cos(b) * np.sin(bc) - np.sin(b) * np.cos(bc) * np.cos(dl))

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

def run_synthetic_selftest(nside=256, lmax=500):
    """healpy builds the ring at the north pole, where a tangential pattern is Q = -E, U = 0 by definition,
    and rotates it to the Cold Spot as E/B multipoles. None of this script's own angles are used."""
    print("=== Self-test: independent E-mode ring ===")
    l0, b0 = 207.8, -56.3
    npix = hp.nside2npix(nside)
    theta = np.degrees(hp.pix2ang(nside, np.arange(npix))[0])
    ring = 1.30 * np.exp(-0.5 * ((theta - 5.0) / 1.5)**2)
    alm = list(hp.map2alm([np.zeros(npix), -ring, np.zeros(npix)], lmax=lmax, iter=3))
    hp.rotate_alm(alm, 0, np.radians(90.0 - b0), np.radians(l0))
    T, Q, U = hp.alm2map(alm, nside, lmax=lmax)
    bins = np.arange(0.0, 26.0, 2.0)
    _, E, B = measure_aperture(T * 1e-6, Q * 1e-6, U * 1e-6, np.ones(npix), l0, b0, bins)
    print(f"  Bin 4-6 deg: true mean +1.21 uK, recovered E_r = {E[2]:+.3f} uK, B_r = {B[2]:+.3f} uK")
    if abs(E[2] - 1.21) > 0.06 or np.max(np.abs(B)) > 0.05:
        raise SystemExit("  SELF-TEST FAILED: this code cannot see a real ring. Do not use its result.")
    print("  SELF-TEST PASSED\n")

def load_wmap():
    """V and W bands at NSIDE 32 (healpy's public test files), noise weighted, monopole and dipole removed. Galactic mask |b| > 20."""
    base = "https://raw.githubusercontent.com/healpy/healpy/main/test/data/"
    maps = {}
    for band in "VW":
        name = f"wmap_band_iqumap_r9_7yr_{band}_v4_udgraded32.fits"
        download_if_needed(base + name, name)
        maps[band] = [np.asarray(m, float) * 1e-3 for m in hp.read_map(name, field=(0, 1, 2))]     # mK -> K
    lat = hp.pix2ang(32, np.arange(hp.nside2npix(32)), lonlat=True)[1]
    w = {b: 1 / np.var(np.r_[m[1][abs(lat) > 30], m[2][abs(lat) > 30]]) for b, m in maps.items()}
    T, Q, U = [sum(w[b] * maps[b][i] for b in maps) / sum(w.values()) for i in range(3)]
    mono, dip = hp.fit_dipole(np.where(abs(lat) < 20, hp.UNSEEN, T))
    T = T - mono - dip @ np.array(hp.pix2vec(32, np.arange(len(T))))
    T, Q, U = [hp.ud_grade(m, 128) for m in (T, Q, U)]
    lat = hp.pix2ang(128, np.arange(hp.nside2npix(128)), lonlat=True)[1]
    return T, Q, U, (abs(lat) > 20).astype(float)

def main(wmap=False):
    run_synthetic_selftest()
    label = "WMAP 7-year V+W" if wmap else "Planck PR3 SMICA"

    print(f"Loading {label} I, Q, U maps...")
    if wmap:
        T_map, Q_map, U_map, pol_mask = load_wmap()
    else:
        download_if_needed(SMICA_URL, SMICA_FILE)
        download_if_needed(MASK_URL, MASK_FILE)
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

    # Temperature: fit depth, width and rim with the full covariance of the control positions
    W = np.linalg.cholesky(np.linalg.inv(np.cov(np.array(T_ctrl).T))).T
    fits = [least_squares(lambda p: W @ (T_cs - contact_profile(theta_centers, *p)), x0, bounds=([0, 2, -1], [600, 20, 5]))
            for x0 in ([110, 5.5, 0.7], [140, 7.5, 0.7], [130, 6.0, 0.2])]
    best = min(fits, key=lambda r: r.cost)
    shape, chi2_c = best.x, 2.0 * best.cost
    old = least_squares(lambda p: W @ (T_cs - contact_profile(theta_centers, p[0], 5.0, 0.55)), [120.0])
    chi2_old = 2.0 * old.cost                                      # the fixed shape used up to v9.1

    # Polarization: matched filter for C_pol, and the same filter on B as a null test
    fine = np.arange(0.05, theta_bins[-1], 0.1)
    unit = np.array([np.average(shear_ring(f, *shape), weights=f)
                     for f in (fine[(fine >= a) & (fine < b)] for a, b in zip(theta_bins, theta_bins[1:]))])

    def coupling(data, ctrl):
        w = np.linalg.solve(np.cov(np.array(ctrl).T), unit)
        return w @ data / (w @ unit), (w @ unit) ** -0.5

    c_pol, c_err = coupling(E_cs, E_ctrl)
    c_null, n_err = coupling(B_cs, B_ctrl)
    ring_v6 = 0.12 * shear_ring(fine, *shape)

    print("theta   T [uK]           E_r [uK]          B_r [uK]")
    for row in zip(theta_centers, T_cs, T_err, E_cs, E_err, B_cs, B_err):
        print("%4.0f  %+7.1f +- %4.1f   %+6.3f +- %.3f   %+6.3f +- %.3f" % row)
    print(f"Contact profile: T_amp = {shape[0]:.0f} uK, width = {shape[1]:.1f} deg, rim k = {shape[2]:.2f}, "
          f"chi2 = {chi2_c:.1f} for {len(T_cs) - 3} dof")
    p_new, p_old = chi2_dist.sf(chi2_c, len(T_cs) - 3), chi2_dist.sf(chi2_old, len(T_cs) - 1)
    print(f"  p = {p_new:.3f}. Shape fixed at 5 deg and 0.55, as in v9.1: chi2 = {chi2_old:.1f} for {len(T_cs) - 1} dof, p = {p_old:.4f}")
    print(f"C_pol = 0.12 deg^2 predicts a ring of {ring_v6.max():+.2f} uK at {fine[ring_v6.argmax()]:.1f} deg")
    print(f"C_pol = {c_pol:+.4f} +- {c_err:.4f} deg^2 (null test on B: {c_null:+.4f} +- {n_err:.4f})")
    print(f"  -> {abs(c_pol) / c_err:.1f} sigma from zero, {abs(0.12 - c_pol) / c_err:.1f} sigma from 0.12")

    # The line above takes the temperature shape as exact. Here the shape is refitted for each C_pol, with the
    # temperature and polarization rings and all their correlations in one fit. This allows for part of the
    # Cold Spot being an ordinary CMB fluctuation, which would make the contact, and its ring, weaker.
    WJ = np.linalg.cholesky(np.linalg.inv(np.cov(np.hstack([T_ctrl, E_ctrl]).T))).T
    def ring_bins(p):
        return np.array([np.average(shear_ring(f, *p), weights=f)
                         for f in (fine[(fine >= a) & (fine < b)] for a, b in zip(theta_bins, theta_bins[1:]))])
    def joint(c):
        run = lambda x0: least_squares(lambda p: WJ @ np.r_[T_cs - contact_profile(theta_centers, *p), E_cs - c * ring_bins(p)],
                                       x0, bounds=([0, 2, -1], [600, 20, 5]))
        return 2.0 * min(run(x0).cost for x0 in ([110, 5.5, 0.7], [140, 7.5, 0.7], [60, 8.0, 1.0], shape))
    diff = joint(0.12) - joint(0.0)
    joint_sigma = float(np.sign(diff) * np.sqrt(abs(diff)))
    print(f"  with the temperature shape free: C_pol = 0.12 fits {'worse' if diff > 0 else 'better'} than no ring, by {abs(joint_sigma):.1f} sigma")
    os.makedirs("results_v9.2", exist_ok=True)
    json.dump(dict(map=label, theta=theta_centers.tolist(), T=T_cs.tolist(), T_err=T_err.tolist(), E=E_cs.tolist(), E_err=E_err.tolist(),
                   B=B_cs.tolist(), B_err=B_err.tolist(), shape=shape.tolist(), chi2=chi2_c, chi2_fixed_shape=chi2_old, p_fixed_shape=p_old,
                   T_amp_fixed_shape=float(old.x[0]), C_pol=[c_pol, c_err], null_B=[c_null, n_err], sigma_012_against_no_ring_shape_free=joint_sigma),
              open("results_v9.2/expD_wmap.json" if wmap else "results_v9.2/expD_planck.json", "w"), indent=1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))
    th_fine = np.linspace(0.5, 24.0, 200)

    ax1.errorbar(theta_centers, T_cs, yerr=T_err, fmt="o", color="#0f172a", capsize=3, label=label)
    ax1.plot(th_fine, contact_profile(th_fine, *shape), "-", color="#b91c1c", lw=2,
             label=rf"Contact fit (width {shape[1]:.1f}$^\circ$, $\chi^2$/dof={chi2_c:.1f}/{len(T_cs) - 3})")
    ax1.axhline(0.0, color="#64748b", ls=":", lw=1)
    ax1.set_xlabel(r"Angular Radius $\theta$ [deg]", fontsize=11)
    ax1.set_ylabel(r"Temperature Profile $\Delta T(\theta)$ [$\mu\mathrm{K}_{\mathrm{CMB}}$]", fontsize=11)
    ax1.set_title(f"{label}: Cold Spot temperature", fontsize=11, fontweight="bold")
    ax1.legend(fontsize=8.5)
    ax1.grid(True, alpha=0.25)

    ax2.errorbar(theta_centers, E_cs, yerr=E_err, fmt="o", color="#0f172a", capsize=3, label=r"$E_r(\theta)$")
    ax2.errorbar(theta_centers + 0.25, B_cs, yerr=B_err, fmt="s", color="#94a3b8", capsize=2, alpha=0.8, label=r"$B_r(\theta)$ (null)")
    ax2.plot(th_fine, c_pol * shear_ring(th_fine, *shape), "-", color="#1d4ed8", lw=2,
             label=rf"Best fit ($C_{{pol}}={c_pol:+.4f}\pm{c_err:.4f}$)")
    ax2.plot(th_fine, 0.12 * shear_ring(th_fine, *shape), "--", color="#b91c1c", lw=1.8, label=r"Heuristic $C_{pol}=0.12$")
    ax2.axhline(0.0, color="#64748b", ls=":", lw=1)
    ax2.set_xlabel(r"Angular Radius $\theta$ [deg]", fontsize=11)
    ax2.set_ylabel(r"Tangential Polarization $E_r(\theta), B_r(\theta)$ [$\mu\mathrm{K}_{\mathrm{CMB}}$]", fontsize=11)
    ax2.set_title(f"{label}: tangential polarization", fontsize=11, fontweight="bold")
    ax2.legend(fontsize=8.5)
    ax2.grid(True, alpha=0.25)

    plt.tight_layout()
    out_fig = "v9_expD_wmap_check.png" if wmap else "v9_expD_planck_pr3_cold_spot_emode_v3.png"
    plt.savefig(out_fig, dpi=180)
    print(f"Saved figure: {out_fig}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--wmap", action="store_true", help="use the small WMAP maps instead of Planck")
    main(ap.parse_args().wmap)
