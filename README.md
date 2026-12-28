# Wobbly-Bubble-Clusters Cosmology (Consolidated Revision v9)

**Author:** SVille72 (Amateur Astronomer / Cosmology Enthusiast, Helsinki, Finland)  
**Status:** Audited & Modular Phenomenological Study (Version 9 — December 28, 2026)

---

## Does Our Universe Live Inside a Giant Cluster of Soap Bubbles?

![Artist's impression of an elastic universe bubble shaped by neighboring bubbles](images/wobbly_bubble_universe.jpg)
*Artist's impression of an elastic universe bubble shaped by friction and collisions with neighboring bubbles, while its internal physics strives to pull it back toward its lowest-energy state: a sphere.*

The current standard model of cosmology ($\Lambda$CDM) is an astonishingly accurate description of our universe, yet intriguing puzzles remain. We still do not know what "dark energy"—the force accelerating cosmic expansion—actually is, and an unexplained cold region (the **CMB Cold Spot**) sits in the cosmic microwave background.

What if part of the answer lies not in exotic new particles, but in **the mechanical elasticity of spacetime itself**? That is the core idea explored by *Wobbly-Bubble-Clusters*:
* **A Mental Model of an Elastic Bubble:** Imagine our observable universe as a finite, flexible membrane inside a larger cluster of wobbling bubbles. Instead of a static cosmological constant ($\Lambda$), the membrane's elastic restoring tension drives cosmic acceleration via a covariant equation of state, $w(a) = -1 + rac{2}{3}rac{a}{a_0 - a}$, which smoothly approaches $\Lambda$CDM as the equilibrium radius $a_0 	o \infty$.
* **What Survives Rigorous Testing:** Following an independent code and data audit (replacing hand-transcribed tables and Taylor approximations with exact distance integrals and official full-sky FITS maps), two components survive:
  1. **Covariant Elastic Dark Energy ($w(a)$):** Joint DESI DR2 (2025) BAO, Planck-calibrated CMB, and Pantheon+ SH0ES data constrain the equilibrium radius to **$a_0 > 15.61$ (95% CL)** while predicting a linear clustering amplitude of **$\sigma_8 = 0.787$** directly from the Planck primordial scalar amplitude.
  2. **Directional Supernova Stretching Along the Cold Spot Axis:** Using exact luminosity-distance integrals, Pantheon+ SH0ES supernovae show a **$2.78\sigma$ ($p = 0.0054$)** quadrupole hint ($A_{\mathrm{CS}} = -0.01973 \pm 0.00710	ext{ mag}$) locked *a priori* to the Planck CMB Cold Spot axis—a testable target for upcoming surveys (ZTF, DES 5-Year, Vera C. Rubin LSST).
* **What Was Falsified or Retired:** Early phenomenological hypotheses—including an elastic boundary redshift ($z_{\mathrm{el}}$) applied to JWST galaxies and a tangential E-mode polarization ring around the Cold Spot—were decisively ruled out when tested globally and directly against official ESA Planck PR3 SMICA full-sky maps ($4.90\sigma$ discrepancy).

*(Accessible layperson articles in Finnish and English are available in `/outreach`.)*

---

## Repository Structure

### 1. Papers & References (`/papers`)
* **`Wobbly-Bubble-Clusters_v9.pdf`:** Consolidated, audited main study (combining and revising former drafts v6 and v7.1 across Modules I–III, including all 4 figures, exact distance integrals, and direct Planck PR3 FITS benchmarks).
* **`Wobbly-Bubble-Clusters_Comparative_Analysis_v9_Supplement_v2.pdf`:** Literature comparison contrasting the surviving covariant elastic equation of state and Cold Spot axis-locked anisotropy against relativistic elastic dark energy (Bucher & Spergel 1999; Battye & Moss 2007, 2009), *Strained State Cosmology* (Tartaglia & Radicella 2010), eternal-inflation bubble collisions (Feeney et al. 2011; Czech et al. 2010; Wainwright et al. 2014), Pantheon+ anisotropy (Sah et al. 2025), and DESI DR2 BAO constraints (DESI Collaboration 2025).
* **`Wobbly-Bubble-Clusters_References_v3.bib`:** Complete BibTeX catalog with arXiv and DOI identifiers.

### 2. Reproducible v9 Verification Scripts (`/scripts`)
* **`v9_expA_cold_spot_axis_quadrupole.py`:** Computes exact luminosity-distance integrals for $N=1580$ Pantheon+ SH0ES supernovae (full `STAT+SYS` covariance), evaluates the unconstrained 5-mode quadrupole ($p = 0.0755$) and the *a priori* Cold Spot axis-locked quadrupole ($A_{\mathrm{CS}} = -0.01973 \pm 0.00710	ext{ mag}$, $2.78\sigma$), and runs Pan-STARRS subset and 2,000-axis Monte Carlo look-elsewhere checks.
* **`v9_expB_elastic_w_a_desi_dr2_joint-v3.py`:** Evaluates the covariant elastic equation of state $w(a) = -1 + rac{2}{3}rac{a}{a_0 - a}$ with Planck-calibrated sound horizons ($r_* = 144.43	ext{ Mpc}$, $r_d = 147.09	ext{ Mpc}$), performs equal-freedom joint fits across DESI DR2 (2025) BAO + Planck CMB + Pantheon+ SH0ES ($N=1590$), derives $a_0 > 15.61$ (95% CL), and integrates linear perturbation growth $\sigma_8 = 0.787$.
* **`v9_expC_consistent_cold_spot_emode.py`:** Eliminates central-core double counting on the legacy binned Cold Spot profile, enforces `absolute_sigma=True`, and benchmarks the consistent membrane-shear E-mode prediction against WMAP 7-yr annulus measurements ($-0.56 \pm 0.71\,\mu	ext{K}$).
* **`v9_expD_planck_pr3_cold_spot_emode.py`:** Downloads the official ESA Planck PR3 SMICA full-sky temperature and polarization FITS map (`COM_CMB_IQU-smica_2048_R3.00_full.fits`) and polarization mask, samples 400 high-latitude control apertures, and tests the Cold Spot temperature profile and tangential E-mode ring prediction directly against Planck polarization data.

### 3. Outreach & Popular Science (`/outreach`)
* **`Elaako_maailmankaikkeutemme_saippuakuplaryppaassa_FI_v3.pdf`:** Layperson article in Finnish.
* **`Does_Our_Universe_Live_Inside_a_Soap_Bubble_Cluster_EN_v3.pdf`:** Layperson article in English.

---

## Summary of Audited v9 Benchmarks

| Module / Script | Dataset / Observable | Audited v9 Result | Disposition |
| :--- | :--- | :--- | :--- |
| **Module I** (`v9_expB`) | DESI DR2 (2025) BAO + Planck CMB + Pantheon+ ($N=1590$) | $1/a_0 < 0.0641 \implies a_0 > 15.61$ (95% CL); $\Delta\chi^2 = 0.00$ vs. $\Lambda$CDM | **Viable** (approaches $\Lambda$CDM limit) |
| **Module I** (`v9_expB`) | Linear Perturbation Growth ($\sigma_8$ from Planck $A_s$) | $\sigma_8 = 0.787$ (at $a_0 = 9.08$); $\sigma_8 = 0.798$ (at $a_0 = 15.61$) | **Derived** (no manual input) |
| **Module II** (`v9_expA`) | Pantheon+ Unconstrained 5-Mode Quadrupole (Exact $d_L$) | Joint $\Delta\chi^2 = 9.99$ (5 dof, $p = 0.0755$); max mode $1.49\sigma$ | **Revised** (Taylor artifact removed) |
| **Module II** (`v9_expA`) | Pantheon+ *A Priori* Cold Spot Axis Quadrupole ($N=1580$) | $A_{\mathrm{CS}} = -0.01973 \pm 0.00710	ext{ mag}$ ($2.78\sigma$, $p = 0.0054$; $1.56\sigma$ w/o Pan-STARRS) | **Survives** (testable by ZTF/DES/Rubin) |
| **Module III** (`v9_expD`) | Official ESA Planck PR3 SMICA Cold Spot Temperature | $T_{\mathrm{amp}} = 85.6 \pm 21.1\,\mu	ext{K}$ ($\chi^2/\mathrm{dof} = 8.81/11$); $l=4$ subvoids null ($lpha_{\mathrm{sub}} = -11.3 \pm 23.4\,\mu	ext{K}$) | **Subvoids Falsified** |
| **Module III** (`v9_expD`) | Official ESA Planck PR3 SMICA Tangential E-Mode Ring | $E_r(5^\circ) = +0.263 \pm 0.230\,\mu	ext{K}$ ($B_r = -0.062 \pm 0.223\,\mu	ext{K}$) vs. $+1.39\,\mu	ext{K}$ model | **Falsified at $4.90\sigma$** |
| **Retired** (Former Exp. 6, 9) | Elastic Boundary Redshift ($z_{\mathrm{el}}$) | Violates COBE/FIRAS blackbody ($	imes 25,000$), BBN age ($11,000	ext{ yr}$), and SN+BAO ($\Delta\chi^2 = +110$) | **Retired / Ruled Out** |

---

## Quickstart: Running the v9 Verification Scripts

1. Clone the repository and install dependencies:
   ```bash
   git clone https://github.com/SVille72/wobbly-bubble-clusters.git
   cd wobbly-bubble-clusters
   pip install -r requirements.txt
   ```
2. For Pantheon+ scripts (`v9_expA` and `v9_expB`), clone the official Pantheon+ SH0ES release into the working directory:
   ```bash
   git clone --depth 1 https://github.com/PantheonPlusSHOES/DataRelease.git
   ```
3. Run any of the standalone v9 verification scripts (note: `v9_expD` automatically downloads the ~2.0 GB ESA Planck PR3 SMICA FITS map and mask on first run):
   ```bash
   python scripts/v9_expA_cold_spot_axis_quadrupole.py
   python scripts/v9_expB_elastic_w_a_desi_dr2_joint-v3.py
   python scripts/v9_expC_consistent_cold_spot_emode.py
   python scripts/v9_expD_planck_pr3_cold_spot_emode.py
   ```

## Acknowledgments & Feedback
Constructive critique, independent code audits, and suggestions regarding theoretical formalization or upcoming survey tests are warmly welcomed.
