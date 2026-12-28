# Wobbly-Bubble-Clusters Cosmology

**Author:** Ville Saari (SVille72 — Amateur Astronomer, Helsinki, Finland)  
**Status:** Exploratory Phenomenological Model & Reproducible v9.1 Computational Tests

![Wobbly Bubble Universe Cluster](images/wobbly_bubble_universe.jpg)

## Does Our Universe Live Inside a Giant Cluster of Soap Bubbles?
The current standard model of cosmology ($\Lambda$CDM) is an astonishingly accurate description of our universe, yet intriguing cracks have appeared in recent years. We still do not know what "dark energy"—the mysterious force accelerating cosmic expansion—actually is, and an unexplained cold anomaly (the CMB Cold Spot) sits in the cosmic microwave background.

*Wobbly-Bubble-Clusters* is an exploratory computational experiment asking whether these phenomena could arise from **the mechanical elastodynamics of spacetime itself**:
* **We live inside a finite elastic bubble:** Our observable universe is modeled as a single spacetime bubble within a larger cluster of rotating, gently wobbling bubbles—much like one bubble inside a giant soap foam shaped by gentle nudges and friction from neighboring bubbles.
* **A "rubber-band effect" replaces dark energy:** Rather than a cosmological constant ($\Lambda$), cosmic acceleration is driven by the elastic restoring tension of the spacetime membrane as it relaxes toward its natural equilibrium radius ($a_0 > 7.74$ at 95% CL, with best-fit $a_0 \approx 16.4$ when Cepheid calibrators are excluded).
* **Self-critical falsification:** Earlier heuristic hypotheses in drafts v6–v8—such as an elastic boundary redshift ($z_{\mathrm{el}}$) and a $+2.09\,\mu\mathrm{K}$ Cold Spot E-mode polarization ring—have been explicitly tested against full-sky ESA Planck PR3 maps and retired where ruled out by data.

*(For non-technical readers, accessible summaries are available in `/outreach` in both English and Finnish.)*

---

## Repository Structure

### 1. Papers & Bibliography (`/papers`)
* **Main Paper (`Wobbly-Bubble-Clusters_v9.1.pdf`):** Unified v9.1 technical report covering the covariant elastic dark energy equation of state $w(a)$, the Cold Spot axis-locked supernova quadrupole, direct ESA Planck PR3 SMICA temperature/polarization checks, full audit of Experiments 1–15, and falsification rules.
* **Comparative Supplement (`Wobbly-Bubble-Clusters_Comparative_Analysis_v9.1_Supplement.pdf`):** Literature comparison against relativistic elastic dark energy (Bucher & Spergel 1999; Battye & Moss 2007, 2009), *Strained State Cosmology* (Tartaglia & Radicella), cosmic bubble collision models (Feeney et al.; Czech et al.; Wainwright et al.), Cold Spot lensing & polarization studies (Vielva et al. 2010; Farhang & Movahed 2021; da Silveira Ferreira & Owusu 2026), KiDS-Legacy (2025) $S_8$ growth constraints, and DESI DR2 (2025) BAO measurements.
* **BibTeX Catalog (`Wobbly-Bubble-Clusters_References_v4.bib`):** Complete 17-entry bibliography with arXiv and DOI identifiers.

### 2. Verification Scripts (`/scripts`)
* **`v9_expA_cold_spot_axis_quadrupole.py`:** Computes exact luminosity distance integrals for Pantheon+ SH0ES Hubble-flow supernovae ($N = 1580$, $z > 0.01$, full `STAT+SYS` covariance) and tests the *a priori* quadrupole aligned with the Planck CMB Cold Spot axis ($l = 207.8^\circ, b = -56.3^\circ$).
* **`v9_expB_elastic_w_a_desi_dr2_joint-v4.py`:** Joint likelihood fit of the covariant elastic equation of state $w(a) = -1 + \frac{2}{3}\frac{a}{a_0 - a}$ against all 13 DESI DR2 (2025) BAO observables, the 3-parameter compressed Planck CMB prior ($\theta_*, \omega_b, \omega_{bc}$), and Pantheon+ Hubble-flow supernovae ($N = 1624$, excluding 77 Cepheid calibrators), plus linear growth predictions ($\sigma_8, S_8$).
* **`v9_expC_consistent_cold_spot_emode.py`:** Intermediate consistency check removing core double-counting from earlier v6/v7 Cold Spot profiles and enforcing `absolute_sigma=True`.
* **`v9_expD_planck_pr3_cold_spot_emode-v2.py`:** Direct measurement of radial temperature $\Delta T(\theta)$ and tangential polarization $E_r(\theta), B_r(\theta)$ profiles around the Cold Spot from official ESA Planck PR3 SMICA full-sky FITS maps (`NSIDE=2048`), including COSMO-to-IAU $U$-sign conversion, synthetic ring injection self-test, and 500 high-latitude control apertures.

### 3. Outreach Articles (`/outreach`)
* **English Popular Article (`Does_Our_Universe_Live_Inside_a_Soap_Bubble_Cluster_EN_v4.pdf`):** Illustrated layman overview of the mental model, surviving signals, retired hypotheses, and upcoming ZTF supernova test.
* **Finnish Popular Article (`Elaako_maailmankaikkeutemme_saippuakuplaryppaassa_FI_v4.pdf`):** Kuvitettu kansantajuinen artikkeli suomeksi.

---

## Summary of Audited v9.1 Benchmarks

| Module / Script | Dataset / Observable | Key Result | Status / Interpretation |
| :--- | :--- | :--- | :--- |
| **`v9_expB` (v4)** | DESI DR2 (13 bins) + Planck CMB + Pantheon+ ($N=1624$, no Cepheids) | $a_0 > 7.74$ (95% CL); best fit $a_0 = 16.4$ ($\Delta\chi^2 = -2.33$) | Consistent with $\Lambda$CDM; $a_0 = 9.08$ remains allowed |
| **`v9_expB` (v4)** | Linear Growth ($\sigma_8, S_8$ at $a_0 = 9.08$) | $\sigma_8 = 0.792$, $S_8 = 0.811$ | Matches KiDS-Legacy (2025) $S_8 = 0.815^{+0.016}_{-0.021}$ |
| **`v9_expA`** | Pantheon+ SH0ES ($N=1580$, exact distances, Cold Spot axis) | $A_{\mathrm{CS}} = -0.01973 \pm 0.00710\,\mathrm{mag}$ ($2.78\sigma, p = 0.0054$) | Strongest directional signal; falsifiable with ZTF |
| **`v9_expC`** | Cold Spot Profile Consistency Audit (`absolute_sigma=True`) | Removes core double-counting ($\alpha_{\mathrm{sub}} = 47.9 \pm 10.4\,\mu\mathrm{K}$) | Transitional diagnostic leading to full FITS test |
| **`v9_expD` (v2)** | Official ESA Planck PR3 SMICA Full-Sky FITS (`NSIDE=2048`) | $C_{\mathrm{pol}} = -0.0041 \pm 0.0093\,\mathrm{deg}^2$ ($13.39\sigma$ vs. $C_{\mathrm{pol}}=0.12$) | Consistent with null polarization (Vielva et al. 2010) |
| **Retired (v6/v7)** | Elastic Boundary Redshift $z_{\mathrm{el}}$ (Exps. 6 & 9) | Violates BBN & COBE/FIRAS CMB blackbody spectrum | **Explicitly retired** in v9/v9.1 |

---

## Quickstart: Running the Verification Scripts

1. Clone the repository and install dependencies (including `healpy` for Planck FITS maps):
   ```bash
   git clone https://github.com/SVille72/wobbly-bubble-clusters.git
   cd wobbly-bubble-clusters
   pip install -r requirements.txt
   ```
2. Run any of the four v9/v9.1 verification scripts from `/scripts` (scripts `A` and `B` automatically clone `PantheonPlusSH0ES/DataRelease`, and script `D` downloads the official Planck PR3 SMICA map from ESA PLA):
   ```bash
   python scripts/v9_expA_cold_spot_axis_quadrupole.py
   python scripts/v9_expB_elastic_w_a_desi_dr2_joint-v4.py
   python scripts/v9_expC_consistent_cold_spot_emode.py
   python scripts/v9_expD_planck_pr3_cold_spot_emode-v2.py
   ```

## Acknowledgments & Contact
Large language model assistants were used for Python script generation, numerical debugging, and manuscript formatting; all physical hypotheses, analytical choices, and repository commits were directed and verified by the author. Constructive scientific critique and independent falsification tests are warmly welcomed.
