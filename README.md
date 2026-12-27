# Wobbly-Bubble-Clusters Cosmology

**Author:** SVille72 (Amateur Astronomer / Cosmology Enthusiast, Finland)  
**Status:** Exploratory Phenomenological Model & Reproducible Computational Tests (v6–v8)

## Overview
*Wobbly-Bubble-Clusters* is an exploratory cosmological model investigating whether late-time cosmic acceleration, directional Hubble-flow anisotropy, and large-angle Cosmic Microwave Background (CMB) anomalies can be described through the thin-membrane elastodynamics of a finite, rotating cosmic bubble interacting with neighboring bubbles in a cluster.

Instead of a cosmological constant ($\Lambda$), cosmic expansion is driven by the elastic restoring tension of the spacetime membrane ($\Omega_{\mathrm{el}} = 0.687$, equilibrium radius $a_0 \approx 9.08$), while inter-bubble contact and internal subvoid stiffness variations generate directional strain and polarization signatures.

## Documents & References (`/papers`)
* **Draft v6 (`Wobbly-Bubble-Clusters_v6.pdf`):** Theoretical formulation and foundational tests (Experiments 1–8: Pantheon+ quadrupole anisotropy, elastic tension fit, CMB Cold Spot contact model, E-mode polarization, NANOGrav pulsar timing, JWST galaxy ages, and $l=4$ subvoid coupling).
* **Draft v7.1 (`Wobbly-Bubble-Clusters_v7.1_DESI_DR2.pdf`):** Extended observational consistency tests (Experiments 9–15: JWST Tolman surface brightness, Pantheon+ supernova light-curve time dilation, Planck $\theta_*$ & **DESI DR2 (2025)** BAO distance ratios, DES/BOSS stacked supervoid comparison, Big Bang Nucleosynthesis, $f\sigma_8$ growth rate, and low-$\ell$ CMB quadrupole suppression).
* **Comparative Supplement (`Wobbly-Bubble-Clusters_Comparative_Analysis_v8_Supplement-v3.pdf`):** Literature comparison against *Strained State Cosmology* (Tartaglia & Radicella), eternal-inflation bubble collision models (Feeney et al., Czech et al., Wainwright et al.), cosmic texture lensing forecasts (Farhang & Movahed 2021; da Silveira Ferreira & Owusu 2026), Pantheon+ anisotropy (Sah et al. 2025), and DESI DR2 dynamical dark-energy constraints (DESI Collaboration 2025).
* **BibTeX Catalog (`Wobbly-Bubble-Clusters_References_v2.bib`):** Full bibliography with arXiv and DOI identifiers.

## Summary of Empirical Benchmarks (Experiments 1–15)

| Exp. | Dataset / Observable | Key Result | Interpretation |
| :--- | :--- | :--- | :--- |
| **1** | Pantheon+ SH0ES ($N=1590$, STAT+SYS) | $Y_{21c} = +0.0777 \pm 0.0242$ ($3.21\sigma$) | Direction-dependent quadrupole strain |
| **2** | Pantheon+ Elastic Tension Fit | $\chi^2 = 1403.39$ vs. $1403.70$ ($\Lambda$CDM) | Matches SNe Ia distances without $\Lambda$ ($a_0 \approx 9.08$) |
| **3** | Planck CMB Cold Spot Profile | $\chi^2/\mathrm{dof} = 1.02$ ($T_{\mathrm{amp}} = 111.2\,\mu\mathrm{K}$) | Two-bubble contact core + hot compression ring |
| **4** | Geometric Pole Alignment | $169.8^\circ$ separation ($10.2^\circ$ from antipode) | SNe compression axis aligns with Cold Spot |
| **5** | NANOGrav 15-yr & Baseline E-mode | $+1.04\,\mu\mathrm{K}$ inner ring; $T_{\mathrm{osc}} \sim \mathrm{Gyr}$ | Fundamental oscillation spans cosmological timescales |
| **6** | JWST Galaxies ($z > 10$) | Ages extended from $287\text{–}436\,\mathrm{Myr}$ to $1.09\text{–}1.37\,\mathrm{Gyr}$ | Elastic boundary redshift $z_{\mathrm{el}}$ resolves age tension |
| **7** | Cold Spot + 4 ATLAS Subvoids ($l=4$) | $\chi^2/\mathrm{dof} = 0.51$ ($\alpha_{\mathrm{sub}} = +38.44\,\mu\mathrm{K}$, $3.69\sigma$) | Explains fine structure & null lensing ($A_{\mathrm{ln}} \approx 0$) |
| **8** | Spin-2 Shear E-Mode Prediction | $+2.093\,\mu\mathrm{K}$ at $5.22^\circ$; $-0.119\,\mu\mathrm{K}$ at $15.75^\circ$ | Falsification target for Simons Observatory / CMB-S4 |
| **9** | JWST Tolman Surface Brightness | $\Delta\mu_{\mathrm{SB}} = -2.82$ to $-3.27\,\mathrm{mag}$ | $13.4\times\text{–}20.4\times$ brightness boost at $z > 10$ |
| **10** | Pantheon+ Light-Curve Time Dilation | $b = 1.1842 \pm 0.0247$ ($N=1590$) | Confirms temporal stretching; rules out tired light |
| **11** | Planck $\theta_*$ & **DESI DR2 (2025)** BAO | $\theta_* = 0.5939^\circ$ ($-0.43\%$); $\chi^2_{\mathrm{BAO}} = 4.80$ vs. $29.47$ | Confirms $H_{0,\mathrm{glob}} = 67.4$ vs. local gradient $73.59$ |
| **12** | DES/BOSS Stacked Supervoids | $12.8\times$ weaker amp.; $3.40\sigma$ $k_{\mathrm{stiff}}$ diff. | Distinguishes external collision from internal voids |
| **13** | Big Bang Nucleosynthesis (BBN) | $\Delta N_{\mathrm{eff}} = 8.66 \times 10^{-30} \ll 0.28$ | Primordial $^4\mathrm{He}$ and $\mathrm{D/H}$ untouched |
| **14** | 14 RSD Surveys ($f\sigma_8$) | $\chi^2 = 10.37$ vs. $11.18$ ($\Lambda$CDM) | Alleviates late-time $S_8$ clustering tension ($\sigma_8 = 0.785$) |
| **15** | Planck Low-$\ell$ TT ($\ell = 2\text{–}30$) | $D_2 = 666.8\,\mu\mathrm{K}^2$ vs. $1019.7\,\mu\mathrm{K}^2$ | Finite bubble IR cutoff ($R \approx 14.5\,\mathrm{Gpc}$) suppresses $D_2$ |

## Quickstart: Running the Verification Scripts (`/scripts`)

1. Clone the repository and install dependencies:
   ```bash
   git clone https://github.com/SVille72/wobbly-bubble-clusters.git
   cd wobbly-bubble-clusters
   pip install -r requirements.txt
   ```
2. For Pantheon+ scripts (Experiments 1, 2, and 10), clone the official Pantheon+ data release into the working directory:
   ```bash
   git clone --depth 1 https://github.com/PantheonPlusSH0ES/DataRelease.git
   ```
3. Run any individual experiment script from `/scripts` (including intermediate validation versions `a/b/c`):
   ```bash
   python scripts/exp11c_desi_dr2_bao_test-v2.py
   ```

## Feedback & Contact
Constructive critique, theoretical objections, and suggestions regarding potential physical or statistical pitfalls are warmly welcomed.
