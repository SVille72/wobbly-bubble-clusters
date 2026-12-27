# Wobbly-Bubble-Clusters Cosmology (v9 Revised)

**Author:** Ville Saari / SVille72 (Amateur Astronomer / Cosmology Enthusiast, Helsinki, Finland)  
**Status:** Modular Phenomenological Model & Audited Computational Tests (v9)

![Artist's Impression of an Elastic Bubble Cluster](images/wobbly_bubble_universe.jpg)

## Does Our Universe Live Inside a Giant Cluster of Soap Bubbles?
*Wobbly-Bubble-Clusters* explores whether late-time cosmic acceleration and directional Hubble-flow anisotropy can be modeled through the thin-membrane elastodynamics of a finite, rotating cosmic bubble interacting with neighboring bubbles in a cluster.

Instead of a cosmological constant ($\Lambda$), cosmic expansion is driven by an elastic restoring potential scaling as $(a - a_0)^2$. Applying local energy conservation ($\nabla_\mu T^{\mu\nu} = 0$) yields an exact one-parameter dynamical dark-energy equation of state:

$$w(a) = -1 + \frac{2}{3}\frac{a}{a_0 - a}, \qquad \Omega_{\mathrm{el}} = 1 - \Omega_m - \Omega_r$$

which smoothly approaches $\Lambda$CDM ($w = -1$) in the limit $a_0 \to \infty$.

### Methodological Revision Notice (v6–v8 $\to$ v9)
Following a thorough independent code and data audit (commit `0cc0c6a`), the repository has been refactored into **independent, modular tests** using exact cosmological distance integrals, `absolute_sigma=True`, and direct FITS/data loaders:
* **Retracted claims:** The earlier elastic boundary redshift ($z_{\mathrm{el}}$) hypothesis (Experiments 6 & 9) has been withdrawn, as applying it universally conflicts with Big Bang Nucleosynthesis and the COBE/FIRAS CMB blackbody spectrum.
* **Corrected polarization benchmark:** Fixing a core double-counting error lowers the membrane shear E-mode ring prediction from $+2.09\,\mu\mathrm{K}$ to $+1.39\,\mu\mathrm{K}$ near $4.8^\circ$, which is in strong tension with WMAP 7-year maps ($-0.56 \pm 0.71\,\mu\mathrm{K}$) and is directly testable against official Planck PR3 polarization maps (`v9_expD`).
* **Surviving empirical results:**
  1. **One-parameter elastic dark energy ($w(a)$):** Joint DESI DR2 + Planck CMB distance prior + Pantheon+ fits yield **$a_0 > 7.3$ (95% CL)** with **$\Delta\chi^2 = -1.7$** over $\Lambda$CDM (no upper bound on $a_0$), and predict **$\sigma_8 = 0.787$** directly from the Planck primordial amplitude.
  2. **Cold Spot axis supernova anisotropy:** Locking a single quadrupole axis *a priori* to the Planck CMB Cold Spot direction ($l = 207.8^\circ, b = -56.3^\circ$) using exact luminosity-distance integrals gives **$-0.0195 \pm 0.0071\,\mathrm{mag}$ ($2.7\sigma, p = 0.006$)** across Pantheon+ SH0ES ($N=1590$).

## Repository Structure
* **`/papers`**:
  * `Wobbly-Bubble-Clusters_Comparative_Analysis_v9_Supplement.pdf`: Revised theoretical positioning against relativistic elastic dark energy (Bucher & Spergel 1999; Battye & Moss 2007, 2009; Tartaglia & Radicella 2010) and updated observational benchmarks.
  * `Wobbly-Bubble-Clusters_References_v3.bib`: Complete BibTeX catalog with arXiv and DOI identifiers.
  * *(Archived drafts `v6` and `v7.1` are retained in git history for transparency.)*
* **`/scripts`**:
  * `v9_expA_cold_spot_axis_quadrupole.py`: Exact-distance Pantheon+ SH0ES GLS quadrupole test locked to the Cold Spot axis ($2.7\sigma$), Pan-STARRS sensitivity check, and 2,000-axis look-elsewhere simulation.
  * `v9_expB_elastic_w_a_desi_dr2_joint.py`: Joint DESI DR2 (2025) + Planck CMB prior + Pantheon+ profile likelihood for $w(a) = -1 + \frac{2}{3}\frac{a}{a_0 - a}$ ($a_0 > 7.3$, $\Delta\chi^2 = -1.7$) and linear growth $\sigma_8 = 0.787$ calculation.
  * `v9_expC_consistent_cold_spot_emode.py`: Corrected Cold Spot joint fit (`absolute_sigma=True`) without core double-counting ($+1.39\,\mu\mathrm{K}$ at $4.8^\circ$).
  * `v9_expD_planck_pr3_cold_spot_emode.py`: Direct ESA Planck PR3 SMICA IQU FITS map loader and tangential $(E_r, B_r)$ radial profile audit against 400 high-latitude control apertures.
  * *(Earlier v6–v8 exploratory scripts `exp01`–`exp15` are preserved in `/scripts` as part of the open audit trail.)*
* **`/outreach`**:
  * `Elaako_maailmankaikkeutemme_saippuakuplaryppaassa_FI_v2.pdf`: Plain-language Finnish overview updated for v9.
  * `Does_Our_Universe_Live_Inside_a_Soap_Bubble_Cluster_EN_v2.pdf`: Plain-language English overview updated for v9.

## Summary of Audited v9 Benchmarks & Falsification Criteria

| Module | Dataset / Observable | Audited v9 Result | Falsification Condition |
| :--- | :--- | :--- | :--- |
| **v9 Exp A** | Pantheon+ SH0ES ($N=1590$, exact $d_L$) | $A_{\mathrm{CS}} = -0.0195 \pm 0.0071\,\mathrm{mag}$ ($2.7\sigma, p=0.006$) | Zero or opposite-sign quadrupole in independent SNe samples (ZTF, DES-5yr, Rubin) |
| **v9 Exp B** | DESI DR2 + CMB Prior + Pantheon+ | $a_0 > 7.3$ (95% CL), $\Delta\chi^2 = -1.7$, $\sigma_8 = 0.787$ | Confirmed phantom crossing ($w < -1$) in future BAO/CMB datasets |
| **v9 Exp C/D** | Planck PR3 / WMAP Cold Spot $E_r(\theta)$ | $+1.39\,\mu\mathrm{K}$ near $4.8^\circ$ vs. WMAP $-0.56 \pm 0.71\,\mu\mathrm{K}$ | Null E-mode ring in official Planck PR3 polarization maps (`v9_expD`) |

## Quickstart: Running the Audited v9 Scripts

```bash
git clone https://github.com/SVille72/wobbly-bubble-clusters.git
cd wobbly-bubble-clusters
pip install -r requirements.txt

# Run audited v9 scripts (automatically fetches Pantheon+ / Planck PR3 public files)
python scripts/v9_expA_cold_spot_axis_quadrupole.py
python scripts/v9_expB_elastic_w_a_desi_dr2_joint.py
python scripts/v9_expC_consistent_cold_spot_emode.py
python scripts/v9_expD_planck_pr3_cold_spot_emode.py
```

## Acknowledgments & Contact
Constructive critique and independent verification—including the comprehensive code and data audit at commit `0cc0c6a`—are gratefully acknowledged. Further theoretical objections or observational checks are warmly welcomed.
