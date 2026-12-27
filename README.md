# Wobbly-Bubble-Clusters Cosmology

**Author:** Ville Saari (`SVille72`, Amateur Astronomer / Cosmology Enthusiast, Helsinki, Finland)  
**Status:** Exploratory Phenomenological Model & Reproducible Computational Tests (v6–v8)

---

## Plain-Language Summary: Does Our Universe Live Inside a Giant Cluster of Soap Bubbles?

![Artist's impression of an elastic universe bubble](images/wobbly_bubble_universe.jpg)
*Artist's impression of an elastic universe bubble shaped by friction and collisions with neighboring bubbles, while its internal physics strives to pull it back toward its lowest-energy state: a sphere.*

The current standard model of cosmology is an astonishingly accurate description of our universe, yet intriguing cracks have appeared in recent years. We still do not know what "dark energy"—the mysterious force accelerating cosmic expansion—actually is. Meanwhile, the James Webb Space Telescope (JWST) has discovered galaxies in the early universe that should not have had enough time to grow so large, and an unexplained cold void (the CMB Cold Spot) gapes in the cosmic microwave background.

What if the answer to these puzzles lies not in exotic new particles, but in **the mechanical structure of spacetime itself**? That is the question explored by this computational modeling experiment, *Wobbly-Bubble-Clusters*.

### A Mental Model: Spacetime as a Stretched Rubber Membrane
In traditional cosmology, space is infinite and identical in every direction, pushed apart by mysterious dark energy. The *Wobbly-Bubble-Clusters* model turns this perspective upside down:

* **We live inside a bubble:** Our entire observable universe (roughly 93 billion light-years across) is just one finite spacetime bubble inside a larger cluster of rotating, gently wobbling bubbles—much like a single bubble inside a giant soap foam, where air currents and nudges from neighboring bubbles cause its surface to ripple.
* **A "rubber-band effect" replaces dark energy:** Imagine a flexible rubber membrane or balloon that has been squeezed into a small volume and wants to spring back to its natural resting size. According to the model's calculations, our bubble's current size is only about **11 percent** of its natural equilibrium radius. As the membrane strives toward its relaxed state, its own elastic restoring force (surface tension) pulls space apart at an accelerating rate—just like a stretched rubber band snapping back into shape. No separate dark energy is needed at all.

### Four "Fingerprints" in the Sky
When the model was tested against public satellite and telescope datasets, four intriguing coincidences emerged:

1. **A Cosmic Bruise and Compression Ring (CMB Cold Spot):** Gently press two soft, flexible balloons against each other. At the point of contact, the membrane stretches thin (cooling the radiation), while displaced membrane material bunches up around the edges into a warm compression ring.
2. **Directional Stretching of Supernovae – Like a Squeezed Beach Ball:** Measurements from 1,590 Type Ia supernovae reveal a subtle oval "wobble" whose compression axis points almost directly to the opposite side of the sky (169.8° away) from the Cosmic Cold Spot—just like a beach ball flattening on the opposite side when pressed.
3. **Why James Webb's Galaxies Had Time to Grow Up:** Light traveling toward the tighter outer edge of the bubble undergoes an "elastic redshift," creating an optical illusion that makes distant galaxies look closer to the Big Bang than they really are. Accounting for this effect gives early JWST galaxies **over a billion years** to evolve.
4. **Modern Galaxy Maps & Big Bang Nucleosynthesis:** Because membrane tension remains small and uniform in the early universe, Big Bang nuclear physics stays intact, while the late-time expansion curve matches the **DESI DR2 (2025)** survey of over 14 million galaxies and quasars even more closely than the standard model.

### How Can the Model Be Proven Wrong?
Because the Cold Spot arises from mechanical membrane stretching rather than a massive gravity well, background galaxies are not gravitationally lensed (matching current observations). Instead, membrane shear should imprint a sharp ring in the **polarization** of the cosmic microwave background around the Cold Spot at a radius of about **5.2°** (more than ten times the width of the full Moon). The **Simons Observatory** and **CMB-S4** will test this prediction over the coming years.

---

## Technical Overview
*Wobbly-Bubble-Clusters* investigates whether late-time cosmic acceleration, directional Hubble-flow anisotropy, and large-angle Cosmic Microwave Background (CMB) anomalies can be described through the thin-membrane elastodynamics of a finite, rotating cosmic bubble interacting with neighboring bubbles in a cluster.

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
