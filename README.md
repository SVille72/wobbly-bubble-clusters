# Wobbly-Bubble-Clusters Cosmology

**Author:** Ville Saari (SVille72, Amateur Astronomer, Helsinki, Finland)  
**Status:** Exploratory phenomenological model with reproducible v9.3 tests. Not peer reviewed.

![Wobbly Bubble Universe Cluster](images/wobbly_bubble_universe.jpg)

## Does Our Universe Live Inside a Giant Cluster of Soap Bubbles?
The current standard model of cosmology ($\Lambda$CDM) is an astonishingly accurate description of our universe, yet some questions remain open. We still do not know what "dark energy", the mysterious force accelerating cosmic expansion, actually is, and an unexplained cold area (the CMB Cold Spot) sits in the cosmic microwave background.

*Wobbly-Bubble-Clusters* is an exploratory computational experiment. It imagines our observable universe as one elastic bubble in a larger cluster, much like one bubble inside a soap foam, and tests three consequences of that picture against public data:
* **Elastic dark energy:** the tension of the bubble acts as dark energy and relaxes toward an equilibrium size $a_0$.
* **A supernova pattern along the Cold Spot axis:** a contact with a neighbouring bubble could stretch space in that direction.
* **The Cold Spot itself:** the contact could leave an imprint on the cosmic microwave background.

**Where it stands in v9.3:** none of the three is detected at a level that favours the picture over $\Lambda$CDM. Elastic dark energy is allowed but not needed. The supernova pattern failed its test on new ZTF data and is dropped. Planck shows no polarization ring around the Cold Spot.

---

## Summary of v9.3 Results

| Script | Data | Result | Status |
| :--- | :--- | :--- | :--- |
| **`v9_expB` (v5)** | Pantheon+ (1,580 supernovae) or DES 5-year (1,820), DESI DR2 (13 numbers), CMB prior | $a_0 > 7.7$ or $a_0 > 7.5$ (95% CL). $\chi^2$ gain over $\Lambda$CDM: 2.0 or 3.0. Free $(w_0, w_a)$ gains 7.8 or 10.7 | Allowed, not preferred |
| **`v9_expA` (v2)** | Pantheon+ (1,580 supernovae, $z > 0.01$), Cold Spot axis | $A_{\mathrm{CS}} = -0.0197 \pm 0.0071$ mag ($2.8\sigma$, $p = 0.0054$). $1.6\sigma$ without Pan-STARRS | Not confirmed by ZTF. Dropped |
| **`v9_expF`** | The same supernovae, compared with the CMB quadrupole | A stretch that starts late and stays would cause a quadrupole of 2,900 to 18,500 µK. About 10 µK is observed | Late stretch excluded |
| **`v9_expD` (v3)** | Planck PR3 SMICA maps | $C_{\mathrm{pol}} = 0.005 \pm 0.021\ \mathrm{deg}^2$ | No ring seen. The hand-set value 0.12 is dropped |
| **`v9_expE`** | ZTF SN Ia DR2, same axis | $A_{\mathrm{CS}} = -0.0022 \pm 0.0084$ mag from 2,416 supernovae. The rule was committed before the data were examined | **Failed.** The directional part of the picture is dropped |

### Dropped by its own rule in v9.3
* **Supernova axis:** the rule was an amplitude above $-0.006$ mag and at least $2\sigma$ from $-0.020$ mag. ZTF meets both conditions, the second at $2.1\sigma$. If the signal were real, about 2% of such samples would still give a result this far from it.

### Corrected or withdrawn since v9.1
* **The $13.39\sigma$ ring exclusion is withdrawn.** The v9.1 script measured angles from east instead of north and could not detect a ring. The repaired script excludes $C_{\mathrm{pol}} = 0.12$ at $5.3\sigma$ if the contact makes the whole Cold Spot, and at about $2\sigma$ if it makes half of it.
* **A late onset of the stretch does not avoid the CMB quadrupole.** The CMB records the whole stretch, however late it starts.
* **$a_0 > 7.74$ is replaced by $a_0 > 7.7$.** The old fit used five DESI measurements twice.
* **$S_8$ is no longer counted as support.** $\Lambda$CDM fits the lensing value equally well.
* **The elastic redshift $z_{\mathrm{el}}$ stays retired**, as in v9 and v9.1.

### What would drop the remaining part
* **Elastic dark energy:** free $(w_0, w_a)$ beats it by $\Delta\chi^2 > 12$ on the same data. The gap is now 5.8 with Pantheon+ and 7.8 with DES.

---

## Repository Structure

### 1. Papers & Bibliography (`/papers`)
* **Main paper (`Wobbly-Bubble-Clusters-v9.3.pdf`):** the three tests, the ZTF result, the corrections to v9.1 and the falsification rules.
* **Bibliography (`Wobbly-Bubble-Clusters_References_v5.bib`):** 33 entries with DOI or arXiv identifiers.

### 2. Scripts (`/scripts`)
* **`v9_expA_cold_spot_axis_quadrupole-v2.py`:** fits the supernova pattern on the Cold Spot axis ($l = 207.8^\circ$, $b = -56.3^\circ$) with the full Pantheon+ covariance and repeats it with every check quoted in the paper.
* **`v9_expB_elastic_vs_w0wa-v5.py`:** fits $\Lambda$CDM, the elastic law $w(a) = -1 + \frac{2}{3}\frac{a}{a_0 - a}$ and free $(w_0, w_a)$ to identical data and applies the drop rule.
* **`v9_expD_planck_pr3_cold_spot_emode-v3.py`:** measures temperature and polarization in rings around the Cold Spot. It first checks that it can recover an independently made ring, and stops if it cannot.
* **`v9_expE_ztf_axis_test.py`:** the ZTF test, with its rule fixed before the data were examined.
* **`v9_expF_stretch_history_vs_cmb.py`:** calculates the CMB quadrupole that a real stretch of space would cause.

Experiment C is retired, because its temperature profile was typed in by hand. The v9.1 scripts, including the ring script with the error, and the v9.1 comparative supplement stay available in the [v9.1 version of this repository](https://github.com/SVille72/wobbly-bubble-clusters/tree/4b3650bd51d8a0e25b6be6ef0238d3237d5fae10).

### 3. Outreach (`/outreach`)
* **Blog post ([`I_tested_my_soap-bubble_universe.pdf`](outreach/I_tested_my_soap-bubble_universe.pdf)):** how a hobbyist and an AI tested this model, what went wrong and what was left. No math needed.

---

## Quickstart

1. Clone the repository and install the dependencies:
   ```bash
   git clone https://github.com/SVille72/wobbly-bubble-clusters.git
   cd wobbly-bubble-clusters
   pip install -r requirements.txt
   ```
2. Run the scripts. Each one downloads its own public data. The Planck maps are about 2 GB.
   ```bash
   python scripts/v9_expA_cold_spot_axis_quadrupole-v2.py
   python scripts/v9_expB_elastic_vs_w0wa-v5.py
   python scripts/v9_expD_planck_pr3_cold_spot_emode-v3.py          # add --wmap for a small, quick check on WMAP maps
   python scripts/v9_expF_stretch_history_vs_cmb.py
   python scripts/v9_expE_ztf_axis_test.py --mock                   # simulated supernovae only
   ```
   Without `--mock`, the last script runs the real ZTF test and needs the `ztfcosmo` package from `requirements.txt`.

## Use of AI & Contact
An AI assistant (Claude, Anthropic) reviewed the earlier versions, wrote the v9.2 scripts, worked out the calculation in section 3.2 of the paper and drafted its text. The physical picture and the choice of ideas to test are the author's. Constructive scientific critique and independent falsification tests are warmly welcomed.
