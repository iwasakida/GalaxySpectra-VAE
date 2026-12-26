# GalaxySpectra-VAE

**A Six-Dimensional Representation of Nearby Galaxy Spectra with DESI DR1**

**English** | [日本語 (Japanese)](README.ja.md)

> **Paper (Quick Access):** [**Open Manuscript PDF (`manuscript/desi-galaxy-manifold/manuscript.pdf`)**](manuscript/desi-galaxy-manifold/manuscript.pdf) · [LaTeX Source (`manuscript/desi-galaxy-manifold/manuscript.tex`)](manuscript/desi-galaxy-manifold/manuscript.tex) · [Source Bundle (`.zip`)](manuscript/desi-galaxy-manifold-source.zip) · [Manuscript Build & Figures](manuscript/desi-galaxy-manifold/README.md) · [Prior SDSS Workshop Paper (arXiv:2311.17414)](https://arxiv.org/abs/2311.17414)

![Median D_n(4000), H-alpha+[N II] EW, and [O III] 5007 EW maps across the leading PC1-PC2 plane of the 6D DESI spectral VAE](manuscript/desi-galaxy-manifold/figures/latent_diagnostics.png)

---

## Data Used

- **DESI DR1 Bright Galaxy Survey (BGS) optical spectra**: **307,276** nearby galaxies at $0.03 \le z < 0.15$ (153,638 BGS Bright and 153,638 BGS Faint, `ZWARN=0`), rebinned onto 4,096 logarithmically spaced rest-frame bins spanning $3650$–$7300\,\mathrm{\AA}$ ($\ge 95\%$ valid bins, mean valid fraction 99.61%, normalized by median valid flux in $5400$–$5600\,\mathrm{\AA}$ with propagated inverse variance).
- **Sky-disjoint HEALPix partitions**: **246,822** training, **29,830** validation, and **30,624** held-out test galaxies across non-overlapping sky pixels, plus matched DESI BGS Group Catalog (5,858 val / 6,088 test) and FastSpecFit tiles (1,072 val / 1,279 test).
- **Legacy SDSS benchmark**: Also includes the original SDSS VAE/CVAE notebooks, saved latent coordinates (`Data/`), and figure reproduction scripts from [Iwasaki, Cooray & Takeuchi (2023)](https://arxiv.org/abs/2311.17414).

## Methodology

- **Noise- and mask-aware Convolutional VAE**: Encodes normalized flux, $\log(1+s_i^{-2})/3$, and valid-bin masks via stride-4 1D convolutions into a $d$-dimensional latent space ($d \in \{3, 4, 6, 8, 16\}$; 405,877 parameters at $d=6$), with a conditional Gaussian likelihood combining measured variance $s_i^2$ and learned per-band variance $\tau_{b(i)}^2$.
- **Predictive dimension selection**: Evaluates log predictive density (LPD) via importance sampling ($K=1,024$ draws from an 85:15 Gaussian mixture) on 4,096 galaxies per split, using 400 paired HEALPix sky-block bootstrap resamples against a 0.005 nat/bin tolerance relative to the 16D reference, alongside linear PPCA (AIC/BIC) and emission-line equivalent-width reconstruction checks.
- **Physical interpretation & attribution**: Applies PCA to 6D posterior means across two independent training seeds, measuring decoder spectral contrasts, partial Spearman correlations with catalog/line diagnostics, grouped wavelength-band Shapley values (SHAP over 96 bands, $\approx 38\,\mathrm{\AA}$ each), and injected-noise sensitivity.

## Key Findings

![Decoder spectral contrasts along all six PCA-aligned latent coordinates for weak-break and strong-break galaxies](manuscript/desi-galaxy-manifold/figures/axis_spectra.png)

- **Six coordinates meet the predictive density tolerance**: $d=6$ is the smallest tested dimension satisfying the $0.005$ nat/bin LPD margin in both validation and test—with a test deficit of only **0.00024 nat/bin** (one-sided 95% upper limit **0.00055** vs. 16D reference), replicated by a second independent training seed (**0.00180**) and across all BGS classes and redshift bins. Linear PPCA selects rank 57–3,641 (or rank 16 when restricted).
- **Emission-line trade-off at $d=6$ vs. $d=8$**: Eight dimensions is the smallest tested model meeting all five individual emission-line EW margins; moving from $d=6$ to $d=8$ lowers median absolute $[\mathrm{O\,II}]$ EW error from **6.10 to 5.74 $\mathrm{\AA}$** across 29,371 test galaxies.
- **Reproducible physical axes & SHAP localization**: Cross-seed Spearman correlations range from **0.55 to 0.96** (canonical correlations **0.852–0.999**). PC1 tracks continuum color, $D_{\mathrm{n}}(4000)$, and sSFR; subsequent axes encode $\mathrm{H}\alpha+[\mathrm{N\,II}]$ strength and excitation-sensitive line ratios. Grouped SHAP shows reproducible responses to the $[\mathrm{O\,III}]$ and $[\mathrm{O\,II}]$ bands in PC5 and PC6, respectively.
- **Noise sensitivity boundary**: Injecting noise to halve nominal S/N across 1,200 test spectra shows that the sixth coordinate exhibits the largest noise response, delineating where higher latent coordinates become sensitive to observational noise and initialization.

## Repository Structure & Reproduction

| Path | Contents |
| --- | --- |
| [`manuscript/desi-galaxy-manifold/`](manuscript/desi-galaxy-manifold/) | Manuscript PDF (`manuscript.pdf`), LaTeX source, figures, aggregate tables, and [editorial review](manuscript/desi-galaxy-manifold/EDITORIAL_REVIEW.md) |
| [`scripts/`](scripts/) | DESI DR1 catalog & preprocessing (`prepare_desi_vae_splits.py`), VAE/PPCA training & evaluation (`train_desi_predictive.py`, `evaluate_desi_predictive.py`), interpretation, SHAP, and noise checks |
| `train_spectra.py` & `0-` to `4-*.ipynb` | SDSS VAE/CVAE training entry point and original analysis notebooks |

See [`manuscript/desi-galaxy-manifold/README.md`](manuscript/desi-galaxy-manifold/README.md) for rebuilding the DESI paper, figures, and tables, and [`README.ja.md`](README.ja.md) for additional local DESI/SDSS execution notes.
