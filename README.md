# GalaxySpectra-VAE

English · [日本語](README.ja.md)

Research code for using variational and conditional variational autoencoders (VAEs and CVAEs) to compress SDSS and DESI optical galaxy spectra into a small set of interpretable latent coordinates. [Iwasaki, Cooray & Takeuchi (2023)](https://arxiv.org/abs/2311.17414)

## DESI DR1 manuscript and analysis code

[A Six-Dimensional Representation of Nearby Galaxy Spectra with DESI (PDF)](manuscript/desi-galaxy-manifold/manuscript.pdf) compares latent dimensions for 307,276 BGS Bright and BGS Faint galaxies and presents spectroscopic diagnostics of the six-dimensional representation, SHAP by wavelength band, and noise tests.

- [LaTeX, figures, and summary tables (ZIP)](manuscript/desi-galaxy-manifold-source.zip)
- [Build the manuscript and reproduce its figures and tables](manuscript/desi-galaxy-manifold/README.md)
- [Manuscript and figure review notes](manuscript/desi-galaxy-manifold/EDITORIAL_REVIEW.md)

| Step | Scripts |
| --- | --- |
| Catalog and preprocessing | [All-sky catalog](scripts/build_desi_allsky_catalog.py), [balanced BGS sample](scripts/prepare_desi_bgs_balanced.py), [sky splits](scripts/prepare_desi_vae_splits.py) |
| Latent dimension comparison | [Train the VAE](scripts/train_desi_predictive.py), [evaluate predictive log-likelihood and emission lines](scripts/evaluate_desi_predictive.py), [PPCA](scripts/compare_desi_ppca.py) |
| Interpret the six-dimensional representation | [Encode and apply PCA](scripts/encode_desi_interpretation.py), [match catalogs](scripts/join_desi_interpretation_catalogs.py), [spectroscopic diagnostics](scripts/analyze_desi_interpretation.py), [noise sensitivity](scripts/check_desi_latent_noise.py) |
| SHAP by wavelength band | [Compute SHAP values](scripts/attribute_desi_latent.py), [summarize results](scripts/summarize_desi_shap.py) |
| Local variation and noise tests (Appendix A) | [Diffusion geometry](scripts/analyze_desi_mdg.py), [appendix figures and tables](manuscript/desi-galaxy-manifold/summarize_mdg_appendix.py) |

The manuscript figures and tables are in `manuscript/`. The workflows generate raw spectra, preprocessed arrays, and trained checkpoints locally under `outputs/`.

## Plot the saved latent space

Run from the repository root. This command was tested with Python 3.14.

```sh
uv run --python 3.14 scripts/plot_latent_space.py
```

The script reads the CSV and NumPy files in `Data/` and writes these artifacts to `outputs/latent/`:

- `latent_space_fig1.pdf` and `.png` map stellar mass, star formation rate (SFR), specific SFR, and T-Type in D1–D2, corresponding to Figure 1 of the paper.
- `latent_space_morphology.pdf` maps nine morphology indicators, including T-Type.
- `latent_spearman.csv` records Spearman ρ and finite-pair counts for D1–D4 against nine physical and nine morphological quantities.

The plot spans −2.5 to 2.5 in D1 and −3.5 to 3.5 in D2. Each axis defaults to 50 bins, and the plot shows medians for bins with at least five finite rows. Correlations include rows outside the plot range. Use `--output-dir`, `--bins`, and `--min-count` to change the destination, resolution, or count threshold. CSV and array rows follow the same order as in the original notebook. The spelling `mophology` is part of an existing filename.

## Train on spectral arrays

Provide preprocessed real-valued NumPy arrays of shape `(N, 4000)`. Use separate galaxies for training and validation. For a CVAE, supply condition arrays of shape `(N,)` or `(N, 1)` with the same row order as the corresponding spectra and consistent scaling. Split and normalize spectra before training. Fit any condition scaler on the training set and apply it to validation and test sets.

```sh
uv run --python 3.14 train_spectra.py \
  --train /path/to/train.npy --validation /path/to/validation.npy \
  --latent-dim 4 --output-dir outputs/vae4
```

For a CVAE, add `--train-condition /path/to/train_condition.npy` and `--validation-condition /path/to/validation_condition.npy`. For a short trial, use `--epochs 2 --batch-size 16 --device cpu`. Use `--init-weights` to initialize from a `state_dict` with the same architecture. Each run writes `config.json`, `history.csv`, and the checkpoint with the lowest validation loss (`best.pth`) to a new directory.

The trainer retains the original MSE and KL weights of 1000 and 0.1, keeps Adam state across epochs, weights losses by the number of observations, and stops early based on validation loss. The legacy `3-0-train-VAE.py` and `3-1-train-CVAE.py` entry points accept the same arguments when dependencies are installed. The original training and validation spectra, condition arrays, and model weights are unavailable in this repository. Training was checked on CPU with synthetic data, and plots were regenerated from saved real data.

## Notebooks and inputs

| Step | Existing file | Reproduction inputs |
| --- | --- | --- |
| Download SDSS FITS | `0-Download-spectra.ipynb` | Original galaxy IDs and target FITS file list |
| Rest-frame conversion and resampling | `1-Make_spectra_Data-Rest-Copy2.ipynb` | Original wavelength grid, quality-mask mapping, and input and output paths |
| Impute missing values and normalize | `2-Itrative-PCA.ipynb` | Spectra, masks, mapping table, normalization procedure, and partition records |
| Train | `3-0-train-VAE.py`, `3-1-train-CVAE.py` | Prepared arrays and CVAE conditions, plus weights and settings for the original run |
| Plot latent space | `4-0-Plot-Latent-Space.ipynb` | Saved CSVs and latent coordinates. The old notebook calls `Plot.py`, which is absent. |
| Reconstruct spectra and vary conditions | `4-1-Plot-Recon-Spectra.ipynb` | Model weights, sample spectra, condition scaler, and wavelength array |
| Plot SHAP values | `4-2-Shap-values-plot.ipynb` | `shap_values.npy`, explained outputs, background data, and analysis settings |

## Download DESI DR1 spectra and retrain

The public DESI spectra checked on December 14, 2026, were from DR1. This workflow selects nearby BGS Bright galaxies for comparison with the original study and uses the `iron/main/bright` redrock and coadd files from the [DESI public archive](https://data.desi.lbl.gov/doc/releases/dr1/).

```sh
run=outputs/desi-dr1-pilot
uv run --python 3.14 scripts/prepare_desi_dr1.py \
  --raw "$run/raw" --output-dir "$run/prepared" \
  --train-pix 31542 --validation-pix 23040 --test-pix 10080

uv run --python 3.14 train_spectra.py \
  --train "$run/prepared/train.npy" --train-mask "$run/prepared/train_mask.npy" \
  --validation "$run/prepared/validation.npy" --validation-mask "$run/prepared/validation_mask.npy" \
  --test "$run/prepared/test.npy" --test-mask "$run/prepared/test_mask.npy" \
  --latent-dim 4 --epochs 3 --batch-size 16 --device cpu --output-dir "$run/vae4"
```

The raw data take about 1.05 GB. For repeat runs, reuse `--raw` and choose new output directories. The original FITS files are verified against public checksums. `provenance.json` records input URLs and SHA-256 checksums, and `objects.csv` records row numbers within each split, TARGETID, HEALPix, and redshift.

- Select BGS Bright, `GALAXY`, `ZWARN=0`, `DELTACHI2>40`, and `0.01<z<0.1`. Use separate HEALPix regions for each split and check for duplicate TARGETIDs across splits. The small sample is intended for a workflow test.
- Combine overlapping B/R/Z pixels with `MASK=0` and valid inverse variance by inverse-variance weighting. Resample onto a linear rest-frame grid of 4,000 bins from 3700 to 8350 Å. A bin is observed only if valid pixels cover it fully. Save wavelength, inverse variance, and mask arrays separately. The inverse-variance approximation omits pixel covariance.
- Normalize by the median valid flux over 5000–5500 Å and scale errors consistently. Fill missing input bins with zero. The loss uses each galaxy's mean squared error over observed bins. The pilot saves inverse variance without using it as a loss weight.
- Select the best checkpoint by validation loss, then record evaluation on a separate sky region in `test_metrics.json`. At larger scales, build the sample table first and separate per-region file processing from GPU training to avoid storing the full survey's coadds locally.

The pilot yielded 70 training, 33 validation, and 13 test spectra. With `--epochs 30 --patience 8`, the CPU run stopped at epoch 21 and selected epoch 13. The masked test MSE was about 0.217, compared with 0.275 for the mean training-spectrum baseline. The pilot checked the end-to-end workflow. Latent dimension selection and emission-line reconstruction were outside its scope.

## Preprocessed DESI DR1 BGS Bright data

Verified public FITS files from nine regions yielded 432 galaxies in `outputs/desi-dr1-prepared-v1/`. There are 296 training, 79 validation, and 57 test spectra, with disjoint HEALPix regions. This workflow covers download and preprocessing.

```sh
uv run --python 3.14 scripts/prepare_desi_dr1.py \
  --raw outputs/desi-dr1-pilot/raw \
  --output-dir outputs/desi-dr1-prepared-v1 \
  --train-pix 31542 31540 31545 16050 27555 \
  --validation-pix 23040 23044 \
  --test-pix 10081 10084
```

Choose a new `--output-dir` when regenerating existing outputs. The 18 FITS files totaled about 3.83 GB and were verified against public SHA-256 checksums. Set `--raw` for the download destination.

- `wavelength_angstrom.npy` contains 4,000 points on a linear rest-frame grid from 3700 to 8350 Å.
- `<split>.npy`, `<split>_ivar.npy`, and `<split>_mask.npy` store flux, inverse variance, and validity in the same row and wavelength order. Use the mask to identify zero-filled missing bins.
- `objects.csv` includes the zero-based row within each split, TARGETID, coordinates, redshift, observed coverage, approximate continuum S/N, and coverage around major emission lines and the 4000 Å break.
- `selection_counts.csv` tracks cumulative counts as filters are applied. Of 8,566 entries, 3,307 were BGS Bright, 3,226 were classified as galaxies, 3,167 passed redshift quality cuts, and 432 were in the selected redshift range. All 432 passed wavelength-coverage and normalization requirements.
- `provenance.json` stores source URLs, checksums, selection criteria, and the wavelength windows used in quality checks.

## All-sky DESI DR1 galaxy catalog

`scripts/build_desi_allsky_catalog.py` queries NOIRLab Astro Data Lab's `desi_dr1.zpix` for all targets with `ZCAT_PRIMARY` set and `SPECTYPE='GALAXY'`. It applies no cuts on sky region, observing program, redshift, or stellar mass. It retains redshift warnings and reports both the total and the count with `ZWARN=0`. [DESI DR1 database](https://data.desi.lbl.gov/doc/access/database/)

```sh
uv run --python 3.14 scripts/build_desi_allsky_catalog.py \
  --output-dir outputs/desi-dr1-allsky
```

The script fetches only the needed database columns and writes compressed Parquet files by HEALPix range, without saving raw FITS or intermediate CSVs. Rerun the same command to resume. Completed files are reused when their row counts match the official catalog.

- `catalog/` contains one row per official primary spectrum with TARGETID, HEALPix, average fiber position, redshift, warning and targeting flags, observing program, and major emission-line flags.
- `counts_by_redshift.csv` gives totals and counts by quality and emission line within each redshift bin. Bins `[a,b)` include the lower edge and exclude the upper edge. Missing and negative redshifts are counted separately and included in the total.
- `healpix_counts.csv` records the per-region official counts. The output row count and unique TARGETID count are checked against their sum. See `catalog_query.sql` and `metadata.json` for selection and aggregation details.

The [DESI DR1 AGN/Galaxy emission-line catalog](https://data.desi.lbl.gov/doc/releases/dr1/vac/agngal/) is joined on `TARGETID`, `SURVEY`, `PROGRAM`, and `HEALPIX`. The three masks use the same bit order starting from bit 0: [O II], Hβ, [O III], Hα, [N II], and [S II].

| Flag | Criterion |
| --- | --- |
| `nominal_coverage_mask` | The line center is in DESI's nominal observed-frame range of 3600–9800 Å. |
| `measured_mask` | The line is in nominal coverage and the public fit for the primary spectrum has finite flux and finite positive inverse variance. |
| `detected_mask` | The measurement has positive flux and S/N of at least 3. |

For [O II] and [S II], both doublet components must be measured and at least one must reach S/N of 3. Targets without a matching catalog row remain in the denominator and count toward neither measurements nor detections. The counts do not use individual FITS pixel masks. [DESI wavelength coverage](https://iopscience.iop.org/article/10.3847/1538-3881/ae4c43)

The pilot FITS files were removed to save disk space, with prepared arrays, source details, and checksums retained. Rerunning downloads the required raw files.

The catalog comprises 45 Parquet files totaling 734,049,609 bytes and contains 15,858,900 unique TARGETIDs. All 18,075 HEALPix regions matched the official counts. There were 14,179,871 objects without redshift warnings and 15,621,788 primary spectra with a line-catalog match. See `counts_by_redshift.csv` for redshift counts and `redshift_and_line_coverage.png` for the subset without redshift warnings over `0 ≤ z < 2`.
