# A Six-Dimensional Representation of Nearby Galaxy Spectra with DESI

The editable manuscript is manuscript.tex. The figures directory contains the vector PDF graphics used by the manuscript. The tables directory contains the aggregate diagnostics underlying the results. The file subgroup_likelihood.csv contains the paired Bright/Faint and redshift-band comparisons added for the manuscript.

## Build

Run the following command from this directory.

    tectonic manuscript.tex

For Overleaf, use manuscript.tex as the main document and pdfLaTeX as the compiler. References are included in the TeX source.

## Reproduce the subgroup comparison

Run from the research repository root. The input consists of the per-galaxy likelihood results saved by the main evaluation.

    uv run manuscript/desi-galaxy-manifold/subgroup_likelihood.py \
      outputs/desi-dr1-bgs-predictive/evaluation

## Reproduce the figures

Run from the research repository root with the saved interpretation arrays.

    uv run manuscript/desi-galaxy-manifold/plot_figures.py \
      outputs/desi-dr1-bgs-interpretation

See EDITORIAL_REVIEW.md for the editorial audit and figure provenance.

## Reproduce Appendix A

The appendix compares local variation before and after a controlled noise perturbation. Reproduce it from the repository root with the prepared BGS data and frozen VAE models. The DESI inference run uses Apple Metal Performance Shaders (MPS), as in the original workflow.

    uv run scripts/analyze_desi_mdg.py \
      --data outputs/desi-dr1-bgs-balanced \
      --interpretation outputs/desi-dr1-bgs-interpretation \
      --models outputs/desi-dr1-bgs-predictive/models \
      --output outputs/desi-dr1-bgs-mdg

    uv run manuscript/desi-galaxy-manifold/summarize_mdg_appendix.py \
      outputs/desi-dr1-bgs-mdg \
      outputs/desi-dr1-bgs-interpretation/latent_coordinates.parquet

The second command regenerates Figure 4, the paired sky-block bootstrap summary in tables/mdg_noise_overlap.csv, and the line equivalent-width matching summary in tables/mdg_halpha_ew_matching.csv.

## Review before submission

The title and author line are provisional. Confirm affiliation, correspondence, any coauthors, and journal-specific wording for acknowledgments and data and code availability. The manuscript reports the sample and analysis currently in hand, including the remaining tests for identifying six distinct physical drivers.
