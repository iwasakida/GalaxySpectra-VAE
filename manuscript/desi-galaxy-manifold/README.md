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

## Review before submission

The title and author line are provisional. Confirm affiliation, correspondence, any coauthors, and journal-specific wording for acknowledgments and data and code availability. The manuscript reports the sample and analysis currently in hand, including the remaining tests for identifying six distinct physical drivers.
