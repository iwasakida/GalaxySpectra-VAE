# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1"]
# ///

"""Summarize held-out likelihood gaps by BGS class and redshift."""

import argparse
import csv
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def load(evaluation, partition, dimension):
    path = evaluation / f"{partition}-vae-{dimension:02d}-20261218-iw1024-2048.parquet"
    table = pq.read_table(path).sort_by("targetid")
    return {name: np.asarray(table[name]) for name in table.column_names}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evaluation", type=Path)
    args = parser.parse_args()
    rng = np.random.default_rng(61218)
    with (
        Path(__file__)
        .with_name("subgroup_likelihood.csv")
        .open("w", newline="") as stream
    ):
        writer = csv.writer(stream)
        writer.writerow(
            ["partition", "group", "dimension", "n", "sky_blocks", "gap", "p05", "p95"]
        )
        for partition in ("validation", "test"):
            reference = load(args.evaluation, partition, 16)
            target_ids = reference["targetid"]
            assert len(np.unique(target_ids)) == 4096
            groups = {
                "bright": reference["bgs_class"] == "bright",
                "faint": reference["bgs_class"] == "faint",
                "0.03-0.07": (reference["z"] >= 0.03) & (reference["z"] < 0.07),
                "0.07-0.11": (reference["z"] >= 0.07) & (reference["z"] < 0.11),
                "0.11-0.15": (reference["z"] >= 0.11) & (reference["z"] < 0.15),
            }
            for name, mask in groups.items():
                _, blocks = np.unique(reference["healpix"][mask], return_inverse=True)
                counts = np.bincount(blocks)
                draws = rng.integers(len(counts), size=(4000, len(counts)))
                denominator = counts[draws].sum(1)
                for dimension in (3, 4, 6, 8):
                    model = load(args.evaluation, partition, dimension)
                    for key in ("targetid", "healpix", "bgs_class", "z"):
                        np.testing.assert_array_equal(model[key], reference[key])
                    gap = (
                        reference["lpd_per_bin"][mask].astype(float)
                        - model["lpd_per_bin"][mask]
                    )
                    sums = np.bincount(blocks, weights=gap)
                    bootstrap = sums[draws].sum(1) / denominator
                    low, high = np.quantile(bootstrap, [0.05, 0.95])
                    writer.writerow(
                        [
                            partition,
                            name,
                            dimension,
                            len(gap),
                            len(counts),
                            gap.mean(),
                            low,
                            high,
                        ]
                    )


if __name__ == "__main__":
    main()
