"""Masked spectral I/O, frozen sampling, and common map validation."""

import csv

import numpy as np
import pyarrow.parquet as pq

SPLIT_SIZES = {"train": 1200, "validation": 400, "test": 400}
SAMPLE_SEED = 20261219
GROWTH_EPOCHS = 8
SMOOTH_EPOCHS = 6


def sample_rows(path):
    rows = pq.read_table(
        path, columns=["targetid", "split", "bgs_class", "shard", "shard_row"]
    )
    split = np.asarray(rows["split"].to_pylist())
    classes = np.asarray(rows["bgs_class"].to_pylist())
    rng = np.random.default_rng(SAMPLE_SEED)
    chosen = [
        rng.choice(
            np.flatnonzero((split == name) & (classes == group)),
            count // 2,
            replace=False,
        )
        for name, count in SPLIT_SIZES.items()
        for group in ("bright", "faint")
    ]
    return rows.take(np.sort(np.concatenate(chosen)))


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load_spectra(data, rows):
    ordered = rows.reset_index(drop=True)
    blocks = ordered.groupby("shard", sort=True)
    for i, (name, group) in enumerate(blocks, 1):
        pos = group["shard_row"].to_numpy()
        with np.load(data / "spectra" / name, allow_pickle=False) as shard:
            np.testing.assert_array_equal(shard["targetid"][pos], group["targetid"])
            flux, valid = shard["flux"][pos], shard["valid"][pos]
        if not np.isfinite(flux[valid]).all() or not valid.any(axis=1).all():
            raise ValueError(f"Invalid spectral input in {name}")
        yield group.index.to_numpy(), np.where(valid, flux, 0), valid
        if i % 400 == 0 or i == len(blocks):
            print(f"Read {i}/{len(blocks)} spectral shards", flush=True)


def assign(flux, valid, weights):
    # Center around the continuum normalization before expanding squared distance.
    prototypes = (weights - 1).astype(np.float64)
    observed = np.where(valid, flux - 1, 0).astype(np.float64)
    distance = valid.astype(np.float64) @ (prototypes**2).T - 2 * (
        observed @ prototypes.T
    )
    rows = np.arange(len(flux))
    first = distance.argmin(axis=1)
    distance[rows, first] = np.inf
    second = distance.argmin(axis=1)
    difference = np.where(valid, flux - weights[first], 0).astype(np.float64)
    rms = np.sqrt(np.square(difference).sum(axis=1) / valid.sum(axis=1))
    return first, second, rms


def summarize(flux, valid, weights, coords):
    first, second, rms = assign(flux, valid, weights)
    separated = np.abs(coords[first] - coords[second]).sum(axis=1) != 1
    return {
        "n": len(first),
        "mean_rms": float(rms.mean()),
        "median_rms": float(np.median(rms)),
        "te_4_neighbor": float(separated.mean()),
        "occupied": int(np.unique(first).size),
    }


def choose(candidates):
    # Demand near-best input-space resolution, then favor compact maps that
    # retain nearly the best lattice adjacency within that resolution range.
    eligible = candidates[candidates.mean_rms <= 1.05 * candidates.mean_rms.min()]
    competitive = eligible[
        eligible.te_4_neighbor <= eligible.te_4_neighbor.min() + 0.05
    ]
    return competitive.sort_values(["nodes", "te_4_neighbor", "mean_rms"]).iloc[0]
