# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "matplotlib==3.11.2", "numba==0.68.1", "numpy==2.5.5",
#   "pandas", "pyarrow==26.0.1", "scipy", "tqdm",
# ]
# ///

"""Reproduce the original 1,200-spectrum online pilot on the frozen sky split."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from lattice import GrowthLattice
from numba import njit
from spectra import (
    GROWTH_EPOCHS,
    SMOOTH_EPOCHS,
    choose,
    load_spectra,
    sample_rows,
    summarize,
    write_csv,
)

BUDGETS = (8, 16, 32, 64)
SEEDS = (42, 73, 101)


@njit(fastmath=True)
def closest(flux, valid, weights):
    best, minimum = 0, np.inf
    for node in range(len(weights)):
        distance = np.float32(0)
        for k in range(len(flux)):
            delta = flux[k] - weights[node, k]
            distance += valid[k] * delta * delta
        if distance < minimum:
            best, minimum = node, distance
    return best, minimum


@njit(fastmath=True)
def update(flux, valid, weights, nodes, rates):
    for i in range(len(nodes)):
        row = weights[nodes[i]]
        for k in range(len(flux)):
            if valid[k]:
                row[k] += rates[i] * (flux[k] - row[k])


def fit(flux, valid, mean, threshold, seed):
    rng = np.random.default_rng(seed)
    initial = rng.choice(len(flux), 4, replace=False)
    model = GrowthLattice(mean, threshold, flux[initial], valid[initial])
    valid_count = valid.sum(axis=1)
    history = [4]
    for epoch in range(GROWTH_EPOCHS + SMOOTH_EPOCHS):
        growing = epoch < GROWTH_EPOCHS
        progress = epoch / (GROWTH_EPOCHS - 1)
        sigma = 2.5 * (0.85 / 2.5) ** progress
        rate = 0.25 * (0.04 / 0.25) ** (epoch / (GROWTH_EPOCHS + SMOOTH_EPOCHS - 1))
        reach = int(np.ceil(2 * sigma))
        offsets = [
            (dx, dy, rate * np.exp(-(dx**2 + dy**2) / (2 * sigma**2)))
            for dx in range(-reach, reach + 1)
            for dy in range(-reach, reach + 1)
            if dx**2 + dy**2 <= (2 * sigma) ** 2
        ]
        for i in rng.permutation(len(flux)):
            winner, distance = closest(
                flux[i], valid[i], model.node_list[: model.node_count]
            )
            x, y = (int(v) for v in model.node_coordinate[winner])
            neighbors = [
                (model.map[x + dx, y + dy], factor)
                for dx, dy, factor in offsets
                if (x + dx, y + dy) in model.map
            ]
            nodes, rates = np.asarray(neighbors, dtype=np.float64).T
            update(flux[i], valid[i], model.node_list, nodes.astype(np.int32), rates)
            if growing:
                model.node_errors[winner] += np.sqrt(distance / valid_count[i])
                if model.node_errors[winner] > threshold:
                    model.distribute_error(x, y, winner)
        history.append(model.node_count)
    weights = model.node_list[: model.node_count].copy()
    coords = model.node_coordinate[: model.node_count].astype(np.int32)
    return weights, coords, history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=Path("outputs/desi-dr1-bgs-balanced")
    )
    parser.add_argument(
        "--vae", type=Path, default=Path("outputs/desi-dr1-bgs-manifold")
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True)
    wave = np.load(args.vae / "wavelength_angstrom.npy", allow_pickle=False)
    sample = sample_rows(args.vae / "splits.parquet").to_pandas()
    flux = np.empty((len(sample), len(wave)), dtype=np.float32)
    valid = np.empty_like(flux, dtype=bool)
    for idx, block, mask in load_spectra(args.data, sample):
        flux[idx], valid[idx] = block, mask
    partitions = {
        name: (flux[mask], valid[mask])
        for name in ("train", "validation", "test")
        if (mask := sample.split == name).any()
    }
    train_flux, train_valid = partitions["train"]
    mean = (train_flux.sum(axis=0) / train_valid.sum(axis=0)).astype(np.float32)
    reference = np.median(
        np.sqrt(
            np.sum(np.where(train_valid, train_flux - mean, 0) ** 2, axis=1)
            / train_valid.sum(axis=1)
        )
    )
    models, metrics, growth = {}, [], []
    for budget in BUDGETS:
        for seed in SEEDS:
            threshold = float(reference * budget)
            weights, coords, history = fit(
                train_flux, train_valid, mean, threshold, seed
            )
            models[budget, seed] = weights, coords
            report = summarize(*partitions["validation"], weights, coords)
            row = {
                "budget": budget,
                "seed": seed,
                "threshold": threshold,
                "nodes": len(coords),
                **report,
            }
            metrics.append(row)
            print(row, flush=True)
            growth.extend(
                {"budget": budget, "seed": seed, "epoch": i, "nodes": n}
                for i, n in enumerate(history)
            )
    write_csv(args.output / "validation_runs.csv", metrics)
    write_csv(args.output / "growth.csv", growth)
    results = pd.DataFrame(metrics)
    grouped = results.drop(columns="seed").groupby("budget").median()
    budget = int(choose(grouped).name)
    selected = choose(results[results.budget == budget])
    seed = int(selected.seed)
    weights, coords = models[budget, seed]
    grouped.assign(selected=grouped.index == budget).to_csv(
        args.output / "validation_budgets.csv"
    )
    np.savez_compressed(
        args.output / "model.npz", flux=weights, coords=coords, wavelength_angstrom=wave
    )
    print({"seed": seed, "budget": budget, "nodes": len(coords)}, flush=True)


if __name__ == "__main__":
    main()
