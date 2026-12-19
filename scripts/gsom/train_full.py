# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "matplotlib==3.11.2", "numba==0.68.1", "numpy==2.5.5",
#   "pandas", "pyarrow==26.0.1", "scipy", "tqdm",
# ]
# ///

"""Train a streamed mini-batch Growing SOM on the complete DESI VAE training split."""

import argparse
import json
import resource
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from lattice import GrowthLattice
from numba import njit
from spectra import (
    GROWTH_EPOCHS,
    SMOOTH_EPOCHS,
    assign,
    choose,
    load_spectra,
    sample_rows,
    write_csv,
)

BATCH = 768
STEPS = 24
BUDGETS = (40, 80, 160)
SEED = 101


def cache_blocks(data, rows, size, directory, *, in_memory=False):
    ready = directory / "blocks.json"
    if ready.exists():
        paths = [directory / name for name in json.loads(ready.read_text())]
        return [load_block(p) for p in paths] if in_memory else paths
    directory.mkdir(parents=True, exist_ok=True)
    paths, parts = [], []
    count = 0
    wave = 4096
    for _, flux, valid in load_spectra(data, rows):
        parts.append((flux, valid))
        count += len(flux)
        if count >= size:
            paths.append(write_block(directory, len(paths), parts, wave))
            parts, count = [], 0
    if parts:
        paths.append(write_block(directory, len(paths), parts, wave))
    ready.write_text(json.dumps([p.name for p in paths]))
    return [load_block(p) for p in paths] if in_memory else paths


def write_block(directory, index, parts, wave):
    path = directory / f"block-{index:04d}.npz"
    flux = np.concatenate([b[0] for b in parts])
    valid = np.packbits(np.concatenate([b[1] for b in parts]), axis=1)
    if flux.shape[1] != wave:
        raise ValueError("Unexpected wavelength grid")
    np.savez(path, flux=flux, valid=valid)
    return path


def load_block(path):
    with np.load(path, allow_pickle=False) as block:
        flux = block["flux"]
        valid = np.unpackbits(block["valid"], axis=1).view(bool)
    return flux, valid


@njit
def accumulate(flux, valid, first, sums, counts):
    for i in range(len(first)):
        node = first[i]
        for k in range(flux.shape[1]):
            sums[node, k] += flux[i, k]
            counts[node, k] += valid[i, k]


def masked_winners(flux, valid, weights):
    centered = weights - 1
    observed = flux - valid
    penalty = np.sum(centered**2, axis=1)
    distance = penalty - (~valid).astype(np.float32) @ (centered**2).T
    distance -= 2 * (observed @ centered.T)
    first = distance.argmin(axis=1)
    delta = np.where(valid, flux - weights[first], 0)
    rms = np.sqrt(np.square(delta).sum(axis=1) / valid.sum(axis=1))
    return first, rms


def neighborhood(coords, sigma):
    delta = coords[:, None] - coords
    dist2 = np.square(delta).sum(axis=2)
    return np.where(
        dist2 <= (2 * sigma) ** 2, np.exp(-dist2 / (2 * sigma**2)), 0
    ).astype(np.float32)


def train(order, n, mean, init, reference, budget):
    threshold = reference * budget * n / 1200
    model = GrowthLattice(mean, threshold, *init)
    rng = np.random.default_rng(SEED)
    results = []
    for epoch in range(GROWTH_EPOCHS + SMOOTH_EPOCHS):
        sigma = 2.5 * (0.85 / 2.5) ** (epoch / (GROWTH_EPOCHS - 1))
        mixing = 0.70 * (0.25 / 0.70) ** (epoch / (GROWTH_EPOCHS + SMOOTH_EPOCHS - 1))
        count, total = 0, 0.0
        for group in np.array_split(
            rng.permutation(len(order)), min(STEPS, len(order))
        ):
            active = model.node_count
            coords = model.node_coordinate[:active]
            weights = model.node_list[:active]
            sums = np.zeros_like(weights)
            counts = np.zeros_like(weights)
            accumulated_error = np.zeros(active, dtype=np.float64)
            for shard in group:
                data = order[shard]
                flux, valid = load_block(data) if isinstance(data, Path) else data
                for begin in range(0, len(flux), BATCH):
                    x, mask = flux[begin : begin + BATCH], valid[begin : begin + BATCH]
                    first, rms = masked_winners(x, mask, weights)
                    accumulate(x, mask, first, sums, counts)
                    accumulated_error += np.bincount(
                        first, weights=rms, minlength=active
                    )
                    count += len(first)
                    total += rms.sum(dtype=np.float64)
            kernel = neighborhood(coords, sigma)
            observed = kernel @ counts
            target = np.divide(
                kernel @ sums, observed, out=weights.copy(), where=observed > 0
            )
            weights += mixing * (target - weights)
            if epoch < GROWTH_EPOCHS:
                model.node_errors[:active] += accumulated_error
                for winner in np.flatnonzero(model.node_errors[:active] > threshold):
                    x, y = map(int, coords[winner])
                    model.distribute_error(x, y, winner)
        if count != n:
            raise ValueError(f"Training pass saw {count} of {n} spectra")
        row = {
            "training_n": n,
            "budget": budget,
            "epoch": epoch + 1,
            "sigma": sigma,
            "used": count,
            "nodes": model.node_count,
            "mean_rms_during_pass": total / count,
        }
        results.append(row)
        print(row, flush=True)
    return (
        model.node_list[: model.node_count].copy(),
        model.node_coordinate[: model.node_count].astype(np.int32),
        results,
    )


def stats(blocks, weights, coords):
    errors, disconnected, winners = [], [], []
    for data in blocks:
        flux, valid = load_block(data) if isinstance(data, Path) else data
        first, second, rms = assign(flux, valid, weights)
        errors.append(rms)
        disconnected.append(np.abs(coords[first] - coords[second]).sum(axis=1) != 1)
        winners.append(first)
    rms = np.concatenate(errors)
    return {
        "n": len(rms),
        "mean_rms": float(rms.mean()),
        "median_rms": float(np.median(rms)),
        "te_4_neighbor": float(np.concatenate(disconnected).mean()),
        "occupied": len(np.unique(np.concatenate(winners))),
    }


def reference(blocks, n):
    sums = np.zeros(4096)
    counts = np.zeros(4096, dtype=np.int64)
    for data in blocks:
        flux, valid = load_block(data) if isinstance(data, Path) else data
        sums += flux.sum(axis=0, dtype=np.float64)
        counts += valid.sum(axis=0)
    if np.any(counts == 0):
        raise ValueError("Unobserved training wavelength")
    mean = (sums / counts).astype(np.float32)
    rng = np.random.default_rng(SEED)
    selected = rng.choice(n, min(4096, n), replace=False)
    errors = []
    start = 0
    for data in blocks:
        x, valid = load_block(data) if isinstance(data, Path) else data
        subset = selected[(selected >= start) & (selected < start + len(x))] - start
        if len(subset):
            errors.extend(assign(x[subset], valid[subset], np.stack([mean, mean]))[-1])
        start += len(x)
    return mean, float(np.median(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=Path("outputs/desi-dr1-bgs-balanced")
    )
    parser.add_argument(
        "--vae", type=Path, default=Path("outputs/desi-dr1-bgs-manifold")
    )
    parser.add_argument(
        "--pilot",
        type=Path,
        default=Path("outputs/desi-dr1-bgs-spectral-gsom/model.npz"),
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    cache = output / "cache"
    manifest = pd.read_parquet(args.vae / "splits.parquet")
    pilot_train = (
        sample_rows(args.vae / "splits.parquet").to_pandas().query("split == 'train'")
    )
    n = len(manifest[manifest.split == "train"])
    if n != 246822 or not manifest.targetid.is_unique:
        raise ValueError("Unexpected frozen VAE split")
    full = cache_blocks(
        args.data, manifest[manifest.split == "train"], 2048, cache / "train"
    )
    validation = cache_blocks(
        args.data, manifest[manifest.split == "validation"], 1536, cache / "validation"
    )
    test = cache_blocks(
        args.data, manifest[manifest.split == "test"], 1536, cache / "test"
    )
    small = cache_blocks(args.data, pilot_train, 50, cache / "pilot", in_memory=True)
    mean_full, rms_full = reference(full, n)
    mean_small, rms_small = reference(small, len(pilot_train))
    pilot_flux = np.concatenate([x[0] for x in small])
    pilot_valid = np.concatenate([x[1] for x in small])
    init = np.random.default_rng(SEED).choice(len(pilot_flux), 4, replace=False)
    initial = pilot_flux[init], pilot_valid[init]
    wave = np.load(args.vae / "wavelength_angstrom.npy", allow_pickle=False)
    validation_rows, traces = [], []
    configurations = [
        (n, full, mean_full, rms_full, BUDGETS),
        (len(pilot_train), small, mean_small, rms_small, BUDGETS),
    ]
    models = {}
    for count, blocks, mean, rms, budgets in configurations:
        for budget in budgets:
            weights, coords, trace = train(blocks, count, mean, initial, rms, budget)
            traces.extend(trace)
            row = {
                "training_n": count,
                "budget": budget,
                "nodes": len(coords),
                "threshold": rms * budget * count / 1200,
                **stats(validation, weights, coords),
            }
            validation_rows.append(row)
            models[count, budget] = weights, coords
            print("validation", row, flush=True)
            write_csv(output / "training_progress.csv", traces)
            write_csv(output / "validation_candidates.csv", validation_rows)
    reports = {}
    with np.load(args.pilot, allow_pickle=False) as pilot:
        reports["original_1200_online"] = {
            "nodes": len(pilot["coords"]),
            "validation": stats(validation, pilot["flux"], pilot["coords"]),
            "test": stats(test, pilot["flux"], pilot["coords"]),
        }
    for count in (n, len(pilot_train)):
        best = choose(pd.DataFrame(validation_rows).query("training_n == @count"))
        budget = int(best.budget)
        weights, coords = models[count, budget]
        name = "full" if count == n else "control_1200"
        np.savez_compressed(
            output / f"{name}.npz",
            flux=weights,
            coords=coords,
            wavelength_angstrom=wave,
        )
        reports[name] = {
            "training_n": count,
            "nodes": len(coords),
            "budget": budget,
            "grid_span": (np.ptp(coords, axis=0) + 1).tolist(),
            "validation": stats(validation, weights, coords),
            "test": stats(test, weights, coords),
        }
    reports["peak_process_rss_mib"] = resource.getrusage(
        resource.RUSAGE_SELF
    ).ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024)
    (output / "training_summary.json").write_text(json.dumps(reports, indent=2) + "\n")
    print(json.dumps(reports, indent=2), flush=True)


if __name__ == "__main__":
    main()
