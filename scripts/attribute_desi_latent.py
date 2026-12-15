# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "torch==2.15.0", "scipy", "matplotlib"]
# ///

"""Estimate grouped permutation Shapley values for the fixed DESI VAE PCs."""

import argparse
import csv
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from encode_desi_interpretation import SEEDS, D, load_models
from scipy.spatial import cKDTree
from train_desi_manifold import DEVICE, metric_table, write_json

SEED = 20261224
N_BANDS = 96
N_TARGETS_PER_CELL = 48
N_PAIRS = 16
N_SHIFT_TARGETS_PER_CELL = 24
N_SHIFT_PAIRS = 8
NEIGHBORS = 64


def select(rows, rng):
    group = rows["bgs_class"]
    dn = rows["observed_dn4000"]
    split = rows["split"]
    by_class = []
    refs = []
    strata = []
    shifted = []
    controls = np.column_stack(
        (
            rows["z"],
            np.log(np.clip(rows["continuum_snr"], 0.1, None)),
            np.log(np.clip(rows["continuum_scale"], 1e-6, None)),
        )
    )
    ok = np.isfinite(controls).all(1)
    for name in ("bright", "faint"):
        training = np.flatnonzero(
            (split == "train") & (group == name) & ok & (rows["valid_bins"] >= 4076)
        )
        x = controls[training]
        q = np.quantile(x, [0.25, 0.75], axis=0)
        scale = q[1] - q[0]
        index = cKDTree(x / scale)
        for label, flag in (("weak", dn < 1.45), ("strong", dn > 1.65)):
            candidates = np.flatnonzero((split == "test") & (group == name) & ok & flag)
            target = rng.choice(candidates, size=N_TARGETS_PER_CELL, replace=False)
            _, neighbor = index.query(controls[target] / scale, k=NEIGHBORS)
            for idx in neighbor:
                refs.append(training[rng.choice(idx, size=N_PAIRS, replace=False)])
            shifted.extend(
                range(len(by_class), len(by_class) + N_SHIFT_TARGETS_PER_CELL)
            )
            by_class.extend(target)
            strata.extend([f"{name}-{label}"] * len(target))
    return np.array(by_class), np.array(refs), np.array(strata), np.array(shifted)


def read_observations(root, rows, selected, n_bins):
    grouped = defaultdict(list)
    for j in selected:
        grouped[rows["shard"][j]].append(j)
    storage = {
        k: np.empty((len(selected), n_bins), dtype=dtype)
        for k, dtype in (("flux", np.float32), ("ivar", np.float32), ("valid", bool))
    }
    for count, (shard, indices) in enumerate(sorted(grouped.items()), 1):
        j = np.asarray(indices)
        positions = rows["shard_row"][j]
        order = np.searchsorted(selected, j)
        with np.load(root / "spectra" / shard, allow_pickle=False) as f:
            if not np.array_equal(f["targetid"][positions], rows["targetid"][j]):
                raise ValueError(f"Wrong spectra in {shard}")
            for key, values in storage.items():
                values[order] = f[key][positions]
        if count % 500 == 0:
            print(f"Read {count}/{len(grouped)} source chunks", flush=True)
    return storage


def spectral_groups(wave, offset=False):
    edges = np.linspace(wave[0], wave[-1], N_BANDS + 1)
    if offset:
        edges = np.r_[edges[0], (edges[:-1] + edges[1:]) * 0.5, edges[-1]]
    membership = np.searchsorted(edges[1:-1], wave, side="right")
    if set(membership) != set(range(len(edges) - 1)):
        raise ValueError("Empty wavelength group")
    return edges, membership


def fill_reference(data):
    wave = np.arange(data["flux"].shape[1])
    corrected = data["flux"].copy()
    for i, valid in enumerate(data["valid"]):
        if not valid.all():
            corrected[i, ~valid] = np.interp(
                wave[~valid], wave[valid], corrected[i, valid]
            )
    return corrected


def encode_pcs(models, transform, flux, ivar, valid):
    return torch.stack(
        [
            (model.encode_observed(flux, ivar, valid)[0] - mean) @ basis
            for model, (mean, basis) in zip(models, transform)
        ]
    )


def permutation_attribution(
    models, transform, original, ivar, valid, donor, membership, n_bands, rng
):
    # Each row in "orders" describes an independent background and a pair of
    # opposite permutations. The same background is used at every path step.
    n_pairs = len(donor)
    half = np.zeros((2, len(models), D, n_bands), dtype=np.float64)
    start = np.zeros((len(models), D), dtype=np.float64)
    end = np.zeros_like(start)
    fixed_var = torch.from_numpy(ivar).to(DEVICE)
    mask = torch.from_numpy(valid).to(DEVICE)
    target = torch.from_numpy(original).to(DEVICE)
    pre = encode_pcs(
        models, transform, target[None, :], fixed_var[None, :], mask[None, :]
    )[:, 0]
    n_steps = n_bands + 1
    for b in range(0, n_pairs, 2):
        r = min(2, n_pairs - b)
        perm = np.stack([rng.permutation(n_bands) for _ in range(r)])
        order = np.concatenate((perm, perm[:, ::-1]), axis=0)
        position = np.argsort(order, axis=1)[:, membership]
        replaced = torch.from_numpy(
            position[:, None, :] < np.arange(n_steps)[None, :, None]
        ).to(DEVICE)
        examples = torch.from_numpy(donor[b : b + r]).to(DEVICE)
        examples = torch.cat((examples, examples), dim=0)
        base = torch.where(mask, examples, 0)
        material = torch.where(replaced, target, base[:, None, :]).reshape(
            -1, len(original)
        )
        repeated = len(material)
        pcs = encode_pcs(
            models,
            transform,
            material,
            fixed_var.expand(repeated, -1),
            mask.expand(repeated, -1),
        )
        pcs = pcs.reshape(len(models), 2 * r, n_steps, D)
        pcs_np = pcs.cpu().numpy()
        if not np.allclose(
            pcs_np[:, :, -1], pre.cpu().numpy()[:, None, :], atol=1e-3, rtol=1e-4
        ):
            raise ValueError("Permutation paths do not end at the actual spectrum")
        diffs = np.diff(pcs_np, axis=2)
        for k, path in enumerate(order):
            half[int((b + (k % r)) >= n_pairs // 2)][:, :, path] += np.swapaxes(
                diffs[:, k], 1, 2
            )
        start += pcs_np[:, :, 0].sum(1)
        end += pcs_np[:, :, -1].sum(1)
    half /= n_pairs
    start /= 2 * n_pairs
    end /= 2 * n_pairs
    total = half.mean(0)
    error = float(np.max(np.abs(total.sum(-1) - (end - start))))
    if error > 1e-4:
        raise ValueError(f"Additivity error {error} in permutation attribution")
    return total, half, start, end, error


def analyze_grid(
    args,
    models,
    transform,
    rows,
    targets,
    donors,
    data,
    originals,
    strata,
    selected,
    wave,
    shifted=None,
):
    offset = shifted is not None
    index = shifted if offset else np.arange(len(targets))
    edges, membership = spectral_groups(wave, offset)
    n_bands = len(edges) - 1
    count = N_SHIFT_PAIRS if offset else N_PAIRS
    rng = np.random.default_rng(SEED + 1 + int(offset))
    result = []
    parts = []
    before = []
    after = []
    max_error = 0
    for i in index:
        k = np.searchsorted(selected, targets[i])
        bg = np.searchsorted(selected, donors[i, :count])
        phi, halves, baseline, output, error = permutation_attribution(
            models,
            transform,
            data["flux"][k],
            data["ivar"][k],
            data["valid"][k],
            originals[bg],
            membership,
            n_bands,
            rng,
        )
        max_error = max(max_error, error)
        result.append(phi)
        parts.append(halves)
        before.append(baseline)
        after.append(output)
        if len(result) % 24 == 0 or len(result) == len(index):
            print(
                f"{'Shifted' if offset else 'Primary'} grid: {len(result)}/{len(index)} spectra",
                flush=True,
            )
    path = args.output / ("shap_shifted.npz" if offset else "shap_grouped.npz")
    temp = path.with_suffix(".part")
    with temp.open("wb") as stream:
        np.savez_compressed(
            stream,
            targetid=rows["targetid"][targets[index]],
            strata=strata[index],
            healpix=rows["healpix"][targets[index]],
            seeds=SEEDS,
            wave_edges=edges,
            phi=np.asarray(result),
            phi_halves=np.asarray(parts),
            background_pc=np.asarray(before),
            target_pc=np.asarray(after),
            max_additivity_error=max_error,
            independent_paths=count,
            permutation_paths=2 * count,
        )
    temp.replace(path)


def precision_only(models, transform, data, indices, rows, output):
    flux, var, mask = (
        torch.from_numpy(data[key][indices]).to(DEVICE)
        for key in ("flux", "ivar", "valid")
    )
    before = encode_pcs(models, transform, flux, var, mask)
    after = encode_pcs(models, transform, flux, var * 0.25, mask)
    shifts = (after - before).cpu().numpy()
    result = []
    for j, seed in enumerate(SEEDS):
        for i in range(D):
            v = shifts[j, :, i]
            result.append(
                {
                    "seed": seed,
                    "pc": i + 1,
                    "n": len(v),
                    "median_abs_pc_sd": float(np.median(abs(v))),
                    "median_signed_pc_sd": float(np.median(v)),
                    "p90_abs_pc_sd": float(np.quantile(abs(v), 0.9)),
                }
            )
    pq.write_table(
        pa.table(
            {
                "targetid": rows,
                "pc_delta_seed_1": shifts[0].tolist(),
                "pc_delta_seed_2": shifts[1].tolist(),
            }
        ),
        output / "precision_only_by_galaxy.parquet",
    )
    with (output / "precision_only.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interpretation", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    rng = np.random.default_rng(SEED)
    rows = metric_table(args.interpretation / "latent_coordinates.parquet")
    wave = np.load(args.data / "wavelength_angstrom.npy", allow_pickle=False)
    targets, donors, strata, shifted = select(rows, rng)
    selected = np.unique(np.r_[targets, donors.ravel()])
    data = read_observations(args.data, rows, selected, len(wave))
    filled = fill_reference(data)
    target_idx = np.searchsorted(selected, targets)
    donor_idx = np.searchsorted(selected, donors)
    matched = pa.table(
        {
            "targetid": rows["targetid"][targets],
            "stratum": strata.tolist(),
            "background_targetids": rows["targetid"][donors].tolist(),
            "z": rows["z"][targets],
            "continuum_snr": rows["continuum_snr"][targets],
            "continuum_scale": rows["continuum_scale"][targets],
            "median_abs_delta_z": np.median(
                abs(rows["z"][donors] - rows["z"][targets, None]), axis=1
            ),
            "median_abs_delta_log_snr": np.median(
                abs(
                    np.log(
                        rows["continuum_snr"][donors]
                        / rows["continuum_snr"][targets, None]
                    )
                ),
                axis=1,
            ),
            "median_abs_delta_log_scale": np.median(
                abs(
                    np.log(
                        rows["continuum_scale"][donors]
                        / rows["continuum_scale"][targets, None]
                    )
                ),
                axis=1,
            ),
            "reference_gap_fraction": (
                (~data["valid"][donor_idx]) & data["valid"][target_idx, None, :]
            ).mean((1, 2)),
        }
    )
    pq.write_table(
        matched, args.output / "sample_and_backgrounds.parquet", compression="zstd"
    )
    models = load_models(args.models)
    transform = []
    with np.load(args.interpretation / "latent_pca.npz", allow_pickle=False) as pca:
        for seed in SEEDS:
            c = pca[f"center_{seed}"]
            b = pca[f"basis_{seed}"] / np.sqrt(pca[f"variance_{seed}"])
            transform.append(
                tuple(
                    torch.from_numpy(np.asarray(a, np.float32)).to(DEVICE)
                    for a in (c, b)
                )
            )
    print(
        f"Fixed {len(targets)} test galaxies and {len(selected) - len(targets)} distinct training references",
        flush=True,
    )
    started = time.perf_counter()
    with torch.inference_mode():
        if not (args.output / "shap_grouped.npz").is_file():
            analyze_grid(
                args,
                models,
                transform,
                rows,
                targets,
                donors,
                data,
                filled,
                strata,
                selected,
                wave,
            )
        if not (args.output / "shap_shifted.npz").is_file():
            analyze_grid(
                args,
                models,
                transform,
                rows,
                targets,
                donors,
                data,
                filled,
                strata,
                selected,
                wave,
                shifted,
            )
        precision_only(
            models, transform, data, target_idx, rows["targetid"][targets], args.output
        )
    write_json(
        args.output / "run_info.json",
        {
            "seed": SEED,
            "targets": len(targets),
            "backgrounds_per_target": N_PAIRS,
            "primary_bands": N_BANDS,
            "shifted_targets": len(shifted),
            "shifted_backgrounds_per_target": N_SHIFT_PAIRS,
            "finished_gpu_seconds": time.perf_counter() - started,
        },
    )


if __name__ == "__main__":
    main()
