# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "torch==2.15.0", "matplotlib", "scipy"]
# ///

"""Test whether controlled S/N degradation moves the interpreted DESI axes."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from analyze_desi_interpretation import write_csv
from encode_desi_interpretation import SEEDS, D, load_models
from train_desi_manifold import DEVICE, metric_table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--models", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    rng = np.random.default_rng(20261223)
    root = args.root
    rows = metric_table(root / "latent_coordinates.parquet")
    selection = np.flatnonzero(
        (rows["split"] == "test")
        & (rows["continuum_snr"] >= 6)
        & (rows["valid_bins"] >= 4056)
    )
    chosen = rng.choice(selection, size=min(1200, len(selection)), replace=False)
    shard_rows = defaultdict(list)
    for i in chosen:
        shard_rows[rows["shard"][i]].append(i)
    wave = np.load(args.data / "wavelength_angstrom.npy", allow_pickle=False)
    norm_band = (wave >= 5400) & (wave <= 5600)
    models = load_models(args.models)
    arrays = {seed: [] for seed in SEEDS}
    with (
        np.load(root / "latent_pca.npz", allow_pickle=False) as pca,
        torch.inference_mode(),
    ):
        for name, indexes in sorted(shard_rows.items()):
            pos = rows["shard_row"][indexes]
            with np.load(args.data / "spectra" / name, allow_pickle=False) as f:
                if not np.array_equal(f["targetid"][pos], rows["targetid"][indexes]):
                    raise ValueError("TARGETID mismatch during noise injection")
                flux, iv, valid = (f[key][pos] for key in ("flux", "ivar", "valid"))
            added = np.divide(3, iv, out=np.zeros_like(iv), where=valid) ** 0.5
            noisy = flux + added * rng.standard_normal(flux.shape, dtype=np.float32)
            norm = np.nanmedian(
                np.where(valid[:, norm_band], noisy[:, norm_band], np.nan), axis=1
            )
            keep = np.isfinite(norm) & (norm > 0)
            noisy = (noisy[keep] / norm[keep, None]).astype(np.float32)
            iv_new = (iv[keep] * (norm[keep, None] ** 2 / 4)).astype(np.float32)
            if not keep.any():
                continue
            clean_inputs = tuple(
                torch.from_numpy(x).to(DEVICE)
                for x in (flux[keep], iv[keep], valid[keep])
            )
            noisy_inputs = tuple(
                torch.from_numpy(x).to(DEVICE) for x in (noisy, iv_new, valid[keep])
            )
            for seed, model in zip(SEEDS, models):
                original = model.encode_observed(*clean_inputs)[0].cpu().numpy()
                shifted = model.encode_observed(*noisy_inputs)[0].cpu().numpy()
                delta = (
                    (shifted - original)
                    @ pca[f"basis_{seed}"]
                    / np.sqrt(pca[f"variance_{seed}"])
                )
                arrays[seed].append(delta)
    records = []
    for seed, rows_list in arrays.items():
        delta = np.concatenate(rows_list)
        for j in range(D):
            a = delta[:, j]
            records.append(
                {
                    "seed": seed,
                    "pc": j + 1,
                    "n": len(a),
                    "original_minimum_continuum_snr": 6,
                    "snr_factor": 0.5,
                    "median_signed_change_pc_sd": float(np.median(a)),
                    "median_absolute_change_pc_sd": float(np.median(np.abs(a))),
                    "p90_absolute_change_pc_sd": float(np.quantile(np.abs(a), 0.9)),
                }
            )
    write_csv(root / "noise_injection.csv", records)
    print(f"Controlled noise injection on {len(delta)} held-out spectra.", flush=True)


if __name__ == "__main__":
    main()
