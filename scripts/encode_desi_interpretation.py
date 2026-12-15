# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "torch==2.15.0", "scipy"]
# ///

"""Encode DESI spectra and freeze PCA coordinates from the training split."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from scipy.optimize import linear_sum_assignment
from train_desi_manifold import DEVICE, Diagnostics, metric_table, write_json
from train_desi_predictive import PredictiveVAE

D = 6
SEEDS = (20261218, 20261219)
METADATA = (
    "targetid",
    "healpix",
    "bgs_class",
    "z",
    "shard",
    "shard_row",
    "continuum_snr",
    "valid_bins",
    "continuum_scale",
)


def load_models(folder):
    models = []
    for seed in SEEDS:
        model = PredictiveVAE(D).to(DEVICE).eval()
        path = folder / f"vae-06-{seed}" / "weights.pt"
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        models.append(model)
    return models


def encode(root, rows, wave, models):
    n = len(rows["targetid"])
    ordered = defaultdict(list)
    for i, name in enumerate(rows["shard"]):
        ordered[name].append(i)
    latent = np.empty((len(models), n, D), dtype=np.float32)
    posterior_sd = np.empty_like(latent)
    diagnostic = Diagnostics(wave)
    observed = {
        key: np.full(n, np.nan, dtype=np.float32)
        for key in ("dn4000", *diagnostic.bands)
    }
    with torch.inference_mode():
        for shard_no, (name, indices) in enumerate(sorted(ordered.items()), start=1):
            idx = np.array(indices)
            pos = rows["shard_row"][idx]
            with np.load(root / "spectra" / name, allow_pickle=False) as file:
                if not np.array_equal(file["targetid"][pos], rows["targetid"][idx]):
                    raise ValueError(f"TARGETID mismatch in {name}")
                flux, ivar, valid = (file[k][pos] for k in ("flux", "ivar", "valid"))
            inputs = tuple(torch.from_numpy(a).to(DEVICE) for a in (flux, ivar, valid))
            for m, model in enumerate(models):
                mean, logvar = model.encode_observed(*inputs)
                latent[m, idx] = mean.cpu().numpy()
                posterior_sd[m, idx] = (0.5 * logvar).exp().cpu().numpy()
            for key, values in diagnostic.measure(flux, valid).items():
                observed[key][idx] = values
            if shard_no % 400 == 0 or shard_no == len(ordered):
                print(f"Encoded {shard_no}/{len(ordered)} shards", flush=True)
    if not np.isfinite(latent).all() or not np.isfinite(posterior_sd).all():
        raise ValueError("Non-finite latent representation")
    return latent, posterior_sd, observed


def pca_coordinates(latent, training):
    fits = []
    scores = []
    for array in latent:
        train = array[training].astype(np.float64)
        center = train.mean(0)
        evals, vecs = np.linalg.eigh(np.cov(train, rowvar=False))
        evals, vecs = evals[::-1], vecs[:, ::-1]
        for col in range(D):
            anchor = np.argmax(np.abs(vecs[:, col]))
            vecs[:, col] *= np.sign(vecs[anchor, col])
        if np.any(evals <= 0):
            raise ValueError("A degenerate latent PCA covariance")
        standardized = (array - center) @ vecs / np.sqrt(evals)
        fits.append((center, vecs, evals))
        scores.append(standardized)
    return fits, scores


def compare_seeds(scores, training, evaluation):
    a, b = scores
    cor = np.corrcoef(a[training].T, b[training].T)[:D, D:]
    row, col = linear_sum_assignment(-np.abs(cor))
    match = col[np.argsort(row)]
    signs = np.sign(cor[np.arange(D), match])
    singular = np.linalg.svd(cor, compute_uv=False)
    test = np.diag(
        np.corrcoef(a[evaluation].T, (b[evaluation][:, match] * signs).T)[:D, D:]
    )
    return {
        "matches": [
            {
                "primary_pc": i + 1,
                "repeat_pc": int(match[i]) + 1,
                "sign": int(signs[i]),
                "train_r": float(abs(cor[i, match[i]])),
                "test_r": float(test[i]),
            }
            for i in range(D)
        ],
        "training_canonical_correlations": singular.tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    rows = {
        name: values
        for name, values in metric_table(args.data / "objects.parquet").items()
        if name in METADATA
    }
    membership = metric_table(args.splits)
    order = np.argsort(membership["targetid"])
    matches = order[np.searchsorted(membership["targetid"][order], rows["targetid"])]
    if not np.array_equal(membership["targetid"][matches], rows["targetid"]):
        raise ValueError("Split table has different TARGETIDs")
    rows["split"] = membership["split"][matches]
    wave = np.load(args.data / "wavelength_angstrom.npy", allow_pickle=False)
    latent, posterior_sd, observed = encode(
        args.data, rows, wave, load_models(args.models)
    )
    training, evaluation = (rows["split"] == k for k in ("train", "test"))
    fits, scores = pca_coordinates(latent, training)
    alignment = compare_seeds(scores, training, evaluation)
    fit_values = {}
    for i, (center, basis, evals) in enumerate(fits):
        seed = SEEDS[i]
        fit_values.update(
            {
                f"center_{seed}": center,
                f"basis_{seed}": basis,
                f"variance_{seed}": evals,
            }
        )
        for j in range(D):
            rows[f"pc{j + 1}_{seed}"] = scores[i][:, j].astype(np.float32)
            rows[f"latent{j + 1}_{seed}"] = latent[i, :, j]
            rows[f"latent_sd{j + 1}_{seed}"] = posterior_sd[i, :, j]
    rows.update({f"observed_{key}": values for key, values in observed.items()})
    np.savez(args.output / "latent_pca.npz", **fit_values)
    write_json(args.output / "seed_alignment.json", alignment)
    table = pa.table(rows)
    temp = args.output / "latent_coordinates.part"
    pq.write_table(table, temp, compression="zstd")
    temp.replace(args.output / "latent_coordinates.parquet")
    print(f"Saved {len(table)} galaxies, two model initializations", flush=True)


if __name__ == "__main__":
    main()
