# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5", "scipy", "pyarrow==26.0.1", "torch==2.15.0"]
# ///

"""Compare maximum-likelihood PPCA ranks on fully observed DESI spectra."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import eigh
from train_desi_manifold import DEVICE, chunks, metric_table, write_json
from train_desi_predictive import DIMS, LOG_2PI


def complete_rows(source):
    valid = np.load(source / "cache" / "valid.npy", mmap_mode="r", allow_pickle=False)
    rows = metric_table(source / "splits.parquet")["split"]
    all_rows = np.arange(len(valid))
    complete = np.concatenate(
        [idx[valid[idx].all(1)] for idx in chunks(all_rows, 4096)]
    )
    return {
        name: complete[rows[complete] == name]
        for name in ("train", "validation", "test")
    }


def covariance(flux, train, scale):
    dimension = flux.shape[1]
    accum = np.zeros(dimension, dtype=np.float64)
    for idx in chunks(train, 1024):
        accum += flux[idx].sum(0, dtype=np.float64)
    mean = accum / len(train)
    center = torch.from_numpy(mean.astype(np.float32)).to(DEVICE)
    sigma = torch.from_numpy(scale.astype(np.float32)).to(DEVICE)
    gram = torch.zeros((dimension, dimension), device=DEVICE)
    for idx in chunks(train, 512):
        x = (torch.from_numpy(flux[idx]).to(DEVICE) - center) / sigma
        gram += x.T @ x
    matrix = gram.cpu().numpy().astype(np.float64) / len(train)
    return mean, 0.5 * (matrix + matrix.T)


def criteria(eigenvalues, trace, n, d, log_scale=0.0):
    result = []
    for rank in range(len(eigenvalues) + 1):
        retained = eigenvalues[:rank]
        noise = (trace - retained.sum()) / (d - rank)
        if noise <= 0:
            raise ValueError("Nonpositive PPCA residual variance")
        log_determinant = np.log(retained).sum() + (d - rank) * np.log(noise)
        loglike = -0.5 * n * (d * (LOG_2PI + 1) + log_determinant) - n * log_scale
        p = d + d * rank - rank * (rank - 1) // 2 + 1
        result.append(
            {
                "rank": rank,
                "train_n": n,
                "input_bins": d,
                "parameters": p,
                "residual_variance": float(noise),
                "train_log_likelihood": float(loglike),
                "aic": float(2 * p - 2 * loglike),
                "bic": float(np.log(n) * p - 2 * loglike),
            }
        )
    return result


def heldout_score(flux, index, mean, basis, values, selected, scale=1.0):
    total = dict.fromkeys(selected, 0.0)
    d = flux.shape[1]
    log_scale = np.log(scale).sum()
    for idx in chunks(index, 1024):
        x = (flux[idx] - mean) / scale
        scores_sq = (x @ basis) ** 2
        full_sq = np.einsum("ij,ij->i", x, x)
        for rank, row in selected.items():
            scores = scores_sq[:, :rank]
            retained = values[:rank]
            noise = row["residual_variance"]
            radius = (scores / retained).sum(1) + (full_sq - scores.sum(1)).clip(
                min=0
            ) / noise
            log_determinant = np.log(retained).sum() + (d - rank) * np.log(noise)
            total[rank] += float(
                (-0.5 * (radius + d * LOG_2PI + log_determinant) - log_scale).sum()
            )
    return {rank: value / len(index) / d for rank, value in total.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--whiten", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    flux = np.load(
        args.source / "cache" / "flux.npy", mmap_mode="r", allow_pickle=False
    )
    subsets = complete_rows(args.source)
    n, d = len(subsets["train"]), flux.shape[1]
    print("Complete-case counts:", {k: len(v) for k, v in subsets.items()}, flush=True)
    scale = np.ones(d, dtype=np.float64)
    if args.whiten:
        ivar = np.load(
            args.source / "cache" / "ivar.npy", mmap_mode="r", allow_pickle=False
        )
        precision = np.median(ivar[subsets["train"]], axis=0, overwrite_input=True)
        if not np.all(precision > 0):
            raise ValueError("Invalid training precision for PPCA whitening")
        scale = 1 / np.sqrt(precision.astype(np.float64))
    log_scale = float(np.log(scale).sum())
    mean, cov = covariance(flux, subsets["train"], scale)
    spectrum = eigh(cov, eigvals_only=True, check_finite=True, driver="evd")[
        ::-1
    ].copy()
    highest = min(d - 1, int((spectrum > 0).sum()))
    trace = float(np.trace(cov))
    if highest < d - 1:
        print(f"Positive eigenvalues: {highest}/{d}; limiting the search", flush=True)
        while highest and trace - spectrum[:highest].sum() <= 0:
            highest -= 1
    rows = criteria(spectrum[:highest], trace, n, d, log_scale)
    rank_aic, rank_bic = (
        min(rows, key=lambda row, key=key: row[key])["rank"] for key in ("aic", "bic")
    )
    selected = {rank: rows[rank] for rank in sorted(set(DIMS) | {rank_aic, rank_bic})}
    print(
        f"PPCA minimum ranks: AIC {rank_aic}, BIC {rank_bic} (searched to {highest})",
        flush=True,
    )
    k = max(selected)
    values, basis = eigh(cov, subset_by_index=[d - k, d - 1], check_finite=True)
    values, basis = values[::-1].copy(), basis[:, ::-1].copy()
    for split in ("validation", "test"):
        scores = heldout_score(
            flux, subsets[split], mean, basis, values, selected, scale
        )
        for rank, score in scores.items():
            rows[rank][f"{split}_n"] = len(subsets[split])
            rows[rank][f"{split}_log_likelihood_per_bin"] = score
    prefix = "ppca_whitened" if args.whiten else "ppca"
    out = args.output / f"{prefix}_information_criteria.csv"
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(key for row in rows for key in row))
        )
        writer.writeheader()
        writer.writerows(rows)
    aic_min, bic_min = rows[rank_aic]["aic"], rows[rank_bic]["bic"]
    summary = {
        "rank_aic": rank_aic,
        "noise_scaling": "training median inverse variance per bin"
        if args.whiten
        else "equal across bins",
        "rank_bic": rank_bic,
        "highest_tested_rank": highest,
        "complete_case_counts": {key: len(value) for key, value in subsets.items()},
        "candidate_ranks": {
            rank: {
                **rows[rank],
                "delta_aic": rows[rank]["aic"] - aic_min,
                "delta_bic": rows[rank]["bic"] - bic_min,
            }
            for rank in DIMS
        },
    }
    write_json(args.output / f"{prefix}_summary.json", summary)
    print(f"PPCA AIC selects {rank_aic}, BIC selects {rank_bic}", flush=True)


if __name__ == "__main__":
    main()
