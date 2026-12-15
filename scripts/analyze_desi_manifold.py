# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib", "numpy==2.5.5", "pyarrow==26.0.1", "torch==2.15.0"]
# ///

"""Report held-out errors, sky-block uncertainty, and VAE latent usage."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from benchmark_desi_vae import SpectralVAE
from train_desi_manifold import (
    DEVICE,
    DIMENSIONS,
    SEED,
    STRONG_EW,
    Diagnostics,
    chunks,
    metric_table,
    observations,
)

LABELS = {
    "weighted_mse": "Inverse-variance-weighted MSE",
    "continuum_rmse": "Continuum RMSE",
    "dn4000_abs_error": r"$D_n(4000)$ absolute error",
    "oii_abs_error": "[O II] EW error (Å)",
    "hbeta_abs_error": r"H$\beta$ EW error (Å)",
    "oiii5007_abs_error": "[O III] 5007 EW error (Å)",
    "halpha_nii_abs_error": r"H$\alpha$ + [N II] EW error (Å)",
    "sii_abs_error": "[S II] EW error (Å)",
}


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_metrics(root, rows):
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.6), constrained_layout=True)
    for key, ax in zip(LABELS, axes.flat):
        relevant = [
            r
            for r in rows
            if r["split"] == "test" and r["group"] == "all" and r["metric"] == key
        ]
        for model, color, marker in (("vae", "#153D77", "o"), ("pca", "#BE532F", "s")):
            means, lows, highs = [], [], []
            for dim in DIMENSIONS:
                data = [
                    float(r["median"])
                    for r in relevant
                    if r["model"] == f"{model}-{dim:02d}"
                    or r["model"].startswith(f"{model}-{dim:02d}-")
                ]
                means.append(np.median(data))
                lows.append(np.min(data))
                highs.append(np.max(data))
            ax.plot(DIMENSIONS, means, label=model.upper(), color=color, marker=marker)
            if model == "vae":
                ax.vlines(DIMENSIONS, lows, highs, color=color, linewidth=3)
        baseline = next(r for r in relevant if r["model"] == "mean")
        ax.axhline(
            float(baseline["median"]),
            color="#999999",
            linestyle="--",
            label="Training mean",
        )
        ax.set_title(LABELS[key], loc="left", fontsize=10)
        ax.set_xscale("log", base=2)
        ax.set_xticks(DIMENSIONS, list(map(str, DIMENSIONS)))
        ax.grid(axis="y", alpha=0.15)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.supxlabel("PCA components or nominal VAE latent dimensions")
    fig.suptitle("Held-out DESI BGS spectra", fontsize=16)
    fig.savefig(root / "heldout_dimension_comparison.png", dpi=180)
    plt.close(fig)


def median_comparison(x, y, sky, rng):
    _, clusters = np.unique(sky, return_inverse=True)
    n_clusters = int(clusters.max()) + 1
    sort_x, sort_y = np.argsort(x), np.argsort(y)
    diff = np.median(x) - np.median(y)
    draws = []
    for _ in range(300):
        multiplicity = np.bincount(
            rng.integers(n_clusters, size=n_clusters), minlength=n_clusters
        )
        positions = np.cumsum(multiplicity[clusters[sort_x]])
        middle = ((positions[-1] + 1) // 2, (positions[-1] + 2) // 2)
        ix = np.searchsorted(positions, middle)
        iy = np.searchsorted(np.cumsum(multiplicity[clusters[sort_y]]), middle)
        draws.append(x[sort_x[ix]].mean() - y[sort_y[iy]].mean())
    low, high = np.quantile(draws, [0.025, 0.975])
    return diff, low, high, n_clusters


def bootstrap(root, candidate, second):
    rng = np.random.default_rng(SEED)
    rows = []
    left = f"vae-{candidate:02d}-{SEED}"
    x = metric_table(root / "evaluation" / f"test-{left}.parquet")
    for right in dict.fromkeys(
        (f"pca-{candidate:02d}", f"vae-{second:02d}-{SEED}", "pca-32")
    ):
        y = metric_table(root / "evaluation" / f"test-{right}.parquet")
        if not np.array_equal(x["targetid"], y["targetid"]):
            raise ValueError("Held-out TARGETID ordering differs")
        for metric in LABELS:
            feature = metric.removesuffix("_abs_error")
            paired = np.isfinite(x[metric]) & np.isfinite(y[metric])
            groups = {"all": paired}
            if feature in STRONG_EW:
                groups[f"strong_{feature}"] = paired & (
                    x[f"reference_{feature}"] >= STRONG_EW[feature]
                )
            for group, mask in groups.items():
                if mask.sum() == 0:
                    continue
                diff, low, high, n = median_comparison(
                    x[metric][mask], y[metric][mask], x["healpix"][mask], rng
                )
                rows.append(
                    {
                        "model": left,
                        "reference": right,
                        "group": group,
                        "metric": metric,
                        "n": int(mask.sum()),
                        "sky_blocks": n,
                        "median_error_difference": diff,
                        "ci95_low": low,
                        "ci95_high": high,
                    }
                )
    write_csv(root / "paired_sky_bootstrap.csv", rows)


def latent_usage(root):
    rows = metric_table(root / "splits.parquet")
    arrays = {
        key: np.load(root / "cache" / f"{key}.npy", mmap_mode="r", allow_pickle=False)
        for key in ("flux", "ivar", "valid")
    }
    index = np.flatnonzero(rows["split"] == "test")
    result = []
    for path in sorted((root / "models").glob("*/metrics.json")):
        config = json.loads(path.read_text())
        dim = config["dimension"]
        model = SpectralVAE(dim).to(DEVICE).eval()
        model.load_state_dict(
            torch.load(
                path.parent / "weights.pt", map_location=DEVICE, weights_only=True
            )
        )
        moments, squares, kl = (torch.zeros(dim, device=DEVICE) for _ in range(3))
        with torch.inference_mode():
            for idx in chunks(index, 512):
                flux, _, valid = observations(arrays, idx)
                _, mean, logvar = model(flux, valid)
                moments += mean.sum(0)
                squares += mean.square().sum(0)
                kl += (mean.square() + logvar.exp() - 1 - logvar).sum(0) * 0.5
        variance = (
            (squares / len(index) - (moments / len(index)).square()).cpu().numpy()
        )
        for i, (value, var) in enumerate(
            zip(kl.cpu().numpy() / len(index), variance), start=1
        ):
            result.append(
                {
                    "model": config["label"],
                    "nominal_dimension": dim,
                    "coordinate": i,
                    "mean_kl_nats": float(value),
                    "posterior_mean_variance": float(var),
                }
            )
    write_csv(root / "latent_usage.csv", result)


def noise_reference(root):
    rows = metric_table(root / "splits.parquet")
    index = np.flatnonzero(rows["split"] == "test")
    ivar = np.load(root / "cache" / "ivar.npy", mmap_mode="r", allow_pickle=False)
    reference = []
    for idx in chunks(index, 512):
        weights = ivar[idx].astype(np.float64)
        reference.append((weights > 0).sum(1) / weights.sum(1))
    scale = np.concatenate(reference)
    result = []
    for group, selected in (
        ("all", np.ones(len(index), dtype=bool)),
        ("bright", rows["bgs_class"][index] == "bright"),
        ("faint", rows["bgs_class"][index] == "faint"),
    ):
        values = scale[selected]
        result.append(
            {
                "group": group,
                "n": len(values),
                "expected_weighted_noise_mse_median": float(np.median(values)),
                "expected_weighted_noise_mse_p90": float(np.quantile(values, 0.90)),
            }
        )
    write_csv(root / "noise_reference.csv", result)


def latent_projection(root, dimension):
    rows = metric_table(root / "splits.parquet")
    arrays = {
        key: np.load(root / "cache" / f"{key}.npy", mmap_mode="r", allow_pickle=False)
        for key in ("flux", "ivar", "valid")
    }
    train = np.flatnonzero(rows["split"] == "train")
    test = np.flatnonzero(rows["split"] == "test")
    diagnostic = Diagnostics(
        np.load(root / "wavelength_angstrom.npy", allow_pickle=False)
    )
    ranks = sorted({r for r in (1, 2, 4, 6, dimension) if r <= dimension})
    output = []
    for folder in sorted((root / "models").glob(f"vae-{dimension:02d}-*")):
        model = SpectralVAE(dimension).eval().to(DEVICE)
        model.load_state_dict(
            torch.load(folder / "weights.pt", map_location=DEVICE, weights_only=True)
        )
        with torch.inference_mode():
            train_means = []
            for idx in chunks(train, 1024):
                flux, _, valid = observations(arrays, idx)
                train_means.append(model.encode(flux, valid)[0].cpu().numpy())
            means = np.concatenate(train_means).astype(np.float64)
            center = torch.from_numpy(means.mean(0).astype(np.float32)).to(DEVICE)
            eigenvalues, eigenvectors = np.linalg.eigh(
                np.atleast_2d(np.cov(means, rowvar=False))
            )
            basis = torch.from_numpy(
                eigenvectors[:, ::-1].astype(np.float32).copy()
            ).to(DEVICE)
            diagnostics = {rank: defaultdict(list) for rank in ranks}
            for idx in chunks(test, 512):
                flux, _, valid = observations(arrays, idx)
                latent = model.encode(flux, valid)[0]
                scores = (latent - center) @ basis
                for rank in ranks:
                    projected = (
                        latent
                        if rank == dimension
                        else scores[:, :rank] @ basis[:, :rank].T + center
                    )
                    prediction = model.decoder(projected).squeeze(1).cpu().numpy()
                    for name, data in diagnostic.errors(
                        arrays["flux"][idx],
                        prediction,
                        arrays["valid"][idx],
                        arrays["ivar"][idx],
                    ).items():
                        if name in LABELS:
                            diagnostics[rank][name].append(data)
        baseline = metric_table(root / "evaluation" / f"test-{folder.name}.parquet")
        for rank, metrics in diagnostics.items():
            for name, batches in metrics.items():
                values = np.concatenate(batches)
                if rank == dimension and not np.allclose(
                    values, baseline[name], atol=1e-4, rtol=1e-4, equal_nan=True
                ):
                    raise ValueError(
                        f"Full-rank reconstruction mismatch for {folder.name}, {name}"
                    )
                output.append(
                    {
                        "model": folder.name,
                        "retained_modes": rank,
                        "metric": name,
                        "median": float(np.nanmedian(values)),
                        "latent_variance_retained": float(
                            eigenvalues[-rank:].sum() / eigenvalues.sum()
                        ),
                    }
                )
        print(
            f"Evaluated posterior-mean principal directions for {folder.name}",
            flush=True,
        )
    write_csv(root / "latent_projection.csv", output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    args = parser.parse_args()
    root = args.root
    with (root / "comparison.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    selection = json.loads((root / "dimension_selection.json").read_text())
    plot_metrics(root, rows)
    bootstrap(root, selection["candidate"], selection["second"])
    latent_usage(root)
    noise_reference(root)
    latent_projection(root, selection["candidate"])
    print("Wrote dimension plot, paired sky bootstrap, and latent usage metrics")


if __name__ == "__main__":
    main()
