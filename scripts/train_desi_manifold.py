# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "torch==2.15.0"]
# ///

"""Train and compare DESI spectral VAEs with a streamed PCA baseline."""

import argparse
import csv
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from benchmark_desi_vae import BETA, N_BINS, SpectralVAE

DIMENSIONS = (1, 2, 4, 8, 16, 32)
SEED = 20261215
EXTRA_SEEDS = (20261216, 20261217)
GROUP_SIZE = 8192
BANDS = {
    "oii": ((3695, 3712), (3718, 3738), (3744, 3760)),
    "hbeta": ((4815, 4840), (4847, 4877), (4882, 4907)),
    "oiii5007": ((4978, 4993), (4998, 5019), (5024, 5044)),
    "halpha_nii": ((6470, 6510), (6525, 6606), (6615, 6650)),
    "sii": ((6660, 6690), (6705, 6745), (6755, 6785)),
}
STRONG_EW = {"oii": 10, "hbeta": 5, "oiii5007": 5, "halpha_nii": 20, "sii": 5}
DEVICE = torch.device("mps")


def write_json(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def save_weights(path, state):
    temp = path.with_suffix(".tmp")
    torch.save(state, temp)
    temp.replace(path)


def chunks(index, size, seed=None):
    if seed is None:
        for i in range(0, len(index), size):
            yield index[i : i + size]
        return
    rng = np.random.default_rng(seed)
    for offset in rng.permutation(np.arange(0, len(index), GROUP_SIZE)):
        block = rng.permutation(index[offset : offset + GROUP_SIZE])
        for i in range(0, len(block), size):
            yield block[i : i + size]


def observations(arrays, indices):
    return tuple(
        torch.from_numpy(arrays[key][indices]).to(DEVICE)
        for key in ("flux", "ivar", "valid")
    )


def loss_values(flux, ivar, valid, prediction, mean, logvar):
    weights = ivar.masked_fill(~valid, 0)
    mse = ((prediction - flux).square() * weights).sum(1).div(weights.sum(1)).mean()
    kl = (mean.square() + logvar.exp() - 1 - logvar).sum(1).mean() * 0.5
    return torch.stack((mse + BETA * kl, mse, kl))


def epoch(model, arrays, index, batch_size, optimizer=None, seed=None):
    model.train(optimizer is not None)
    start = time.perf_counter()
    sums = torch.zeros(3, device=DEVICE)
    with torch.set_grad_enabled(model.training):
        for points in chunks(index, batch_size, seed):
            flux, ivar, valid = observations(arrays, points)
            if model.training:
                optimizer.zero_grad(set_to_none=True)
            prediction, mean, logvar = model(flux, valid)
            values = loss_values(flux, ivar, valid, prediction, mean, logvar)
            if model.training:
                values[0].backward()
                optimizer.step()
            sums += values.detach() * len(points)
    values = sums.cpu().numpy() / len(index)
    if not np.isfinite(values).all():
        raise ValueError("Training produced a non-finite objective")
    return dict(
        seconds=time.perf_counter() - start,
        **dict(zip(("loss", "weighted_mse", "kl"), map(float, values))),
    )


def train_model(root, arrays, split, dimension, seed, epochs, batch_size):
    label = f"vae-{dimension:02d}-{seed}"
    folder = root / "models" / label
    folder.mkdir(parents=True, exist_ok=True)
    finished = folder / "metrics.json"
    if finished.is_file():
        return label
    initial = folder / "resume.pt"
    best_path = folder / "weights.pt"
    torch.manual_seed(seed)
    model = SpectralVAE(dimension).to(DEVICE)
    optim = torch.optim.AdamW(model.parameters(), lr=0.001)
    history = []
    best = float("inf")
    best_epoch = 0
    if initial.is_file():
        state = torch.load(initial, map_location="cpu", weights_only=True)
        model.load_state_dict(state["weights"])
        optim.load_state_dict(state["optimizer"])
        history, best, best_epoch = state["history"], state["best"], state["best_epoch"]
    for i in range(len(history) + 1, epochs + 1):
        torch.manual_seed(seed + i)
        train = epoch(model, arrays, split["train"], batch_size, optim, seed + i)
        validation = epoch(model, arrays, split["validation"], batch_size)
        history.append({"epoch": i, "train": train, "validation": validation})
        if validation["loss"] < best:
            best = validation["loss"]
            best_epoch = i
            save_weights(best_path, model.state_dict())
        save_weights(
            initial,
            {
                "weights": model.state_dict(),
                "optimizer": optim.state_dict(),
                "history": history,
                "best": best,
                "best_epoch": best_epoch,
            },
        )
        print(
            f"{label} epoch {i}/{epochs}: train {train['loss']:.5f}, "
            f"validation {validation['loss']:.5f}, {train['seconds']:.1f}s",
            flush=True,
        )
    write_json(
        finished,
        {
            "label": label,
            "dimension": dimension,
            "seed": seed,
            "best_epoch": best_epoch,
            "parameters": sum(p.numel() for p in model.parameters()),
            "history": history,
        },
    )
    initial.unlink(missing_ok=True)
    return label


def pca(root, arrays, train):
    path = root / "pca.npz"
    if path.is_file():
        with np.load(path, allow_pickle=False) as data:
            return tuple(
                torch.from_numpy(data[k]).to(DEVICE) for k in ("mean", "basis")
            )
    print("Fitting randomized PCA on training spectra", flush=True)
    sums = torch.zeros(N_BINS, device=DEVICE)
    counts = torch.zeros(N_BINS, device=DEVICE)
    for idx in chunks(train, 1024):
        flux, _, valid = observations(arrays, idx)
        sums += (flux * valid).sum(0)
        counts += valid.sum(0)
    mean = sums / counts.clamp_min(1)
    rng = np.random.default_rng(SEED)
    q = torch.from_numpy(rng.standard_normal((N_BINS, 56), dtype=np.float32)).to(DEVICE)
    for _ in range(2):
        product = torch.zeros_like(q)
        for idx in chunks(train, 1024):
            flux, _, valid = observations(arrays, idx)
            centered = (flux - mean) * valid
            product += centered.T @ (centered @ q)
        q = torch.from_numpy(np.linalg.qr(product.cpu().numpy(), mode="reduced")[0]).to(
            DEVICE
        )
    gram = torch.zeros((q.shape[1], q.shape[1]), device=DEVICE)
    for idx in chunks(train, 1024):
        flux, _, valid = observations(arrays, idx)
        scores = ((flux - mean) * valid) @ q
        gram += scores.T @ scores
    values, vectors = np.linalg.eigh(gram.cpu().numpy())
    basis = q @ torch.from_numpy(vectors[:, np.argsort(values)[::-1][:32]].copy()).to(
        DEVICE
    )
    with path.with_suffix(".tmp").open("wb") as f:
        np.savez(f, mean=mean.cpu().numpy(), basis=basis.cpu().numpy())
    path.with_suffix(".tmp").replace(path)
    return mean, basis


class Diagnostics:
    def __init__(self, wave):
        self.wave = wave
        self.width = np.gradient(wave)
        self.bands = {
            key: tuple((wave >= lo) & (wave <= hi) for lo, hi in windows)
            for key, windows in BANDS.items()
        }
        self.dn = tuple(
            (wave >= lo) & (wave < hi) for lo, hi in ((3850, 3950), (4000, 4100))
        )
        self.continuum = ~np.logical_or.reduce(
            [flags[1] for flags in self.bands.values()]
        )

    def measure(self, values, valid):
        def band_mean(region, flux):
            supported = valid[:, region]
            weights = supported * self.width[region]
            denom = weights.sum(1)
            return np.divide(
                (flux[:, region] * weights).sum(1),
                denom,
                out=np.full(len(flux), np.nan),
                where=denom > 0,
            )

        def coverage(region):
            return valid[:, region].mean(1) >= 0.9

        blue, red = self.dn
        dn_blue, dn_red = (band_mean(b, values * self.wave**2) for b in self.dn)
        output = {
            "dn4000": np.divide(
                dn_red,
                dn_blue,
                out=np.full(len(values), np.nan),
                where=coverage(blue) & coverage(red) & (dn_blue > 0),
            ),
        }
        for name, (left, line, right) in self.bands.items():
            low, high = (band_mean(region, values) for region in (left, right))
            x0, x1 = (self.wave[region].mean() for region in (left, right))
            fraction = (self.wave[line] - x0) / (x1 - x0)
            baseline = low[:, None] * (1 - fraction) + high[:, None] * fraction
            good = (
                coverage(left)
                & coverage(line)
                & coverage(right)
                & (baseline > 0.001).all(1)
            )
            normalized = np.divide(
                values[:, line],
                baseline,
                out=np.zeros_like(baseline),
                where=baseline > 0.001,
            )
            equivalent_width = (
                (normalized - 1) * valid[:, line] * self.width[line]
            ).sum(1)
            equivalent_width[~good] = np.nan
            output[name] = equivalent_width
        return output

    def errors(self, truth, prediction, valid, ivar):
        residual_sq = (prediction - truth) ** 2
        errors = {
            "weighted_mse": (residual_sq * ivar).sum(1) / ivar.sum(1),
            "continuum_rmse": np.sqrt(
                (residual_sq[:, self.continuum] * valid[:, self.continuum]).sum(1)
                / valid[:, self.continuum].sum(1)
            ),
        }
        truth_values = self.measure(truth, valid)
        predicted = self.measure(prediction, valid)
        errors.update(
            {
                f"{name}_abs_error": np.abs(predicted[name] - truth_values[name])
                for name in truth_values
            }
        )
        errors.update(
            {f"reference_{name}": value for name, value in truth_values.items()}
        )
        return errors


def evaluate(root, label, arrays, index, split_name, rows, diagnostic, predict):
    path = root / "evaluation" / f"{split_name}-{label}.parquet"
    if path.is_file():
        return
    metrics = defaultdict(list)
    with torch.inference_mode():
        for idx in chunks(index, 512):
            flux, _, valid = observations(arrays, idx)
            prediction = predict(flux, valid).cpu().numpy()
            for name, data in diagnostic.errors(
                arrays["flux"][idx],
                prediction,
                arrays["valid"][idx],
                arrays["ivar"][idx],
            ).items():
                metrics[name].append(data)
    output = {
        name: rows[name][index] for name in ("targetid", "healpix", "bgs_class", "z")
    }
    output.update({name: np.concatenate(data) for name, data in metrics.items()})
    temp = path.with_suffix(".tmp")
    pq.write_table(pa.table(output), temp)
    temp.replace(path)
    print(f"Evaluated {label} on {split_name}", flush=True)


def metric_table(path):
    t = pq.read_table(path)
    return {name: t[name].to_numpy() for name in t.column_names}


def medians(path):
    data = metric_table(path)
    return {
        k: float(np.nanmedian(v))
        for k, v in data.items()
        if k == "continuum_rmse" or k.endswith("_abs_error")
    }


def select_for_confirmation(root, labels):
    metrics = {
        dim: medians(root / "evaluation" / f"validation-{label}.parquet")
        for dim, label in labels.items()
    }
    best = {
        name: min(result[name] for result in metrics.values())
        for name in next(iter(metrics.values()))
    }
    ratios = {
        dim: {name: value / best[name] for name, value in result.items()}
        for dim, result in metrics.items()
    }
    best_joint = min(metrics, key=lambda dim: np.mean(list(ratios[dim].values())))
    within = [dim for dim, result in ratios.items() if max(result.values()) <= 1.05]
    candidate = (
        min(within)
        if within
        else min(metrics, key=lambda dim: max(ratios[dim].values()))
    )
    alternative = (
        best_joint
        if best_joint != candidate
        else DIMENSIONS[max(0, DIMENSIONS.index(candidate) - 1)]
    )
    if alternative == candidate:
        alternative = DIMENSIONS[1]
    write_json(
        root / "dimension_selection.json",
        {
            "rule": "Smallest dimension within 5% of the per-metric best validation median; "
            "if none, minimize the worst relative gap. Confirm a second dimension "
            "using the mean relative gap or the next smaller dimension.",
            "candidate": candidate,
            "second": alternative,
            "joint_best": best_joint,
            "within_five_percent": within,
            "validation_medians": metrics,
            "ratios_to_best": ratios,
        },
    )
    return candidate, alternative


def summarize(root):
    valid_paths = sorted((root / "evaluation").glob("*.parquet"))
    summary = []
    for path in valid_paths:
        split, label = path.stem.split("-", maxsplit=1)
        data = metric_table(path)
        n = len(data["z"])
        for group, selection in (
            ("all", np.ones(n, dtype=bool)),
            ("bright", data["bgs_class"] == "bright"),
            ("faint", data["bgs_class"] == "faint"),
            ("z_003_007", data["z"] < 0.07),
            ("z_007_011", (data["z"] >= 0.07) & (data["z"] < 0.11)),
            ("z_011_015", data["z"] >= 0.11),
        ):
            for name, values in data.items():
                if not name.startswith("reference_") and name not in {
                    "targetid",
                    "healpix",
                    "bgs_class",
                    "z",
                }:
                    active = values[selection & np.isfinite(values)]
                    if len(active):
                        summary.append(
                            {
                                "split": split,
                                "model": label,
                                "group": group,
                                "metric": name,
                                "n": len(active),
                                "median": float(np.median(active)),
                                "p90": float(np.quantile(active, 0.90)),
                            }
                        )
        for feature, minimum in STRONG_EW.items():
            name = f"{feature}_abs_error"
            values = data[name]
            active = values[
                (data[f"reference_{feature}"] >= minimum) & np.isfinite(values)
            ]
            if len(active):
                summary.append(
                    {
                        "split": split,
                        "model": label,
                        "group": f"strong_{feature}",
                        "metric": name,
                        "n": len(active),
                        "median": float(np.median(active)),
                        "p90": float(np.quantile(active, 0.90)),
                    }
                )
    path = root / "comparison.csv"
    with path.with_suffix(".tmp").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    path.with_suffix(".tmp").replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS GPU unavailable")
    torch.set_num_threads(1)
    root = args.root
    (root / "evaluation").mkdir(exist_ok=True)
    config = {
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "dimensions": DIMENSIONS,
        "seed": SEED,
        "extra_seeds": EXTRA_SEEDS,
    }
    config_path = root / "experiment.json"
    if config_path.is_file() and json.dumps(
        json.loads(config_path.read_text())
    ) != json.dumps(config):
        raise ValueError(
            "Experiment configuration changed; use another output directory"
        )
    write_json(config_path, config)
    rows = metric_table(root / "splits.parquet")
    split = {
        name: np.flatnonzero(rows["split"] == name)
        for name in ("train", "validation", "test")
    }
    arrays = {
        key: np.load(root / "cache" / f"{key}.npy", mmap_mode="r", allow_pickle=False)
        for key in ("flux", "ivar", "valid")
    }
    diagnostic = Diagnostics(
        np.load(root / "wavelength_angstrom.npy", allow_pickle=False)
    )

    def score_model(label, dimension, partition):
        model = SpectralVAE(dimension).to(DEVICE).eval()
        model.load_state_dict(
            torch.load(
                root / "models" / label / "weights.pt",
                map_location=DEVICE,
                weights_only=True,
            )
        )
        evaluate(
            root,
            label,
            arrays,
            split[partition],
            partition,
            rows,
            diagnostic,
            lambda x, mask: model(x, mask)[0],
        )

    labels = {}
    for dimension in DIMENSIONS:
        label = train_model(
            root, arrays, split, dimension, SEED, args.epochs, args.batch_size
        )
        labels[dimension] = label
        score_model(label, dimension, "validation")
    confirmation = select_for_confirmation(root, labels)
    for dimension in confirmation:
        for seed in EXTRA_SEEDS:
            label = train_model(
                root, arrays, split, dimension, seed, args.epochs, args.batch_size
            )
            score_model(label, dimension, "validation")
    mean, basis = pca(root, arrays, split["train"])
    for partition in ("validation", "test"):
        evaluate(
            root,
            "mean",
            arrays,
            split[partition],
            partition,
            rows,
            diagnostic,
            lambda x, _: mean.expand_as(x),
        )
        for dimension in DIMENSIONS:
            vectors = basis[:, :dimension]
            evaluate(
                root,
                f"pca-{dimension:02d}",
                arrays,
                split[partition],
                partition,
                rows,
                diagnostic,
                lambda x, mask, vectors=vectors: (
                    ((x - mean) * mask) @ vectors @ vectors.T + mean
                ),
            )
    for dimension, label in labels.items():
        score_model(label, dimension, "test")
    for dimension in confirmation:
        for seed in EXTRA_SEEDS:
            score_model(f"vae-{dimension:02d}-{seed}", dimension, "test")
    summarize(root)
    print(f"Completed comparisons in {root / 'comparison.csv'}", flush=True)


if __name__ == "__main__":
    main()
