# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "torch==2.15.0"]
# ///

"""Benchmark one epoch of a masked 4096-bin VAE on a balanced DESI sample."""

import argparse
import csv
import hashlib
import json
import resource
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torch import nn

N_BINS = 4096
SEED = 20261215
BETA = 0.001


class SpectralVAE(nn.Module):
    def __init__(self, latent_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(2, 8, kernel_size=8, stride=4, padding=2),
            nn.SiLU(),
            nn.Conv1d(8, 16, kernel_size=8, stride=4, padding=2),
            nn.SiLU(),
            nn.Conv1d(16, 24, kernel_size=8, stride=4, padding=2),
            nn.SiLU(),
            nn.Flatten(),
            nn.Linear(24 * 64, 128),
            nn.SiLU(),
        )
        self.posterior = nn.Linear(128, 2 * latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 24 * 64),
            nn.SiLU(),
            nn.Unflatten(1, (24, 64)),
            nn.ConvTranspose1d(24, 16, kernel_size=8, stride=4, padding=2),
            nn.SiLU(),
            nn.ConvTranspose1d(16, 8, kernel_size=8, stride=4, padding=2),
            nn.SiLU(),
            nn.ConvTranspose1d(8, 1, kernel_size=8, stride=4, padding=2),
        )

    def encode(self, flux, valid):
        encoded = self.encoder(torch.stack((flux, valid.to(flux.dtype)), dim=1))
        mean, log_variance = self.posterior(encoded).chunk(2, dim=1)
        return mean, log_variance.clamp(-12, 8)

    def forward(self, flux, valid):
        mean, log_variance = self.encode(flux, valid)
        latent = mean
        if self.training:
            latent = mean + torch.randn_like(mean) * (0.5 * log_variance).exp()
        return self.decoder(latent).squeeze(1), mean, log_variance


def choose_rows(root, per_class):
    table = pq.read_table(
        root / "objects.parquet",
        columns=["targetid", "bgs_class", "shard", "shard_row"],
    )
    candidates = defaultdict(list)
    for row in table.to_pylist():
        candidates[row["bgs_class"]].append(row)
    selected = []
    for name in ("bright", "faint"):
        ranked = sorted(
            candidates[name],
            key=lambda row: hashlib.blake2b(
                f"{SEED}:{row['targetid']}".encode(), digest_size=8
            ).digest(),
        )
        if len(ranked) < per_class:
            raise ValueError(f"Insufficient {name} targets")
        for i, row in enumerate(ranked[:per_class]):
            selected.append(
                dict(row, split="validation" if i < per_class // 10 else "train")
            )
    if len({row["targetid"] for row in selected}) != len(selected):
        raise ValueError("Duplicate TARGETIDs in the benchmark")
    return selected


def load_spectra(root, selected, cache):
    arrays = {
        key: np.lib.format.open_memmap(
            cache / f"{key}.npy", mode="w+", dtype=dtype, shape=(len(selected), N_BINS)
        )
        for key, dtype in (
            ("flux", np.float32),
            ("ivar", np.float32),
            ("valid", np.bool_),
        )
    }
    by_shard = defaultdict(list)
    for index, row in enumerate(selected):
        by_shard[row["shard"]].append((index, row))
    for n, (name, rows) in enumerate(sorted(by_shard.items()), start=1):
        index = [i for i, _ in rows]
        position = [row["shard_row"] for _, row in rows]
        with np.load(root / "spectra" / name, allow_pickle=False) as data:
            if not np.array_equal(
                data["targetid"][position], [row["targetid"] for _, row in rows]
            ):
                raise ValueError(f"Unexpected TARGETIDs in {name}")
            for key, array in arrays.items():
                array[index] = data[key][position]
        if n % 400 == 0 or n == len(by_shard):
            print(f"Read {n}/{len(by_shard)} shards", flush=True)
    for array in arrays.values():
        array.flush()
    return arrays


class MetalMemory:
    def __init__(self):
        self.tensor_bytes = 0
        self.driver_bytes = 0

    def sample(self):
        self.tensor_bytes = max(self.tensor_bytes, torch.mps.current_allocated_memory())
        self.driver_bytes = max(self.driver_bytes, torch.mps.driver_allocated_memory())


def run_epoch(model, arrays, order, batch_size, memory, optimizer=None):
    training = optimizer is not None
    model.train(training)
    totals = np.zeros(3)
    started = time.perf_counter()
    with torch.set_grad_enabled(training):
        for start in range(0, len(order), batch_size):
            indices = order[start : start + batch_size]
            flux, ivar, valid = (
                torch.from_numpy(arrays[name][indices]).to("mps")
                for name in ("flux", "ivar", "valid")
            )
            if training:
                optimizer.zero_grad(set_to_none=True)
            reconstruction, mean, log_variance = model(flux, valid)
            weights = ivar.masked_fill(~valid, 0)
            mse = (
                ((reconstruction - flux).square() * weights).sum(dim=1)
                / weights.sum(dim=1)
            ).mean()
            kl = (
                0.5
                * (mean.square() + log_variance.exp() - 1 - log_variance)
                .sum(dim=1)
                .mean()
            )
            loss = mse + BETA * kl
            memory.sample()
            if training:
                loss.backward()
                optimizer.step()
                memory.sample()
            values = torch.stack((loss, mse, kl)).detach().cpu().numpy()
            if not np.isfinite(values).all():
                raise ValueError(f"Non-finite objective at row {start}")
            totals += len(indices) * values
            if training and (start // batch_size + 1) % 50 == 0:
                print(
                    f"Trained on {min(start + batch_size, len(order))}/{len(order)} spectra",
                    flush=True,
                )
    torch.mps.synchronize()
    return dict(
        seconds=time.perf_counter() - started,
        count=len(order),
        **dict(zip(("loss", "weighted_mse", "kl"), totals / len(order))),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--batch-size", default=64, type=int)
    parser.add_argument("--per-class", default=10_000, type=int)
    parser.add_argument("--latent-dim", default=8, type=int)
    args = parser.parse_args()
    if args.batch_size < 1 or args.per_class < 10 or args.latent_dim < 1:
        parser.error(
            "batch size and latent dimension must be positive, and each class needs at least 10 rows"
        )
    if not torch.backends.mps.is_available():
        raise RuntimeError("This benchmark requires an available PyTorch MPS device")
    if np.load(args.data / "wavelength_angstrom.npy", allow_pickle=False).shape != (
        N_BINS,
    ):
        raise ValueError(f"Expected a {N_BINS}-bin dataset")
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)

    args.output.mkdir(parents=True, exist_ok=False)
    prep_started = time.perf_counter()
    rows = choose_rows(args.data, args.per_class)
    with (args.output / "sample.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    train = np.array([i for i, row in enumerate(rows) if row["split"] == "train"])
    validation = np.array(
        [i for i, row in enumerate(rows) if row["split"] == "validation"]
    )
    with tempfile.TemporaryDirectory(
        prefix="benchmark-cache-", dir=args.output
    ) as cache:
        arrays = load_spectra(args.data, rows, Path(cache))
        preprocessing_seconds = time.perf_counter() - prep_started
        device = torch.device("mps")
        model = SpectralVAE(args.latent_dim).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        memory = MetalMemory()
        before = run_epoch(model, arrays, validation, args.batch_size, memory)
        print(
            f"Initial validation weighted MSE: {before['weighted_mse']:.6g}", flush=True
        )
        model.train()
        training = run_epoch(
            model, arrays, rng.permutation(train), args.batch_size, memory, optimizer
        )
        after = run_epoch(model, arrays, validation, args.batch_size, memory)
        torch.save(model.state_dict(), args.output / "weights.pt")
        result = {
            "device": str(device),
            "torch": torch.__version__,
            "seed": SEED,
            "batch_size": args.batch_size,
            "latent_dim": args.latent_dim,
            "trainable_parameters": sum(
                p.numel() for p in model.parameters() if p.requires_grad
            ),
            "preparation_seconds": preprocessing_seconds,
            "validation_before": before,
            "training": training,
            "validation_after": after,
            "peak_sampled_mps_tensor_bytes": memory.tensor_bytes,
            "peak_sampled_mps_driver_bytes": memory.driver_bytes,
            "peak_process_rss_bytes": resource.getrusage(
                resource.RUSAGE_SELF
            ).ru_maxrss,
            "beta": BETA,
        }
        path = args.output / "metrics.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(result, indent=2) + "\n")
        temporary.replace(path)
        print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
