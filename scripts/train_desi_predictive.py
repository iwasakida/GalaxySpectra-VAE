# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "torch==2.15.0"]
# ///

"""Fit DESI Gaussian observation VAEs with a common model and true ELBO."""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from benchmark_desi_vae import N_BINS, SpectralVAE
from torch import nn
from train_desi_manifold import (
    DEVICE,
    chunks,
    metric_table,
    observations,
    save_weights,
    write_json,
)

DIMS = (3, 4, 6, 8, 16)
SEED = 20261218
LOG_2PI = math.log(2 * math.pi)


class PredictiveVAE(SpectralVAE):
    def __init__(self, dimension):
        super().__init__(dimension)
        self.encoder[0] = nn.Conv1d(3, 8, kernel_size=8, stride=4, padding=2)
        self.log_extra_variance = nn.Parameter(torch.full((32,), math.log(0.04)))

    def encode_observed(self, flux, ivar, valid):
        inputs = torch.stack((flux, torch.log1p(ivar) / 3, valid.to(flux.dtype)), dim=1)
        mean, logvar = self.posterior(self.encoder(inputs)).chunk(2, dim=1)
        return mean, logvar.clamp(-16, 6)

    def observation_variance(self, ivar):
        extra = (
            self.log_extra_variance.clamp(-14, 4).exp().repeat_interleave(N_BINS // 32)
        )
        return ivar.clamp_min(1e-12).reciprocal() + extra

    def decode(self, z):
        return self.decoder(z).squeeze(1)


def gaussian_log_probability(flux, prediction, variance, valid):
    terms = (flux - prediction).square() / variance + variance.log() + LOG_2PI
    return -0.5 * terms.masked_fill(~valid, 0).sum(-1)


def objective(model, flux, ivar, valid):
    mean, logvar = model.encode_observed(flux, ivar, valid)
    z = mean + (0.5 * logvar).exp() * torch.randn_like(mean)
    log_like = gaussian_log_probability(
        flux, model.decode(z), model.observation_variance(ivar), valid
    )
    kl = (mean.square() + logvar.exp() - 1 - logvar).sum(-1) * 0.5
    return torch.stack(((-log_like + kl).mean(), -log_like.mean(), kl.mean())) / N_BINS


def epoch(model, arrays, index, batch_size, optimizer=None, epoch_seed=None):
    train = optimizer is not None
    model.train(train)
    torch.manual_seed(SEED + 100_000 if not train else epoch_seed)
    sums = torch.zeros(3, device=DEVICE)
    start = time.perf_counter()
    with torch.set_grad_enabled(train):
        for points in chunks(index, batch_size, epoch_seed if train else None):
            flux, ivar, valid = observations(arrays, points)
            if train:
                optimizer.zero_grad(set_to_none=True)
            values = objective(model, flux, ivar, valid)
            if train:
                values[0].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                optimizer.step()
            sums += values.detach() * len(points)
    result = sums.cpu().numpy() / len(index)
    if not np.isfinite(result).all():
        raise ValueError("Non-finite Gaussian ELBO")
    return {
        "seconds": time.perf_counter() - start,
        **dict(
            zip(
                ("negative_elbo_per_grid_bin", "nll_per_grid_bin", "kl_per_grid_bin"),
                map(float, result),
            )
        ),
    }


def experiment(root, source, dimensions, seed, epochs, batch_size):
    split = metric_table(source / "splits.parquet")["split"]
    train, val = (np.flatnonzero(split == name) for name in ("train", "validation"))
    arrays = {
        key: np.load(source / "cache" / f"{key}.npy", mmap_mode="r", allow_pickle=False)
        for key in ("flux", "ivar", "valid")
    }
    for d in dimensions:
        folder = root / "models" / f"vae-{d:02d}-{seed}"
        folder.mkdir(parents=True, exist_ok=True)
        config_path = folder / "config.json"
        config = {
            "dimension": d,
            "seed": seed,
            "epochs": epochs,
            "batch_size": batch_size,
        }
        if config_path.is_file() and json.loads(config_path.read_text()) != config:
            raise ValueError(f"Configuration changed for {folder}")
        write_json(config_path, config)
        finished = folder / "history.json"
        if finished.is_file():
            continue
        torch.manual_seed(seed)
        model = PredictiveVAE(d).to(DEVICE)
        optim = torch.optim.AdamW(model.parameters(), lr=0.001)
        checkpoint = folder / "resume.pt"
        history = []
        best = float("inf")
        best_epoch = 0
        if checkpoint.is_file():
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            model.load_state_dict(state["weights"])
            optim.load_state_dict(state["optimizer"])
            history, best, best_epoch = (
                state["history"],
                state["best"],
                state["best_epoch"],
            )
        for i in range(len(history) + 1, epochs + 1):
            train_values = epoch(model, arrays, train, batch_size, optim, seed + i)
            val_values = epoch(model, arrays, val, batch_size)
            history.append(
                {"epoch": i, "train": train_values, "validation": val_values}
            )
            metric = val_values["negative_elbo_per_grid_bin"]
            if metric < best:
                best, best_epoch = metric, i
                save_weights(folder / "weights.pt", model.state_dict())
            save_weights(
                checkpoint,
                {
                    "weights": model.state_dict(),
                    "optimizer": optim.state_dict(),
                    "history": history,
                    "best": best,
                    "best_epoch": best_epoch,
                },
            )
            print(
                f"{folder.name} epoch {i}/{epochs} validation NELBO/bin "
                f"{metric:.5f}; KL/bin {val_values['kl_per_grid_bin']:.5f}; "
                f"{train_values['seconds']:.1f}s train",
                flush=True,
            )
        write_json(
            finished,
            {
                **config,
                "best_epoch": best_epoch,
                "parameters": sum(p.numel() for p in model.parameters()),
                "history": history,
            },
        )
        checkpoint.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--dimensions", nargs="+", type=int, default=DIMS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS needed for the full-data training run")
    torch.set_num_threads(1)
    experiment(
        args.root, args.source, args.dimensions, args.seed, args.epochs, args.batch_size
    )


if __name__ == "__main__":
    main()
