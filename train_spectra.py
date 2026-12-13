# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.5.5", "torch==2.15.0"]
# ///

"""Train a spectral VAE or a VAE conditioned on one numerical property."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from Model import Spectra_CVAE, Spectra_VAE
from Model_train import KL_Loss


class SpectraDataset(Dataset):
    def __init__(self, spectra_path, condition_path=None):
        self.spectra = np.load(spectra_path, mmap_mode="r", allow_pickle=False)
        if (
            self.spectra.ndim != 2
            or self.spectra.shape[1] != 4000
            or not len(self.spectra)
        ):
            raise ValueError(f"{spectra_path}: expected a nonempty (N, 4000) array")
        if self.spectra.dtype.kind not in "fiu":
            raise ValueError(f"{spectra_path}: spectra must contain real numbers")
        self.condition = None
        if condition_path is not None:
            condition = np.load(condition_path, allow_pickle=False)
            n = len(self.spectra)
            if condition.shape not in {(n,), (n, 1)}:
                raise ValueError(
                    f"{condition_path}: expected a ({n},) or ({n}, 1) array"
                )
            if condition.dtype.kind not in "fiu":
                raise ValueError(
                    f"{condition_path}: condition must contain real numbers"
                )
            self.condition = condition.astype(np.float32).reshape(n, 1)
            if not np.isfinite(self.condition).all():
                raise ValueError(
                    f"{condition_path}: condition contains NaN or infinity"
                )

    def __len__(self):
        return len(self.spectra)

    def __getitem__(self, index):
        spectra = np.array(self.spectra[index], dtype=np.float32)
        return (
            (spectra,) if self.condition is None else (spectra, self.condition[index])
        )


def run_epoch(model, loader, device, alpha, beta, optimizer=None):
    training = optimizer is not None
    model.train(training)
    totals = np.zeros(3)
    with torch.set_grad_enabled(training):
        for batch_number, batch in enumerate(loader, start=1):
            inputs = tuple(tensor.to(device) for tensor in batch)
            if training:
                optimizer.zero_grad(set_to_none=True)
            reconstruction, mean, log_var, _ = model(*inputs)
            mse = F.mse_loss(reconstruction, inputs[0])
            kl = KL_Loss(mean, log_var)
            loss = alpha * mse + beta * kl
            if not torch.isfinite(loss):
                stage = "training" if training else "validation"
                raise ValueError(
                    f"Non-finite {stage} loss at batch {batch_number}. Check the inputs."
                )
            if training:
                loss.backward()
                optimizer.step()
            totals += len(inputs[0]) * np.array([loss.item(), mse.item(), kl.item()])
    return totals / len(loader.dataset)


def parse_args(require_condition=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train", type=Path, required=True, help="training spectra .npy"
    )
    parser.add_argument(
        "--validation", type=Path, required=True, help="validation spectra .npy"
    )
    parser.add_argument("--train-condition", type=Path)
    parser.add_argument("--validation-condition", type=Path)
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="directory for a new run"
    )
    parser.add_argument(
        "--init-weights", type=Path, help="optional Model.py state_dict"
    )
    parser.add_argument("--latent-dim", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--alpha", type=float, default=1e3)
    parser.add_argument("--beta", type=float, default=1e-1)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument(
        "--device", choices=["auto", "cpu", "cuda", "mps"], default="auto"
    )
    args = parser.parse_args()
    if (args.train_condition is None) != (args.validation_condition is None):
        parser.error("provide both condition arrays for CVAE or omit both for VAE")
    if require_condition is True and args.train_condition is None:
        parser.error("CVAE requires --train-condition and --validation-condition")
    if require_condition is False and args.train_condition is not None:
        parser.error(
            "use 3-1-train-CVAE.py or train_spectra.py for conditional training"
        )
    for name in ("latent_dim", "batch_size", "epochs", "patience"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    if not np.isfinite([args.lr, args.alpha, args.beta]).all() or not (
        args.lr > 0 and args.alpha > 0 and args.beta >= 0
    ):
        parser.error(
            "--lr and --alpha must be finite and positive, --beta finite and nonnegative"
        )
    if args.train.resolve() == args.validation.resolve():
        parser.error("use separate arrays for training and validation")
    return args


def main(require_condition=None):
    args = parse_args(require_condition)
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    torch.manual_seed(args.seed)

    training = SpectraDataset(args.train, args.train_condition)
    validation = SpectraDataset(args.validation, args.validation_condition)
    loader = DataLoader(training, batch_size=args.batch_size, shuffle=True)
    validation_loader = DataLoader(validation, batch_size=args.batch_size)

    conditional = args.train_condition is not None
    model = (
        Spectra_CVAE(args.latent_dim, n_class=1)
        if conditional
        else Spectra_VAE(args.latent_dim)
    ).to(device)
    if args.init_weights is not None:
        model.load_state_dict(
            torch.load(args.init_weights, map_location="cpu", weights_only=True)
        )
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, amsgrad=True)

    args.output_dir.mkdir(parents=True, exist_ok=False)
    config = dict(
        vars(args),
        model="CVAE" if conditional else "VAE",
        device=device_name,
        n_train=len(training),
        n_validation=len(validation),
        torch_version=torch.__version__,
    )
    (args.output_dir / "config.json").write_text(
        json.dumps(config, indent=2, default=str) + "\n"
    )
    print(
        f"{config['model']} on {device}: {len(training):,} training, {len(validation):,} validation"
    )

    best_loss = float("inf")
    best_epoch = 0
    with (args.output_dir / "history.csv").open("w", newline="") as history:
        writer = csv.writer(history)
        writer.writerow(
            [
                "epoch",
                "train_loss",
                "train_mse",
                "train_kl",
                "validation_loss",
                "validation_mse",
                "validation_kl",
            ]
        )
        for epoch in range(1, args.epochs + 1):
            train_metrics = run_epoch(
                model, loader, device, args.alpha, args.beta, optimizer
            )
            val_metrics = run_epoch(
                model, validation_loader, device, args.alpha, args.beta
            )
            if val_metrics[0] < best_loss:
                best_loss, best_epoch = val_metrics[0], epoch
                checkpoint = args.output_dir / "best.pth"
                temporary = checkpoint.with_suffix(".tmp")
                torch.save(model.state_dict(), temporary)
                temporary.replace(checkpoint)
            writer.writerow([epoch, *train_metrics, *val_metrics])
            history.flush()
            print(
                f"{epoch}: train={train_metrics[0]:.6g} validation={val_metrics[0]:.6g}"
            )
            if epoch - best_epoch >= args.patience:
                break
    print(f"Best epoch: {best_epoch} (validation loss {best_loss:.6g})")


if __name__ == "__main__":
    main()
