# /// script
# requires-python = ">=3.14"
# dependencies = [
#   "matplotlib==3.11.2", "numpy==2.5.5", "pyarrow==26.0.1",
#   "scikit-learn==1.10.0", "torch==2.15.0",
# ]
# ///

"""Compare pointwise diffusion geometry in DESI spectra and frozen VAE coordinates."""

import argparse
import csv
import json
import time
from pathlib import Path

import matplotlib
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from attribute_desi_latent import fill_reference, read_observations
from desi_mdg_geometry import orthonormal_rows, principal_similarity, tangent_geometry
from encode_desi_interpretation import SEEDS, load_models
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits
from train_desi_manifold import BANDS as LINE_WINDOWS
from train_desi_manifold import DEVICE

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

DRAW_SEED = 20261225
COLORS = ("#007487", "#ae5300")
MIN_VALID = 4076
MIN_SNR = 4.0
BANDS = ("Dn4000", "Halpha_NII", "OIII", "OII")


def read_sample(root, size, rng):
    pc_columns = [f"pc{i}_{seed}" for seed in SEEDS for i in range(1, 7)]
    table = pq.read_table(
        root / "latent_coordinates.parquet",
        columns=[
            "targetid",
            "bgs_class",
            "z",
            "healpix",
            "continuum_snr",
            "valid_bins",
            "observed_dn4000",
            "shard",
            "shard_row",
            *pc_columns,
        ],
        filters=[
            ("split", "=", "test"),
            ("valid_bins", ">=", MIN_VALID),
            ("continuum_snr", ">=", MIN_SNR),
        ],
    )
    if len(table) < size:
        raise ValueError(f"Only {len(table)} spectra pass quality cuts")
    index = np.sort(rng.choice(len(table), size=size, replace=False))
    table = table.take(index)
    rows = {name: table[name].to_numpy() for name in table.column_names}
    if len(np.unique(rows["targetid"])) != len(table):
        raise ValueError("Unexpected duplicate TARGETID")
    return rows


def match_groups(rows):
    """Match weak and strong break anchors within class and z/SNR calipers."""
    dn, z = rows["observed_dn4000"], rows["z"]
    log_snr = np.log(rows["continuum_snr"].astype(np.float64))
    paired = []
    for name in ("bright", "faint"):
        group = rows["bgs_class"] == name
        weak, strong = (
            np.flatnonzero(group & (dn < 1.45)),
            np.flatnonzero(group & (dn > 1.65)),
        )
        dz = abs(z[weak, None] - z[strong]) / 0.015
        ds = abs(log_snr[weak, None] - log_snr[strong]) / np.log(1.25)
        allowed = (dz <= 1) & (ds <= 1)
        i, j = linear_sum_assignment(np.where(allowed, dz**2 + ds**2, 1e6))
        keep = allowed[i, j]
        paired.extend(zip(weak[i[keep]], strong[j[keep]], strict=True))
    pairs = np.asarray(paired)
    if len(pairs) < 40 or len(np.unique(pairs)) != pairs.size:
        raise ValueError("Insufficient or non-unique matched pairs")
    return pairs


def spectrum_views(data, wave, rng):
    flux, ivar, valid = (data[key] for key in ("flux", "ivar", "valid"))
    variance = np.divide(3, ivar, out=np.zeros_like(ivar), where=valid)
    disturbed = flux + np.sqrt(variance) * rng.standard_normal(
        flux.shape, dtype=np.float32
    )
    band = (wave >= 5400) & (wave <= 5600)
    scale = np.nanmedian(np.where(valid[:, band], disturbed[:, band], np.nan), axis=1)
    if not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Noise injection invalidated the continuum normalization")
    disturbed = (disturbed / scale[:, None]).astype(np.float32)
    ivar_noisy = (ivar * (scale[:, None] ** 2 / 4)).astype(np.float32)
    return (
        fill_reference(data),
        fill_reference({"flux": disturbed, "valid": valid}),
        disturbed,
        ivar_noisy,
    )


def block_mean(x, factor):
    return x.reshape(*x.shape[:-1], -1, factor).mean(axis=-1)


def pca_transform(root):
    with np.load(root / "latent_pca.npz", allow_pickle=False) as p:
        return {
            seed: tuple(
                p[f"{name}_{seed}"].astype(np.float32)
                for name in ("center", "basis", "variance")
            )
            for seed in SEEDS
        }


@torch.inference_mode()
def encode_noise(model, data, flux, ivar, transform):
    center, basis, variance = transform
    basis = basis / np.sqrt(variance)
    clean_pcs, noisy_pcs = [], []
    for lo in range(0, len(flux), 256):
        idx = slice(lo, lo + 256)
        mask = torch.from_numpy(data["valid"][idx]).to(DEVICE)
        for f, iv, result in (
            (data["flux"], data["ivar"], clean_pcs),
            (flux, ivar, noisy_pcs),
        ):
            f = np.where(data["valid"][idx], f[idx], 0).astype(np.float32)
            mean, _ = model.encode_observed(
                torch.from_numpy(f).to(DEVICE),
                torch.from_numpy(iv[idx]).to(DEVICE),
                mask,
            )
            result.append((mean.cpu().numpy() - center) @ basis)
    return np.concatenate(clean_pcs), np.concatenate(noisy_pcs)


@torch.inference_mode()
def decode_directions(model, coords, tangent, transform):
    center, basis, variance = transform
    inv_transform = (basis * np.sqrt(variance)).T
    eps = 0.04
    flux_basis = []
    for start in range(0, len(coords), 128):
        idx = slice(start, start + 128)
        center_points = coords[idx, None, :]
        shift = eps * tangent[idx, :2]
        latent = (
            np.stack((center_points + shift, center_points - shift)) @ inv_transform
            + center
        )
        out = (
            model.decode(
                torch.from_numpy(
                    latent.astype(np.float32).reshape(-1, coords.shape[-1])
                ).to(DEVICE)
            )
            .cpu()
            .numpy()
            .reshape(2, len(center_points), 2, -1)
        )
        flux_basis.append(block_mean((out[0] - out[1]) / (2 * eps), 8))
    return orthonormal_rows(np.concatenate(flux_basis).astype(np.float64))


def spectral_templates(wave):
    def mask(bounds):
        return (wave >= bounds[0]) & (wave < bounds[1])

    def contrast(positive, negatives):
        v = mask(positive).astype(float)
        v /= v.sum()
        for region in negatives:
            m = mask(region)
            v[m] -= 1 / (len(negatives) * m.sum())
        return v / np.linalg.norm(v)

    return np.stack(
        [
            contrast((4000, 4100), [(3850, 3950)]),
            *[
                contrast(
                    LINE_WINDOWS[name][1],
                    [LINE_WINDOWS[name][0], LINE_WINDOWS[name][2]],
                )
                for name in ("halpha_nii", "oiii5007", "oii")
            ],
        ]
    )


def projected_templates(bases, templates):
    components = bases @ templates.T
    energy = np.square(components).sum(axis=1)
    projections = components.swapaxes(1, 2) @ bases
    return energy, projections


def quantiles(values):
    return np.quantile(values, [0.16, 0.50, 0.84], axis=0)


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def benchmark():
    rng = np.random.default_rng(87)
    records = []
    for d in (1, 2, 5):
        u = rng.normal(size=(1200, d + 1))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        rotation = np.linalg.qr(rng.normal(size=(12, d + 1)))[0]
        x = u @ rotation.T
        truth = np.linalg.svd(u[:, None, :], full_matrices=True)[2][:, 1:] @ rotation.T
        rank = min(d, 3)
        for noise in (0.0, 0.025, 0.06):
            g = tangent_geometry(x + rng.normal(0, noise, x.shape), tangent_rank=rank)
            cross = g.tangent @ truth.swapaxes(-1, -2)
            similarity = np.square(cross).sum(axis=(-1, -2)) / rank
            summary = {
                "true_dimension": d,
                "noise_sd": noise,
                "n": len(u),
                "tangent_rank": rank,
                "median_dimension": float(np.median(g.dimension)),
                "exact_dimension_fraction": float((g.dimension == d).mean()),
                "median_nonzero_gap_dimension": float(
                    np.median(g.nonzero_gap_dimension)
                ),
                "median_truth_tangent_overlap": float(np.median(similarity)),
            }
            records.append(summary)
            if (
                d <= 2
                and noise == 0
                and (
                    summary["median_dimension"] != d
                    or summary["median_truth_tangent_overlap"] < 0.85
                )
            ):
                raise ValueError(f"Failed clean sphere check: {summary}")
    return records


def plot_main(path, dims, metrics, pairs, energy, profiles, wave):
    fig, axes = plt.subplots(2, 2, figsize=(11.7, 7.6), layout="constrained")
    ax = axes[0, 0]
    labels = {
        "Flux direct": "Flux · direct",
        "Flux 512": "Flux · bandlimited",
        "VAE 1 direct": "VAE 1 · direct",
        "VAE 1": "VAE 1 · bandlimited",
        "VAE 2 direct": "VAE 2 · direct",
        "VAE 2": "VAE 2 · bandlimited",
    }
    display = ("Flux direct", "Flux 512", "VAE 1", "VAE 2")
    y = np.arange(len(display))[::-1]
    for pos, name in zip(y, display, strict=True):
        for j, suffix in enumerate(("", " noisy")):
            fraction = (dims[name + suffix] == 0).mean()
            center = pos + (0.12 if j == 0 else -0.12)
            ax.plot(
                fraction,
                center,
                color=COLORS[j],
                marker=("o", "s")[j],
                label=("Observed", "S/N halved")[j] if pos == y[0] else None,
            )
    ax.set_yticks(y, [labels[key] for key in display])
    ax.set_xlim(0, 1.04)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0))
    ax.set_xlabel("Fraction of galaxies assigned dimension 0")
    ax.legend(frameon=False, fontsize=9)
    ax.set_title(
        "A  Failure of the integer dimension rule", loc="left", fontweight="bold"
    )

    ax = axes[0, 1]
    display = tuple(labels)
    y = np.arange(len(display))[::-1]
    for pos, name in zip(y, display, strict=True):
        for j in range(2):
            q = quantiles(metrics[f"{name} noise overlap"][pairs[:, j]])
            center = pos + (0.15 if j == 0 else -0.15)
            ax.errorbar(
                q[1],
                center,
                xerr=[[q[1] - q[0]], [q[2] - q[1]]],
                color=COLORS[j],
                marker=("o", "s")[j],
                lw=1.7,
                capsize=3,
                label=("Weak break", "Strong break")[j] if pos == y[0] else None,
            )
    ax.set_yticks(y, [labels[key] for key in display])
    ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel("Top-two tangent overlap after halving S/N")
    ax.legend(frameon=False, fontsize=9)
    ax.set_title(
        "B  Tangent stability in matched galaxies", loc="left", fontweight="bold"
    )

    ax = axes[1, 0]
    labels = ("4000 Å break", "Hα + [N II]", "[O III]", "[O II]")
    for j in range(2):
        q = quantiles(energy[pairs[:, j]])
        yline = np.arange(len(labels))[::-1] + (0.13 if j == 0 else -0.13)
        ax.errorbar(
            q[1],
            yline,
            xerr=[q[1] - q[0], q[2] - q[1]],
            fmt=("o", "s")[j],
            color=COLORS[j],
            capsize=3,
            label=("Weak break", "Strong break")[j],
        )
    ax.set_yticks(np.arange(len(labels))[::-1], labels)
    ax.set_xlim(left=0)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Template energy within top-two direct flux tangents")
    ax.legend(frameon=False, fontsize=9)
    ax.set_title(
        "C  Spectral features in the flux tangent", loc="left", fontweight="bold"
    )

    ax = axes[1, 1]
    for j in range(2):
        q = quantiles(profiles[pairs[:, j], 1])
        ax.plot(
            wave,
            q[1],
            color=COLORS[j],
            lw=1.4,
            ls=("-", "--")[j],
            label=("Weak break", "Strong break")[j],
        )
        ax.fill_between(wave, q[0], q[2], color=COLORS[j], alpha=0.15, lw=0)
    for w in (3728, 4000, 4862, 5008, 6565, 6725):
        ax.axvline(w, color="#9aa4ac", lw=0.6, ls=":")
    ax.axhline(0, color="#7b868d", lw=0.6)
    ax.set_xlim(3650, 7300)
    ax.set_xlabel("Rest-frame wavelength (Å)")
    ax.set_ylabel("Projected contrast (unitless)")
    ax.set_title("D  Tangent response to Hα + [N II]", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=9)

    for ax in axes.flat:
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="x", color="#edf0f1", lw=0.6)
        ax.set_axisbelow(True)
    for ext in ("pdf", "png"):
        fig.savefig(path / f"desi_mdg_results.{ext}", dpi=180)
    plt.close(fig)


def plot_sensitivity(path, results, metrics, pairs):
    fig, (ax, other) = plt.subplots(1, 2, figsize=(11.5, 4.5), layout="constrained")
    keys = (
        "Flux 512",
        "Flux direct",
        "Flux direct wider",
        "Flux 512 k96",
        "Flux 512 narrower",
        "Flux 512 wider",
        "Flux 256",
        "VAE 1",
        "VAE 2",
    )
    for i, name in enumerate(keys):
        d = results[name].dimension
        ds = results[name].nonzero_gap_dimension
        for j, value in enumerate((d, ds)):
            q = quantiles(value)
            h = len(keys) - 1 - i + (0.13 if j == 0 else -0.13)
            ax.errorbar(
                q[1],
                h,
                xerr=[[q[1] - q[0]], [q[2] - q[1]]],
                fmt=("o", "s")[j],
                capsize=3,
                color=COLORS[j],
                label=("Paper rule", "Gap restricted to d ≥ 1")[j] if i == 0 else None,
            )
    ax.set_yticks(np.arange(len(keys))[::-1], keys)
    ax.set_xlabel("Pointwise dimension")
    ax.set_title("A  Sensitivity to geometry settings", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=8)

    compare = {
        "Direct · bandwidth ×2": "Flux direct wider overlap",
        "Direct vs bandlimited": "Flux bandlimited overlap",
        "Bandlimited · 96 neighbors": "Flux k96 overlap",
        "Flux vs VAE 1 decoder": "Flux vs VAE 1 decoded overlap",
        "Flux vs VAE 2 decoder": "Flux vs VAE 2 decoded overlap",
        "VAE 1 vs VAE 2 decoders": "Decoded cross-seed overlap",
    }
    for i, (label, key) in enumerate(compare.items()):
        for j in range(2):
            q = quantiles(metrics[key][pairs[:, j]])
            h = len(compare) - 1 - i + (0.12 if j == 0 else -0.12)
            other.errorbar(
                q[1],
                h,
                xerr=[[q[1] - q[0]], [q[2] - q[1]]],
                fmt=("o", "s")[j],
                capsize=3,
                color=COLORS[j],
                label=("Weak break", "Strong break")[j] if i == 0 else None,
            )
    other.set_yticks(np.arange(len(compare))[::-1], compare)
    other.set_xlim(-0.02, 1.02)
    other.set_xlabel("Top-two tangent overlap in flux space")
    other.set_title("B  Do the same directions persist?", loc="left", fontweight="bold")
    other.legend(frameon=False, fontsize=8)
    for axis in (ax, other):
        axis.spines[["right", "top"]].set_visible(False)
    for ext in ("pdf", "png"):
        fig.savefig(path / f"desi_mdg_sensitivity.{ext}", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--interpretation", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-size", type=int, default=3600)
    args = parser.parse_args()
    if args.sample_size < 300:
        parser.error("--sample-size must be at least 300")
    args.output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(DRAW_SEED)
    torch.set_num_threads(2)

    with threadpool_limits(limits=4):
        checks = benchmark()
        write_csv(args.output / "synthetic_checks.csv", checks)
        print("Synthetic checks complete", flush=True)
        rows = read_sample(args.interpretation, args.sample_size, rng)
        pairs = match_groups(rows)
        wave = np.load(args.data / "wavelength_angstrom.npy", allow_pickle=False)
        data = read_observations(
            args.data, rows, np.arange(args.sample_size), len(wave)
        )
        flux, flux_noisy, noisy_original, ivar_noisy = spectrum_views(data, wave, rng)
        views = {
            "Flux 512": (block_mean(flux, 8), {}),
            "Flux 512 noisy": (block_mean(flux_noisy, 8), {}),
            "Flux 256": (block_mean(flux, 16), {}),
            "Flux direct": (block_mean(flux, 8), {"modes": 0}),
            "Flux direct noisy": (block_mean(flux_noisy, 8), {"modes": 0}),
            "Flux direct wider": (
                block_mean(flux, 8),
                {"modes": 0, "bandwidth_factor": 2.0},
            ),
        }
        views.update(
            {
                "Flux 512 k96": (views["Flux 512"][0], {"neighbors": 96}),
                "Flux 512 narrower": (views["Flux 512"][0], {"bandwidth_factor": 0.7}),
                "Flux 512 wider": (views["Flux 512"][0], {"bandwidth_factor": 2.0}),
            }
        )
        models = load_models(args.models)
        transform = pca_transform(args.interpretation)
        for j, (seed, model) in enumerate(zip(SEEDS, models, strict=True), 1):
            clean = np.column_stack([rows[f"pc{i}_{seed}"] for i in range(1, 7)])
            regenerated, noisy = encode_noise(
                model, data, noisy_original, ivar_noisy, transform[seed]
            )
            np.testing.assert_allclose(regenerated, clean, atol=4e-4, rtol=3e-5)
            views[f"VAE {j}"] = (clean, {})
            views[f"VAE {j} noisy"] = (noisy, {})
            views[f"VAE {j} direct"] = (clean, {"modes": 0})
            views[f"VAE {j} direct noisy"] = (noisy, {"modes": 0})

        results, metrics, decoded = {}, {}, {}
        for label, (coordinates, settings) in views.items():
            started = time.monotonic()
            g = tangent_geometry(coordinates, **settings)
            results[label] = g
            print(
                f"{label}: {time.monotonic() - started:.1f}s, "
                f"median d={np.median(g.dimension):.1f}, "
                f"median effective neighbors={np.median(g.effective_neighbors):.1f}",
                flush=True,
            )
        raw_tangent = results["Flux direct"].tangent
        for label in (
            "Flux 512",
            "Flux direct",
            "VAE 1",
            "VAE 2",
            "VAE 1 direct",
            "VAE 2 direct",
        ):
            metrics[f"{label} noise overlap"] = principal_similarity(
                results[label].tangent, results[f"{label} noisy"].tangent, 2
            )
        for label in ("narrower", "wider", "k96"):
            metrics[f"Flux {label} overlap"] = principal_similarity(
                results["Flux 512"].tangent, results[f"Flux 512 {label}"].tangent, 2
            )
        metrics["Flux direct wider overlap"] = principal_similarity(
            raw_tangent, results["Flux direct wider"].tangent, 2
        )
        metrics["Flux bandlimited overlap"] = principal_similarity(
            raw_tangent, results["Flux 512"].tangent, 2
        )
        for j, (seed, model) in enumerate(zip(SEEDS, models, strict=True), 1):
            label = f"VAE {j}"
            decoded[label] = decode_directions(
                model, views[label][0], results[label].tangent, transform[seed]
            )
            metrics[f"Flux vs {label} decoded overlap"] = principal_similarity(
                raw_tangent, decoded[label], 2
            )
        metrics["Decoded cross-seed overlap"] = principal_similarity(
            *decoded.values(), 2
        )

    wave512 = block_mean(wave, 8)
    templates = spectral_templates(wave512)
    energy, profiles = projected_templates(raw_tangent[:, :2], templates)
    energy_wide, _ = projected_templates(
        results["Flux direct wider"].tangent[:, :2], templates
    )
    energy_noisy, _ = projected_templates(
        results["Flux direct noisy"].tangent[:, :2], templates
    )
    dims = {label: g.dimension for label, g in results.items()}
    dim_summary = []
    cohort = {
        "all": np.arange(args.sample_size),
        "weak matched": pairs[:, 0],
        "strong matched": pairs[:, 1],
    }
    for label, g in results.items():
        for group, indices in cohort.items():
            q = quantiles(g.dimension[indices])
            dim_summary.append(
                {
                    "representation": label,
                    "population": group,
                    "n": len(indices),
                    "p16": q[0],
                    "median": q[1],
                    "p84": q[2],
                    "zero_fraction": (g.dimension[indices] == 0).mean(),
                    "median_nonzero_gap": np.median(g.nonzero_gap_dimension[indices]),
                    "median_effective_neighbors": np.median(
                        g.effective_neighbors[indices]
                    ),
                    "epsilon": g.epsilon,
                }
            )
    write_csv(args.output / "pointwise_dimension_summary.csv", dim_summary)
    stats = []
    for label, values in {
        **metrics,
        **{name: energy[:, i] for i, name in enumerate(BANDS)},
        **{f"{name} wider": energy_wide[:, i] for i, name in enumerate(BANDS)},
        **{f"{name} noisy": energy_noisy[:, i] for i, name in enumerate(BANDS)},
    }.items():
        for group, idx in cohort.items():
            q = quantiles(values[idx])
            stats.append(
                {
                    "metric": label,
                    "population": group,
                    "n": len(idx),
                    "p16": q[0],
                    "median": q[1],
                    "p84": q[2],
                }
            )
    write_csv(args.output / "tangent_summary.csv", stats)
    pair_rows = {
        f"{label}_{key}": rows[key][pairs[:, j]]
        for j, label in enumerate(("weak", "strong"))
        for key in (
            "targetid",
            "bgs_class",
            "z",
            "healpix",
            "continuum_snr",
            "observed_dn4000",
        )
    }
    pq.write_table(pa.table(pair_rows), args.output / "matched_anchors.parquet")
    sample = {
        k: rows[k]
        for k in (
            "targetid",
            "healpix",
            "bgs_class",
            "z",
            "valid_bins",
            "continuum_snr",
            "observed_dn4000",
        )
    }
    for label, g in results.items():
        sample[f"{label} dimension"] = g.dimension
        sample[f"{label} positive gap dimension"] = g.nonzero_gap_dimension
    pq.write_table(
        pa.table({**sample, **metrics}), args.output / "pointwise_mdg.parquet"
    )
    np.savez_compressed(
        args.output / "spectral_tangents.npz",
        targetid=rows["targetid"],
        wavelength=wave512,
        templates=templates,
        observed_tangent=raw_tangent[:, :2].astype(np.float32),
        observed_noisy_tangent=results["Flux direct noisy"]
        .tangent[:, :2]
        .astype(np.float32),
        vae_1_decoded=decoded["VAE 1"].astype(np.float32),
        vae_2_decoded=decoded["VAE 2"].astype(np.float32),
        matched_pairs=pairs,
        projected_templates=profiles.astype(np.float32),
    )
    plot_main(args.output, dims, metrics, pairs, energy, profiles, wave512)
    plot_sensitivity(args.output, results, metrics, pairs)
    info = {
        "sample_size": args.sample_size,
        "draw_seed": DRAW_SEED,
        "min_continuum_snr": MIN_SNR,
        "min_valid_bins": MIN_VALID,
        "matched_pairs": len(pairs),
        "matched_by_class": {
            c: int((rows["bgs_class"][pairs[:, 0]] == c).sum())
            for c in ("bright", "faint")
        },
        "median_abs_redshift_gap": float(
            np.median(abs(pair_rows["weak_z"] - pair_rows["strong_z"]))
        ),
        "median_abs_log_snr_gap": float(
            np.median(
                abs(
                    np.log(
                        pair_rows["weak_continuum_snr"]
                        / pair_rows["strong_continuum_snr"]
                    )
                )
            )
        ),
        "median_interpolated_fraction": float(
            np.median(1 - rows["valid_bins"] / len(wave))
        ),
        "kernel_neighbors_excluding_self": 48,
        "bandlimit_modes": 80,
        "vae_seeds": SEEDS,
        "bootstrap_intervals": False,
    }
    (args.output / "run_info.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
