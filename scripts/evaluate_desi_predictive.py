# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "torch==2.15.0", "matplotlib"]
# ///

"""Compare marginal predictive scores and spectral diagnostics by dimension."""

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from train_desi_manifold import (
    DEVICE,
    STRONG_EW,
    Diagnostics,
    chunks,
    metric_table,
    observations,
    write_json,
)
from train_desi_predictive import (
    DIMS,
    LOG_2PI,
    SEED,
    PredictiveVAE,
    gaussian_log_probability,
)

MC_SEED = 184132
MC_TOLERANCE = 0.001
LPD_TOLERANCE = 0.005
EW_TOLERANCE = 0.15
EW_RELATIVE_TOLERANCE = 0.05
LINES = [f"{line}_abs_error" for line in STRONG_EW]
FEATURES = ("continuum_rmse", "dn4000_abs_error", *LINES)
LABELS = (
    "Predictive log density",
    "Continuum RMSE",
    "Dn(4000) error",
    "[O II] EW error",
    "Hβ EW error",
    "[O III] EW error",
    "Hα+[N II] EW error",
    "[S II] EW error",
)


def importance(model, flux, ivar, valid, draws):
    mean, logvar = model.encode_observed(flux, ivar, valid)
    sigma = (0.5 * logvar).exp()
    variance = model.observation_variance(ivar)
    weights = []
    for _ in range(0, draws, 16):
        shape = (16, *mean.shape)
        epsilon = torch.randn(shape, device=DEVICE)
        broad = torch.rand((*shape[:-1], 1), device=DEVICE) < 0.15
        standard = epsilon * (1 + broad)
        latent = mean + sigma * standard
        prediction = model.decode(latent.reshape(-1, mean.shape[-1])).reshape(
            16, len(flux), flux.shape[-1]
        )
        log_like = gaussian_log_probability(flux, prediction, variance, valid)
        log_prior = -0.5 * (latent.square() + LOG_2PI).sum(-1)
        primary = -0.5 * (standard.square() + logvar + LOG_2PI).sum(-1)
        defensive = -0.5 * (standard.square() / 4 + logvar + math.log(4) + LOG_2PI).sum(
            -1
        )
        log_proposal = torch.logaddexp(
            primary + math.log(0.85), defensive + math.log(0.15)
        )
        weights.append(log_like + log_prior - log_proposal)
    weights = torch.cat(weights)
    total = torch.logsumexp(weights, dim=0)
    count = valid.sum(-1)
    ess = (2 * total - torch.logsumexp(2 * weights, dim=0)).exp()
    output = {
        "lpd_per_bin": (total - math.log(draws)) / count,
        "lpd_half_per_bin": (
            torch.logsumexp(weights[: draws // 2], 0) - math.log(draws // 2)
        )
        / count,
        "importance_ess": ess,
    }
    return {name: data.cpu().numpy() for name, data in output.items()}


def likelihood_subset(index, rows, per_class):
    rng = np.random.default_rng(MC_SEED)
    chosen = []
    for name in ("bright", "faint"):
        group = index[rows["bgs_class"][index] == name]
        chosen.extend(rng.choice(group, size=per_class, replace=False))
    return np.array(sorted(chosen), dtype=int)


def score_model(
    root, model_path, arrays, index, partition, rows, diagnostics, draws, per_class
):
    label = model_path.name
    baseline = root / "evaluation" / f"{partition}-{label}.parquet"
    likelihood = (
        root / "evaluation" / f"{partition}-{label}-iw{draws}-{per_class}.parquet"
    )
    if baseline.is_file() and likelihood.is_file():
        return baseline, likelihood
    config = json.loads((model_path / "history.json").read_text())
    model = PredictiveVAE(config["dimension"]).to(DEVICE).eval()
    model.load_state_dict(
        torch.load(model_path / "weights.pt", map_location="cpu", weights_only=True)
    )
    metadata = ("targetid", "healpix", "bgs_class", "z")

    def save(path, selected, data):
        temp = path.with_suffix(".tmp")
        records = {key: rows[key][selected] for key in metadata}
        records.update({name: np.concatenate(values) for name, values in data.items()})
        pq.write_table(pa.table(records), temp)
        temp.replace(path)

    with torch.inference_mode():
        if not baseline.is_file():
            data = defaultdict(list)
            for idx in chunks(index, 512):
                x, ivar, v = observations(arrays, idx)
                mean, _ = model.encode_observed(x, ivar, v)
                prediction = model.decode(mean).cpu().numpy()
                errors = diagnostics.errors(
                    arrays["flux"][idx],
                    prediction,
                    arrays["valid"][idx],
                    arrays["ivar"][idx],
                )
                for key, values in errors.items():
                    data[key].append(values)
            save(baseline, index, data)
        if not likelihood.is_file():
            subset = likelihood_subset(index, rows, per_class)
            torch.manual_seed(MC_SEED)
            data = defaultdict(list)
            start = 0
            for idx in chunks(subset, 32):
                for key, values in importance(
                    model, *observations(arrays, idx), draws
                ).items():
                    if not np.isfinite(values).all():
                        raise ValueError(
                            f"Non-finite importance estimates for {label},{partition}"
                        )
                    data[key].append(values)
                start += len(idx)
                if start % 1024 == 0 or start == len(subset):
                    print(
                        f"{partition} {label}: likelihood {start}/{len(subset)}",
                        flush=True,
                    )
            save(likelihood, subset, data)
    return baseline, likelihood


def cluster_interval(a, b, sky, reducer):
    rng = np.random.default_rng(MC_SEED)
    _, groups = np.unique(sky, return_inverse=True)
    n = int(groups.max()) + 1
    count = np.bincount(groups)
    if reducer == "mean":
        sums = np.bincount(groups, weights=a - b)
        estimates = []
        for _ in range(400):
            use = rng.integers(n, size=n)
            estimates.append(sums[use].sum() / count[use].sum())
        point = float(np.mean(a - b))
    else:
        sa, sb = np.argsort(a), np.argsort(b)
        estimates = []
        for _ in range(400):
            multiplicity = np.bincount(rng.integers(n, size=n), minlength=n)
            cumulative = np.cumsum(multiplicity[groups[sa]])
            mid = ((cumulative[-1] + 1) // 2, (cumulative[-1] + 2) // 2)
            ma = a[sa[np.searchsorted(cumulative, mid)]].mean()
            mb = b[sb[np.searchsorted(np.cumsum(multiplicity[groups[sb]]), mid)]].mean()
            estimates.append(ma - mb)
        point = float(np.median(a) - np.median(b))
    return (
        point,
        float(np.quantile(estimates, 0.05)),
        float(np.quantile(estimates, 0.95)),
        n,
    )


def compare(partition, files, frozen=None):
    by_dim = {dim: tuple(map(metric_table, paths)) for dim, paths in files.items()}
    available_dims = sorted(by_dim)
    metrics = ["lpd_per_bin", *LINES]
    pairs = []
    references = {}
    for metric in metrics:
        is_likelihood = metric == "lpd_per_bin"
        table_index = int(is_likelihood)
        bundle = {dim: tables[table_index] for dim, tables in by_dim.items()}
        anchor = bundle[available_dims[0]]
        if any(
            not np.array_equal(anchor["targetid"], record["targetid"])
            for record in bundle.values()
        ):
            raise ValueError("Candidates have unequal evaluation target lists")
        common = np.logical_and.reduce(
            [np.isfinite(t[metric]) for t in bundle.values()]
        )
        sampled = {dim: t[metric][common] for dim, t in bundle.items()}
        aggregate = np.mean if is_likelihood else np.median
        best = (max if is_likelihood else min)(
            sampled, key=lambda dim: aggregate(sampled[dim])
        )
        if frozen is None:
            reference = best
            tolerance = (
                LPD_TOLERANCE
                if is_likelihood
                else max(
                    EW_TOLERANCE,
                    EW_RELATIVE_TOLERANCE * float(aggregate(sampled[reference])),
                )
            )
        else:
            reference, tolerance = frozen[metric]
        references[metric] = (reference, tolerance)
        for dim, values in sampled.items():
            relative = (
                (sampled[reference], values)
                if is_likelihood
                else (values, sampled[reference])
            )
            diff, low, upper, groups = cluster_interval(
                *relative,
                anchor["healpix"][common],
                "mean" if is_likelihood else "median",
            )
            mc_drift, ess = None, None
            if is_likelihood:
                reference_half = bundle[reference]["lpd_half_per_bin"][common]
                candidate_half = bundle[dim]["lpd_half_per_bin"][common]
                mc_drift = float(abs(diff - np.mean(reference_half - candidate_half)))
                ess = float(np.median(bundle[dim]["importance_ess"][common]))
            pairs.append(
                {
                    "partition": partition,
                    "dimension": dim,
                    "metric": metric,
                    "n": len(values),
                    "sky_blocks": groups,
                    "mean_or_median": float(aggregate(values)),
                    "reference_dimension": reference,
                    "tolerance": tolerance,
                    "degradation": diff,
                    "bootstrap_p05": low,
                    "bootstrap_p95": upper,
                    "importance_half_full_drift": mc_drift,
                    "median_importance_ess": ess,
                    "within_margin": upper <= tolerance
                    and (not is_likelihood or mc_drift <= MC_TOLERANCE),
                }
            )
    selected = [
        dim
        for dim in available_dims
        if all(row["within_margin"] for row in pairs if row["dimension"] == dim)
    ]
    return pairs, references, selected


def summaries(files):
    output = []
    for partition, by_dim in files.items():
        for dim, (features, lpd) in by_dim.items():
            for path, metrics in (
                (features, FEATURES),
                (lpd, ("lpd_per_bin", "importance_ess")),
            ):
                data = metric_table(path)
                z = data["z"]
                for metric in metrics:
                    values = data[metric]
                    masks = {
                        "all": np.ones(len(z), dtype=bool),
                        "bright": data["bgs_class"] == "bright",
                        "faint": data["bgs_class"] == "faint",
                        "z_003_007": z < 0.07,
                        "z_007_011": (z >= 0.07) & (z < 0.11),
                        "z_011_015": z >= 0.11,
                    }
                    feature = metric.removesuffix("_abs_error")
                    if feature in STRONG_EW:
                        masks["strong_line"] = (
                            data[f"reference_{feature}"] >= STRONG_EW[feature]
                        )
                    for group, sel in masks.items():
                        sample = values[sel & np.isfinite(values)]
                        if len(sample):
                            output.append(
                                {
                                    "partition": partition,
                                    "dimension": dim,
                                    "group": group,
                                    "metric": metric,
                                    "n": len(sample),
                                    "mean": float(np.mean(sample)),
                                    "median": float(np.median(sample)),
                                    "p90": float(np.quantile(sample, 0.9)),
                                }
                            )
    return output


def write_csv(path, data):
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    temp.replace(path)


def plot(root, rows):
    metrics = ("lpd_per_bin", *FEATURES)
    fig, axes = plt.subplots(2, 4, figsize=(13, 6), constrained_layout=True)
    for ax, metric, text in zip(axes.flat, metrics, LABELS):
        for split, color, mark in (
            ("validation", "#557B47", "s"),
            ("test", "#203F74", "o"),
        ):
            values = [
                r
                for r in rows
                if r["partition"] == split
                and r["metric"] == metric
                and r["group"] == "all"
            ]
            ax.plot(
                [r["dimension"] for r in values],
                [r["mean" if metric == "lpd_per_bin" else "median"] for r in values],
                label=split.capitalize(),
                color=color,
                marker=mark,
            )
        ax.set_title(text, loc="left", fontsize=10)
        ax.set_xticks(DIMS)
        ax.grid(axis="y", alpha=0.18)
        ax.spines[["right", "top"]].set_visible(False)
        if metric == "lpd_per_bin":
            ax.set_ylabel("nat per valid bin")
        elif metric in LINES:
            ax.set_ylabel("Å")
    axes[0, 0].legend(frameon=False)
    fig.supxlabel("Nominal VAE latent dimension")
    fig.savefig(root / "predictive_dimension_comparison.png", dpi=170)
    plt.close(fig)


def sensitivity(root, comparisons):
    report = []
    for partition in ("validation", "test"):
        for lpd_limit in (0.001, 0.005, 0.01):
            for ew_factor in (0.5, 1, 2):
                accepted = []
                for dim in DIMS:
                    rows = [
                        r
                        for r in comparisons
                        if r["partition"] == partition and r["dimension"] == dim
                    ]
                    if rows and all(
                        r["bootstrap_p95"]
                        <= (
                            lpd_limit
                            if r["metric"] == "lpd_per_bin"
                            else ew_factor * r["tolerance"]
                        )
                        and (
                            r["importance_half_full_drift"] is None
                            or r["importance_half_full_drift"] <= MC_TOLERANCE
                        )
                        for r in rows
                    ):
                        accepted.append(dim)
                report.append(
                    {
                        "partition": partition,
                        "lpd_tolerance": lpd_limit,
                        "ew_tolerance_multiplier": ew_factor,
                        "passing_dimensions": ",".join(map(str, accepted)),
                    }
                )
    write_csv(root / "tolerance_sensitivity.csv", report)


def plot_ppca(root):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), constrained_layout=True)
    for variant, label, color in (
        ("ppca", "Equal variance", "#203F74"),
        ("ppca_whitened", "Rescaled by wavelength", "#A85532"),
    ):
        with (root / f"{variant}_information_criteria.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        rank = np.array([int(r["rank"]) for r in rows])
        for key, ax in zip(("aic", "bic"), axes):
            scores = np.array([float(r[key]) for r in rows]) / int(rows[0]["train_n"])
            best = np.argmin(scores)
            delta = scores - scores[best]
            ax.plot(
                rank,
                delta,
                color=color,
                linewidth=1.5,
                label=f"{label} (min {rank[best]})",
            )
            ax.scatter(rank[best], delta[best], color=color, zorder=5)
            ax.set_xscale("symlog", linthresh=4)
            ax.set_yscale("symlog", linthresh=1)
            ax.set_title(key.upper(), loc="left")
            ax.set_xlabel("PPCA rank")
            ax.set_ylabel("Difference from minimum / training galaxy")
            ax.grid(axis="y", alpha=0.2)
            ax.spines[["top", "right"]].set_visible(False)
            ax.legend(frameon=False, fontsize=8)
    fig.savefig(root / "ppca_rank_comparison.png", dpi=170)
    plt.close(fig)


def confirm(root, source, seed, dimensions, draws, per_class, partition):
    decision = json.loads((root / "dimension_decision.json").read_text())
    if (decision["importance_draws"], decision["likelihood_targets_per_class"]) != (
        draws,
        per_class,
    ):
        raise ValueError("Use the same likelihood budget as the primary comparison")
    frozen = decision["validation"]["reference_and_tolerance"]
    rows = metric_table(source / "splits.parquet")
    arrays = {
        key: np.load(source / "cache" / f"{key}.npy", mmap_mode="r", allow_pickle=False)
        for key in ("flux", "ivar", "valid")
    }
    idx = np.flatnonzero(rows["split"] == partition)
    diagnostics = Diagnostics(
        np.load(source / "wavelength_angstrom.npy", allow_pickle=False)
    )
    primary = {}
    data = []
    for dim in dimensions:
        features, likelihood = score_model(
            root,
            root / "models" / f"vae-{dim:02d}-{seed}",
            arrays,
            idx,
            partition,
            rows,
            diagnostics,
            draws,
            per_class,
        )
        followup = metric_table(features), metric_table(likelihood)
        for metric, (refdim, tolerance) in frozen.items():
            which = int(metric == "lpd_per_bin")
            key = (refdim, which)
            if key not in primary:
                suffix = f"-iw{draws}-{per_class}" if which else ""
                primary[key] = metric_table(
                    root
                    / "evaluation"
                    / f"{partition}-vae-{refdim:02d}-{SEED}{suffix}.parquet"
                )
            reference, measured = primary[key], followup[which]
            if not np.array_equal(reference["targetid"], measured["targetid"]):
                raise ValueError("Different TARGETIDs in repeat check")
            mask = np.isfinite(reference[metric]) & np.isfinite(measured[metric])
            a, b = measured[metric][mask], reference[metric][mask]
            diff, low, high, groups = cluster_interval(
                b if which else a,
                a if which else b,
                measured["healpix"][mask],
                "mean" if which else "median",
            )
            mc_drift = None
            if which:
                half_diff = np.mean(
                    reference["lpd_half_per_bin"][mask]
                    - measured["lpd_half_per_bin"][mask]
                )
                mc_drift = float(abs(diff - half_diff))
            data.append(
                {
                    "dimension": dim,
                    "seed": seed,
                    "metric": metric,
                    "reference_dimension": refdim,
                    "reference_seed": SEED,
                    "n": int(mask.sum()),
                    "sky_blocks": groups,
                    "mean_or_median": float((np.mean if which else np.median)(a)),
                    "tolerance": tolerance,
                    "degradation": diff,
                    "bootstrap_p05": low,
                    "bootstrap_p95": high,
                    "importance_half_full_drift": mc_drift,
                    "within_margin": high <= tolerance
                    and (mc_drift is None or mc_drift <= MC_TOLERANCE),
                }
            )
    write_csv(
        root
        / (
            "seed_confirmation.csv"
            if partition == "validation"
            else f"seed_confirmation_{partition}.csv"
        ),
        data,
    )
    print(f"Wrote {partition} checks for the second initialization", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=256)
    parser.add_argument("--per-class", type=int, default=2048)
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument("--confirmation-seed", type=int)
    parser.add_argument(
        "--confirmation-partition", choices=("validation", "test"), default="validation"
    )
    parser.add_argument(
        "--confirmation-dimensions", nargs="+", type=int, default=(6, 8)
    )
    args = parser.parse_args()
    if args.draws < 32 or args.draws % 32:
        parser.error("draws must be a positive multiple of 32")
    torch.set_num_threads(1)
    root, source = args.root, args.source
    (root / "evaluation").mkdir(exist_ok=True)
    if args.confirmation_seed is not None:
        confirm(
            root,
            source,
            args.confirmation_seed,
            args.confirmation_dimensions,
            args.draws,
            args.per_class,
            args.confirmation_partition,
        )
        return
    rows = metric_table(source / "splits.parquet")
    arrays = {
        k: np.load(source / "cache" / f"{k}.npy", mmap_mode="r", allow_pickle=False)
        for k in ("flux", "ivar", "valid")
    }
    diagnostics = Diagnostics(
        np.load(source / "wavelength_angstrom.npy", allow_pickle=False)
    )
    files = {}
    records = []
    frozen = None
    decision = {
        "importance_draws": args.draws,
        "likelihood_targets_per_class": args.per_class,
    }
    for name in ("validation",) if args.validation_only else ("validation", "test"):
        idx = np.flatnonzero(rows["split"] == name)
        files[name] = {
            dim: score_model(
                root,
                root / "models" / f"vae-{dim:02d}-{SEED}",
                arrays,
                idx,
                name,
                rows,
                diagnostics,
                args.draws,
                args.per_class,
            )
            for dim in DIMS
        }
        comparisons, references, passing = compare(name, files[name], frozen)
        records.extend(comparisons)
        if frozen is None:
            frozen = references
        decision[name] = {
            "passing_dimensions": passing,
            "reference_and_tolerance": references,
        }
        print(f"{name}: passing dimensions {passing}", flush=True)
    write_csv(root / "paired_dimension_comparison.csv", records)
    sensitivity(root, records)
    summary = summaries(files)
    write_csv(root / "predictive_summary.csv", summary)
    write_json(root / "dimension_decision.json", decision)
    if not args.validation_only:
        plot(root, summary)
        plot_ppca(root)


if __name__ == "__main__":
    main()
