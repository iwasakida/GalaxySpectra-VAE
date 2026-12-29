# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "matplotlib",
#   "numpy",
#   "pyarrow",
#   "scikit-learn",
#   "scipy",
#   "sympy",
#   "torch",
# ]
# ///

"""End-to-end symbolic distillation of the 6D DESI spectral VAE decoder.

Pipeline:
  1. Load the trained 6D PredictiveVAE decoder and DESI DR1 BGS latent coordinates.
  2. Decode training latent vectors and fit a spectral basis decomposition
     (continuum + major emission lines, PCA, or NMF).
  3. Fit symbolic regression (PySR or sparse nonlinear polynomial OMP) mapping
     the 6D latent vector (PC1..PC6 or raw z1..z6) to each basis coefficient.
  4. Evaluate decoder surrogate fidelity (overall, continuum, line windows,
     Dn(4000), and 5 emission-line EWs) on held-out validation and test splits,
     and optionally compare directly against observed DESI spectra.
  5. Save basis templates, closed-form equations (JSON + Markdown/LaTeX),
     evaluation metrics, and diagnostic figures.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from symbolic_decoder_basis import (
    DEFAULT_SEED,
    SpectralBasis,
    decode_latent_batch,
    fit_spectral_basis,
    load_latent_split,
    load_vae_model,
)
from symbolic_decoder_sr import (
    SymbolicEquation,
    evaluate_equation,
    fit_symbolic_coefficient,
)
from train_desi_manifold import Diagnostics


def load_observed_subset(
    data_dir: Path, split_data: dict[str, np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    """Load observed DESI flux and valid mask for the selected rows."""
    n = len(split_data["targetid"])
    flux = np.empty((n, 4096), dtype=np.float32)
    valid = np.empty((n, 4096), dtype=bool)
    by_shard: dict[str, list[int]] = defaultdict(list)
    for i, name in enumerate(split_data["shard"]):
        by_shard[str(name)].append(i)

    for shard_name, idxs in sorted(by_shard.items()):
        idx = np.asarray(idxs)
        pos = split_data["shard_row"][idx]
        with np.load(data_dir / "spectra" / shard_name, allow_pickle=False) as f:
            if not np.array_equal(f["targetid"][pos], split_data["targetid"][idx]):
                raise ValueError(f"TARGETID mismatch in {shard_name}")
            flux[idx] = f["flux"][pos]
            valid[idx] = f["valid"][pos]
    return flux, valid


def predict_coefficients(
    equations: list[SymbolicEquation],
    feature_names: list[str],
    x: np.ndarray,
) -> np.ndarray:
    cols = [
        evaluate_equation(
            eq.sympy_str,
            feature_names,
            x,
            target_transform=eq.target_transform,
            transform_scale=eq.transform_scale,
        )
        for eq in equations
    ]
    return np.column_stack(cols).astype(np.float32)


def compute_spectral_metrics(
    ref_spectra: np.ndarray,
    pred_spectra: np.ndarray,
    wave: np.ndarray,
    valid: np.ndarray | None = None,
) -> dict[str, float]:
    """Compute continuum, line-window, Dn4000, and 5-line EW fidelity metrics."""
    diag = Diagnostics(wave)
    if valid is None:
        valid = np.ones_like(ref_spectra, dtype=bool)

    diff = pred_spectra - ref_spectra
    cont_mask = diag.continuum
    line_mask = ~cont_mask

    all_valid = valid
    cont_valid = valid & cont_mask[None, :]
    line_valid = valid & line_mask[None, :]

    def masked_rmse(mask: np.ndarray) -> float:
        return float(np.sqrt(np.mean(diff[mask] ** 2)))

    def masked_med_abs(mask: np.ndarray) -> float:
        return float(np.median(np.abs(diff[mask])))

    metrics: dict[str, float] = {
        "rmse_all": masked_rmse(all_valid),
        "med_abs_all": masked_med_abs(all_valid),
        "rmse_continuum": masked_rmse(cont_valid),
        "med_abs_continuum": masked_med_abs(cont_valid),
        "rmse_lines": masked_rmse(line_valid),
        "med_abs_lines": masked_med_abs(line_valid),
    }

    m_ref = diag.measure(ref_spectra, valid)
    m_pred = diag.measure(pred_spectra, valid)
    for key in m_ref:
        ok = np.isfinite(m_ref[key]) & np.isfinite(m_pred[key])
        if np.any(ok):
            err = np.abs(m_pred[key][ok] - m_ref[key][ok])
            metrics[f"med_abs_{key}"] = float(np.median(err))
            metrics[f"mean_abs_{key}"] = float(np.mean(err))
        else:
            metrics[f"med_abs_{key}"] = float("nan")
            metrics[f"mean_abs_{key}"] = float("nan")
    return metrics


def write_equations_markdown(
    path: Path,
    basis: SpectralBasis,
    equations: list[SymbolicEquation],
    test_coef_r2: list[float],
    metrics: dict,
    args: argparse.Namespace,
) -> None:
    lines = [
        "# Symbolic Decoder Formulas for the 6D DESI Spectral VAE",
        "",
        f"- **Model**: `vae-06-{args.seed}` (`PredictiveVAE`, 6D latent space)",
        f"- **Coordinate space**: `{args.coord_space}`",
        f"- **Basis decomposition**: `{basis.method}` ({basis.n_components} components)",
        f"- **Symbolic regression backend**: `{args.sr_backend}`",
        f"- **Line target transform**: `{args.line_transform}`",
        "",
        "## Spectral Reconstruction Form",
        "",
        r"$$\hat{F}_{\mathrm{SR}}(\lambda; \mathbf{z}) = \mu(\lambda) + \sum_{k=1}^{K} \hat{c}_k(\mathbf{z})\,\phi_k(\lambda)$$",
        "",
        "## Discovered Coefficient Formulas",
        "",
        "| Coefficient | Kind | Complexity | Val $R^2$ | Test $R^2$ | Val $\\rho$ | Formula |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for eq, t_r2 in zip(equations, test_coef_r2):
        lines.append(
            f"| `{eq.coef_name}` | {eq.coef_kind} | {eq.complexity} | "
            f"{eq.val_r2:.4f} | {t_r2:.4f} | {eq.val_spearman:.4f} | `${eq.latex_str}$` |"
        )

    sr_vs_vae = metrics["test"]["sr_vs_vae"]
    basis_vs_vae = metrics["test"]["basis_vs_vae"]
    lines += [
        "",
        "## Held-Out Test Set Fidelity (vs. Exact 6D VAE Decoder)",
        "",
        "| Metric | Basis Truncation Only | Symbolic Formula (SR) |",
        "| --- | ---: | ---: |",
        f"| All-bin RMSE | {basis_vs_vae['rmse_all']:.5f} | {sr_vs_vae['rmse_all']:.5f} |",
        f"| Continuum RMSE | {basis_vs_vae['rmse_continuum']:.5f} | {sr_vs_vae['rmse_continuum']:.5f} |",
        f"| Line-window RMSE | {basis_vs_vae['rmse_lines']:.5f} | {sr_vs_vae['rmse_lines']:.5f} |",
        f"| Median $|\\Delta D_n(4000)|$ | {basis_vs_vae['med_abs_dn4000']:.5f} | {sr_vs_vae['med_abs_dn4000']:.5f} |",
        f"| Median $|\\Delta \\mathrm{{EW}}([\\mathrm{{O\\,II}}])|$ (Å) | {basis_vs_vae['med_abs_oii']:.3f} | {sr_vs_vae['med_abs_oii']:.3f} |",
        f"| Median $|\\Delta \\mathrm{{EW}}(\\mathrm{{H}}\\beta)|$ (Å) | {basis_vs_vae['med_abs_hbeta']:.3f} | {sr_vs_vae['med_abs_hbeta']:.3f} |",
        f"| Median $|\\Delta \\mathrm{{EW}}([\\mathrm{{O\\,III}}])|$ (Å) | {basis_vs_vae['med_abs_oiii5007']:.3f} | {sr_vs_vae['med_abs_oiii5007']:.3f} |",
        f"| Median $|\\Delta \\mathrm{{EW}}(\\mathrm{{H}}\\alpha+[\\mathrm{{N\\,II}}])|$ (Å) | {basis_vs_vae['med_abs_halpha_nii']:.3f} | {sr_vs_vae['med_abs_halpha_nii']:.3f} |",
        f"| Median $|\\Delta \\mathrm{{EW}}([\\mathrm{{S\\,II}}])|$ (Å) | {basis_vs_vae['med_abs_sii']:.3f} | {sr_vs_vae['med_abs_sii']:.3f} |",
        "",
    ]

    if "sr_vs_observed" in metrics["test"]:
        vae_obs = metrics["test"]["vae_vs_observed"]
        sr_obs = metrics["test"]["sr_vs_observed"]
        lines += [
            "## Held-Out Test Set vs. Observed DESI Spectra",
            "",
            "| Metric | Exact 6D VAE | Symbolic Formula (SR) |",
            "| --- | ---: | ---: |",
            f"| Continuum median $|\\Delta F|$ | {vae_obs['med_abs_continuum']:.5f} | {sr_obs['med_abs_continuum']:.5f} |",
            f"| Median $|\\Delta D_n(4000)|$ | {vae_obs['med_abs_dn4000']:.5f} | {sr_obs['med_abs_dn4000']:.5f} |",
            f"| Median $|\\Delta \\mathrm{{EW}}([\\mathrm{{O\\,II}}])|$ (Å) | {vae_obs['med_abs_oii']:.3f} | {sr_obs['med_abs_oii']:.3f} |",
            f"| Median $|\\Delta \\mathrm{{EW}}(\\mathrm{{H}}\\alpha+[\\mathrm{{N\\,II}}])|$ (Å) | {vae_obs['med_abs_halpha_nii']:.3f} | {sr_obs['med_abs_halpha_nii']:.3f} |",
            "",
        ]

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_diagnostics(
    out_dir: Path,
    basis: SpectralBasis,
    equations: list[SymbolicEquation],
    test_coef_r2: list[float],
    test_vae: np.ndarray,
    test_basis: np.ndarray,
    test_sr: np.ndarray,
    test_obs: np.ndarray | None,
    test_data: dict[str, np.ndarray],
) -> None:
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    wave = basis.wave

    # 1. Coefficient R^2 summary bar plot
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x_pos = np.arange(len(equations))
    colors = [
        "#2b5c8f" if eq.coef_kind == "continuum" else "#c44e52" if eq.coef_kind == "line" else "#4c72b0"
        for eq in equations
    ]
    bar_vals = [max(v, 0.0) for v in test_coef_r2]
    ax.bar(x_pos, bar_vals, color=colors, edgecolor="black", linewidth=0.5)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([eq.coef_name for eq in equations], rotation=35, ha="right", fontsize=8.5)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Held-out Test $R^2$")
    ax.set_title(f"Symbolic Regression Fidelity per Basis Coefficient ({basis.method}, {equations[0].backend})")
    ax.grid(axis="y", alpha=0.3)
    for i, val in enumerate(test_coef_r2):
        y_txt = min(max(val, 0.0) + 0.02, 1.02)
        ax.text(i, y_txt, f"{val:.3f}", ha="center", va="bottom", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(out_dir / "coefficient_r2.png", dpi=180)
    plt.close(fig)

    # 2. Example test spectra across 4 quantiles of PC1 (star-forming -> quiescent)
    pc1 = test_data["z_pc"][:, 0]
    quantiles = [0.05, 0.35, 0.65, 0.95]
    order = np.argsort(pc1)
    chosen = [order[int(q * (len(order) - 1))] for q in quantiles]
    labels = ["Blue / Strong-line (PC1 5%)", "Intermediate-Blue (PC1 35%)", "Intermediate-Red (PC1 65%)", "Quiescent / Red (PC1 95%)"]

    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), sharex=True)
    for ax, idx, title in zip(axes.flat, chosen, labels):
        if test_obs is not None:
            ax.plot(wave, test_obs[idx], color="#bbbbbb", lw=0.6, alpha=0.8, label="Observed DESI")
        ax.plot(wave, test_vae[idx], color="#1f77b4", lw=1.2, label="6D VAE Decoder")
        ax.plot(wave, test_basis[idx], color="#2ca02c", lw=0.9, ls="--", alpha=0.85, label="Basis Projection")
        ax.plot(wave, test_sr[idx], color="#d62728", lw=1.0, alpha=0.9, label="Symbolic Formula")
        ymax = max(np.percentile(test_vae[idx], 99.7) * 1.15, 2.2)
        ax.set_ylim(0.0, min(ymax, max(test_vae[idx].max() * 1.08, 2.2)))
        ax.set_title(f"{title}  (TARGETID {test_data['targetid'][idx]})", fontsize=9.5)
        ax.grid(alpha=0.25)
    axes[0, 0].legend(fontsize=8, loc="upper right")
    axes[1, 0].set_xlabel("Rest-frame Wavelength (Å)")
    axes[1, 1].set_xlabel("Rest-frame Wavelength (Å)")
    axes[0, 0].set_ylabel("Normalized Flux")
    axes[1, 0].set_ylabel("Normalized Flux")
    fig.suptitle(f"6D VAE vs. Symbolic Formula Reconstruction ({basis.method} + {equations[0].backend})", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(out_dir / "example_reconstructions.png", dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Path to GalaxySpectra-VAE repository root.",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=None,
        help="Directory containing vae-06-<seed>/weights.pt.",
    )
    parser.add_argument(
        "--latent-parquet",
        type=Path,
        default=None,
        help="Path to latent_coordinates.parquet.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Path to desi-dr1-bgs-balanced directory (wavelength + spectra shards).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory for basis, equations, metrics, and plots.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="VAE training seed (20261218 or 20261219).")
    parser.add_argument("--coord-space", choices=("pca", "raw"), default="pca", help="6D latent input coordinates.")
    parser.add_argument(
        "--basis",
        choices=("continuum_lines", "pca", "nmf"),
        default="continuum_lines",
        help="Spectral basis decomposition method.",
    )
    parser.add_argument("--n-components", type=int, default=10, help="Number of components for pca/nmf.")
    parser.add_argument("--n-continuum", type=int, default=5, help="Number of continuum PCA modes for continuum_lines.")
    parser.add_argument(
        "--sr-backend",
        choices=("sparse_poly", "pysr"),
        default="sparse_poly",
        help="Symbolic regression engine.",
    )
    parser.add_argument(
        "--line-transform",
        choices=("none", "asinh"),
        default="asinh",
        help="Target transform for emission-line coefficients (none or asinh).",
    )
    parser.add_argument("--max-terms", type=int, default=8, help="Max terms for sparse_poly OMP.")
    parser.add_argument("--max-degree", type=int, default=2, help="Max polynomial degree for sparse_poly.")
    parser.add_argument("--no-nonlinear", action="store_true", help="Disable tanh/exp/rational terms in sparse_poly.")
    parser.add_argument("--pysr-iterations", type=int, default=40, help="PySR niterations.")
    parser.add_argument("--pysr-maxsize", type=int, default=20, help="PySR maxsize.")
    parser.add_argument("--pysr-timeout", type=int, default=120, help="PySR per-coefficient timeout (s).")
    parser.add_argument(
        "--pysr-no-nesting",
        action="store_true",
        help="Forbid nested unary functions in PySR (only 1-stage tanh/asinh/exp) and disallow division.",
    )
    parser.add_argument("--n-train", type=int, default=8192, help="Training galaxies for basis + SR fit.")
    parser.add_argument("--n-val", type=int, default=2048, help="Validation galaxies for SR model selection.")
    parser.add_argument("--n-test", type=int, default=2048, help="Held-out test galaxies for final evaluation.")
    parser.add_argument(
        "--max-abs-pc",
        type=float,
        default=5.0,
        help="Exclude extreme >max_abs_pc sigma latent outliers (0 to disable; 5.0 retains ~99.2%% of galaxies).",
    )
    parser.add_argument("--eval-observed", action="store_true", help="Also compare against observed DESI test spectra.")
    parser.add_argument("--device", type=str, default="auto", help="PyTorch device (auto, cpu, mps).")
    args = parser.parse_args()

    t0 = time.perf_counter()
    root = args.repo_root
    models_dir = args.models_dir or (root / "outputs/desi-dr1-bgs-predictive/models")
    latent_parquet = args.latent_parquet or (root / "outputs/desi-dr1-bgs-interpretation/latent_coordinates.parquet")
    data_dir = args.data_dir or (root / "outputs/desi-dr1-bgs-balanced")
    out_dir = args.output_dir or (
        root / f"outputs/desi-dr1-bgs-symbolic/{args.basis}-{args.sr_backend}-{args.coord_space}-s{args.seed}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    device = (
        torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    torch.set_num_threads(min(4, os.cpu_count() or 1))

    print(f"[1/4] Loading 6D PredictiveVAE (seed={args.seed}, device={device}) and DESI latent splits...", flush=True)
    wave = np.load(data_dir / "wavelength_angstrom.npy", allow_pickle=False)
    model = load_vae_model(models_dir, seed=args.seed, device=device)

    max_abs_pc = args.max_abs_pc if args.max_abs_pc > 0 else None
    train_data = load_latent_split(
        latent_parquet, args.seed, args.coord_space, "train", args.n_train, sample_seed=101, max_abs_pc=max_abs_pc
    )
    val_data = load_latent_split(
        latent_parquet, args.seed, args.coord_space, "validation", args.n_val, sample_seed=202, max_abs_pc=max_abs_pc
    )
    test_data = load_latent_split(
        latent_parquet, args.seed, args.coord_space, "test", args.n_test, sample_seed=303, max_abs_pc=max_abs_pc
    )
    feature_names = [str(x) for x in train_data["feature_names"]]
    if max_abs_pc is not None:
        print(
            f"      Bulk manifold filter |pc| <= {max_abs_pc}: retained "
            f"train={float(train_data['retained_fraction'])*100:.2f}%, "
            f"val={float(val_data['retained_fraction'])*100:.2f}%, "
            f"test={float(test_data['retained_fraction'])*100:.2f}%",
            flush=True,
        )

    train_spec = decode_latent_batch(model, train_data["z_raw"], device=device)
    val_spec = decode_latent_batch(model, val_data["z_raw"], device=device)
    test_spec = decode_latent_batch(model, test_data["z_raw"], device=device)

    print(f"[2/4] Fitting '{args.basis}' spectral basis on {len(train_spec)} decoded training spectra...", flush=True)
    basis, c_train = fit_spectral_basis(
        train_spec,
        wave,
        method=args.basis,
        n_components=args.n_components,
        n_continuum=args.n_continuum,
    )
    c_val = basis.project(val_spec)
    c_test = basis.project(test_spec)
    basis.save(out_dir / "basis.npz")
    print(f"      Fitted {basis.n_components} basis components: {basis.coef_names}", flush=True)

    print(f"[3/4] Running '{args.sr_backend}' symbolic regression for {basis.n_components} coefficients...", flush=True)
    equations: list[SymbolicEquation] = []
    pysr_kwargs = {
        "niterations": args.pysr_iterations,
        "maxsize": args.pysr_maxsize,
        "timeout_in_seconds": args.pysr_timeout,
        "no_nesting": args.pysr_no_nesting,
        "no_division": args.pysr_no_nesting,
    }
    for k, (name, kind) in enumerate(zip(basis.coef_names, basis.coef_kinds)):
        transform = args.line_transform if (kind == "line" and not name.endswith("_m2")) else "none"
        eq = fit_symbolic_coefficient(
            train_data["features"],
            c_train[:, k],
            val_data["features"],
            c_val[:, k],
            feature_names=feature_names,
            coef_name=name,
            coef_kind=kind,
            backend=args.sr_backend,
            target_transform=transform,
            max_terms=args.max_terms,
            max_degree=args.max_degree,
            include_nonlinear=not args.no_nonlinear,
            pysr_dir=out_dir / "pysr_runs",
            pysr_kwargs=pysr_kwargs,
        )
        equations.append(eq)
        print(
            f"      {name:22s} ({kind:9s}) | complexity={eq.complexity:2d} | "
            f"val R2={eq.val_r2:.4f} | rho={eq.val_spearman:.4f}",
            flush=True,
        )

    print("[4/4] Evaluating held-out test reconstruction and generating plots...", flush=True)
    c_val_sr = predict_coefficients(equations, feature_names, val_data["features"])
    c_test_sr = predict_coefficients(equations, feature_names, test_data["features"])

    test_coef_r2 = [
        float(
            1.0
            - np.sum((c_test[:, k] - c_test_sr[:, k]) ** 2)
            / max(float(np.sum((c_test[:, k] - c_test[:, k].mean()) ** 2)), 1e-30)
        )
        for k in range(basis.n_components)
    ]

    val_basis_rec = basis.reconstruct(c_val)
    val_sr_rec = basis.reconstruct(c_val_sr)
    test_basis_rec = basis.reconstruct(c_test)
    test_sr_rec = basis.reconstruct(c_test_sr)

    metrics: dict = {
        "config": {
            "seed": args.seed,
            "coord_space": args.coord_space,
            "basis": args.basis,
            "n_components": basis.n_components,
            "sr_backend": args.sr_backend,
            "line_transform": args.line_transform,
            "n_train": len(train_spec),
            "n_val": len(val_spec),
            "n_test": len(test_spec),
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
        },
        "basis_metadata": basis.metadata,
        "test_coefficient_r2": dict(zip(basis.coef_names, test_coef_r2)),
        "validation": {
            "basis_vs_vae": compute_spectral_metrics(val_spec, val_basis_rec, wave),
            "sr_vs_vae": compute_spectral_metrics(val_spec, val_sr_rec, wave),
        },
        "test": {
            "basis_vs_vae": compute_spectral_metrics(test_spec, test_basis_rec, wave),
            "sr_vs_vae": compute_spectral_metrics(test_spec, test_sr_rec, wave),
        },
    }

    test_obs = None
    if args.eval_observed:
        print("      Loading observed DESI test spectra for direct comparison...", flush=True)
        test_obs, test_valid = load_observed_subset(data_dir, test_data)
        metrics["test"]["vae_vs_observed"] = compute_spectral_metrics(
            test_obs, test_spec, wave, valid=test_valid
        )
        metrics["test"]["basis_vs_observed"] = compute_spectral_metrics(
            test_obs, test_basis_rec, wave, valid=test_valid
        )
        metrics["test"]["sr_vs_observed"] = compute_spectral_metrics(
            test_obs, test_sr_rec, wave, valid=test_valid
        )

    (out_dir / "equations.json").write_text(
        json.dumps([eq.to_dict() for eq in equations], indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    write_equations_markdown(
        out_dir / "equations.md", basis, equations, test_coef_r2, metrics, args
    )
    plot_diagnostics(
        out_dir,
        basis,
        equations,
        test_coef_r2,
        test_spec,
        test_basis_rec,
        test_sr_rec,
        test_obs,
        test_data,
    )
    print(f"Done in {time.perf_counter() - t0:.1f}s. Outputs written to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
