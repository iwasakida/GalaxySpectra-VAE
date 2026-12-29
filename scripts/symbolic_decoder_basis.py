"""Basis decomposition models for 6D DESI spectral VAE decoder outputs.

Supports three decomposition modes for decoder spectra F_dec(lambda; z):
  - ``continuum_lines``: Masks major optical emission lines, fits a low-rank
    continuum PCA basis, and extracts window-local emission-line profile modes.
  - ``pca``: Standard SVD/PCA basis on full decoder spectra.
  - ``nmf``: Non-negative Matrix Factorization on clipped non-negative decoder spectra.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from sklearn.decomposition import NMF
from train_desi_predictive import PredictiveVAE

DEFAULT_SEED = 20261218
LATENT_DIM = 6

# Rest-frame emission-line windows (Angstrom): (name, line_lo, line_hi, n_modes)
# Sidebands for continuum bridging are taken as [line_lo - pad, line_lo) and
# (line_hi, line_hi + pad] outside all masked line windows.
EMISSION_LINE_SPECS: tuple[tuple[str, float, float, int], ...] = (
    ("oii_3727", 3708.0, 3746.0, 1),
    ("neiii_3869", 3855.0, 3885.0, 1),
    ("hdelta_4102", 4085.0, 4120.0, 1),
    ("hgamma_4340", 4322.0, 4360.0, 1),
    ("hbeta_4861", 4840.0, 4885.0, 1),
    ("oiii_4959_5007", 4940.0, 5030.0, 1),
    ("oi_6300", 6285.0, 6315.0, 1),
    ("halpha_nii", 6525.0, 6606.0, 2),
    ("sii_6716_6731", 6700.0, 6750.0, 1),
)
SIDEBAND_PAD_AA = 25.0


def load_vae_model(
    models_dir: Path,
    seed: int = DEFAULT_SEED,
    latent_dim: int = LATENT_DIM,
    device: str | torch.device = "cpu",
) -> PredictiveVAE:
    """Load a trained PredictiveVAE checkpoint."""
    model = PredictiveVAE(latent_dim).to(device).eval()
    weights_path = models_dir / f"vae-{latent_dim:02d}-{seed}" / "weights.pt"
    if not weights_path.is_file():
        raise FileNotFoundError(f"VAE weights not found: {weights_path}")
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return model


def load_latent_split(
    latent_parquet: Path,
    seed: int = DEFAULT_SEED,
    coord_space: str = "pca",
    split: str = "train",
    max_samples: int | None = None,
    sample_seed: int = 42,
    latent_dim: int = LATENT_DIM,
    max_abs_pc: float | None = None,
) -> dict[str, np.ndarray]:
    """Load latent coordinates (PCA-aligned and raw) and metadata for one split."""
    if coord_space not in ("pca", "raw"):
        raise ValueError(f"coord_space must be 'pca' or 'raw', got {coord_space!r}")

    raw_cols = [f"latent{i}_{seed}" for i in range(1, latent_dim + 1)]
    pc_cols = [f"pc{i}_{seed}" for i in range(1, latent_dim + 1)]
    meta_cols = ["targetid", "split", "shard", "shard_row", "bgs_class", "z"]
    table = pq.read_table(latent_parquet, columns=meta_cols + raw_cols + pc_cols)

    splits = table["split"].to_numpy()
    indices = np.flatnonzero(splits == split)
    if len(indices) == 0:
        raise ValueError(f"No rows found for split={split!r} in {latent_parquet}")

    total_split = len(indices)
    if max_abs_pc is not None and max_abs_pc > 0:
        pc_all = np.stack([table[col].to_numpy()[indices] for col in pc_cols], axis=1)
        in_domain = np.all(np.abs(pc_all) <= max_abs_pc, axis=1)
        indices = indices[in_domain]
    retained_fraction = float(len(indices) / total_split)

    if max_samples is not None and len(indices) > max_samples:
        rng = np.random.default_rng(sample_seed)
        indices = np.sort(rng.choice(indices, size=max_samples, replace=False))

    z_raw = np.stack(
        [table[col].to_numpy()[indices] for col in raw_cols], axis=1
    ).astype(np.float32)
    z_pc = np.stack(
        [table[col].to_numpy()[indices] for col in pc_cols], axis=1
    ).astype(np.float32)

    features = z_pc if coord_space == "pca" else z_raw
    feature_names = [
        f"pc{i}" if coord_space == "pca" else f"z{i}" for i in range(1, latent_dim + 1)
    ]

    return {
        "indices": indices,
        "retained_fraction": np.array(retained_fraction, dtype=np.float64),
        "targetid": table["targetid"].to_numpy()[indices],
        "shard": table["shard"].to_numpy()[indices],
        "shard_row": table["shard_row"].to_numpy()[indices],
        "bgs_class": table["bgs_class"].to_numpy()[indices],
        "z_redshift": table["z"].to_numpy()[indices],
        "z_raw": z_raw,
        "z_pc": z_pc,
        "features": features,
        "feature_names": np.array(feature_names),
    }


def decode_latent_batch(
    model: PredictiveVAE,
    z_raw: np.ndarray,
    batch_size: int = 512,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """Decode raw 6D latent vectors into 4096-bin spectra."""
    n = len(z_raw)
    out = np.empty((n, 4096), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            batch = torch.from_numpy(z_raw[start:end]).to(device)
            out[start:end] = model.decode(batch).cpu().numpy()
    return out


def extract_continuum(
    spectra: np.ndarray,
    wave: np.ndarray,
    line_specs: tuple[tuple[str, float, float, int], ...] = EMISSION_LINE_SPECS,
    sideband_pad: float = SIDEBAND_PAD_AA,
) -> np.ndarray:
    """Bridge emission-line windows linearly from adjacent continuum sidebands."""
    cont = spectra.astype(np.float64, copy=True)
    all_line_mask = np.zeros(len(wave), dtype=bool)
    for _, lo, hi, _ in line_specs:
        all_line_mask |= (wave >= lo) & (wave <= hi)

    for _, lo, hi, _ in line_specs:
        line_mask = (wave >= lo) & (wave <= hi)
        if not np.any(line_mask):
            continue
        left_mask = (wave >= lo - sideband_pad) & (wave < lo) & (~all_line_mask)
        right_mask = (wave > hi) & (wave <= hi + sideband_pad) & (~all_line_mask)
        if not np.any(left_mask) or not np.any(right_mask):
            continue
        left_val = np.median(spectra[:, left_mask], axis=1, keepdims=True)
        right_val = np.median(spectra[:, right_mask], axis=1, keepdims=True)
        x0 = float(wave[left_mask].mean())
        x1 = float(wave[right_mask].mean())
        t = ((wave[line_mask] - x0) / (x1 - x0))[None, :]
        cont[:, line_mask] = left_val * (1.0 - t) + right_val * t
    return cont.astype(np.float32)


@dataclass
class SpectralBasis:
    """Linear spectral basis F(lambda) ~= mean(lambda) + coeffs @ components."""

    method: str
    wave: np.ndarray
    mean: np.ndarray
    components: np.ndarray  # shape (K, N_bins)
    coef_names: list[str]
    coef_kinds: list[str]  # "continuum" | "line" | "pca" | "nmf"
    metadata: dict

    @property
    def n_components(self) -> int:
        return int(self.components.shape[0])

    def reconstruct(self, coeffs: np.ndarray) -> np.ndarray:
        """Reconstruct spectra from basis coefficients (N, K) -> (N, N_bins)."""
        return (self.mean[None, :] + coeffs @ self.components).astype(np.float32)

    def project(self, spectra: np.ndarray) -> np.ndarray:
        """Project spectra onto the basis to obtain ground-truth coefficients."""
        if self.method == "pca":
            return ((spectra - self.mean[None, :]) @ self.components.T).astype(
                np.float32
            )
        if self.method == "continuum_lines":
            n_cont = int(self.metadata["n_continuum"])
            cont = extract_continuum(spectra, self.wave)
            cont_basis = self.components[:n_cont]
            c_cont = (cont - self.mean[None, :]) @ cont_basis.T
            # Line residual relative to the reconstructed continuum so total error stays minimal
            resid = spectra - (self.mean[None, :] + c_cont @ cont_basis)
            line_basis = self.components[n_cont:]
            # Solve window-local least squares (components in distinct windows are disjoint)
            gram = line_basis @ line_basis.T
            rhs = resid @ line_basis.T
            c_line = np.linalg.solve(gram + 1e-12 * np.eye(len(line_basis)), rhs.T).T
            return np.concatenate([c_cont, c_line], axis=1).astype(np.float32)
        if self.method == "nmf":
            # Non-negative least squares via projected gradient / lstsq fallback
            clipped = np.clip(spectra, 0.0, None).astype(np.float64)
            w = self.components.astype(np.float64)
            gram = w @ w.T + 1e-10 * np.eye(w.shape[0])
            coeffs = np.linalg.solve(gram, (clipped @ w.T).T).T
            return np.clip(coeffs, 0.0, None).astype(np.float32)
        raise ValueError(f"Unknown basis method: {self.method}")

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            path,
            method=np.array(self.method),
            wave=self.wave.astype(np.float32),
            mean=self.mean.astype(np.float32),
            components=self.components.astype(np.float32),
            coef_names=np.array(self.coef_names),
            coef_kinds=np.array(self.coef_kinds),
            metadata_json=np.array(json.dumps(self.metadata)),
        )

    @classmethod
    def load(cls, path: Path) -> "SpectralBasis":
        with np.load(path, allow_pickle=False) as data:
            return cls(
                method=str(data["method"]),
                wave=data["wave"],
                mean=data["mean"],
                components=data["components"],
                coef_names=[str(x) for x in data["coef_names"]],
                coef_kinds=[str(x) for x in data["coef_kinds"]],
                metadata=json.loads(str(data["metadata_json"])),
            )


def fit_spectral_basis(
    spectra: np.ndarray,
    wave: np.ndarray,
    method: str = "continuum_lines",
    n_components: int = 10,
    n_continuum: int = 5,
    seed: int = 42,
) -> tuple[SpectralBasis, np.ndarray]:
    """Fit a spectral basis on decoded training spectra and return (basis, train_coeffs)."""
    if method == "pca":
        mean = spectra.mean(axis=0).astype(np.float64)
        centered = spectra.astype(np.float64) - mean[None, :]
        _, s, vt = np.linalg.svd(centered, full_matrices=False)
        comps = vt[:n_components].copy()
        # Deterministic sign convention: largest magnitude element positive
        for k in range(n_components):
            anchor = int(np.argmax(np.abs(comps[k])))
            if comps[k, anchor] < 0:
                comps[k] = -comps[k]
        evr = (s**2) / np.sum(s**2)
        basis = SpectralBasis(
            method="pca",
            wave=wave.astype(np.float32),
            mean=mean.astype(np.float32),
            components=comps.astype(np.float32),
            coef_names=[f"pca_{k + 1}" for k in range(n_components)],
            coef_kinds=["pca"] * n_components,
            metadata={
                "n_components": n_components,
                "explained_variance_ratio": evr[:n_components].tolist(),
                "cumulative_variance_ratio": float(np.sum(evr[:n_components])),
            },
        )
        coeffs = basis.project(spectra)
        return basis, coeffs

    if method == "nmf":
        clipped = np.clip(spectra, 0.0, None).astype(np.float64)
        nmf = NMF(
            n_components=n_components,
            init="nndsvda",
            max_iter=400,
            random_state=seed,
        )
        w_coeffs = nmf.fit_transform(clipped)
        h_comps = nmf.components_
        # Normalize each template to unit L2 norm so coefficients carry flux scale
        norms = np.linalg.norm(h_comps, axis=1, keepdims=True)
        norms = np.where(norms > 0, norms, 1.0)
        h_comps = h_comps / norms
        w_coeffs = w_coeffs * norms.T
        basis = SpectralBasis(
            method="nmf",
            wave=wave.astype(np.float32),
            mean=np.zeros(spectra.shape[1], dtype=np.float32),
            components=h_comps.astype(np.float32),
            coef_names=[f"nmf_{k + 1}" for k in range(n_components)],
            coef_kinds=["nmf"] * n_components,
            metadata={
                "n_components": n_components,
                "reconstruction_err": float(nmf.reconstruction_err_),
            },
        )
        return basis, w_coeffs.astype(np.float32)

    if method == "continuum_lines":
        cont = extract_continuum(spectra, wave)
        mean_cont = cont.mean(axis=0).astype(np.float64)
        centered_cont = cont.astype(np.float64) - mean_cont[None, :]
        _, s_cont, vt_cont = np.linalg.svd(centered_cont, full_matrices=False)
        cont_comps = vt_cont[:n_continuum].copy()
        for k in range(n_continuum):
            anchor = int(np.argmax(np.abs(cont_comps[k])))
            if cont_comps[k, anchor] < 0:
                cont_comps[k] = -cont_comps[k]
        cont_evr = (s_cont**2) / np.sum(s_cont**2)

        # Residual relative to the rank-n_continuum continuum approximation
        c_cont = centered_cont @ cont_comps.T
        resid = spectra.astype(np.float64) - (mean_cont[None, :] + c_cont @ cont_comps)

        dlam = np.gradient(wave).astype(np.float64)
        line_comps = []
        line_names = []
        line_meta = []
        for name, lo, hi, n_modes in EMISSION_LINE_SPECS:
            mask = (wave >= lo) & (wave <= hi)
            if not np.any(mask):
                continue
            sub = resid[:, mask]
            _, s_line, vt_line = np.linalg.svd(sub, full_matrices=False)
            evr_line = (s_line**2) / max(float(np.sum(s_line**2)), 1e-30)
            for m in range(min(n_modes, vt_line.shape[0])):
                vec = vt_line[m].copy()
                # Sign convention: positive peak for mode 0 (emission flux),
                # positive max-abs for higher modes (e.g. [N II]/Halpha contrast)
                if m == 0:
                    if np.sum(vec * dlam[mask]) < 0:
                        vec = -vec
                    # Normalize mode 0 so integral(profile * dlambda) = 1 Angstrom;
                    # then the coefficient equals integrated emission-line flux (~EW).
                    area = float(np.sum(vec * dlam[mask]))
                    if abs(area) > 1e-6:
                        vec = vec / area
                else:
                    anchor = int(np.argmax(np.abs(vec)))
                    if vec[anchor] < 0:
                        vec = -vec
                full = np.zeros(len(wave), dtype=np.float64)
                full[mask] = vec
                line_comps.append(full)
                suffix = "" if n_modes == 1 else f"_m{m + 1}"
                line_names.append(f"line_{name}{suffix}")
                line_meta.append(
                    {
                        "name": f"line_{name}{suffix}",
                        "window": [lo, hi],
                        "mode": m + 1,
                        "window_evr": float(evr_line[m]),
                    }
                )

        all_comps = np.vstack([cont_comps, np.asarray(line_comps)])
        coef_names = [f"cont_{k + 1}" for k in range(n_continuum)] + line_names
        coef_kinds = ["continuum"] * n_continuum + ["line"] * len(line_names)

        basis = SpectralBasis(
            method="continuum_lines",
            wave=wave.astype(np.float32),
            mean=mean_cont.astype(np.float32),
            components=all_comps.astype(np.float32),
            coef_names=coef_names,
            coef_kinds=coef_kinds,
            metadata={
                "n_continuum": n_continuum,
                "n_lines": len(line_names),
                "continuum_evr": cont_evr[:n_continuum].tolist(),
                "continuum_cum_evr": float(np.sum(cont_evr[:n_continuum])),
                "lines": line_meta,
            },
        )
        coeffs = basis.project(spectra)
        return basis, coeffs

    raise ValueError(
        f"Unsupported basis method {method!r}; choose from 'continuum_lines', 'pca', 'nmf'"
    )
