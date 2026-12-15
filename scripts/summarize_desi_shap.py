# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "scipy", "matplotlib"]
# ///

"""Verify the DESI SHAP calculations and summarize the wavelength profiles."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np
import pyarrow.parquet as pq
from scipy.stats import spearmanr

matplotlib.use("Agg")
import itertools

import matplotlib.pyplot as plt

LINES = (
    (3728, "[O II]"),
    (3935, "Ca K"),
    (4103, r"H$\delta$"),
    (4863, r"H$\beta$"),
    (5008, "[O III]"),
    (5175, "Mg b"),
    (5893, "Na D"),
    (6565, r"H$\alpha$"),
    (6726, "[S II]"),
)
REGIONS = {
    "below_5000": (3650, 5000),
    "OII_region": (3690, 3770),
    "CaHK_break_region": (3900, 4100),
    "Hbeta_region": (4825, 4900),
    "OIII_region": (4960, 5040),
    "Halpha_NII_region": (6520, 6610),
    "SII_region": (6680, 6770),
}
COLORS = ("#217396", "#be5626")


def csv_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def overlap_fractions(edges, bounds):
    edges = np.asarray(edges)
    bounds = np.asarray(bounds)
    overlap = np.minimum(edges[1:], bounds[:, 1, None]) - np.maximum(
        edges[:-1], bounds[:, 0, None]
    )
    return np.clip(overlap, 0, None) / np.diff(edges)


def normalized_profile(phi):
    mean_abs = abs(phi).mean(axis=0)
    return mean_abs / mean_abs.sum(axis=-1, keepdims=True)


def verify(primary, shifted, manifest, catalog):
    target_ids = manifest["targetid"]
    refs = np.asarray(manifest["background_targetids"])
    positions = {int(t): i for i, t in enumerate(target_ids)}
    subset = np.array([positions[int(t)] for t in shifted["targetid"]])
    assert len(positions) == 192
    assert all(len(set(row)) == 16 for row in refs)
    assert not np.intersect1d(target_ids, refs).size
    index = np.argsort(catalog["targetid"])
    sorted_ids = catalog["targetid"][index]
    train = index[np.searchsorted(sorted_ids, refs.ravel())].reshape(refs.shape)
    test = index[np.searchsorted(sorted_ids, target_ids)]
    np.testing.assert_array_equal(catalog["targetid"][train], refs)
    np.testing.assert_array_equal(catalog["targetid"][test], target_ids)
    assert (catalog["split"][test] == "test").all()
    assert (catalog["split"][train] == "train").all()
    assert (catalog["valid_bins"][train] >= 4076).all()
    assert (catalog["bgs_class"][test, None] == catalog["bgs_class"][train]).all()
    np.testing.assert_array_equal(primary["targetid"], target_ids)
    np.testing.assert_array_equal(primary["strata"], manifest["stratum"])
    np.testing.assert_array_equal(shifted["strata"], primary["strata"][subset])
    for data, size, bands, per_stratum in (
        (primary, 192, 96, 48),
        (shifted, 96, 97, 24),
    ):
        assert data["phi"].shape == (size, 2, 6, bands)
        assert len(np.unique(data["targetid"])) == size
        _, counts = np.unique(data["strata"], return_counts=True)
        np.testing.assert_array_equal(counts, [per_stratum] * 4)
        np.testing.assert_allclose(data["phi_halves"].mean(1), data["phi"], atol=1e-10)
        np.testing.assert_allclose(
            data["phi"].sum(-1), data["target_pc"] - data["background_pc"], atol=1e-4
        )
    np.testing.assert_allclose(
        primary["target_pc"][subset], shifted["target_pc"], atol=1e-4
    )
    expected = np.stack(
        [
            np.column_stack([catalog[f"pc{i}_{seed}"][test] for i in range(1, 7)])
            for seed in primary["seeds"]
        ],
        axis=1,
    )
    np.testing.assert_allclose(primary["target_pc"], expected, atol=3e-4, rtol=2e-5)
    score_error = float(np.max(abs(primary["target_pc"] - expected)))
    return subset, score_error


def annotate_lines(ax, names=False):
    for wave, name in LINES:
        ax.axvline(wave, color="#a3aab0", lw=0.55, alpha=0.65)
        if names and wave in (3728, 4863, 5008, 6565, 6726):
            ax.text(
                wave,
                1.02,
                name,
                transform=ax.get_xaxis_transform(),
                fontsize=8,
                color="#525b61",
                ha="left",
            )
    ax.axvspan(3900, 4100, color="#c5ced6", alpha=0.23)
    ax.set_xlim(3650, 7300)
    ax.set_xticks([4000, 4500, 5000, 5500, 6000, 6500, 7000])
    ax.spines[["right", "top"]].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e6ebef", lw=0.55)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("interpretation", type=Path)
    args = parser.parse_args()
    path = args.interpretation / "shap"
    catalog = {
        k: np.asarray(v)
        for k, v in pq.read_table(
            args.interpretation / "latent_coordinates.parquet",
            columns=[
                "targetid",
                "split",
                "bgs_class",
                "valid_bins",
                *[
                    f"pc{i}_{seed}"
                    for seed in (20261218, 20261219)
                    for i in range(1, 7)
                ],
            ],
        )
        .to_pydict()
        .items()
    }
    manifest = pq.read_table(path / "sample_and_backgrounds.parquet").to_pydict()
    with np.load(path / "shap_grouped.npz", allow_pickle=False) as f:
        primary = dict(f)
    with np.load(path / "shap_shifted.npz", allow_pickle=False) as f:
        shifted = dict(f)
    subset, score_error = verify(primary, shifted, manifest, catalog)
    matches = json.loads((args.interpretation / "seed_alignment.json").read_text())[
        "matches"
    ]
    repeat = [m["repeat_pc"] - 1 for m in matches]
    signs = np.array([m["sign"] for m in matches])[:, None]
    for data in (primary, shifted):
        for key in ("phi", "phi_halves"):
            data[key][..., 1, :, :] = data[key][..., 1, repeat, :] * signs

    agreement = []
    for grid_name, data in (("primary", primary), ("shifted", shifted)):
        band_edges = data["wave_edges"]
        for wave, name in LINES:
            k = np.searchsorted(band_edges[1:-1], wave, side="right")
            for i in range(6):
                a, b = data["phi"][:, :, i, k].T
                agreement.append(
                    {
                        "grid": grid_name,
                        "pc": i + 1,
                        "feature": name,
                        "wave_A": wave,
                        "wave_low_A": band_edges[k],
                        "wave_high_A": band_edges[k + 1],
                        "n": len(a),
                        "signed_spearman": spearmanr(a, b).statistic,
                        "same_sign_fraction": np.mean(a * b > 0),
                    }
                )
    csv_rows(path / "shap_signed_agreement.csv", agreement)

    edges = primary["wave_edges"]
    phi = primary["phi"]
    profile = normalized_profile(phi)
    primary_sub = normalized_profile(primary["phi_halves"][subset, 0])
    shifted_profile = (
        normalized_profile(shifted["phi"])
        @ overlap_fractions(
            shifted["wave_edges"], np.column_stack((edges[:-1], edges[1:]))
        ).T
    )
    split_profiles = [
        normalized_profile(part) for part in primary["phi_halves"].swapaxes(0, 1)
    ]
    weights = overlap_fractions(edges, list(REGIONS.values()))
    csv_rows(
        path / "shap_stability.csv",
        [
            {
                "pc": i + 1,
                "between_seeds_spearman": spearmanr(*profile[:, i]).statistic,
                **{
                    f"{comparison}_spearman_{seed}": spearmanr(
                        a[j, i], b[j, i]
                    ).statistic
                    for comparison, a, b in (
                        ("background_halves", *split_profiles),
                        ("shifted_grid", primary_sub, shifted_profile),
                    )
                    for j, seed in enumerate(primary["seeds"])
                },
            }
            for i in range(6)
        ],
    )
    regions = []
    bands = []
    groups = {"all": np.ones(len(phi), bool)}
    groups.update(
        {
            label: np.char.endswith(primary["strata"], label)
            for label in ("weak", "strong")
        }
    )
    for label, subset_mask in groups.items():
        sub = phi[subset_mask]
        shares = normalized_profile(sub)
        avg_abs = abs(sub).mean(axis=0)
        signed = sub.mean(axis=0)
        for j, seed in enumerate(primary["seeds"]):
            for i in range(6):
                row = {
                    "seed": int(seed),
                    "pc": i + 1,
                    "population": label,
                    "n": len(sub),
                }
                for k, (low, high) in enumerate(itertools.pairwise(edges)):
                    bands.append(
                        dict(
                            **row,
                            wave_low_A=low,
                            wave_high_A=high,
                            mean_abs_pc_sd=avg_abs[j, i, k],
                            mean_signed_pc_sd=signed[j, i, k],
                            abs_share=shares[j, i, k],
                        )
                    )
                for k, (name, (low, high)) in enumerate(REGIONS.items()):
                    regions.append(
                        dict(
                            **row,
                            region=name,
                            wave_low_A=low,
                            wave_high_A=high,
                            abs_share=np.dot(shares[j, i], weights[k]),
                        )
                    )
    csv_rows(path / "shap_band_summary.csv", bands)
    csv_rows(path / "shap_region_summary.csv", regions)
    peaks = [
        {
            "seed": int(seed),
            "pc": i + 1,
            "rank": rank,
            "wave_low_A": edges[k],
            "wave_high_A": edges[k + 1],
            "abs_share": profile[j, i, k],
        }
        for j, seed in enumerate(primary["seeds"])
        for i in range(6)
        for rank, k in enumerate(np.argsort(-profile[j, i])[:5], 1)
    ]
    csv_rows(path / "shap_peak_bands.csv", peaks)

    fig, axes = plt.subplots(3, 2, figsize=(12, 8), sharex=True, layout="constrained")
    for i, ax in enumerate(axes.flat):
        annotate_lines(ax, names=i < 2)
        for j, seed in enumerate(primary["seeds"]):
            ax.stairs(
                100 * profile[j, i],
                edges,
                baseline=None,
                color=COLORS[j],
                label=str(seed),
                lw=1.35,
            )
        ax.set_title(
            f"PC{i + 1}",
            loc="left",
            fontweight="bold",
            fontsize=10,
            pad=17 if i < 2 else 5,
        )
    axes[0, 1].legend(frameon=False, loc="upper right", fontsize=8)
    fig.suptitle(
        "Wavelength attribution of six DESI VAE coordinates", fontweight="bold"
    )
    fig.supxlabel("Rest-frame wavelength (Å)")
    fig.supylabel("Share of mean absolute SHAP per band (%)")
    for ext in ("png", "pdf"):
        fig.savefig(path / f"shap_wavelength_profiles.{ext}", dpi=180)
    plt.close(fig)

    # An illustrative weak-break galaxy chosen by a typical total attribution
    # magnitude for PCs 3 and 4, without selecting any wavelength peak.
    weak = np.flatnonzero(groups["weak"])
    size = abs(phi[weak, :, 2:4, :]).sum((1, 2, 3))
    case = weak[np.argmin(abs(size - np.median(size)))]
    fig, axes = plt.subplots(2, 1, figsize=(10, 5), sharex=True, layout="constrained")
    for i, ax in zip((2, 3), axes):
        annotate_lines(ax, names=i == 2)
        ax.axhline(0, color="#657580", lw=0.7)
        for j, seed in enumerate(primary["seeds"]):
            ax.stairs(
                phi[case, j, i],
                edges,
                baseline=None,
                color=COLORS[j],
                label=str(seed),
                lw=1.35,
            )
        ax.set_title(
            f"PC{i + 1}",
            loc="left",
            fontweight="bold",
            fontsize=10,
            pad=17 if i == 2 else 5,
        )
    axes[0].legend(frameon=False, loc="upper right", fontsize=8)
    targetid = int(primary["targetid"][case])
    fig.suptitle(
        f"Example DESI galaxy with a weak 4000 Å break (TARGETID {targetid})",
        fontweight="bold",
    )
    fig.supxlabel("Rest-frame wavelength (Å)")
    fig.supylabel("Signed SHAP (training PC standard deviations)")
    for ext in ("png", "pdf"):
        fig.savefig(path / f"shap_signed_example.{ext}", dpi=180)
    plt.close(fig)
    shifted_edges = shifted["wave_edges"]
    shifted_blue_edge = shifted_edges[np.argmin(abs(shifted_edges - 5000))]
    shifted_total = abs(shifted["phi"]).mean(0).sum(1)
    total = abs(phi).mean(0).sum(1)
    verification = {
        "max_difference_from_catalog_pc": score_error,
        "blue_cutoff_on_shifted_grid_A": float(shifted_blue_edge),
        "all_pc_blue_share_on_shifted_grid_by_seed": (
            shifted_total[:, shifted_edges[1:] <= shifted_blue_edge].sum(1)
            / shifted_total.sum(1)
        ).tolist(),
        "all_pc_strictly_below_5000_share_by_seed": (
            total[:, edges[1:] <= 5000].sum(1) / total.sum(1)
        ).tolist(),
        "all_pc_5000_crossing_band_share_by_seed": (
            total[:, (edges[:-1] < 5000) & (edges[1:] > 5000)].sum(1) / total.sum(1)
        ).tolist(),
        "primary_target_count": len(phi),
        "shifted_target_count": len(subset),
        "distinct_training_references": len(
            np.unique(manifest["background_targetids"])
        ),
        "max_additivity_error": [
            float(data["max_additivity_error"]) for data in (primary, shifted)
        ],
        "median_reference_gap_fraction": float(
            np.median(manifest["reference_gap_fraction"])
        ),
        "max_reference_gap_fraction": float(np.max(manifest["reference_gap_fraction"])),
        "median_target_match_distance": {
            k: float(np.median(manifest[k]))
            for k in (
                "median_abs_delta_z",
                "median_abs_delta_log_snr",
                "median_abs_delta_log_scale",
            )
        },
        "all_pc_below_5000_share_by_seed": (
            (total @ weights[0]) / total.sum(1)
        ).tolist(),
        "example_targetid": targetid,
    }
    (path / "shap_verification.json").write_text(
        json.dumps(verification, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
