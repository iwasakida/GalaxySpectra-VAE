# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "torch==2.15.0", "scipy", "matplotlib"]
# ///

"""Interpret DESI latent directions using observed and decoded spectra."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from encode_desi_interpretation import SEEDS, D, load_models
from scipy.spatial import cKDTree
from scipy.stats import rankdata
from train_desi_manifold import DEVICE, Diagnostics, metric_table, write_json

CORE = {
    "observed_dn4000": "Dn(4000)",
    "group_g_r": "Rest-frame g−r",
    "group_logmstar": "Stellar mass",
    "observed_halpha_nii": "Hα+[N II] window EW",
    "observed_oii": "[O II] window EW",
    "fs_logssfr": "log sSFR",
    "fs_o3hb": "log [O III]/Hβ",
    "fs_n2ha": "log [N II]/Hα",
    "fs_balm": "log Hα/Hβ",
}
EXTENDED = (
    *CORE,
    "observed_hbeta",
    "observed_oiii5007",
    "observed_sii",
    "group_abs_mag_r",
    "group_quiescent",
    "fs_age",
    "fs_tau_v",
    "fs_zzsun",
    "fs_vdisp",
    "fs_dn4000",
    "fs_fiber_fraction_r",
    "z",
    "app_r",
    "continuum_snr",
    "valid_bins",
)
SEED = 20261222


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def catalog_properties(latent, physical):
    selectors = np.argsort(latent["targetid"])
    index = selectors[
        np.searchsorted(latent["targetid"][selectors], physical["targetid"])
    ]
    if not np.array_equal(latent["targetid"][index], physical["targetid"]):
        raise ValueError("Physical catalog TARGETIDs differ from latent")
    data = {key: arr[index] for key, arr in latent.items()}
    if not np.array_equal(data["split"], physical["split"]):
        raise ValueError("Catalog joins changed the sky split")
    data.update({key: val for key, val in physical.items() if key not in data})

    def coalesce(x, y):
        return np.where(np.isfinite(x), x, y)

    data["app_r"] = coalesce(data["group_app_mag_r"], data["fs_r_mag"])
    data["is_faint"] = (data["bgs_class"] == "faint").astype(float)
    data["fs_tau_v"] = data["fs_tauv"]
    with np.errstate(invalid="ignore", divide="ignore"):
        data["fs_logssfr"] = np.log10(data["fs_sfr"]) - data["fs_logmstar"]
        for a, b, name in (
            ("oiii_5007", "hbeta", "fs_o3hb"),
            ("nii_6584", "halpha", "fs_n2ha"),
            ("halpha", "hbeta", "fs_balm"),
        ):
            fa, fb = (data[f"fs_{line}_flux"] for line in (a, b))
            ia, ib = (data[f"fs_{line}_flux_ivar"] for line in (a, b))
            good = (
                (fa > 0)
                & (fb > 0)
                & (ia > 0)
                & (ib > 0)
                & (fa * np.sqrt(ia) >= 3)
                & (fb * np.sqrt(ib) >= 3)
            )
            data[name] = np.where(good, np.log10(fa / fb), np.nan)
    return data


def control_names(property_name, mode, scope):
    brightness = (
        "continuum_scale"
        if property_name.startswith("observed_")
        or property_name in {"z", "continuum_snr", "valid_bins"}
        else "app_r"
    )
    controls = ["z", brightness, "continuum_snr", "is_faint"]
    if scope == "fastspec" and property_name != "fs_fiber_fraction_r":
        controls.append("fs_fiber_fraction_r")
    if mode == "mass_color":
        controls.extend(("fs_logmstar", "fs_gr"))
    return tuple(name for name in controls if name != property_name)


def control_matrix(raw):
    ranks = np.column_stack([rankdata(c) / len(raw) - 0.5 for c in raw.T])
    return np.column_stack((np.ones(len(raw)), ranks, ranks**2))


def partial_correlations(x, y, control, sky, intervals):
    x = np.apply_along_axis(rankdata, 0, x)
    y = rankdata(y)
    values = np.column_stack((x, y))
    values -= values.mean(0)
    crude = np.corrcoef(values, rowvar=False)[-1, :-1]
    design = control_matrix(control)
    resid = values - design @ np.linalg.lstsq(design, values, rcond=None)[0]
    xx, yy = resid[:, :-1], resid[:, -1]
    dot = (xx * yy[:, None]).sum(0)
    norms = np.sqrt((xx**2).sum(0) * (yy**2).sum())
    r = np.divide(dot, norms, out=np.full(len(dot), np.nan), where=norms > 0)
    _, groups = np.unique(sky, return_inverse=True)
    block_count = int(groups.max()) + 1
    low = np.full(len(dot), np.nan)
    high = low.copy()
    if intervals and block_count >= 10:
        rng = np.random.default_rng(SEED)
        stats = np.column_stack([xx * yy[:, None], xx**2, yy**2])
        sums = np.column_stack([np.bincount(groups, weights=col) for col in stats.T])
        weight = rng.multinomial(
            block_count, np.full(block_count, 1 / block_count), size=300
        )
        sampled = weight @ sums
        d = xx.shape[1]
        den = np.sqrt(sampled[:, d : 2 * d] * sampled[:, -1, None])
        boot = np.divide(
            sampled[:, :d], den, out=np.full_like(den, np.nan), where=den > 0
        )
        low, high = np.nanquantile(boot, [0.025, 0.975], axis=0)
    return crude, r, low, high, block_count


def associations(data, output):
    records = []
    for split in ("validation", "test"):
        for name in EXTENDED:
            if name not in data:
                continue
            raw = data[name]
            for mode, scope in (
                [("observational", "all"), ("mass_color", "fastspec")]
                if name in {"fs_o3hb", "fs_n2ha", "fs_balm", "fs_logssfr"}
                else [("observational", "all")]
            ):
                source = "fastspec" if name.startswith("fs_") else scope
                names = control_names(name, mode, source)
                control = np.column_stack([data[k] for k in names])
                selected = (
                    (data["split"] == split)
                    & np.isfinite(raw)
                    & np.isfinite(control).all(1)
                )
                for prop_group in (
                    ("all", "bright", "faint")
                    if split == "test" and mode == "observational"
                    else ("all",)
                ):
                    use = (
                        selected
                        if prop_group == "all"
                        else selected & (data["bgs_class"] == prop_group)
                    )
                    if use.sum() < 50 or np.unique(raw[use]).size < 2:
                        continue
                    x = np.column_stack(
                        [
                            data[f"pc{i}_{seed}"][use]
                            for seed in SEEDS
                            for i in range(1, D + 1)
                        ]
                    )
                    r0, r, low, high, n_sky = partial_correlations(
                        x,
                        raw[use],
                        control[use],
                        data["healpix"][use],
                        intervals=split == "test" and prop_group == "all",
                    )
                    for j in range(len(r)):
                        records.append(
                            {
                                "split": split,
                                "seed": SEEDS[j // D],
                                "pc": j % D + 1,
                                "property": name,
                                "controls": mode,
                                "subsample": prop_group,
                                "n": int(use.sum()),
                                "sky_blocks": n_sky,
                                "spearman": float(r0[j]),
                                "partial_spearman": float(r[j]),
                                "ci95_low": float(low[j]),
                                "ci95_high": float(high[j]),
                            }
                        )
    write_csv(output / "axis_associations.csv", records)
    return records


def beyond_pc1(data, output):
    records = []
    for property_name in CORE:
        control_names_for_property = control_names(
            property_name,
            "mass_color"
            if property_name in {"fs_o3hb", "fs_n2ha", "fs_balm"}
            else "observational",
            "fastspec" if property_name.startswith("fs_") else "all",
        )
        target = data[property_name]
        basic = np.column_stack([data[k] for k in control_names_for_property])
        use = (
            (data["split"] == "test") & np.isfinite(basic).all(1) & np.isfinite(target)
        )
        if use.sum() < 80:
            continue
        for seed in SEEDS:
            x = np.column_stack([data[f"pc{i}_{seed}"][use] for i in range(2, D + 1)])
            controls = np.column_stack((basic[use], data[f"pc1_{seed}"][use]))
            _, r, low, high, groups = partial_correlations(
                x,
                target[use],
                controls,
                data["healpix"][use],
                intervals=True,
            )
            for i in range(D - 1):
                records.append(
                    {
                        "seed": seed,
                        "pc": i + 2,
                        "property": property_name,
                        "n": int(use.sum()),
                        "sky_blocks": groups,
                        "partial_spearman": float(r[i]),
                        "ci95_low": float(low[i]),
                        "ci95_high": float(high[i]),
                    }
                )
    write_csv(output / "association_beyond_pc1.csv", records)


def readout(data, output):
    records = []
    predictions = {}
    for property_name in CORE:
        primary = control_names(
            property_name,
            "mass_color"
            if property_name in {"fs_o3hb", "fs_n2ha", "fs_balm"}
            else "observational",
            "fastspec" if property_name.startswith("fs_") else "all",
        )
        control = np.column_stack([data[name] for name in primary])
        target = data[property_name]
        okay = np.isfinite(control).all(1) & np.isfinite(target)
        train = okay & (data["split"] == "validation")
        test = okay & (data["split"] == "test")
        if min(train.sum(), test.sum()) < 80:
            continue

        def rank_on_validation(x, train=train):
            reference = np.sort(x[train])
            return (
                np.searchsorted(reference, x, side="left")
                + np.searchsorted(reference, x, side="right")
            ) / (2 * len(reference)) - 0.5

        c = np.column_stack([rank_on_validation(col) for col in control.T])
        y = rank_on_validation(target)
        null = np.column_stack((np.ones(len(y)), c, c**2))
        pred0 = null[test] @ np.linalg.lstsq(null[train], y[train], rcond=None)[0]
        ref = np.square(y[test] - y[train].mean()).sum()
        r0 = 1 - np.square(y[test] - pred0).sum() / ref
        for seed in SEEDS:
            pcs = np.column_stack([data[f"pc{i}_{seed}"] for i in range(1, D + 1)])
            rank_pc = np.column_stack([rank_on_validation(col) for col in pcs.T])
            design = np.column_stack((null, rank_pc))
            fitted = np.linalg.lstsq(design[train], y[train], rcond=None)[0]
            pred = design[test] @ fitted
            delta = rank_pc[test] @ fitted[-D:]
            predictions.setdefault(property_name, []).append(delta)
            r = 1 - np.square(y[test] - pred).sum() / ref
            records.append(
                {
                    "property": property_name,
                    "seed": seed,
                    "validation_n": int(train.sum()),
                    "test_n": int(test.sum()),
                    "control_r2": float(r0),
                    "control_plus_6pc_r2": float(r),
                    "incremental_r2": float(r - r0),
                    **{
                        f"rank_pc{i + 1}_coefficient": float(v)
                        for i, v in enumerate(fitted[-D:])
                    },
                }
            )
    for row in records:
        row["test_correlation_between_seed_latent_scores"] = float(
            np.corrcoef(*predictions[row["property"]])[0, 1]
        )
    write_csv(output / "physical_readout.csv", records)


def sweeps(root, latent, models, wave):
    diag = Diagnostics(wave)
    fig, axes = plt.subplots(
        D, 1, figsize=(10, 11), sharex=True, constrained_layout=True
    )
    rng = np.random.default_rng(SEED)
    records = []
    arrays = {}
    with (
        np.load(root / "latent_pca.npz", allow_pickle=False) as fit,
        torch.inference_mode(),
    ):
        for seed, model in zip(SEEDS, models):
            scores = np.column_stack([latent[f"pc{i}_{seed}"] for i in range(1, D + 1)])
            basis, center, variance = (
                fit[f"{key}_{seed}"] for key in ("basis", "center", "variance")
            )
            use_train = latent["split"] == "train"
            q = np.quantile(scores[use_train], [0.005, 0.25, 0.75, 0.995], axis=0)
            width = q[2] - q[1]
            central = ((scores >= q[0]) & (scores <= q[3])).all(1) & (
                latent["split"] == "test"
            )
            dn = latent["observed_dn4000"]
            for label, condition, color in (
                ("weak break", dn < 1.45, "#176F75"),
                ("strong break", dn > 1.65, "#9F492F"),
            ):
                context = scores[central & condition]
                if len(context) < 400:
                    raise ValueError(f"Not enough support for {label}")
                for j in range(D):
                    other = np.arange(D) != j
                    tree = cKDTree(context[:, other] / width[other])
                    sample = context[rng.choice(len(context), size=60, replace=False)]
                    _, neigh = tree.query(sample[:, other] / width[other], k=128)
                    extrema = np.quantile(context[neigh, j], [0.2, 0.8], axis=1)
                    low, high = sample.copy(), sample.copy()
                    low[:, j], high[:, j] = extrema
                    support_tree = cKDTree(context / width)
                    support = np.maximum(
                        support_tree.query(low / width)[0],
                        support_tree.query(high / width)[0],
                    )
                    mask = support <= 0.8
                    low, high = low[mask], high[mask]
                    if len(low) < 12:
                        raise ValueError(
                            f"Insufficient observed support for PC{j + 1} {label}"
                        )
                    coords = (
                        np.concatenate((low, high)) * np.sqrt(variance) @ basis.T
                        + center
                    )
                    out = (
                        model.decode(
                            torch.from_numpy(coords.astype(np.float32)).to(DEVICE)
                        )
                        .cpu()
                        .numpy()
                    )
                    f0, f1 = np.split(out, 2)
                    spectra = f1 - f0
                    m0, m1 = (
                        diag.measure(f, np.ones_like(f, dtype=bool)) for f in (f0, f1)
                    )
                    record = {
                        "seed": seed,
                        "pc": j + 1,
                        "population": label,
                        "n_anchors": len(low),
                        "median_standardized_pc_step": float(
                            np.median(high[:, j] - low[:, j])
                        ),
                        "support_distance_max": float(support[mask].max()),
                    }
                    for key in m0:
                        values = m1[key] - m0[key]
                        record[f"delta_{key}"] = float(np.nanmedian(values))
                    records.append(record)
                    change = np.quantile(spectra, [0.16, 0.5, 0.84], axis=0)
                    arrays[f"pc{j + 1}_{seed}_{label.replace(' ', '_')}"] = change
                    if seed == SEEDS[0]:
                        axes[j].plot(wave, change[1], color=color, label=label, lw=1.15)
                        axes[j].fill_between(
                            wave, change[0], change[2], color=color, alpha=0.12, lw=0
                        )
    for j, ax in enumerate(axes, 1):
        ax.axhline(0, color="#929292", lw=0.7)
        for line in (3728, 4000, 4862, 5008, 6565, 6725):
            ax.axvline(line, color="#A4A4A4", lw=0.65, linestyle=":")
        ax.set_ylabel(f"PC{j}")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(loc="best", frameon=False)
    fig.supxlabel("Rest-frame wavelength (Å)")
    fig.supylabel("Decoded high-PC minus low-PC normalized flux")
    fig.savefig(root / "axis_spectra.png", dpi=165)
    plt.close(fig)
    np.savez_compressed(root / "axis_spectra.npz", wavelength=wave, **arrays)
    write_csv(root / "axis_spectral_effects.csv", records)


def association_plot(root, records):
    plot = [
        r
        for r in records
        if r["split"] == "test"
        and r["subsample"] == "all"
        and r["seed"] == SEEDS[0]
        and r["controls"] == "observational"
    ]
    values = {(r["pc"], r["property"]): r["partial_spearman"] for r in plot}
    matrix = np.array(
        [[values.get((i, key), np.nan) for key in CORE] for i in range(1, D + 1)]
    )
    fig, ax = plt.subplots(figsize=(11, 4.5), constrained_layout=True)
    image = ax.imshow(matrix, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_yticks(np.arange(D), [f"PC{i}" for i in range(1, D + 1)])
    ax.set_xticks(np.arange(len(CORE)), list(CORE.values()), rotation=30, ha="right")
    for row, col in np.ndindex(matrix.shape):
        v = matrix[row, col]
        if np.isfinite(v):
            ax.text(
                col,
                row,
                f"{v:+.2f}",
                ha="center",
                va="center",
                color="white" if abs(v) > 0.6 else "#161616",
            )
    fig.colorbar(image, ax=ax, label="Partial Spearman correlation")
    ax.set_title("Held-out DESI BGS associations", loc="left")
    fig.savefig(root / "axis_associations.png", dpi=175)
    plt.close(fig)


def seed_rank_stability(data, root):
    path = root / "seed_alignment.json"
    alignment = json.loads(path.read_text())
    selected = data["split"] == "test"
    for row in alignment["matches"]:
        a = data[f"pc{row['primary_pc']}_{SEEDS[0]}"][selected]
        b = data[f"pc{row['repeat_pc']}_{SEEDS[1]}"][selected] * row["sign"]
        row["test_spearman"] = float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])
    write_json(path, alignment)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    a = parser.parse_args()
    torch.set_num_threads(1)
    latent = metric_table(a.root / "latent_coordinates.parquet")
    physical = metric_table(a.root / "physical_catalog.parquet")
    data = catalog_properties(latent, physical)
    counts = {}
    for split in ("validation", "test"):
        m = data["split"] == split
        counts[split] = {
            "total": int(m.sum()),
            "group": int((m & data["group_match"]).sum()),
            "fastspec": int((m & data["fs_match"]).sum()),
        }
    write_json(a.root / "catalog_coverage.json", counts)
    seed_rank_stability(data, a.root)
    print("Estimating axis associations and held-out physical readout", flush=True)
    values = associations(data, a.root)
    association_plot(a.root, values)
    readout(data, a.root)
    beyond_pc1(data, a.root)
    print("Decoding shifts supported by observed neighborhoods", flush=True)
    sweeps(
        a.root,
        latent,
        load_models(a.models),
        np.load(a.data / "wavelength_angstrom.npy", allow_pickle=False),
    )
    print("Saved interpreted latent axes and physical readouts", flush=True)


if __name__ == "__main__":
    main()
