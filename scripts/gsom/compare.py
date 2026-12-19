# /// script
# requires-python = ">=3.12"
# dependencies = [
#   "matplotlib==3.11.2", "numba==0.68.1", "numpy==2.5.5",
#   "pandas", "pyarrow==26.0.1", "scipy", "tqdm",
# ]
# ///

"""Compare full-sample and pilot spectral GSOMs on the same galaxies and color scales."""

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from spectra import assign, load_spectra

MODELS = ("original_1200", "control_1200", "full")
READOUT = ("fs_logmstar", "fs_sfr", "fs_ssfr", "observed_dn4000", "observed_halpha_nii")
OBSERVATIONS = ("z", "continuum_snr", "continuum_scale", "bgs_class")
LABELS_FOR_JOIN = (
    "fs_logmstar",
    "fs_sfr",
    "fs_ssfr",
    "observed_dn4000",
    "observed_halpha_nii",
    "observed_oiii5007",
    "fs_age",
    "fs_tauv",
    "continuum_snr",
    "continuum_scale",
)
COORDS = ["gsom_x", "gsom_y"]


def transformed(values, key):
    scale = {"fs_sfr": 0.01, "fs_ssfr": 1e-12, "number": 1}.get(key)
    return np.log10(1 + values / scale) if scale is not None else values


def align(current, original):
    validation = current[current.split == "validation"].merge(
        original[["targetid", *COORDS]],
        on="targetid",
        suffixes=("", "_reference"),
        validate="one_to_one",
    )
    source = validation[COORDS].to_numpy()
    reference = validation[[f"{col}_reference" for col in COORDS]].to_numpy()
    corr = spearmanr(np.column_stack((source, reference))).statistic[:2, 2:]
    choices = []
    for order in ((0, 1), (1, 0)):
        for signs in itertools.product((-1, 1), repeat=2):
            strength = corr[list(order), [0, 1]] * signs
            choices.append((strength.sum(), order, signs, strength))
    _, order, signs, strength = max(choices, key=lambda item: item[0])
    translation = np.round(
        np.median(reference - source[:, order] * signs, axis=0)
    ).astype(int)
    info = {
        "axis_permutation": list(order),
        "axis_signs": list(signs),
        "translation": translation.tolist(),
        "validation_axis_rho": strength.tolist(),
    }
    return order, signs, translation, info


def collect_nodes(table, coords):
    nodes = pd.DataFrame(coords, columns=COORDS)
    nodes.index.name = "node"
    by = table.groupby("node")
    nodes["number"] = by.size().reindex(nodes.index, fill_value=0)
    for p in LABELS_FOR_JOIN:
        nodes[p] = by[p].median()
        nodes[f"n_{p}"] = by[p].count().reindex(nodes.index, fill_value=0)
        if p in READOUT[:3]:
            spread = table.assign(value=transformed(table[p], p)).groupby("node").value
            nodes[f"iqr_{p}"] = spread.quantile(0.75) - spread.quantile(0.25)
    return nodes


def correlations(table, name):
    for sample, frame in (("all", table), ("test", table[table.split == "test"])):
        for prop in LABELS_FOR_JOIN[:8]:
            for axis, other in (COORDS, COORDS[::-1]):
                controls = [*OBSERVATIONS, other]
                data = frame[[axis, prop, *controls]].dropna().copy()
                data["bgs_class"] = data.bgs_class.eq("bright").astype(int)
                yield {
                    "model": name,
                    "sample": sample,
                    "property": prop,
                    "axis": axis,
                    "n": len(data),
                    "partial_rho": correlation(data[axis], data[prop], data[controls]),
                }


def readout(table, name, error_blocks, curves):
    validation = table[table.split == "validation"]
    test = table[table.split == "test"]
    for p in READOUT:
        calib = validation[["node", p]].dropna()
        local = calib.groupby("node")[p].agg(["size", "median"])
        local = local["median"].where(local["size"] >= 5)
        known = test[["node", "healpix", p]].dropna()
        predicted = known.node.map(local)
        fallback = calib[p].median()
        measured = transformed(known[p], p)
        estimate = transformed(predicted.fillna(fallback), p)
        err = np.abs(measured - estimate)
        constant = np.abs(transformed(known[p], p) - transformed(fallback, p))
        if p in READOUT[:3]:
            bins = pd.qcut(measured, 10, labels=False, duplicates="drop")
            grouped_bins = pd.DataFrame(
                {"measured": measured, "estimate": estimate, "error": err}
            ).groupby(bins)
            for index, group in grouped_bins:
                curves.append(
                    {
                        "model": name,
                        "property": p,
                        "bin": int(index),
                        "n": len(group),
                        "measured_median": group.measured.median(),
                        "estimate_median": group.estimate.median(),
                        "estimate_p16": group.estimate.quantile(0.16),
                        "estimate_p84": group.estimate.quantile(0.84),
                        "mae": group.error.mean(),
                    }
                )
        grouped = known.assign(error=err).groupby("healpix")["error"]
        error_blocks[name, p] = grouped.agg(["sum", "size"])
        yield {
            "model": name,
            "property": p,
            "n": len(known),
            "local_coverage": float(predicted.notna().mean()),
            "test_mae": float(err.mean()),
            "global_median_mae": float(constant.mean()),
        }


def end_regions(table, name):
    validation = table[table.split == "validation"]
    lower, upper = validation.gsom_x.quantile([0.2, 0.8])
    if lower == upper:
        return
    for region, subset, limit in (
        ("left", table[table.gsom_x <= lower], lower),
        ("right", table[table.gsom_x >= upper], upper),
    ):
        yield {
            "model": name,
            "region": region,
            "x_limit": limit,
            "galaxies": len(subset),
            **subset[list(READOUT)].median().to_dict(),
        }


def correlation(a, b, controls=None):
    ranked = rankdata(np.column_stack([a, b]).astype(float), axis=0)
    if controls is not None:
        rank_controls = rankdata(np.asarray(controls, dtype=float), axis=0)
        design = np.column_stack([np.ones(len(a)), rank_controls])
        ranked -= design @ np.linalg.lstsq(design, ranked, rcond=None)[0]
    return np.corrcoef(ranked.T)[0, 1]


def project(args, weights, coords, directory):
    path = directory / "spectral_assignments.parquet"
    if path.is_file():
        return pd.read_parquet(path)
    rows = pd.read_parquet(args.vae / "splits.parquet")
    node, error = np.empty(len(rows), dtype=np.int32), np.empty(len(rows))
    for idx, flux, valid in load_spectra(args.data, rows):
        node[idx], _, error[idx] = assign(flux, valid, weights)
    rows = rows.drop(columns=["shard", "shard_row"]).assign(
        node=node, gsom_x=coords[node, 0], gsom_y=coords[node, 1], rms=error
    )
    if not rows.targetid.is_unique or not np.isfinite(error).all():
        raise ValueError("Incomplete spectral projection")
    rows.to_parquet(path, index=False)
    return rows


def external_labels(args):
    observed = [p for p in LABELS_FOR_JOIN if not p.startswith("fs_")]
    labels = pd.read_parquet(args.diagnostics, columns=["targetid", *observed])
    catalog = pd.read_parquet(
        args.catalog, columns=["targetid", "fs_logmstar", "fs_sfr", "fs_age", "fs_tauv"]
    )
    labels = labels.merge(catalog, on="targetid", how="left", validate="one_to_one")
    labels["fs_logmstar"] = labels.fs_logmstar.where(labels.fs_logmstar.between(5, 14))
    for key in ("fs_sfr", "fs_age", "fs_tauv"):
        values = labels[key]
        labels[key] = values.where(
            np.isfinite(values) & ((values > 0) if key == "fs_age" else (values >= 0))
        )
    labels["fs_ssfr"] = labels.fs_sfr / np.power(10.0, labels.fs_logmstar)
    return labels


def bootstrap_readout(blocks, repeats=2000):
    """Paired sky-block intervals for fixed models and fixed validation medians."""
    rng = np.random.default_rng(997)
    result = []
    for prop in READOUT:
        reference = blocks[MODELS[0], prop]
        draws = rng.integers(len(reference), size=(repeats, len(reference)))
        for name in MODELS[1:]:
            other = blocks[name, prop].reindex(reference.index)
            np.testing.assert_array_equal(reference["size"], other["size"])
            delta = (other["sum"] - reference["sum"]).to_numpy()
            counts = reference["size"].to_numpy()
            interval = np.quantile(
                delta[draws].sum(axis=1) / counts[draws].sum(axis=1), [0.025, 0.975]
            )
            result.append(
                {
                    "model": name,
                    "reference": MODELS[0],
                    "property": prop,
                    "difference": delta.sum() / counts.sum(),
                    "low": interval[0],
                    "high": interval[1],
                    "sky_pixels": len(counts),
                    "replicates": repeats,
                }
            )
    return pd.DataFrame(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path("outputs")
    parser.add_argument("--data", type=Path, default=root / "desi-dr1-bgs-balanced")
    parser.add_argument("--vae", type=Path, default=root / "desi-dr1-bgs-manifold")
    parser.add_argument(
        "--pilot-model",
        type=Path,
        default=root / "desi-dr1-bgs-spectral-gsom/model.npz",
    )
    parser.add_argument(
        "--catalog",
        type=Path,
        default=root / "desi-dr1-bgs-spectral-gsom-all/fastspec.parquet",
    )
    parser.add_argument(
        "--diagnostics",
        type=Path,
        default=root / "desi-dr1-bgs-interpretation/latent_coordinates.parquet",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    labels = external_labels(args)
    stats, readings, regions, curves, orientation, error_blocks = [], [], [], [], {}, {}
    for name in MODELS:
        print(f"Projecting and comparing {name}", flush=True)
        path = args.pilot_model if name == MODELS[0] else args.output / f"{name}.npz"
        with np.load(path, allow_pickle=False) as model:
            weights, coords = model["flux"], model["coords"]
        work = args.output / name
        work.mkdir(exist_ok=True)
        table = project(args, weights, coords, work).merge(
            labels, on="targetid", validate="one_to_one"
        )
        if name == MODELS[0]:
            baseline = table[["targetid", *COORDS]]
        else:
            order, signs, offset, info = align(table, baseline)
            orientation[name] = info
            coords = coords[:, order] * signs + offset
            table[COORDS] = coords[table.node]
        if len(table) != 307276 or not table.targetid.is_unique:
            raise ValueError("Models must be projected on the identical full sample")
        nodes = collect_nodes(table, coords)
        stats.extend(correlations(table, name))
        readings.extend(readout(table, name, error_blocks, curves))
        regions.extend(end_regions(table, name))
        nodes.to_csv(args.output / f"{name}_node_properties.csv")
        table.to_parquet(work / "all_galaxies.parquet", index=False)
    pd.DataFrame(stats).to_csv(args.output / "axis_comparisons.csv", index=False)
    pd.DataFrame(curves).to_csv(args.output / "readout_calibration.csv", index=False)
    pd.DataFrame(regions).to_csv(args.output / "axis_end_regions.csv", index=False)
    pd.DataFrame(readings).to_csv(
        args.output / "physical_readout_test.csv", index=False
    )
    (args.output / "orientation.json").write_text(
        json.dumps(orientation, indent=2) + "\n"
    )
    bootstrap_readout(error_blocks).to_csv(
        args.output / "physical_readout_intervals.csv", index=False
    )


if __name__ == "__main__":
    main()
