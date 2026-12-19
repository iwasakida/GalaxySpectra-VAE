# /// script
# requires-python = ">=3.14"
# dependencies = [
#   "matplotlib==3.11.2", "numpy==2.5.5", "pyarrow==26.0.1", "scipy",
# ]
# ///

"""Reproduce the MDG appendix figure and quantitative summaries."""

import argparse
import csv
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from plot_mdg import plot_mdg
from scipy.optimize import linear_sum_assignment

ORDER = ("Flux direct", "VAE 1 direct", "VAE 2 direct")


def csv_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def block_intervals(scores, pixels, draws=2000):
    rng = np.random.default_rng(7441)
    _, group = np.unique(pixels, return_inverse=True)
    members = [np.flatnonzero(group == i) for i in range(group.max() + 1)]
    gaps = scores[:, 1:] - scores[:, :1]
    medians = np.empty((draws, gaps.shape[1]))
    for i in range(draws):
        selected = rng.integers(len(members), size=len(members))
        idx = np.concatenate([members[j] for j in selected])
        medians[i] = np.median(gaps[idx], axis=0)
    return np.quantile(medians, [0.025, 0.975], axis=0), len(members)


def matches(dn, z, snr, ew, group, caliper):
    scaled_ew = np.arcsinh(ew / 5)
    snr = np.log(snr.astype(np.float64))
    pairs = []
    for name in ("bright", "faint"):
        keep = (group == name) & np.isfinite(scaled_ew)
        a = np.flatnonzero(keep & (dn < 1.45))
        b = np.flatnonzero(keep & (dn > 1.65))
        dz = abs(z[a, None] - z[b]) / 0.015
        ds = abs(snr[a, None] - snr[b]) / np.log(1.25)
        allowed = (dz <= 1) & (ds <= 1)
        cost = dz**2 + ds**2
        if caliper is not None:
            de = abs(scaled_ew[a, None] - scaled_ew[b]) / caliper
            allowed &= de <= 1
            cost += de**2
        i, j = linear_sum_assignment(np.where(allowed, cost, 1e6))
        use = allowed[i, j]
        pairs.extend(zip(a[i[use]], b[j[use]], strict=True))
    return np.array(pairs)


def ew_comparisons(mdg, latent, table):
    ids = table["targetid"].to_numpy()
    lines = pq.read_table(
        latent,
        columns=["targetid", "observed_halpha_nii"],
        filters=[("split", "=", "test")],
    ).sort_by("targetid")
    line_ids = lines["targetid"].to_numpy()
    lookup = np.searchsorted(line_ids, ids)
    np.testing.assert_array_equal(line_ids[lookup], ids)
    ew = lines["observed_halpha_nii"].to_numpy()[lookup]
    with np.load(mdg / "spectral_tangents.npz", allow_pickle=False) as arrays:
        np.testing.assert_array_equal(ids, arrays["targetid"])
        original = arrays["matched_pairs"]
        template = arrays["templates"][1]
        projection = np.square(arrays["observed_tangent"] @ template).sum(axis=1)
        np.testing.assert_allclose(
            np.median(projection[original], axis=0), [0.02149597, 0.00264104], atol=1e-7
        )
    original = original[np.isfinite(ew[original]).all(axis=1)]
    group = table["bgs_class"].to_numpy()
    data = tuple(
        table[key].to_numpy() for key in ("observed_dn4000", "z", "continuum_snr")
    )
    conditions = [("Original matches with valid EW", original)]
    for c in (None, 0.075, 0.15, 0.30):
        label = "Rematched without EW" if c is None else f"EW caliper {c:g}"
        conditions.append((label, matches(*data, ew, group, c)))
    rows = []
    for label, pairs in conditions:
        first, second = pairs.T
        if len(np.unique(pairs)) != pairs.size:
            raise ValueError("Repeated galaxy in an anchor match")
        np.testing.assert_array_equal(group[first], group[second])
        en = projection[pairs]
        rows.append(
            {
                "matching": label,
                "n_pairs": len(pairs),
                "n_bright_pairs": int((group[first] == "bright").sum()),
                "weak_median_ew_A": np.median(ew[first]),
                "strong_median_ew_A": np.median(ew[second]),
                "median_abs_ew_gap_A": np.median(abs(ew[first] - ew[second])),
                "weak_projection_pct": 100 * np.median(en[:, 0]),
                "strong_projection_pct": 100 * np.median(en[:, 1]),
                "median_paired_projection_gap_pp": 100 * np.median(en[:, 0] - en[:, 1]),
                "weak_higher_fraction": np.mean(en[:, 0] > en[:, 1]),
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mdg", type=Path)
    parser.add_argument("coordinates", type=Path)
    parser.add_argument("--outdir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    output = args.outdir
    for folder in ("tables", "figures"):
        (output / folder).mkdir(parents=True, exist_ok=True)
    table = pq.read_table(args.mdg / "pointwise_mdg.parquet")
    scores = np.column_stack(
        [table[f"{name} noise overlap"].to_numpy() for name in ORDER]
    )
    if not np.isfinite(scores).all() or np.any((scores < 0) | (scores > 1)):
        raise ValueError("Tangent overlaps must be finite and within [0, 1]")
    pixels = table["healpix"].to_numpy()
    intervals, n_pixels = block_intervals(scores, pixels)
    q = np.quantile(scores, [0.16, 0.50, 0.84], axis=0)
    noise = [
        {
            "representation": name,
            "n_galaxies": len(table),
            "n_sky_blocks": n_pixels,
            "p16_overlap": q[0, j],
            "median_overlap": q[1, j],
            "p84_overlap": q[2, j],
            "median_paired_advantage": np.median(scores[:, j] - scores[:, 0])
            if j
            else "",
            "paired_advantage_ci95_low": intervals[0, j - 1] if j else "",
            "paired_advantage_ci95_high": intervals[1, j - 1] if j else "",
        }
        for j, name in enumerate(ORDER)
    ]
    ew = ew_comparisons(args.mdg, args.coordinates, table)
    csv_rows(output / "tables" / "mdg_noise_overlap.csv", noise)
    csv_rows(output / "tables" / "mdg_halpha_ew_matching.csv", ew)
    plot_mdg(noise, ew, output / "figures" / "mdg_noise_and_ew.pdf")


if __name__ == "__main__":
    main()
