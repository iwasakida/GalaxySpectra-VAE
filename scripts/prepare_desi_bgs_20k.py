# /// script
# requires-python = ">=3.12"
# dependencies = ["astropy==8.0.3", "duckdb==2.0.1", "numpy==2.3.5", "pyarrow==26.0.1", "sparclclient==1.3.1", "requests>=2.32,<3"]
# ///

"""Sample the full DR1 BGS Bright footprint and prepare optical spectra."""

import argparse
import csv
import io
import json
import math
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import pairwise
from pathlib import Path
from threading import local
from types import SimpleNamespace

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import requests
from build_desi_allsky_catalog import request_csv
from prepare_desi_dr1 import resample
from sparcl.client import SparclClient

SEED = 36507300
TOTAL = 20_000
HOLDOUT = 4_000
POOL = 36_000
WAVE = np.geomspace(3650, 7300, 4096)
Z_EDGES = [0.03, 0.07, 0.11, 0.15, 0.20, 0.25]
R_CUTS = [17.5, 18.5, 19.0]
COLOR_CUTS = [0.5, 0.8, 1.1]
WINDOWS = {
    "continuum": (5400, 5600),
    "oii": (3718, 3738),
    "dn4000_blue": (3850, 3950),
    "dn4000_red": (4000, 4100),
    "hbeta": (4850, 4875),
    "oiii": (4996, 5020),
    "halpha": (6554, 6575),
    "nii": (6575, 6595),
    "sii": (6705, 6745),
}
WINDOW_BINS = {key: (WAVE >= lo) & (WAVE <= hi) for key, (lo, hi) in WINDOWS.items()}
FIELDS = [
    "targetid",
    "healpix",
    "survey",
    "program",
    "redshift",
    "wavelength",
    "flux",
    "ivar",
    "mask",
    "wave_sigma",
    "sparcl_id",
]
DR = ["DESI-DR1"]
WORKER = local()


def retry(function, *args):
    for attempt in range(4):
        try:
            return function(*args)
        except Exception as error:
            if attempt == 3:
                raise
            print(
                f"Retry {attempt + 1}: {type(error).__name__}: {str(error)[:200]}",
                flush=True,
            )
            time.sleep(2**attempt)


def write_table(path, rows):
    temp = path.with_suffix(".part")
    pq.write_table(
        rows if isinstance(rows, pa.Table) else pa.Table.from_pylist(rows), temp
    )
    temp.replace(path)


def photometry(rows):
    ids = ",".join(str(row["targetid"]) for row in rows)
    query = (
        "SELECT targetid,flux_g,flux_r,mw_transmission_g,mw_transmission_r "
        f"FROM desi_dr1.photometry WHERE targetid IN ({ids})"
    )
    with request_csv(query) as response:
        result = {}
        for row in csv.DictReader(io.TextIOWrapper(response)):
            target = int(row["targetid"])
            if target in result:
                raise ValueError(f"Duplicate photometry for {target}")
            magnitudes = []
            for band in ("g", "r"):
                flux = float(row[f"flux_{band}"] or "nan")
                transmission = float(row[f"mw_transmission_{band}"] or "nan")
                magnitudes.append(
                    22.5 - 2.5 * math.log10(flux / transmission)
                    if flux > 0 and transmission > 0
                    else float("nan")
                )
            g, r = magnitudes
            result[target] = (r, g - r)
        return result


def select(catalog, root):
    path = root / "sample.parquet"
    if path.exists():
        return pq.read_table(path).to_pylist()
    connection = duckdb.connect()
    rows = (
        connection.sql(
            """
        SELECT targetid, healpix, ra_deg, dec_deg, z, zerr, deltachi2,
               measured_mask, detected_mask
        FROM read_parquet(?)
        WHERE survey='main' AND program='bright' AND (bgs_target & 2)<>0
              AND zwarn=0 AND z>=0.03 AND z<0.25
        ORDER BY md5(targetid::VARCHAR || ':36507300')
        LIMIT ?
    """,
            params=[str(catalog / "*.parquet"), POOL],
        )
        .to_arrow_table()
        .to_pylist()
    )
    if len(rows) != POOL or len({row["targetid"] for row in rows}) != POOL:
        raise ValueError("Unexpected sampling pool size or duplicate target IDs")
    with ThreadPoolExecutor(max_workers=6) as executor:
        inputs = [rows[i : i + 750] for i in range(0, len(rows), 750)]
        mags = {
            key: val
            for result in executor.map(lambda batch: retry(photometry, batch), inputs)
            for key, val in result.items()
        }
    strata = defaultdict(list)
    for row in rows:
        r, color = mags.get(row["targetid"], (float("nan"), float("nan")))
        zbin = int(np.searchsorted(Z_EDGES, row["z"], side="right") - 1)
        rbin = int(np.searchsorted(R_CUTS, r, side="right")) if np.isfinite(r) else -1
        cbin = (
            int(np.searchsorted(COLOR_CUTS, color, side="right"))
            if np.isfinite(color)
            else -1
        )
        row.update(r_mag=r, g_minus_r=color, z_bin=zbin, r_bin=rbin, color_bin=cbin)
    sample = rows[:HOLDOUT]
    for row in sample:
        row.update(split="test", weight=1.0)
    for row in rows[HOLDOUT:]:
        strata[(row["z_bin"], row["r_bin"], row["color_bin"])].append(row)
    # Keep sparse photometric strata represented, with near-proportional allocation elsewhere.
    wanted = TOTAL - HOLDOUT
    floor = {key: min(4, len(group)) for key, group in strata.items()}
    remainder = wanted - sum(floor.values())
    available = len(rows) - HOLDOUT - sum(floor.values())
    exact = {
        key: remainder * (len(group) - floor[key]) / available
        for key, group in strata.items()
    }
    counts = {key: floor[key] + int(exact[key]) for key in strata}
    for key in sorted(exact, key=lambda key: (-(exact[key] % 1), key))[
        : wanted - sum(counts.values())
    ]:
        counts[key] += 1
    rng = np.random.default_rng(SEED)
    for key, group in strata.items():
        count = counts[key]
        for index in rng.permutation(len(group))[:count]:
            row = group[index]
            row.update(split="development", weight=len(group) / count)
            sample.append(row)
    sample.sort(key=lambda row: row["targetid"])
    if len(sample) != TOTAL:
        raise ValueError(f"Expected {TOTAL} rows, selected {len(sample)}")
    write_table(path, sample)
    print(
        f"Selected {len(sample)} targets over {len({row['healpix'] for row in sample})} HEALPixels",
        flush=True,
    )
    return sample


def prepare_spectrum(record, row):
    if (
        int(record.healpix) != row["healpix"]
        or record.survey.strip() != "main"
        or record.program.strip() != "bright"
        or not np.isclose(record.redshift, row["z"], atol=1e-7, rtol=0)
    ):
        raise ValueError(f"SPARCL record disagrees with catalog for {row['targetid']}")
    wave = np.asarray(record.wavelength, dtype=float)
    flux = np.asarray(record.flux, dtype=float)
    ivar = np.asarray(record.ivar, dtype=float)
    native_mask = np.asarray(record.mask)
    sigma = np.asarray(record.wave_sigma, dtype=float)
    if (
        wave.ndim != 1
        or any(a.shape != wave.shape for a in (flux, ivar, native_mask, sigma))
        or not np.all(np.isfinite(wave))
        or not np.all(np.diff(wave) > 0)
    ):
        raise ValueError(f"Invalid SPARCL arrays for {row['targetid']}")
    good = (native_mask == 0) & np.isfinite(flux) & np.isfinite(ivar) & (ivar > 0)
    flux, ivar = resample(
        wave, np.where(good, flux, 0), np.where(good, ivar, 0), row["z"], grid=WAVE
    )
    valid = ivar > 0
    window = WINDOW_BINS["continuum"]
    coverage = (valid & window).sum() / window.sum()
    norm = window & valid
    scale = float(np.median(flux[norm])) if norm.any() else float("nan")
    scale_ok = bool(np.isfinite(scale) and scale > 0 and coverage >= 0.9)
    snr = (
        float(np.median(flux[norm] * np.sqrt(ivar[norm])))
        if norm.any()
        else float("nan")
    )
    if scale_ok:
        flux = flux / scale
        ivar = ivar * scale**2
    sigma_good = good & np.isfinite(sigma) & (sigma > 0)
    sigma_grid = np.interp(WAVE * (1 + row["z"]), wave, np.where(sigma_good, sigma, 0))
    sigma_grid[~valid] = 0
    return (flux, ivar, valid, sigma_grid, scale, scale_ok, snr, str(record.sparcl_id))


def retrieve_sparcl(client, http, ids):
    # The JSON response supports HTTP gzip compression and contains full precision values.
    with http.post(
        f"{client.apiurl}/spectras/",
        params={"dataset_list": DR[0], "include": ",".join(FIELDS), "format": "json"},
        json=ids,
        timeout=(30, 180),
    ) as response:
        response.raise_for_status()
        metadata, *records = response.json()
    if not metadata["status"]["success"]:
        raise ValueError(f"SPARCL retrieval failed: {metadata['status']}")
    return records


def fetch(client, http, rows):
    ids = [row["targetid"] for row in rows]
    found = client.find(
        ["sparcl_id", "targetid"],
        constraints={"data_release": DR, "specprimary": [True], "targetid": ids},
        limit=len(ids) + 1,
    )
    if {int(record.targetid) for record in found.records} != set(ids) or len(
        found.records
    ) != len(ids):
        missing = set(ids) - {int(record.targetid) for record in found.records}
        raise ValueError(f"Primary SPARCL ID lookup mismatch: {sorted(missing)[:10]}")
    records = retrieve_sparcl(client, http, found.ids)
    by_id = {int(record["targetid"]): record for record in records}
    if len(records) != len(ids) or set(by_id) != set(ids):
        raise ValueError("Incomplete or duplicate SPARCL spectrum response")
    return by_id


def verify_shard(path, rows):
    with np.load(path, allow_pickle=False) as data:
        if not np.array_equal(data["targetid"], [row["targetid"] for row in rows]):
            raise ValueError(f"Wrong TARGETIDs in {path}")
        flux, ivar, good, sigma = (
            data[key] for key in ("flux", "ivar", "valid", "wave_sigma")
        )
        if (
            any(a.shape != (len(rows), len(WAVE)) for a in (flux, ivar, good, sigma))
            or not (
                np.isfinite(flux).all()
                and np.isfinite(ivar).all()
                and np.isfinite(sigma).all()
            )
            or not np.array_equal(ivar > 0, good)
            or np.any(flux[~good] != 0)
            or np.any(ivar[~good] != 0)
            or np.any(sigma[~good] != 0)
        ):
            raise ValueError(f"Invalid arrays in {path}")
        if len(set(data["sparcl_id"])) != len(rows):
            raise ValueError(f"Repeated SPARCL records in {path}")


def process(path, rows):
    if path.exists():
        verify_shard(path, rows)
        return
    if not hasattr(WORKER, "client"):
        WORKER.client = retry(
            lambda: SparclClient(
                announcement=False, connect_timeout=30, read_timeout=180
            )
        )
        WORKER.http = requests.Session()
    source_records = retry(fetch, WORKER.client, WORKER.http, rows)
    spectra = [
        prepare_spectrum(SimpleNamespace(**source_records[row["targetid"]]), row)
        for row in rows
    ]
    flux, ivar, valid, sigma, scale, ok, snr, source = zip(*spectra)
    temp = path.with_suffix(".part")
    with temp.open("wb") as stream:
        np.savez_compressed(
            stream,
            targetid=[row["targetid"] for row in rows],
            flux=np.asarray(flux, dtype="float32"),
            ivar=np.asarray(ivar, dtype="float32"),
            valid=valid,
            wave_sigma=np.asarray(sigma, dtype="float32"),
            continuum_scale=scale,
            normalized=ok,
            continuum_snr=snr,
            sparcl_id=source,
        )
    verify_shard(temp, rows)
    temp.replace(path)


def summarize(root, batches):
    objects = []
    counts = np.zeros(len(WAVE), dtype=int)
    for path, rows in batches:
        with np.load(path, allow_pickle=False) as data:
            valid = data["valid"]
            counts += valid.sum(axis=0)
            for i, row in enumerate(rows):
                row = dict(
                    row,
                    shard=path.name,
                    shard_row=i,
                    sparcl_id=str(data["sparcl_id"][i]),
                    valid_fraction=float(valid[i].mean()),
                    continuum_scale=float(data["continuum_scale"][i]),
                    normalized=bool(data["normalized"][i]),
                    continuum_snr=float(data["continuum_snr"][i]),
                )
                row.update(
                    {
                        f"{name}_valid_fraction": float(valid[i, window].mean())
                        for name, window in WINDOW_BINS.items()
                    }
                )
                objects.append(row)
    write_table(root / "objects.parquet", objects)
    by_wave = np.column_stack([WAVE, counts, counts / len(objects)])
    np.savetxt(
        root / "coverage_by_wavelength.csv",
        by_wave,
        delimiter=",",
        header="rest_wavelength_angstrom,n_valid,valid_fraction",
        comments="",
        fmt=["%.6f", "%d", "%.8f"],
    )
    groups = []
    for name, rows in [
        ("all", objects),
        ("test", [r for r in objects if r["split"] == "test"]),
        *[
            (f"{lo:.2f}–{hi:.2f}", [r for r in objects if r["z_bin"] == i])
            for i, (lo, hi) in enumerate(pairwise(Z_EDGES))
        ],
    ]:
        if not rows:
            continue
        fraction = np.array([row["valid_fraction"] for row in rows])
        group = {
            "group": name,
            "n": len(rows),
            "mean_valid_fraction": float(fraction.mean()),
            "p05_valid_fraction": float(np.quantile(fraction, 0.05)),
            "median_valid_fraction": float(np.median(fraction)),
            "n_full": int((fraction == 1).sum()),
            "n_ge_99": int((fraction >= 0.99).sum()),
            "n_ge_95": int((fraction >= 0.95).sum()),
            "n_normalized": sum(r["normalized"] for r in rows),
            "n_ge_95_and_normalized": sum(
                r["valid_fraction"] >= 0.95 and r["normalized"] for r in rows
            ),
        }
        group.update(
            {
                f"{key}_all_bins_valid": sum(
                    r[f"{key}_valid_fraction"] == 1 for r in rows
                )
                for key in WINDOWS
            }
        )
        groups.append(group)
    with (root / "coverage_summary.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(groups[0]))
        writer.writeheader()
        writer.writerows(groups)
    np.save(root / "wavelength_angstrom.npy", WAVE)
    print(json.dumps(groups[0]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=200)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    shards = args.output / "spectra"
    shards.mkdir(exist_ok=True)
    rows = select(args.catalog, args.output)
    batches = [
        (shards / f"part-{i:05d}.npz", rows[i : i + args.batch_size])
        for i in range(0, len(rows), args.batch_size)
    ]
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(process, path, group): path for path, group in batches
        }
        errors = []
        for done in as_completed(futures):
            path = futures[done]
            error = done.exception()
            if error is None:
                print(f"Verified {path.name}", flush=True)
            else:
                errors.append(path.name)
                print(
                    f"FAILED {path.name}: {type(error).__name__}: {str(error)[:500]}",
                    flush=True,
                )
    if errors:
        raise RuntimeError(
            f"{len(errors)} batches failed; verified shards can be reused"
        )
    summarize(args.output, batches)


if __name__ == "__main__":
    main()
