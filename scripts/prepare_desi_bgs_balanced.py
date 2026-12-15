# /// script
# requires-python = ">=3.12"
# dependencies = ["astropy==8.0.3", "duckdb==2.0.1", "numpy==2.3.5", "pyarrow==26.0.1", "sparclclient==1.3.1", "requests>=2.32,<3"]
# ///

"""Prepare the largest quality-checked, class-balanced DR1 BGS optical sample."""

import argparse
import csv
import fcntl
import json
import shutil
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

import duckdb
import numpy as np
import pyarrow.parquet as pq
import requests
from prepare_desi_bgs_20k import (
    DR,
    WAVE,
    WORKER,
    prepare_spectrum,
    retrieve_sparcl,
    retry,
    verify_shard,
    write_table,
)
from sparcl.client import SparclClient

BATCH = 200
RESERVE_CHUNK = 2_000
EXPECTED_FAINT = 153_827
ARRAYS = (
    "flux",
    "ivar",
    "valid",
    "wave_sigma",
    "continuum_scale",
    "normalized",
    "continuum_snr",
    "sparcl_id",
)
MIN_PIXELS = 3892  # ceil(.95 * 4096)
MIN_FREE_BYTES = 5 * 1024**3


def write_json(path, value):
    temp = path.with_suffix(".json.part")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def select(catalog, root):
    path = root / "candidates.parquet"
    if path.is_file():
        return path
    with duckdb.connect() as connection:
        table = connection.sql(
            """
            WITH eligible AS (
                SELECT targetid, healpix, ra_deg, dec_deg, z, zerr, deltachi2,
                       measured_mask, detected_mask,
                       CASE WHEN (bgs_target & 1)<>0 THEN 'faint' ELSE 'bright' END AS bgs_class,
                       CASE WHEN z<.07 THEN 0 WHEN z<.11 THEN 1 ELSE 2 END AS z_bin
                FROM read_parquet(?)
                WHERE survey='main' AND program='bright' AND zwarn=0
                      AND z>=.03 AND z<.15 AND (bgs_target & 3)<>0
            ), ordered AS (
                SELECT *, row_number() OVER (
                    PARTITION BY bgs_class ORDER BY md5(targetid::VARCHAR || ':bgs-balanced-v1'), targetid
                ) AS sampling_rank
                FROM eligible
            )
            SELECT * FROM ordered
            ORDER BY sampling_rank, bgs_class
        """,
            params=[str(catalog / "*.parquet")],
        ).to_arrow_table()
    if table.num_rows != 1_417_185:
        raise ValueError(f"Unexpected catalog size {table.num_rows}")
    write_table(path, table)
    return path


def load_reusable(previous, initial):
    if previous is None:
        return {}
    selected = {row["targetid"]: row for row in initial if row["bgs_class"] == "bright"}
    groups = defaultdict(list)
    for row in pq.read_table(previous / "objects.parquet").to_pylist():
        target = selected.get(row["targetid"])
        if (
            target is not None
            and target["healpix"] == row["healpix"]
            and target["z"] == row["z"]
        ):
            groups[row["shard"]].append(row)
    result = {}
    if not np.array_equal(np.load(previous / "wavelength_angstrom.npy"), WAVE):
        raise ValueError("Previous dataset uses another wavelength grid")
    for name, rows in groups.items():
        with np.load(previous / "spectra" / name, allow_pickle=False) as data:
            payload = [data[key] for key in ARRAYS]
            for row in rows:
                i = row["shard_row"]
                if int(data["targetid"][i]) != row["targetid"]:
                    raise ValueError(f"Mismatched cached record in {name}")
                result[row["targetid"]] = tuple(column[i].copy() for column in payload)
    print(
        f"Reusing {len(result)} validated Bright spectra from the 20k dataset",
        flush=True,
    )
    return result


def matches(record, row):
    return (
        record.get("healpix") == row["healpix"]
        and record.get("survey") == "main"
        and record.get("program") == "bright"
        and record.get("redshift") is not None
        and abs(record["redshift"] - row["z"]) <= 1e-7
    )


def fetch_records(client, http, rows):
    ids = [row["targetid"] for row in rows]
    found = client.find(
        ["sparcl_id", "targetid"],
        constraints={
            "data_release": DR,
            "specprimary": [True],
            "targetid": ids,
        },
        limit=2 * len(rows),
    )
    targets = {row["targetid"]: row for row in rows}
    chosen = {}
    records = retrieve_sparcl(client, http, found.ids) if found.ids else []
    for record in records:
        target = record["targetid"]
        if target in targets and matches(record, targets[target]):
            chosen[target] = record
    missing = sorted(set(ids) - chosen.keys())
    if missing:
        fallback = client.find(
            ["sparcl_id", "targetid"],
            constraints={
                "data_release": DR,
                "targetid": missing,
            },
            limit=500,
        )
        if len(fallback.records) == 500:
            raise ValueError("SPARCL fallback reached the result limit")
        if fallback.ids:
            for record in retrieve_sparcl(client, http, fallback.ids):
                target = record["targetid"]
                if target in targets and matches(record, targets[target]):
                    chosen.setdefault(target, record)
    return chosen


def read_batch(path, rows):
    with np.load(path, allow_pickle=False) as data:
        if not np.array_equal(data["targetid"], [r["targetid"] for r in rows]):
            raise ValueError(f"Wrong target IDs in {path}")
        valid_bins = data["valid"].sum(axis=1)
        normalized = data["normalized"]
        available = data["available"]
        ids = data["sparcl_id"]
        scale = data["continuum_scale"]
        snr = data["continuum_snr"]
    status = []
    for i, row in enumerate(rows):
        status.append(
            dict(
                row,
                shard=path.with_suffix(".npz").name,
                shard_row=i,
                sparcl_id=str(ids[i]) if available[i] else None,
                source_status="available" if available[i] else "unavailable",
                valid_bins=int(valid_bins[i]),
                normalized=bool(normalized[i]),
                continuum_scale=float(scale[i]),
                continuum_snr=float(snr[i]),
                eligible=bool(
                    available[i] and normalized[i] and valid_bins[i] >= MIN_PIXELS
                ),
            )
        )
    return status


def process_batch(path, rows, reuse):
    if path.is_file():
        return read_batch(path, rows)
    if shutil.disk_usage(path.parent).free < MIN_FREE_BYTES:
        raise OSError("Less than 5 GiB free, paused before downloading another batch")
    sources = [row for row in rows if row["targetid"] not in reuse]
    records = {}
    if sources:
        if not hasattr(WORKER, "client"):
            WORKER.client = retry(
                lambda: SparclClient(
                    announcement=False, connect_timeout=30, read_timeout=180
                )
            )
            WORKER.http = requests.Session()
        records = retry(fetch_records, WORKER.client, WORKER.http, sources)
    spectra = []
    available = []
    for row in rows:
        key = row["targetid"]
        spectrum = reuse.get(key)
        if spectrum is None and key in records:
            spectrum = prepare_spectrum(SimpleNamespace(**records[key]), row)
        available.append(spectrum is not None)
        if spectrum is None:
            empty = np.zeros(len(WAVE), dtype=np.float32)
            spectrum = (
                empty,
                empty,
                empty.astype(bool),
                empty,
                np.nan,
                False,
                np.nan,
                f"unavailable-{key}",
            )
        spectra.append(spectrum)
    columns = dict(zip(ARRAYS, zip(*spectra)))
    for key in ("flux", "ivar", "wave_sigma"):
        columns[key] = np.asarray(columns[key], dtype=np.float32)
    temp = path.with_suffix(".part")
    with temp.open("wb") as stream:
        np.savez_compressed(
            stream,
            **columns,
            available=available,
            targetid=[row["targetid"] for row in rows],
        )
    verify_shard(temp, rows)
    summary = read_batch(temp, rows)
    temp.replace(path)
    return summary


def process_batches(root, batches, reuse, workers):
    all_status = {}
    pending = dict(batches)
    time_started = time.monotonic()
    for attempt in range(4):
        failures = {}
        with ThreadPoolExecutor(max_workers=workers) as executor:
            tasks = {
                executor.submit(process_batch, path, rows, reuse): path
                for path, rows in pending.items()
            }
            for done in as_completed(tasks):
                path = tasks[done]
                error = done.exception()
                if error is not None:
                    failures[path] = pending[path]
                    print(
                        f"FAILED {path.name}: {type(error).__name__}: {str(error)[:400]}",
                        flush=True,
                    )
                    continue
                all_status[path] = done.result()
                completed = sum(len(rows) for rows in all_status.values())
                print(
                    f"Verified {path.name}; {completed}/{sum(len(rows) for _, rows in batches)} rows",
                    flush=True,
                )
                write_json(
                    root / "progress.json",
                    {
                        "stage": "retrieval",
                        "current_stage_verified": completed,
                        "current_stage_total": sum(len(rows) for _, rows in batches),
                        "shards_on_disk": len(list((root / "spectra").glob("*.npz"))),
                        "elapsed_seconds_this_stage": round(
                            time.monotonic() - time_started
                        ),
                        "free_bytes": shutil.disk_usage(root).free,
                    },
                )
        if not failures:
            return [row for rows in all_status.values() for row in rows]
        pending = failures
        if shutil.disk_usage(root).free < MIN_FREE_BYTES:
            break
        time.sleep(15 * (attempt + 1))
    raise RuntimeError(
        f"{len(pending)} unresolved batches; rerun to resume verified files"
    )


def batches_for(root, rows, label):
    return [
        (root / "spectra" / f"{label}-{i // BATCH:05d}.npz", rows[i : i + BATCH])
        for i in range(0, len(rows), BATCH)
    ]


def finalize(root, status):
    good = {
        name: sorted(
            (r for r in status if r["eligible"] and r["bgs_class"] == name),
            key=lambda row: row["sampling_rank"],
        )
        for name in ("bright", "faint")
    }
    n = min(map(len, good.values()))
    selected = {r["targetid"] for rows in good.values() for r in rows[:n]}
    for row in status:
        row["selected"] = row["targetid"] in selected
    status.sort(key=lambda row: (row["bgs_class"], row["sampling_rank"]))
    if (
        len({row["targetid"] for row in status}) != len(status)
        or len(selected) != 2 * n
    ):
        raise ValueError("Duplicate IDs or unbalanced manifest")
    write_table(root / "quality.parquet", status)
    write_table(root / "objects.parquet", [r for r in status if r["selected"]])
    counts = defaultdict(lambda: [0, 0, 0, 0])
    for row in status:
        counter = counts[row["bgs_class"], row["z_bin"]]
        for i, criterion in enumerate(
            (
                True,
                row["source_status"] == "available",
                row["eligible"],
                row["selected"],
            )
        ):
            counter[i] += criterion
    temp = root / "coverage_summary.csv.part"
    with temp.open("w") as stream:
        out = csv.writer(stream)
        out.writerow(
            ("bgs_class", "z_bin", "attempted", "available", "quality_pass", "selected")
        )
        for (name, zbin), values in sorted(counts.items()):
            out.writerow((name, zbin, *values))
    temp.replace(root / "coverage_summary.csv")
    write_json(
        root / "progress.json",
        {
            "stage": "complete",
            "attempted": len(status),
            "selected": 2 * n,
            "bright": n,
            "faint": n,
            "unavailable": sum(r["source_status"] != "available" for r in status),
        },
    )


def run(args):
    root = args.output
    (root / "spectra").mkdir(exist_ok=True)
    catalog = select(args.catalog, root)
    candidates = pq.read_table(
        catalog, filters=[("sampling_rank", "<=", EXPECTED_FAINT)]
    ).to_pylist()
    faint = [row for row in candidates if row["bgs_class"] == "faint"]
    bright = [row for row in candidates if row["bgs_class"] == "bright"]
    if len(faint) != EXPECTED_FAINT:
        raise ValueError("Unexpected BGS Faint target count")
    initial = [row for pair in zip(faint, bright) for row in pair]
    print(
        f"Catalog ready: {pq.ParquetFile(catalog).metadata.num_rows} candidates, {len(initial)} initial balanced targets",
        flush=True,
    )
    reuse = load_reusable(args.previous, initial)
    np.save(root / "wavelength_angstrom.npy", WAVE)
    status = process_batches(
        root, batches_for(root, initial, "sample"), reuse, args.workers
    )
    target = sum(r["eligible"] and r["bgs_class"] == "faint" for r in status)
    bright_good = sum(r["eligible"] and r["bgs_class"] == "bright" for r in status)
    for offset in range(EXPECTED_FAINT, 1_263_358, RESERVE_CHUNK):
        if bright_good >= target:
            break
        reserve = pq.read_table(
            catalog,
            filters=[
                ("bgs_class", "=", "bright"),
                ("sampling_rank", ">", offset),
                ("sampling_rank", "<=", offset + RESERVE_CHUNK),
            ],
        ).to_pylist()
        recovered = process_batches(
            root, batches_for(root, reserve, f"reserve-{offset}"), {}, args.workers
        )
        bright_good += sum(r["eligible"] for r in recovered)
        status.extend(recovered)
    finalize(root, status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
