# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "torch==2.15.0"]
# ///

"""Freeze disjoint DESI sky splits and materialize a local training cache."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from benchmark_desi_vae import N_BINS, load_spectra


def split_rows(data):
    columns = ("targetid", "bgs_class", "healpix", "z", "shard", "shard_row")
    rows = pq.read_table(data / "objects.parquet", columns=list(columns)).to_pylist()
    for row in rows:
        sky = int(
            hashlib.md5(f"desi-vae-sky:20261215:{row['healpix']}".encode()).hexdigest()[
                :8
            ],
            16,
        )
        bucket = sky % 100
        row["split"] = (
            "train" if bucket < 80 else "validation" if bucket < 90 else "test"
        )
    rows.sort(
        key=lambda r: (
            r["split"],
            hashlib.md5(f"desi-vae-order:{r['targetid']}".encode()).digest(),
        )
    )
    seen = {}
    ids = set()
    for row in rows:
        if (
            row["targetid"] in ids
            or seen.setdefault(row["healpix"], row["split"]) != row["split"]
        ):
            raise ValueError("Duplicate target or sky leakage")
        ids.add(row["targetid"])
    if len(ids) != 307_276:
        raise ValueError(f"Unexpected dataset size {len(ids)}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    cache = root / "cache"
    cache.mkdir(exist_ok=True)
    if (cache / "ready.json").is_file():
        print(f"Existing training cache at {cache}")
        return
    rows = split_rows(args.data)
    temp = root / "splits.parquet.part"
    pq.write_table(pa.Table.from_pylist(rows), temp)
    temp.replace(root / "splits.parquet")
    wave = np.load(args.data / "wavelength_angstrom.npy", allow_pickle=False)
    if wave.shape != (N_BINS,):
        raise ValueError("Unexpected wavelength grid")
    np.save(root / "wavelength_angstrom.npy", wave)
    arrays = load_spectra(args.data, rows, cache)
    counts = {}
    for split in ("train", "validation", "test"):
        counts[split] = {
            group: sum(
                row["split"] == split and row["bgs_class"] == group for row in rows
            )
            for group in ("bright", "faint")
        }
    print(json.dumps(counts, indent=2), flush=True)
    if not all(a.shape == (len(rows), N_BINS) for a in arrays.values()):
        raise ValueError("Training cache has incorrect array shape")
    (cache / "ready.json").write_text(json.dumps(counts, indent=2) + "\n")
    (root / "split_counts.json").write_text(json.dumps(counts, indent=2) + "\n")


if __name__ == "__main__":
    main()
