# /// script
# requires-python = ">=3.12"
# dependencies = ["astropy", "numpy==2.5.5", "pandas", "pyarrow==26.0.1"]
# ///

"""Cross-match DESI BGS to the public Iron v4.0 FastSpecFit bright catalogs."""

import argparse
import concurrent.futures
import os
import tempfile
import time
from http.client import HTTPException
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import pandas as pd
from astropy.io import fits

URL = "https://data.desi.lbl.gov/public/dr1/vac/dr1/fastspecfit/iron/v4.0/catalogs"
BLOCK = 2880
CHUNK = 48 * 1024**2


def ranges(url, start, stop):
    headers = {"Range": f"bytes={start}-{stop - 1}", "Accept-Encoding": "identity"}
    for attempt in range(5):
        try:
            suffix = f"&attempt={attempt}" if attempt else ""
            request = Request(
                f"{url}?bytes={start}-{stop - 1}{suffix}", headers=headers
            )
            with urlopen(request, timeout=65) as response:
                if response.status != 206 or not response.headers[
                    "Content-Range"
                ].startswith(f"bytes {start}-{stop - 1}/"):
                    raise ValueError(f"Incorrect response for range {start}:{stop}")
                data = response.read()
                if len(data) != stop - start:
                    raise ValueError(f"Truncated range {start}:{stop}")
                return data
        except (OSError, ValueError, HTTPException):
            if attempt == 4:
                raise
            time.sleep(2**attempt)


def read_header(url, start):
    raw = ranges(url, start, start + 24 * BLOCK)
    for i in range(0, len(raw), 80):
        if raw[i : i + 8] == b"END     ":
            header = fits.Header.fromstring(raw[: i + 80].decode("ascii"))
            offset = start + ((i + 80 + BLOCK - 1) // BLOCK) * BLOCK
            return header, offset
    raise ValueError(f"Could not read FITS header at {url}, {start}")


def hdu_end(header, offset):
    size = (
        header["NAXIS1"] * header["NAXIS2"] + header["PCOUNT"] if header["NAXIS"] else 0
    )
    return offset + ((size + BLOCK - 1) // BLOCK) * BLOCK


def download_prefix(url, file, end):
    def fetch(start):
        payload = ranges(url, start, min(start + CHUNK, end))
        written = os.pwrite(file.fileno(), payload, start)
        if written != len(payload):
            raise OSError(f"Incomplete write at offset {start}")

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch, range(0, end, CHUNK)))


def extract(job):
    hp, rows, cache = job
    path = cache / f"hp{hp:02d}.parquet"
    if path.exists():
        return path
    url = f"{URL}/fastspec-iron-main-bright-nside1-hp{hp:02d}.fits"
    primary, pos = read_header(url, 0)
    meta, pos = read_header(url, hdu_end(primary, pos))
    spec, pos = read_header(url, hdu_end(meta, pos))
    if (meta["EXTNAME"], spec["EXTNAME"]) != ("METADATA", "SPECPHOT"):
        raise ValueError(f"Unexpected HDU layout for hp{hp:02d}")
    end = hdu_end(spec, pos)
    print(
        f"hp{hp:02d} · fetching {end / 1e6:,.0f} MB of metadata and SPECPHOT",
        flush=True,
    )
    with tempfile.NamedTemporaryFile(dir=cache, suffix=".fits") as temp:
        download_prefix(url, temp, end)
        with fits.open(temp.name, memmap=True) as hdus:
            metadata, phot = hdus["METADATA"].data, hdus["SPECPHOT"].data
            ids = metadata["TARGETID"]
            if not np.array_equal(ids, phot["TARGETID"]):
                raise ValueError(f"FITS TARGETID order mismatch in hp{hp:02d}")
            use = np.flatnonzero(np.isin(ids, rows.targetid.to_numpy()))
            columns = {
                "targetid": ids[use].astype("int64"),
                "healpix": metadata["HEALPIX"][use].astype("int32"),
                "catalog_z": metadata["Z_RR"][use].astype("float64"),
                "fs_logmstar": phot["LOGMSTAR"][use].astype("float64"),
                "fs_sfr": phot["SFR"][use].astype("float64"),
                "fs_age": phot["AGE"][use].astype("float64"),
                "fs_tauv": phot["TAUV"][use].astype("float64"),
            }
    joined = rows.merge(
        pd.DataFrame(columns),
        on=["targetid", "healpix"],
        how="inner",
        validate="one_to_one",
    )
    joined = joined[np.isclose(joined.z, joined.catalog_z, rtol=0, atol=1e-4)]
    temporary = path.with_suffix(".tmp")
    joined.drop(columns="z").to_parquet(temporary, index=False)
    temporary.replace(path)
    print(f"hp{hp:02d} · matched {len(joined):,}/{len(rows):,}", flush=True)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--splits",
        type=Path,
        default=Path("outputs/desi-dr1-bgs-manifold/splits.parquet"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    cache = args.output.parent / "fastspec_parts"
    cache.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_parquet(args.splits, columns=["targetid", "healpix", "z"])
    jobs = [
        (hp, rows, cache) for hp, rows in manifest.groupby(manifest.healpix // 4096)
    ]
    paths, failed = [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = {pool.submit(extract, job): job for job in jobs}
        for future in concurrent.futures.as_completed(pending):
            try:
                paths.append(future.result())
            except (OSError, ValueError, HTTPException) as error:
                job = pending[future]
                print(f"hp{job[0]:02d} failed; will retry: {error}", flush=True)
                failed.append(job)
    for job in failed:
        paths.append(extract(job))
    joined = pd.concat(
        [pd.read_parquet(path) for path in sorted(paths)], ignore_index=True
    )
    if not joined.targetid.is_unique:
        raise ValueError("Duplicate FastSpecFit TARGETID")
    joined.to_parquet(args.output, index=False)


if __name__ == "__main__":
    main()
