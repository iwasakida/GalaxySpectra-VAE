# /// script
# requires-python = ">=3.12"
# dependencies = ["duckdb==2.0.1", "pyarrow==26.0.1"]
# ///

"""Export one DESI DR1 galaxy row per primary TARGETID, with emission-line flags."""

import argparse
import csv
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import duckdb
import pyarrow as pa
import pyarrow.csv as arrow_csv
import pyarrow.parquet as pq

ENDPOINT = "https://datalab.noirlab.edu/query/query"
RADIAL_BINS = (0.01, 0.05, 0.1, 0.15, 0.2, 0.3, 0.45, 0.6, 0.8, 1, 1.2, 1.5, 2, 3)
SOURCE_SELECTION = "z.zcat_primary AND z.spectype='GALAXY'"
LINES = {
    "OII": (("oii_3726", 3727.092), ("oii_3729", 3729.875)),
    "Hbeta": (("hbeta", 4862.683),),
    "OIII": (("oiii_5007", 5008.240),),
    "Halpha": (("halpha", 6564.613),),
    "NII": (("nii_6584", 6585.27),),
    "SII": (("sii_6716", 6718.295), ("sii_6731", 6732.674)),
}
TYPES = {
    "targetid": pa.int64(),
    "healpix": pa.int32(),
    "ra_deg": pa.float64(),
    "dec_deg": pa.float64(),
    "z": pa.float64(),
    "zerr": pa.float32(),
    "zwarn": pa.int64(),
    "deltachi2": pa.float32(),
    "survey": pa.string(),
    "program": pa.string(),
    "desi_target": pa.int64(),
    "bgs_target": pa.int64(),
    "line_catalog_match": pa.uint8(),
    "nominal_coverage_mask": pa.uint8(),
    "measured_mask": pa.uint8(),
    "detected_mask": pa.uint8(),
}


def emission_query():
    groups = {"nominal_coverage_mask": [], "measured_mask": [], "detected_mask": []}
    for i, components in enumerate(LINES.values()):
        covered, measured, detected = [], [], []
        for name, wavelength in components:
            flux = f"a.{name}_flux"
            ivar = f"a.{name}_flux_ivar"
            covered.append(f"({wavelength}*(1+z.z) BETWEEN 3600 AND 9800)")
            measured.extend(
                (
                    f"({ivar}>0 AND {ivar}<'Infinity'::float8)",
                    f"({flux}>'-Infinity'::float8 AND {flux}<'Infinity'::float8)",
                )
            )
            detected.append(f"({flux}>0 AND {flux}::float8*{flux}::float8*{ivar}>=9)")
        coverage = " AND ".join(covered)
        measurement = " AND ".join([coverage, *measured])
        detection = f"{measurement} AND ({' OR '.join(detected)})"
        for key, condition in zip(groups, (coverage, measurement, detection)):
            groups[key].append(f"CASE WHEN {condition} THEN {1 << i} ELSE 0 END")
    return ",\n".join(
        f"({' + '.join(parts)}) AS {key}" for key, parts in groups.items()
    )


QUERY = f"""
SELECT z.targetid, z.healpix, z.mean_fiber_ra AS ra_deg, z.mean_fiber_dec AS dec_deg,
       z.z, z.zerr, z.zwarn, z.deltachi2, z.survey, z.program, z.desi_target, z.bgs_target,
       CASE WHEN a.targetid IS NULL THEN 0 ELSE 1 END AS line_catalog_match,
       {emission_query()}
FROM desi_dr1.zpix AS z
LEFT JOIN desi_dr1.agngal AS a
    ON a.targetid=z.targetid AND a.healpix=z.healpix AND a.survey=z.survey AND a.program=z.program
WHERE {SOURCE_SELECTION} AND z.healpix >= {{lower}} AND z.healpix < {{upper}}
""".strip()


def request_csv(query):
    params = urlencode({"sql": query, "ofmt": "csv", "async": "False"})
    request = Request(
        f"{ENDPOINT}?{params}",
        headers={
            "X-DL-AuthToken": "anonymous.0.0.anon_access",
            "User-Agent": "DESI-DR1-catalog/1.0",
        },
    )
    return urlopen(request, timeout=180)


def ranges(counts, limit):
    start, stop, total = None, None, 0
    for pixel, n in counts:
        if total and total + n > limit:
            yield start, stop, total
            start, total = None, 0
        if start is None:
            start = pixel
        stop, total = pixel + 1, total + n
    if total:
        yield start, stop, total


def export(output, group):
    lower, upper, expected = group
    name = f"healpix-{lower:05}-{upper:05}.parquet"
    destination = output / name
    if destination.exists() and pq.read_metadata(destination).num_rows == expected:
        return
    query = QUERY.format(lower=lower, upper=upper)
    with TemporaryDirectory(prefix=".work-", dir=output) as work:
        pending = Path(work) / name
        for attempt in range(3):
            try:
                with request_csv(query) as response:
                    header = response.readline().decode().strip()
                    if header.split(",") != list(TYPES):
                        raise ValueError(f"Data Lab returned {header[:160]!r}")
                    # The stream follows the consumed header and is never written as a CSV.
                    reader = arrow_csv.open_csv(
                        pa.input_stream(response),
                        read_options=arrow_csv.ReadOptions(
                            column_names=list(TYPES), block_size=4 << 20
                        ),
                        convert_options=arrow_csv.ConvertOptions(
                            column_types=TYPES, strings_can_be_null=True
                        ),
                    )
                    count = 0
                    with pq.ParquetWriter(
                        pending, reader.schema, compression="zstd"
                    ) as writer:
                        for batch in reader:
                            count += batch.num_rows
                            writer.write_batch(batch)
                if count != expected:
                    raise ValueError(
                        f"expected {expected:,} primary targets, received {count:,}"
                    )
                pending.replace(destination)
                print(f"{name}: {count:,} rows", flush=True)
                return
            except (OSError, ValueError, pa.ArrowException) as exc:
                if attempt == 2:
                    raise RuntimeError(f"{name}: {exc}") from exc
                time.sleep(2**attempt)


def aggregate(root, expected):
    con = duckdb.connect()
    con.execute("SET memory_limit='768MB'")
    pattern = str(root / "catalog" / "*.parquet").replace("'", "''")
    con.execute(f"CREATE VIEW source AS SELECT * FROM read_parquet('{pattern}')")
    total, unique = con.execute(
        "SELECT count(*), count(DISTINCT targetid) FROM source"
    ).fetchone()
    if total != expected or unique != total:
        raise ValueError(
            f"expected {expected:,} unique targets; found {total:,} rows, {unique:,} IDs"
        )

    bins = ["WHEN z IS NULL OR NOT isfinite(z) THEN -2", "WHEN z < 0 THEN -1"]
    bins.extend(f"WHEN z < {edge} THEN {i}" for i, edge in enumerate(RADIAL_BINS))
    bins.append(f"ELSE {len(RADIAL_BINS)}")
    con.execute(
        "CREATE VIEW binned AS SELECT *, CASE "
        + " ".join(bins)
        + " END AS band FROM source"
    )
    metrics = [
        "count(*) AS galaxy_count",
        "count_if(zwarn=0) AS good_redshift_count",
        "count_if(line_catalog_match=1) AS line_catalog_count",
        "count_if(line_catalog_match=1 AND zwarn=0) AS good_line_catalog_count",
    ]
    for i, name in enumerate(LINES):
        for kind, column in (
            ("in_band", "nominal_coverage_mask"),
            ("measured", "measured_mask"),
            ("detected", "detected_mask"),
        ):
            has_flag = f"({column} & {1 << i}) != 0"
            metrics.extend(
                (
                    f"count_if({has_flag}) AS {name}_{kind}",
                    f"count_if({has_flag} AND zwarn=0) AS {name}_{kind}_good_z",
                )
            )
    report = con.execute(
        f"SELECT band, {', '.join(metrics)} FROM binned GROUP BY band ORDER BY band"
    )
    fields = [col[0] for col in report.description]
    edges = (0, *RADIAL_BINS, None)
    with (root / "counts_by_redshift.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["z_range", *fields[1:]])
        for band, *counts in report.fetchall():
            if band == -2:
                label = "missing/nonfinite"
            elif band == -1:
                label = "z<0"
            elif edges[band + 1] is None:
                label = f"{edges[band]}+"
            else:
                label = f"[{edges[band]},{edges[band + 1]})"
            writer.writerow([label, *counts])

    invalid = con.execute("""
        SELECT count(*) FROM source WHERE
        (detected_mask & measured_mask) != detected_mask
        OR (measured_mask & nominal_coverage_mask) != measured_mask
        OR (line_catalog_match=0 AND measured_mask!=0)
    """).fetchone()[0]
    if invalid:
        raise ValueError(f"invalid line masks for {invalid:,} targets")
    quality = con.execute(
        "SELECT count_if(zwarn=0), count_if(line_catalog_match=1) FROM source"
    ).fetchone()
    print(
        f"Verified {total:,} unique primary galaxy targets, {quality[0]:,} with ZWARN=0, {quality[1]:,} matched line records."
    )
    (root / "metadata.json").write_text(
        json.dumps(
            {
                "source": "NOIRLab Astro Data Lab / DESI DR1 zpix and agngal",
                "selection": SOURCE_SELECTION,
                "unique_targets": total,
                "good_redshifts": quality[0],
                "matching_emission_line_records": quality[1],
                "nominal_observed_wavelength_angstrom": [3600, 9800],
                "line_mask_bits": {name: i for i, name in enumerate(LINES)},
                "rest_wavelengths_vacuum_angstrom": LINES,
                "measured_definition": "Matched agngal row, nominal band, finite flux and positive finite flux IVAR for every listed component.",
                "detected_definition": "Measured and at least one listed component with positive flux and flux times sqrt(IVAR) >= 3.",
                "coordinate_definition": "Mean coadd fiber position in degrees, not imaging centroid.",
            },
            indent=2,
        )
        + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--chunk-rows", type=int, default=360_000)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.chunk_rows < 10_000 or not 1 <= args.workers <= 5:
        parser.error("use at least 10,000 rows per chunk and 1–5 workers")
    root = args.output_dir
    root.mkdir(parents=True, exist_ok=True)
    stats = root / "healpix_counts.csv"
    if not stats.exists():
        counts_query = f"SELECT healpix, count(*) AS n FROM desi_dr1.zpix AS z WHERE {SOURCE_SELECTION} GROUP BY healpix ORDER BY healpix"
        with request_csv(counts_query) as response:
            data = response.read()
        if not data.startswith(b"healpix,n"):
            raise ValueError(f"invalid HEALPix count response: {data[:160]!r}")
        stats.write_bytes(data)
    with stats.open() as stream:
        counts = [(int(r["healpix"]), int(r["n"])) for r in csv.DictReader(stream)]
    groups = list(ranges(counts, args.chunk_rows))
    output = root / "catalog"
    output.mkdir(exist_ok=True)
    (root / "catalog_query.sql").write_text(QUERY + "\n")
    print(
        f"{len(groups)} chunks, {sum(n for _, n in counts):,} expected rows", flush=True
    )
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(lambda group: export(output, group), groups))
    aggregate(root, sum(n for _, n in counts))


if __name__ == "__main__":
    main()
