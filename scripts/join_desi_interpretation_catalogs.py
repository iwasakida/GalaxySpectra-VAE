# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5", "pyarrow==26.0.1", "astropy==8.0.3"]
# ///

"""Join verified public BGS-group and FastSpecFit catalogs to DESI latent rows."""

import argparse
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from astropy.io import fits

HPS = (0, 8, 9, 10, 11)
LINES = (
    "OII_3726",
    "OII_3729",
    "HBETA",
    "OIII_5007",
    "HALPHA",
    "NII_6584",
    "SII_6716",
    "SII_6731",
)


def join_positions(ids, source):
    source = np.asarray(source, dtype=np.int64)
    order = np.argsort(source)
    sorted_ids = source[order]
    at = np.searchsorted(sorted_ids, ids).clip(max=len(source) - 1)
    match = sorted_ids[at] == ids
    neighbors = np.minimum(at + 1, len(source) - 1)
    unique = (at == neighbors) | (sorted_ids[at] != sorted_ids[neighbors])
    return order[at], match & unique


def float_array(values):
    return np.asarray(values, dtype=np.float64)


def buffers(data, rows, name, values):
    if name not in data:
        data[name] = np.full(len(data["targetid"]), np.nan)
    if np.any(np.isfinite(data[name][rows])):
        raise ValueError(f"Duplicate accepted source row for {name}")
    data[name][rows] = values


def attach_groups(data, path):
    with fits.open(path, memmap=True) as h:
        group = h["GALAXIES"].data
        pos, match = join_positions(data["targetid"], group["TARGETID"])
        accepted = match & (group["Z_ASSIGNED_FLAG"][pos] == 0)
        accepted &= np.isclose(group["Z"][pos], data["z"], rtol=0, atol=1e-4)
        idx = np.flatnonzero(accepted)
        pos = pos[idx]
        data["group_match"] = accepted
        for name in (
            "APP_MAG_R",
            "ABS_MAG_R",
            "G_R",
            "LOGMSTAR",
            "QUIESCENT",
            "IS_SAT",
        ):
            values = float_array(group[name][pos])
            if name == "LOGMSTAR":
                values[(values < 5) | (values > 14)] = np.nan
            buffers(data, idx, f"group_{name.lower()}", values)
    print(f"BGS Group observed-redshift matches: {len(idx)}", flush=True)


def attach_fastspec(data, cache, pixels):
    present = np.zeros(len(data["targetid"]), dtype=bool)
    for hp in pixels:
        path = cache / f"fastspec-iron-main-bright-nside1-hp{hp:02d}.fits"
        if not path.is_file():
            raise FileNotFoundError(path)
        query = np.flatnonzero(data["healpix"] // 4096 == hp)
        with fits.open(path, memmap=True) as h:
            meta, spec, lines = (
                h[name].data for name in ("METADATA", "SPECPHOT", "FASTSPEC")
            )
            if not np.array_equal(
                meta["TARGETID"], spec["TARGETID"]
            ) or not np.array_equal(meta["TARGETID"], lines["TARGETID"]):
                raise ValueError(
                    f"FastSpecFit extensions differ in row order for hp{hp}"
                )
            pos, accepted = join_positions(data["targetid"][query], meta["TARGETID"])
            accepted &= meta["HEALPIX"][pos] == data["healpix"][query]
            accepted &= np.isclose(meta["Z"][pos], data["z"][query], rtol=0, atol=1e-4)
            idx = query[accepted]
            pos = pos[accepted]
            if present[idx].any():
                raise ValueError("FastSpecFit match appeared in two files")
            present[idx] = True
            for col in (
                "LOGMSTAR",
                "SFR",
                "TAUV",
                "AGE",
                "ZZSUN",
                "VDISP",
                "DN4000",
                "DN4000_IVAR",
            ):
                values = float_array(spec[col][pos])
                if col == "LOGMSTAR":
                    values[(values < 5) | (values > 14)] = np.nan
                elif col in ("SFR", "AGE", "VDISP", "DN4000"):
                    values[values <= 0] = np.nan
                buffers(data, idx, f"fs_{col.lower()}", values)
            ls_g = float_array(meta["FLUX_G"][pos]) / float_array(
                meta["MW_TRANSMISSION_G"][pos]
            )
            ls_r = float_array(meta["FLUX_R"][pos]) / float_array(
                meta["MW_TRANSMISSION_R"][pos]
            )
            g_r = np.where(
                (ls_g > 0) & (ls_r > 0),
                -2.5 * np.log10(np.maximum(ls_g, 1e-12) / np.maximum(ls_r, 1e-12)),
                np.nan,
            )
            fiber_r = float_array(meta["FIBERFLUX_R"][pos])
            total_r = float_array(meta["FLUX_R"][pos])
            fiberfrac = np.divide(
                fiber_r,
                total_r,
                out=np.full(len(pos), np.nan),
                where=(total_r > 0) & (fiber_r > 0),
            )
            buffers(data, idx, "fs_gr", g_r)
            buffers(data, idx, "fs_fiber_fraction_r", fiberfrac)
            buffers(
                data,
                idx,
                "fs_r_mag",
                np.where(
                    ls_r > 0, 22.5 - 2.5 * np.log10(np.maximum(ls_r, 1e-12)), np.nan
                ),
            )
            for name in LINES:
                for suffix in ("FLUX", "FLUX_IVAR"):
                    key = f"{name}_{suffix}"
                    buffers(
                        data, idx, f"fs_{key.lower()}", float_array(lines[key][pos])
                    )
        print(f"FastSpecFit hp{hp:02d} matches: {len(idx)}", flush=True)
    data["fs_match"] = present
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--pixels", nargs="+", type=int, default=HPS)
    args = parser.parse_args()
    root = args.root
    raw = pq.read_table(
        root / "latent_coordinates.parquet",
        columns=["targetid", "healpix", "z", "split"],
    )
    keep = raw["split"].to_numpy() != "train"
    data = {name: raw[name].to_numpy()[keep] for name in raw.column_names}
    cache = root / "catalog-cache"
    attach_groups(data, cache / "bgs-groups-dr1-v1.0.fits")
    attach_fastspec(data, cache, args.pixels)
    temp = root / "physical_catalog.part"
    pq.write_table(pa.table(data), temp, compression="zstd")
    temp.replace(root / "physical_catalog.parquet")


if __name__ == "__main__":
    main()
