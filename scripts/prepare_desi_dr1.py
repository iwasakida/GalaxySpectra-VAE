# /// script
# requires-python = ">=3.12"
# dependencies = ["astropy==8.0.3", "numpy==2.5.5"]
# ///

"""Retrieve and preprocess public DESI DR1 BGS Bright optical spectra."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen

import numpy as np
from astropy.io import fits

BASE = "https://data.desi.lbl.gov/public/dr1/spectro/redux/iron/healpix/main/bright"
BANDS = ("B", "R", "Z")
WAVE = np.linspace(3700.0, 8350.0, 4000)
SPLITS = ("train", "validation", "test")
MIN_COVERAGE = 0.95
MIN_CONTINUUM_COVERAGE = 0.90
QC_WINDOWS = {
    "continuum": (5000, 5500),
    "oii": (3718, 3738),
    "oiii": (4996, 5020),
    "halpha": (6554, 6575),
    "dn4000_blue": (3850, 3950),
    "dn4000_red": (4000, 4100),
}
WINDOW_BINS = {
    name: (WAVE >= lower) & (WAVE <= upper)
    for name, (lower, upper) in QC_WINDOWS.items()
}


def retrieve(directory, base, name, expected=None):
    path = directory / name
    temporary = path.with_suffix(path.suffix + ".part")
    candidate = path if path.is_file() else temporary
    if candidate == temporary:
        with (
            urlopen(f"{base}/{name}", timeout=60) as response,
            temporary.open("wb") as stream,
        ):
            copyfileobj(response, stream, length=1024 * 1024)
    if expected is not None:
        with candidate.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"Checksum mismatch: {candidate}")
    if candidate == temporary:
        temporary.replace(path)
    return path


def source_files(directory, pixel):
    group = pixel // 100
    base = f"{BASE}/{group}/{pixel}"
    manifest = directory / f"{pixel}.sha256sum"
    if not manifest.exists():
        manifest = retrieve(
            directory, base, f"redux_iron_healpix_main_bright_{group}_{pixel}.sha256sum"
        )
    checksums = {}
    for line in manifest.read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        checksums[Path(name.lstrip("*")).name] = digest
    names = [f"{kind}-main-bright-{pixel}.fits" for kind in ("redrock", "coadd")]
    paths = [retrieve(directory, base, name, checksums[name]) for name in names]
    return paths, {f"{base}/{name}": checksums[name] for name in names}


def bin_edges(centers):
    middle = (centers[:-1] + centers[1:]) / 2
    return np.r_[2 * centers[0] - middle[0], middle, 2 * centers[-1] - middle[-1]]


def resample(wavelength, flux, ivar, redshift, grid=WAVE):
    """Average overlapping Å bins and propagate diagonal statistical variance."""
    source = bin_edges(wavelength / (1 + redshift))
    dest = bin_edges(grid)
    first = np.searchsorted(source, dest[:-1], side="right") - 1
    end = np.searchsorted(source, dest[1:], side="left")
    indices = first[:, None] + np.arange(max(1, int(np.max(end - first))))
    inside = (indices >= 0) & (indices < len(wavelength))
    index = np.clip(indices, 0, len(wavelength) - 1)
    overlap = np.minimum(source[index + 1], dest[1:, None]) - np.maximum(
        source[index], dest[:-1, None]
    )
    observed = inside & (ivar[index] > 0)
    weight = np.where(observed, np.maximum(overlap, 0), 0)
    width = weight.sum(axis=1)
    complete = width >= np.diff(dest) * (1 - 1e-8)
    weighted = (weight * flux[index]).sum(axis=1)
    variance_sum = np.divide(
        weight**2, ivar[index], out=np.zeros_like(weight), where=observed
    ).sum(axis=1)
    valid = complete & (variance_sum > 0)
    resampled_flux = np.divide(weighted, width, out=np.zeros_like(width), where=valid)
    resampled_ivar = np.divide(
        width**2, variance_sum, out=np.zeros_like(width), where=valid
    )
    return resampled_flux, resampled_ivar


def read_pixel(paths, pixel, counts):
    with fits.open(paths[0]) as catalog, fits.open(paths[1]) as coadd:
        redshifts = catalog["REDSHIFTS"].data
        targets = catalog["FIBERMAP"].data
        coadd_ids = coadd["FIBERMAP"].data["TARGETID"]
        if not np.array_equal(redshifts["TARGETID"], targets["TARGETID"]):
            raise ValueError(f"{pixel}: redrock tables have different target order")
        if len(np.unique(coadd_ids)) != len(coadd_ids):
            raise ValueError(f"{pixel}: duplicate TARGETID in coadd")
        index_for_id = {int(target): i for i, target in enumerate(coadd_ids)}
        z = redshifts["Z"]
        selected = (targets["BGS_TARGET"] & 2) != 0
        counts["input"] = len(z)
        counts["bgs_bright"] = int(selected.sum())
        for name, criteria in (
            ("galaxy", redshifts["SPECTYPE"] == "GALAXY"),
            (
                "good_redshift",
                (redshifts["ZWARN"] == 0) & (redshifts["DELTACHI2"] > 40),
            ),
            ("redshift_range", (z > 0.01) & (z < 0.1)),
        ):
            selected &= criteria
            counts[name] = int(selected.sum())
        counts.update(coverage=0, continuum_coverage=0, accepted=0)
        wavelengths = [coadd[f"{band}_WAVELENGTH"].data for band in BANDS]
        start = min(wave[0] for wave in wavelengths)
        steps = [np.rint((wave - start) / 0.8).astype(int) for wave in wavelengths]
        common_grid = start + 0.8 * np.arange(max(index[-1] for index in steps) + 1)
        if any(
            not np.allclose(common_grid[index], wave, atol=1e-4, rtol=0)
            for index, wave in zip(steps, wavelengths)
        ):
            raise ValueError(f"{pixel}: camera wavelength grids do not align at 0.8 Å")
        normalizing_window = WINDOW_BINS["continuum"]
        for row in np.flatnonzero(selected):
            target = int(redshifts["TARGETID"][row])
            position = index_for_id[target]
            weighted_flux = np.zeros(len(common_grid))
            total_ivar = np.zeros(len(common_grid))
            for band, indices in zip(BANDS, steps):
                flux = coadd[f"{band}_FLUX"].section[position, :]
                ivar = coadd[f"{band}_IVAR"].section[position, :]
                mask = coadd[f"{band}_MASK"].section[position, :]
                valid = np.isfinite(flux) & np.isfinite(ivar) & (ivar > 0) & (mask == 0)
                weighted_flux[indices[valid]] += flux[valid] * ivar[valid]
                total_ivar[indices[valid]] += ivar[valid]
            flux = np.divide(
                weighted_flux,
                total_ivar,
                out=np.zeros_like(total_ivar),
                where=total_ivar > 0,
            )
            spectrum, ivar = resample(common_grid, flux, total_ivar, float(z[row]))
            valid = ivar > 0
            coverage = float(valid.mean())
            normalization = valid & normalizing_window
            if coverage < MIN_COVERAGE:
                continue
            counts["coverage"] += 1
            if normalization.sum() < normalizing_window.sum() * MIN_CONTINUUM_COVERAGE:
                continue
            counts["continuum_coverage"] += 1
            scale = float(np.median(spectrum[normalization]))
            if not np.isfinite(scale) or scale <= 0:
                continue
            normalized_flux = (spectrum / scale).astype("float32")
            normalized_ivar = (ivar * scale**2).astype("float32")
            if (
                not np.isfinite(normalized_flux).all()
                or not np.isfinite(normalized_ivar).all()
                or not np.array_equal(normalized_ivar > 0, valid)
            ):
                raise ValueError(
                    f"{pixel}: normalization out of float32 range for {target}"
                )
            counts["accepted"] += 1
            yield (
                {
                    "targetid": target,
                    "healpix": pixel,
                    "ra_deg": float(targets["TARGET_RA"][row]),
                    "dec_deg": float(targets["TARGET_DEC"][row]),
                    "z": float(z[row]),
                    "deltachi2": float(redshifts["DELTACHI2"][row]),
                    "valid_fraction": coverage,
                    "continuum_scale": scale,
                    "continuum_snr_median": float(
                        np.median(
                            spectrum[normalization] * np.sqrt(ivar[normalization])
                        )
                    ),
                    **{
                        f"{name}_valid_fraction": float(valid[window].mean())
                        for name, window in WINDOW_BINS.items()
                    },
                },
                normalized_flux,
                normalized_ivar,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    for split in SPLITS:
        parser.add_argument(f"--{split}-pix", type=int, nargs="+", required=True)
    args = parser.parse_args()
    pixels = {split: getattr(args, f"{split}_pix") for split in SPLITS}
    all_pixels = [pixel for group in pixels.values() for pixel in group]
    if len(set(all_pixels)) != len(all_pixels) or any(
        not 0 <= pixel < 12 * 64**2 for pixel in all_pixels
    ):
        parser.error("provide distinct NSIDE=64 HEALPix numbers")
    if args.output_dir.exists():
        parser.error("use a new output directory")
    args.raw.mkdir(exist_ok=True, parents=True)

    sources = {}
    samples = {}
    selection_counts = []
    seen = set()
    for split, group in pixels.items():
        samples[split] = []
        for pixel in group:
            paths, manifest = source_files(args.raw, pixel)
            sources.update(manifest)
            counts = {"split": split, "healpix": pixel}
            for record, flux, ivar in read_pixel(paths, pixel, counts):
                if record["targetid"] in seen:
                    raise ValueError(f"Duplicate TARGETID: {record['targetid']}")
                seen.add(record["targetid"])
                samples[split].append((record, flux, ivar))
            selection_counts.append(counts)
        if not samples[split]:
            raise ValueError(f"No spectra passed the selection in {split}")

    args.output_dir.mkdir(parents=True, exist_ok=False)
    np.save(args.output_dir / "wavelength_angstrom.npy", WAVE)
    with (args.output_dir / "objects.csv").open("w", newline="") as stream:
        fields = ["split", "row", *samples["train"][0][0]]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for split, rows in samples.items():
            metadata, flux, ivar = zip(*rows)
            flux, ivar = np.stack(flux), np.stack(ivar)
            np.save(args.output_dir / f"{split}.npy", flux)
            np.save(args.output_dir / f"{split}_ivar.npy", ivar)
            np.save(args.output_dir / f"{split}_mask.npy", ivar > 0)
            writer.writerows(
                dict(record, split=split, row=i) for i, record in enumerate(metadata)
            )
            print(f"{split}: {len(rows)} spectra from {pixels[split]}")
    with (args.output_dir / "selection_counts.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(selection_counts[0]))
        writer.writeheader()
        writer.writerows(selection_counts)
    (args.output_dir / "provenance.json").write_text(
        json.dumps(
            {
                "release": "DESI DR1 iron main/bright",
                "pixels": pixels,
                "sha256": sources,
                "redshift_bounds_exclusive": [0.01, 0.1],
                "min_deltachi2_exclusive": 40,
                "min_coverage": MIN_COVERAGE,
                "min_normalization_window_coverage": MIN_CONTINUUM_COVERAGE,
                "normalization_window_A": QC_WINDOWS["continuum"],
                "qc_windows_A": QC_WINDOWS,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
