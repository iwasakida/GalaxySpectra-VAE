# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.5", "pandas", "pyarrow==26.0.1"]
# ///

"""Measure DESI spectral indices without a trained model."""

import argparse
from pathlib import Path

import numpy as np

BANDS = {
    "oii": ((3695, 3712), (3718, 3738), (3744, 3760)),
    "hbeta": ((4815, 4840), (4847, 4877), (4882, 4907)),
    "oiii5007": ((4978, 4993), (4998, 5019), (5024, 5044)),
    "halpha_nii": ((6470, 6510), (6525, 6606), (6615, 6650)),
    "sii": ((6660, 6690), (6705, 6745), (6755, 6785)),
}


class Diagnostics:
    def __init__(self, wave):
        self.wave = wave
        self.width = np.gradient(wave)
        self.bands = {
            key: tuple((wave >= lo) & (wave <= hi) for lo, hi in windows)
            for key, windows in BANDS.items()
        }
        self.dn = tuple(
            (wave >= lo) & (wave < hi) for lo, hi in ((3850, 3950), (4000, 4100))
        )
        self.continuum = ~np.logical_or.reduce(
            [flags[1] for flags in self.bands.values()]
        )

    def measure(self, values, valid):
        def band_mean(region, flux):
            supported = valid[:, region]
            weights = supported * self.width[region]
            denom = weights.sum(1)
            return np.divide(
                (flux[:, region] * weights).sum(1),
                denom,
                out=np.full(len(flux), np.nan),
                where=denom > 0,
            )

        def coverage(region):
            return valid[:, region].mean(1) >= 0.9

        blue, red = self.dn
        dn_blue, dn_red = (band_mean(b, values * self.wave**2) for b in self.dn)
        output = {
            "dn4000": np.divide(
                dn_red,
                dn_blue,
                out=np.full(len(values), np.nan),
                where=coverage(blue) & coverage(red) & (dn_blue > 0),
            ),
        }
        for name, (left, line, right) in self.bands.items():
            low, high = (band_mean(region, values) for region in (left, right))
            x0, x1 = (self.wave[region].mean() for region in (left, right))
            fraction = (self.wave[line] - x0) / (x1 - x0)
            baseline = low[:, None] * (1 - fraction) + high[:, None] * fraction
            good = (
                coverage(left)
                & coverage(line)
                & coverage(right)
                & (baseline > 0.001).all(1)
            )
            normalized = np.divide(
                values[:, line],
                baseline,
                out=np.zeros_like(baseline),
                where=baseline > 0.001,
            )
            equivalent_width = (
                (normalized - 1) * valid[:, line] * self.width[line]
            ).sum(1)
            equivalent_width[~good] = np.nan
            output[name] = equivalent_width
        return output

    def errors(self, truth, prediction, valid, ivar):
        residual_sq = (prediction - truth) ** 2
        errors = {
            "weighted_mse": (residual_sq * ivar).sum(1) / ivar.sum(1),
            "continuum_rmse": np.sqrt(
                (residual_sq[:, self.continuum] * valid[:, self.continuum]).sum(1)
                / valid[:, self.continuum].sum(1)
            ),
        }
        truth_values = self.measure(truth, valid)
        predicted = self.measure(prediction, valid)
        errors.update(
            {
                f"{name}_abs_error": np.abs(predicted[name] - truth_values[name])
                for name in truth_values
            }
        )
        errors.update(
            {f"reference_{name}": value for name, value in truth_values.items()}
        )
        return errors


def main():
    import pandas as pd

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, default=Path("outputs/desi-dr1-bgs-balanced")
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    identifiers = ["targetid", "shard", "shard_row"]
    metadata = ["continuum_snr", "continuum_scale"]
    rows = pd.read_parquet(
        args.data / "objects.parquet", columns=identifiers + metadata
    )
    if not rows.targetid.is_unique:
        raise ValueError("Duplicate TARGETIDs in input spectra")
    wave = np.load(args.data / "wavelength_angstrom.npy", allow_pickle=False)
    diagnostic = Diagnostics(wave)
    names = ("dn4000", *diagnostic.bands)
    values = {key: np.full(len(rows), np.nan, dtype=np.float32) for key in names}
    groups = rows.groupby("shard")
    for i, (name, group) in enumerate(groups, 1):
        pos = group.shard_row.to_numpy()
        with np.load(args.data / "spectra" / name, allow_pickle=False) as shard:
            np.testing.assert_array_equal(shard["targetid"][pos], group.targetid)
            measurements = diagnostic.measure(shard["flux"][pos], shard["valid"][pos])
        for key, measurement in measurements.items():
            values[key][group.index] = measurement
        if i % 400 == 0 or i == len(groups):
            print(f"Measured {i}/{len(groups)} spectral shards", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = rows[["targetid", *metadata]].assign(
        **{f"observed_{name}": array for name, array in values.items()}
    )
    result.to_parquet(args.output, index=False)


if __name__ == "__main__":
    main()
