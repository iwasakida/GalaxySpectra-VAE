# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy==2.5.5", "pandas==3.1.2", "matplotlib==3.11.2"]
# ///

"""Plot the saved four-dimensional representations without loading a VAE."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
AXES = ["D1", "D2", "D3", "D4"]
# Approximate bounds of Figure 1 in Iwasaki et al. (2023).
D1_RANGE = (-2.5, 2.5)
D2_RANGE = (-2.5, 3.5)
PHYSICS = {
    "log_M*": (r"$\log_{10}(M_*/M_\odot)$", "Spectral_r"),
    "logSFR_SED": (
        r"$\log_{10}(\mathrm{SFR}/[M_\odot\,\mathrm{yr}^{-1}])$",
        "Spectral",
    ),
    "logsSFR": (r"$\log_{10}(\mathrm{sSFR}/[\mathrm{yr}^{-1}])$", "Spectral"),
}
MORPHOLOGY = {
    "TType": "T-Type",
    "Pdisk": "Disk",
    "Pedgeon": "Edge-on",
    "PbarGZ2": "Bar (GZ2)",
    "PbarNair10": "Bar (Nair & Abraham)",
    "Pbulge": "Bulge",
    "Pcigar": "Cigar-shaped",
    "PS0": "S0",
    "Pmerg": "Merger",
}


def load_catalog(data_dir, suffix, fields):
    table = pd.read_csv(data_dir / f"df_{suffix}.csv", index_col=0)
    latent = np.load(data_dir / f"Latent_variables_{suffix}.npy", allow_pickle=False)
    if latent.shape != (len(table), len(AXES)):
        raise ValueError(
            f"{suffix}: expected latent shape {(len(table), len(AXES))}, got {latent.shape}"
        )
    # The exported arrays and tables are paired by row position, as in notebook 4-0.
    return (
        table.loc[:, fields].reset_index(drop=True).assign(**dict(zip(AXES, latent.T)))
    )


def draw_panel(fig, ax, table, field, label, cmap, x_edges, y_edges, min_count):
    values = table.loc[:, ["D1", "D2", field]]
    values = values[np.isfinite(values).all(axis=1)]
    visible = values[
        values["D1"].between(x_edges[0], x_edges[-1])
        & values["D2"].between(y_edges[0], y_edges[-1])
    ]
    bins = len(x_edges) - 1
    x_bin = np.minimum(
        np.searchsorted(x_edges, visible["D1"], side="right") - 1, bins - 1
    )
    y_bin = np.minimum(
        np.searchsorted(y_edges, visible["D2"], side="right") - 1, bins - 1
    )
    grouped = visible[field].groupby([y_bin, x_bin]).agg(["size", "median"])
    supported = grouped[grouped["size"] >= min_count]
    if supported.empty:
        raise ValueError(f"{field}: no bins have at least {min_count} finite rows")
    grid = np.full((bins, bins), np.nan)
    row, col = supported.index.to_frame(index=False).to_numpy().T
    grid[row, col] = supported["median"]
    mesh = ax.pcolormesh(x_edges, y_edges, grid, cmap=cmap, rasterized=True)
    ax.set(xlabel="D1", ylabel="D2", title=label)
    fig.colorbar(mesh, ax=ax, label="Median")
    print(
        f"{field}: {len(visible):,} of {len(values):,} finite rows in range, {len(supported):,} bins shown"
    )


def save_maps(panels, rows, columns, path, bins, min_count):
    x_edges = np.linspace(*D1_RANGE, bins + 1)
    y_edges = np.linspace(*D2_RANGE, bins + 1)
    fig, axes = plt.subplots(
        rows, columns, figsize=(4.6 * columns, 3.6 * rows), layout="constrained"
    )
    for ax, panel in zip(axes.flat, panels):
        draw_panel(fig, ax, *panel, x_edges, y_edges, min_count)
    fig.savefig(path)
    if rows == 2:
        fig.savefig(path.with_suffix(".png"), dpi=180)
    plt.close(fig)


def summarize(catalog, table):
    rows = []
    for field in table.columns.drop(AXES):
        for axis in AXES:
            pair = table[[field, axis]]
            pair = pair[np.isfinite(pair).all(axis=1)]
            rho = pair.rank().corr().loc[field, axis]
            rows.append((catalog, field, axis, len(pair), rho))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "Data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs" / "latent")
    parser.add_argument("--bins", type=int, default=50, help="bins per axis")
    parser.add_argument(
        "--min-count", type=int, default=5, help="finite rows required per plotted bin"
    )
    args = parser.parse_args()
    if args.bins < 2 or args.min_count < 1:
        parser.error("--bins must be at least 2 and --min-count must be positive")

    physics = load_catalog(
        args.data_dir,
        "X2",
        [*PHYSICS, "exp_met", "exp_veldisp", "exp_tau", "A_FUV", "A_B", "A_V"],
    )
    morphology = load_catalog(args.data_dir, "mophology", list(MORPHOLOGY))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    panels = [(physics, field, *style) for field, style in PHYSICS.items()]
    panels.append((morphology, "TType", MORPHOLOGY["TType"], "plasma"))
    save_maps(
        panels,
        2,
        2,
        args.output_dir / "latent_space_fig1.pdf",
        args.bins,
        args.min_count,
    )

    panels = [
        (morphology, field, label, "plasma") for field, label in MORPHOLOGY.items()
    ]
    save_maps(
        panels,
        3,
        3,
        args.output_dir / "latent_space_morphology.pdf",
        args.bins,
        args.min_count,
    )

    rows = summarize("X2", physics) + summarize("morphology", morphology)
    summary = pd.DataFrame(
        rows, columns=["catalog", "property", "axis", "n", "spearman_rho"]
    )
    summary.to_csv(
        args.output_dir / "latent_spearman.csv", index=False, float_format="%.8g"
    )
    print(f"Saved maps and correlations in {args.output_dir}")


if __name__ == "__main__":
    main()
