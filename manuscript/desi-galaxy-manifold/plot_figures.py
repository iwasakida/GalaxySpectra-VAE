# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib==3.11.2", "numpy==2.5.5", "pyarrow==26.0.1"]
# ///

"""Render the DESI VAE paper figures from bundled summaries or interpretation outputs."""

import argparse
from pathlib import Path

import numpy as np
from figure_data import PROPERTIES, collect
from figure_style import (
    BLUE,
    ORANGE,
    TEAL,
    configure,
    plt,
    tag,
    wave_guides,
    wave_ruler,
    write_pdf,
)
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
from plot_mdg import plot_mdg_tables

ROOT = Path(__file__).resolve().parent
STYLES = ((BLUE, "-"), (ORANGE, "--"))


def add_legend(fig, labels):
    handles = [
        Line2D([], [], color=color, ls=style, lw=1.15, label=label)
        for label, (color, style) in zip(labels, STYLES, strict=True)
    ]
    fig.legend(
        handles=handles,
        loc="outside upper center",
        ncols=2,
        fontsize=8.3,
        handlelength=2.4,
        columnspacing=2,
    )


def spectral_grid(labels):
    fig = plt.figure(figsize=(6.62, 4.55), layout="constrained")
    gs = fig.add_gridspec(
        4, 2, height_ratios=[0.19, 1, 1, 1], wspace=0.06, hspace=0.055
    )
    axes = []
    for i in range(2):
        wave_ruler(fig.add_subplot(gs[0, i]))
    for row in range(1, 4):
        for col in range(2):
            ax = fig.add_subplot(gs[row, col])
            wave_guides(ax)
            ax.tick_params(labelbottom=row == 3)
            tag(ax, chr(ord("a") + len(axes)), f"PC{len(axes) + 1}")
            axes.append(ax)
    add_legend(fig, labels)
    fig.supxlabel(r"Rest-frame wavelength ($\AA$)", fontsize=9.5)
    return fig, axes


def decoder_figure(data, outdir):
    labels = (
        r"Weak break, $D_\mathrm{n}(4000)<1.45$",
        r"Strong break, $D_\mathrm{n}(4000)>1.65$",
    )
    fig, axes = spectral_grid(labels)
    wave = data["decoder_wave"]
    for ax, groups in zip(axes, data["decoder_summary"], strict=True):
        for (low, median, high), (color, style) in zip(groups, STYLES, strict=True):
            ax.fill_between(wave, low, high, color=color, alpha=0.16, lw=0)
            ax.plot(wave, median, color=color, ls=style, lw=0.95)
        ax.margins(y=0.14)
    fig.supylabel(r"Change in normalized flux, $\Delta f$", fontsize=9.5)
    write_pdf(fig, outdir / "axis_spectra.pdf")


def shap_profile(data, outdir):
    fig, axes = spectral_grid([f"Seed {seed}" for seed in data["seeds"]])
    for i, ax in enumerate(axes):
        for values, (color, style) in zip(
            data["shap_profile"][:, i], STYLES, strict=True
        ):
            ax.stairs(
                values, data["shap_edges"], baseline=None, color=color, ls=style, lw=1
            )
        ax.set_ylim(0, data["shap_profile"][:, i].max() * 1.18)
    fig.supylabel("Mean absolute SHAP share per band (%)", fontsize=9.5)
    write_pdf(fig, outdir / "shap_wavelength_profiles.pdf")


def shap_example(data, outdir):
    fig = plt.figure(figsize=(6.62, 3.45), layout="constrained")
    gs = fig.add_gridspec(3, 2, height_ratios=(0.18, 1, 0.7), hspace=0.06)
    add_legend(fig, [f"Seed {seed}" for seed in data["seeds"]])
    values = data["shap_example"]
    diff = values[1] - values[0]
    a = 1.14 * np.max(np.abs(values))
    b = 1.17 * np.max(np.abs(diff))
    for col in range(2):
        wave_ruler(fig.add_subplot(gs[0, col]))
        top = fig.add_subplot(gs[1, col])
        bottom = fig.add_subplot(gs[2, col], sharex=top)
        for ax in (top, bottom):
            wave_guides(ax)
        tag(top, "ab"[col], f"PC{col + 3}")
        tag(bottom, "cd"[col], f"PC{col + 3}")
        for v, (color, style) in zip(values[:, col], STYLES, strict=True):
            top.stairs(
                v, data["shap_edges"], baseline=None, color=color, ls=style, lw=1
            )
        bottom.stairs(
            diff[col],
            data["shap_edges"],
            baseline=0,
            fill=True,
            facecolor=TEAL,
            alpha=0.24,
            linewidth=0,
        )
        bottom.stairs(diff[col], data["shap_edges"], baseline=None, color=TEAL, lw=0.95)
        top.set_ylim(-a, a)
        bottom.set_ylim(-b, b)
        top.tick_params(labelbottom=False, labelleft=col == 0)
        bottom.tick_params(labelleft=col == 0)
        if col == 0:
            top.set_ylabel("Signed SHAP\n(training PC SD)")
            bottom.set_ylabel("Repeat − primary\n(training PC SD)")
    fig.supxlabel(r"Rest-frame wavelength ($\AA$)", fontsize=9.5)
    write_pdf(fig, outdir / "shap_signed_example.pdf")


def latent_figure(data, outdir):
    fig, axes = plt.subplots(
        2, 3, figsize=(6.62, 4.13), sharex=True, sharey=True, layout="constrained"
    )
    x, y = data["latent_edges"]
    for j, (_, title, palette) in enumerate(PROPERTIES):
        for i, (key, cmap) in enumerate(
            (("latent_medians", palette), ("latent_iqr", "Blues"))
        ):
            values = data[key][j]
            valid = np.isfinite(values)
            vmin = 0 if i else np.nanquantile(values, 0.02)
            vmax = np.nanquantile(values, 0.98)
            ax = axes[i, j]
            ax.set_facecolor("#ededee")
            mesh = ax.pcolormesh(
                x,
                y,
                np.ma.masked_where(~valid, values),
                cmap=cmap,
                vmin=vmin,
                vmax=vmax,
            )
            cbar = fig.colorbar(
                mesh,
                ax=ax,
                location="top" if i == 0 else "bottom",
                pad=0.025,
                shrink=0.96,
                aspect=22,
                extend="max" if i else "both",
            )
            spread_label = "IQR (dimensionless)" if j == 0 else r"IQR ($\AA$)"
            cbar.set_label(title if i == 0 else spread_label, labelpad=1.5)
            cbar.locator = MaxNLocator(4)
            cbar.update_ticks()
            tag(ax, "abcdef"[i * 3 + j])
            ax.xaxis.set_major_locator(MaxNLocator(4, integer=True))
            ax.yaxis.set_major_locator(MaxNLocator(5, integer=True))
            if j == 0:
                ax.set_ylabel("PC2 (training SD)")
            if i == 1:
                ax.set_xlabel("PC1 (training SD)")
    write_pdf(fig, outdir / "latent_diagnostics.pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "interpretation",
        type=Path,
        nargs="?",
        help="Recompute plotted summaries from the original interpretation directory",
    )
    parser.add_argument(
        "--snapshot", type=Path, default=ROOT / "tables" / "figure_profiles.npz"
    )
    parser.add_argument(
        "--write-snapshot",
        action="store_true",
        help="Replace the snapshot with recomputed summaries",
    )
    parser.add_argument("--tables", type=Path, default=ROOT / "tables")
    parser.add_argument("--outdir", type=Path, default=ROOT / "figures")
    args = parser.parse_args()
    if args.write_snapshot and args.interpretation is None:
        parser.error("--write-snapshot requires an interpretation directory")
    if args.interpretation is None:
        with np.load(args.snapshot, allow_pickle=False) as snapshot:
            data = dict(snapshot)
    else:
        data = collect(args.interpretation)
        if args.write_snapshot:
            np.savez_compressed(args.snapshot, **data)
    args.outdir.mkdir(parents=True, exist_ok=True)
    configure()
    latent_figure(data, args.outdir)
    decoder_figure(data, args.outdir)
    shap_profile(data, args.outdir)
    shap_example(data, args.outdir)
    plot_mdg_tables(args.tables, args.outdir / "mdg_noise_and_ew.pdf")


if __name__ == "__main__":
    main()
