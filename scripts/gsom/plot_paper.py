# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib==3.11.2", "numpy==2.5.5", "pandas"]
# ///

"""Render the manuscript's vector figures from its published aggregate tables."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, to_rgba
from matplotlib.ticker import MaxNLocator

matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODELS = ("original_1200", "control_1200", "full")
NAMES = ("Online, 1,200", "Mini-batch, 1,200", "Mini-batch, 246,822")
COLORS = ("#3b4994", "#b16124", "#16776d")
MARKERS = ("o", "s", "D")
FIELDS = {
    "fs_logmstar": (r"$\log_{10}(M_\star/M_\odot)$", "cividis", None),
    "fs_sfr": (r"$\log_{10}(1+\mathrm{SFR}/S_0)$", "magma", 0.01),
    "fs_ssfr": (r"$\log_{10}(1+\mathrm{sSFR}/s_0)$", "viridis", 1e-12),
}
PHYSICS = {
    "fs_logmstar": r"$M_\star$",
    "fs_sfr": "SFR",
    "fs_ssfr": "sSFR",
    "fs_age": "Stellar age",
    "fs_tauv": r"$\tau_V$",
    "observed_dn4000": r"$D_n(4000)$",
    "observed_halpha_nii": r"H$\alpha$+[N II] EW",
    "observed_oiii5007": r"[O III] EW",
}


def mark(ax, letter):
    ax.text(
        0.04,
        0.94,
        f"({letter})",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8,
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1},
    )


def save(fig, path):
    fig.savefig(path, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)


def render_nodes(ax, nodes, values, limits, cmap, extent):
    left, right, bottom, top = extent
    image = np.ones((top - bottom, right - left, 4))
    mapping = ScalarMappable(norm=Normalize(*limits), cmap=cmap)
    colors = mapping.to_rgba(values)
    colors[~np.isfinite(values)] = to_rgba("#d6d6d6")
    image[nodes.gsom_y - bottom, nodes.gsom_x - left] = colors
    ax.pcolormesh(
        np.arange(left, right + 1) - 0.5,
        np.arange(bottom, top + 1) - 0.5,
        image,
        edgecolors="white",
        linewidth=0.22,
    )
    ax.set_aspect("equal")
    ax.set_xticks(np.arange(-12, 12, 6))
    ax.set_yticks(np.arange(-8, 9, 4))
    ax.set(xlim=(left - 0.5, right - 0.5), ylim=(bottom - 0.5, top - 0.5))
    return mapping


def property_maps(tables, output):
    models = [pd.read_csv(tables / f"{name}_node_properties.csv") for name in MODELS]
    combined = pd.concat(models)
    extent = (
        combined.gsom_x.min(),
        combined.gsom_x.max() + 1,
        combined.gsom_y.min(),
        combined.gsom_y.max() + 1,
    )
    fig, axes = plt.subplots(4, 3, figsize=(7.10, 5.32), layout="constrained")
    for col, (field, (label, cmap, scale)) in enumerate(FIELDS.items()):
        medians = [n[field].where(n[f"n_{field}"] >= 5).to_numpy() for n in models]
        if scale is not None:
            medians = [np.log10(1 + values / scale) for values in medians]
        limits = tuple(np.nanquantile(np.concatenate(medians), [0.02, 0.98]))
        for row, (n, values) in enumerate(zip(models, medians)):
            ax = axes[row, col]
            mapping = render_nodes(ax, n, values, limits, cmap, extent)
            mark(ax, "abcdefghi"[row * 3 + col])
            ax.tick_params(labelbottom=False, labelleft=col == 0)
            if col == 0:
                ax.set_ylabel(NAMES[row] + "\n" + r"$y$")
        bar = fig.colorbar(
            mapping,
            ax=axes[:3, col],
            location="top",
            pad=0.015,
            shrink=0.94,
            aspect=26,
            extend="both",
        )
        bar.set_label(label, labelpad=2)
        bar.ax.xaxis.set_major_locator(MaxNLocator(4))
        ax = axes[3, col]
        n = models[-1]
        spread = n[f"iqr_{field}"].where(n[f"n_{field}"] >= 5).to_numpy()
        mapping = render_nodes(
            ax, n, spread, (0, np.nanquantile(spread, 0.98)), "Blues", extent
        )
        mark(ax, "jkl"[col])
        bar = fig.colorbar(
            mapping,
            ax=ax,
            location="bottom",
            pad=0.035,
            shrink=0.94,
            aspect=26,
            extend="max",
        )
        bar.set_label("Interquartile range", labelpad=1)
        bar.ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.set_xlabel(r"$x$", labelpad=0)
        ax.tick_params(labelleft=col == 0)
        if col == 0:
            ax.set_ylabel("Full-sample scatter\n" + r"$y$")
    save(fig, output / "property_maps.pdf")


def calibration(tables, output):
    rows = pd.read_csv(tables / "readout_calibration.csv")
    fig, axes = plt.subplots(
        2,
        3,
        figsize=(7.10, 3.48),
        height_ratios=(2.15, 1),
        sharex="col",
        layout="constrained",
    )
    for i, (key, (label, _, _)) in enumerate(FIELDS.items()):
        top, bottom = axes[:, i]
        sample = rows[rows.property == key]
        lo = min(sample.measured_median.min(), sample.estimate_median.min())
        hi = max(sample.measured_median.max(), sample.estimate_median.max())
        top.plot([lo, hi], [lo, hi], ":", color="0.5", lw=0.8)
        full = sample[sample.model == "full"].sort_values("bin")
        for j, (name, desc, clr, marker) in enumerate(
            zip(MODELS, NAMES, COLORS, MARKERS)
        ):
            series = sample[sample.model == name].sort_values("bin")
            top.plot(
                series.measured_median,
                series.estimate_median,
                marker=marker,
                ms=2.4,
                lw=0.9,
                color=clr,
                label=desc,
            )
            if j == 2:
                top.fill_between(
                    series.measured_median,
                    series.estimate_p16,
                    series.estimate_p84,
                    color=clr,
                    alpha=0.13,
                    linewidth=0,
                )
            else:
                bottom.plot(
                    series.measured_median,
                    full.mae.to_numpy() - series.mae.to_numpy(),
                    color=clr,
                    marker=marker,
                    ms=2.4,
                    lw=0.85,
                )
        top.set_title(label, fontsize=8)
        bottom.axhline(0, color="0.45", ls=":", lw=0.8)
        bottom.set_xlabel("Catalog value")
        for ax in (top, bottom):
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.yaxis.set_major_locator(MaxNLocator(4))
        mark(top, "abc"[i])
        mark(bottom, "def"[i])
    axes[0, 0].set_ylabel("Node estimate")
    axes[1, 0].set_ylabel(r"$\Delta\mathrm{MAE}$")
    axes[0, 1].legend(loc="lower right", fontsize=5.9)
    save(fig, output / "calibration.pdf")


def axis_and_intervals(tables, output):
    axes_results = pd.read_csv(tables / "axis_comparisons.csv")
    intervals = pd.read_csv(tables / "physical_readout_intervals.csv")
    fig, axes = plt.subplots(
        1, 3, figsize=(7.10, 2.7), layout="constrained", width_ratios=(1.24, 1.24, 1.05)
    )
    for col, axis in enumerate(("gsom_x", "gsom_y")):
        ax = axes[col]
        table = axes_results[
            (axes_results["sample"] == "test") & (axes_results.axis == axis)
        ]
        for j, (name, clr, marker) in enumerate(zip(MODELS, COLORS, MARKERS)):
            rho = (
                table[table.model == name]
                .set_index("property")
                .partial_rho.reindex(PHYSICS)
            )
            ax.scatter(
                rho,
                np.arange(len(rho)) + (j - 1) * 0.19,
                color=clr,
                marker=marker,
                s=13,
                label=NAMES[j],
                linewidths=0,
            )
        ax.set(
            yticks=np.arange(len(PHYSICS)),
            yticklabels=list(PHYSICS.values()) if col == 0 else [],
            xlim=(-0.95, 0.95),
            xticks=[-0.8, -0.4, 0, 0.4, 0.8],
            xlabel=rf"Partial rank correlation with ${axis[-1]}$",
        )
        ax.invert_yaxis()
        ax.axvline(0, color=".55", ls=":", lw=0.8)
        mark(ax, "ab"[col])
    axes[0].legend(
        loc="lower left",
        fontsize=5.6,
        frameon=True,
        facecolor="white",
        edgecolor="white",
        framealpha=0.95,
    )
    ax = axes[2]
    show = (
        intervals[(intervals.model == "full") & intervals.property.isin(FIELDS)]
        .set_index("property")
        .reindex(FIELDS)
    )
    x = show.difference.to_numpy()
    ax.errorbar(
        x,
        np.arange(len(x)),
        xerr=[x - show.low, show.high - x],
        color=COLORS[-1],
        fmt="D",
        ms=3,
        capsize=2,
        lw=0.9,
    )
    ax.set(
        yticks=np.arange(len(x)),
        yticklabels=[PHYSICS[k] for k in FIELDS],
        xlabel=r"$\Delta\mathrm{MAE}$ vs online",
        ylim=(-0.65, 2.65),
    )
    ax.invert_yaxis()
    ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.axvline(0, color=".55", ls=":", lw=0.8)
    mark(ax, "c")
    save(fig, output / "physical_summary.pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    manuscript = Path("manuscript/desi-growing-som")
    parser.add_argument("--tables", type=Path, default=manuscript / "tables")
    parser.add_argument("--output", type=Path, default=manuscript / "figures")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
            "font.size": 8,
            "axes.linewidth": 0.6,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.size": 2.7,
            "ytick.major.size": 2.7,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.labelsize": 7.3,
            "ytick.labelsize": 7.3,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    property_maps(args.tables, args.output)
    calibration(args.tables, args.output)
    axis_and_intervals(args.tables, args.output)


if __name__ == "__main__":
    main()
