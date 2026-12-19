"""Draw the MDG appendix from the existing summary statistics."""

import csv

from figure_style import BLUE, GREY, ORANGE, TEAL, ZERO, configure, plt, tag, write_pdf
from matplotlib.ticker import MaxNLocator, PercentFormatter

REPRESENTATIONS = ("Observed flux", "VAE 20261218", "VAE 20261219")
STYLES = ((GREY, "o"), (BLUE, "s"), (ORANGE, "D"))


def plot_mdg(noise, ew, path):
    configure()
    fig, axes = plt.subplots(
        1,
        3,
        figsize=(6.68, 2.10),
        layout="constrained",
        gridspec_kw={"width_ratios": (1, 0.8, 1.18)},
    )
    a, b, c = axes
    for i, (row, (color, marker)) in enumerate(zip(noise, STYLES, strict=True)):
        mid = float(row["median_overlap"])
        a.errorbar(
            mid,
            i,
            xerr=[[mid - float(row["p16_overlap"])], [float(row["p84_overlap"]) - mid]],
            fmt=marker,
            color=color,
            ms=4.2,
            lw=1.05,
            capsize=2.3,
        )
        if i:
            d = float(row["median_paired_advantage"])
            b.errorbar(
                d,
                i,
                xerr=[
                    [d - float(row["paired_advantage_ci95_low"])],
                    [float(row["paired_advantage_ci95_high"]) - d],
                ],
                fmt=marker,
                color=color,
                ms=4.2,
                lw=1.05,
                capsize=2.3,
            )
    a.set(
        yticks=range(3),
        yticklabels=REPRESENTATIONS,
        xlim=(0, 1),
        ylim=(2.48, -0.97),
        xlabel="Top-two overlap",
    )
    b.axvline(0, color=ZERO, lw=0.6, ls=":")
    b.set(
        yticks=[1, 2],
        ylim=(2.48, -0.97),
        xlim=(-0.012, 0.27),
        xlabel="Paired gain vs flux",
    )
    b.tick_params(axis="y", left=False, labelleft=False)
    selected = ("Original matches with valid EW", "EW caliper 0.15", "EW caliper 0.075")
    by_label = {row["matching"]: row for row in ew}
    labels = []
    for i, (key, label) in enumerate(
        zip(
            selected,
            ("Original", r"$\delta\leq0.15$", r"$\delta\leq0.075$"),
            strict=True,
        )
    ):
        row = by_label[key]
        fraction = float(row["weak_higher_fraction"])
        c.plot(fraction, i, "o", color=TEAL, ms=4.2)
        c.annotate(
            f"{fraction:.1%}",
            (fraction, i),
            xytext=(4, 0),
            textcoords="offset points",
            va="center",
            fontsize=7.5,
        )
        labels.append(f"{label}  ({row['n_pairs']})")
    c.axvline(0.5, color=ZERO, lw=0.6, ls=":")
    c.set(
        yticks=range(3),
        yticklabels=labels,
        xlim=(0.38, 1.03),
        ylim=(2.48, -0.97),
        xlabel="Weak-break galaxy higher",
    )
    c.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    for ax, letter in zip(axes, "abc", strict=True):
        ax.xaxis.set_major_locator(MaxNLocator(4))
        ax.grid(axis="x", color="#e6e9eb", linewidth=0.5)
        ax.set_axisbelow(True)
        tag(ax, letter)
    write_pdf(fig, path)


def plot_mdg_tables(tables, path):
    rows = []
    for file in ("mdg_noise_overlap.csv", "mdg_halpha_ew_matching.csv"):
        with (tables / file).open(newline="") as stream:
            rows.append(list(csv.DictReader(stream)))
    plot_mdg(*rows, path)
