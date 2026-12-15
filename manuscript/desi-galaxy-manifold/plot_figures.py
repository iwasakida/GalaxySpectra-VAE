# /// script
# requires-python = ">=3.12"
# dependencies = ["matplotlib==3.10.8", "numpy==2.5.5"]
# ///
"""Render manuscript figures from saved decoder and SHAP arrays."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

WAVELENGTH_LIMITS = (3650, 7300)
STYLES = (("#0072B2", "-"), ("#A04300", "--"))
SPECTRAL_LINES = {
    3728: "[O II]",
    3935: "Ca K",
    4103: r"H$\delta$",
    4863: r"H$\beta$",
    5008: "[O III]",
    5175: "Mg b",
    5893: "Na D",
    6565: r"H$\alpha$",
    6726: "[S II]",
}
DECODER_MARKS = {
    3728: "[O II]",
    4000: "4000 Å",
    4862: r"H$\beta$",
    5008: "[O III]",
    6565: r"H$\alpha$",
    6725: "[S II]",
}
FEATURE_LABELS = {3728, 4862, 4863, 5008, 6565, 6725, 6726}


def configure():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#555555",
            "axes.linewidth": 0.55,
            "axes.labelsize": 9,
            "xtick.major.width": 0.55,
            "ytick.major.width": 0.55,
            "pdf.fonttype": 42,
            "pdf.compression": 9,
        }
    )


def wavelength_axes(ax, pc, panel, marks, *, labels=False, highlight=False):
    ax.set_xlim(*WAVELENGTH_LIMITS)
    ax.set_xticks(np.arange(4000, 7300, 1000))
    ax.axhline(0, color="#6B6B6B", linewidth=0.45, zorder=0)
    if highlight:
        ax.axvspan(3900, 4100, color="#eeeeee", linewidth=0, zorder=-2)
    for wavelength in marks:
        ax.axvline(
            wavelength, color="#A1A1A1", linewidth=0.55, linestyle=":", zorder=-1
        )
    if labels:
        for wavelength in FEATURE_LABELS.intersection(marks):
            ax.annotate(
                marks[wavelength],
                (wavelength, 1),
                xycoords=ax.get_xaxis_transform(),
                xytext=(0, 3),
                textcoords="offset points",
                ha="right" if wavelength in (4862, 4863, 6565) else "left",
                va="bottom",
                fontsize=7,
                color="#444444",
            )
    ax.set_ylabel("")
    ax.set_title(
        f"({chr(97 + panel)}) PC{pc}",
        loc="left",
        pad=18 if labels else 5,
        fontsize=9,
        fontweight="semibold",
    )


def save(fig, outfile, handles, ylabel):
    fig.legend(
        handles=handles,
        loc="outside upper center",
        ncols=2,
        frameon=False,
        fontsize=8.5,
    )
    fig.supxlabel("Rest-frame wavelength (Å)", fontsize=9)
    fig.supylabel(ylabel, fontsize=9)
    fig.savefig(outfile, metadata={"Creator": "plot_figures.py", "CreationDate": None})
    plt.close(fig)


def decoder_figure(source, outfile, seed):
    fig, axes = plt.subplots(
        3, 2, figsize=(7.8, 5.7), sharex=True, layout="constrained"
    )
    with np.load(source, allow_pickle=False) as arrays:
        wave = arrays["wavelength"]
        for pc, ax in enumerate(axes.flat, start=1):
            wavelength_axes(ax, pc, pc - 1, DECODER_MARKS, labels=pc <= 2)
            handles = []
            for key, label, (color, linestyle) in zip(
                ("weak_break", "strong_break"),
                (
                    r"Weak break ($D_\mathrm{n}(4000)<1.45$)",
                    r"Strong break ($D_\mathrm{n}(4000)>1.65$)",
                ),
                STYLES,
                strict=True,
            ):
                low, median, high = arrays[f"pc{pc}_{seed}_{key}"]
                ax.fill_between(wave, low, high, color=color, alpha=0.19, lw=0)
                (line,) = ax.plot(
                    wave, median, color=color, linestyle=linestyle, lw=1, label=label
                )
                handles.append(line)
    save(fig, outfile, handles, "High-PC minus low-PC normalized flux")


def shap_axes(axes, values, edges, seeds, pcs, *, percent=False):
    handles = []
    for panel, (pc, ax) in enumerate(zip(pcs, axes.flat, strict=True)):
        wavelength_axes(
            ax,
            pc,
            panel,
            SPECTRAL_LINES,
            labels=panel < (2 if percent else 1),
            highlight=True,
        )
        handles = [
            ax.stairs(
                values[j, pc - 1],
                edges,
                baseline=None,
                color=color,
                linestyle=linestyle,
                lw=1.05,
                label=f"Seed {seed}",
            )
            for j, (seed, (color, linestyle)) in enumerate(
                zip(seeds, STYLES, strict=True)
            )
        ]
        if percent:
            ax.set_ylim(bottom=0)
    return handles


def shap_figures(root, outdir):
    shap = root / "shap"
    matches = json.loads((root / "seed_alignment.json").read_text())["matches"]
    matches = sorted(matches, key=lambda match: match["primary_pc"])
    repeat = [match["repeat_pc"] - 1 for match in matches]
    signs = np.array([match["sign"] for match in matches])[:, None]
    targetid = json.loads((shap / "shap_verification.json").read_text())[
        "example_targetid"
    ]
    with np.load(shap / "shap_grouped.npz", allow_pickle=False) as arrays:
        phi = arrays["phi"]
        seeds = arrays["seeds"]
        edges = arrays["wave_edges"]
        case = np.flatnonzero(arrays["targetid"] == targetid).item()
    phi[:, 1] = phi[:, 1][:, repeat] * signs

    profile = np.abs(phi).mean(axis=0)
    profile *= 100 / profile.sum(axis=-1, keepdims=True)
    np.testing.assert_allclose(profile.sum(axis=-1), 100)
    fig, axes = plt.subplots(
        3, 2, figsize=(7.8, 5.7), sharex=True, layout="constrained"
    )
    handles = shap_axes(axes, profile, edges, seeds, range(1, 7), percent=True)
    save(
        fig,
        outdir / "shap_wavelength_profiles.pdf",
        handles,
        "Mean absolute SHAP share per band (%)",
    )

    fig, axes = plt.subplots(2, 1, figsize=(7.8, 4), sharex=True, layout="constrained")
    handles = shap_axes(axes, phi[case], edges, seeds, (3, 4))
    save(
        fig,
        outdir / "shap_signed_example.pdf",
        handles,
        "Signed SHAP (training-set PC SD)",
    )
    return seeds[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("interpretation", type=Path)
    parser.add_argument(
        "--outdir", type=Path, default=Path(__file__).parent / "figures"
    )
    args = parser.parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    configure()
    seed = shap_figures(args.interpretation, args.outdir)
    decoder_figure(
        args.interpretation / "axis_spectra.npz", args.outdir / "axis_spectra.pdf", seed
    )


if __name__ == "__main__":
    main()
