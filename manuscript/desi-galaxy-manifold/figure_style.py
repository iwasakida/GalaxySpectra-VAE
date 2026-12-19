"""Shared typography and spectral guides for the DESI VAE figures."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

INK = "#20252a"
BLUE = "#0072b2"
ORANGE = "#b44810"
TEAL = "#16806b"
GREY = "#617080"
ZERO = "#707982"
GRID = "#c7cdd1"

LIMITS = (3650, 7300)
FEATURES = {
    3728: r"$[\mathrm{O\,II}]$",
    4863: r"$\mathrm{H}\beta$",
    5008: r"$[\mathrm{O\,III}]$",
    6565: r"$\mathrm{H}\alpha$",
    6726: r"$[\mathrm{S\,II}]$",
}


def configure():
    plt.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
            "font.size": 9,
            "axes.labelsize": 9.5,
            "axes.titlesize": 9.5,
            "axes.linewidth": 0.65,
            "axes.edgecolor": INK,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "xtick.labelsize": 8.2,
            "ytick.labelsize": 8.2,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "pdf.compression": 9,
        }
    )


def tag(ax, panel, text=""):
    ax.text(
        0.035,
        0.945,
        f"({panel})" + (f"  {text}" if text else ""),
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=8.4,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.89, "pad": 1},
        zorder=7,
    )


def wave_guides(ax):
    ax.set(xlim=LIMITS, xticks=(4000, 5000, 6000, 7000))
    ax.axvspan(3900, 4100, color="#edf0f1", lw=0, zorder=-3)
    for wavelength in FEATURES:
        ax.axvline(wavelength, color=GRID, lw=0.55, ls=":", zorder=-1)
    ax.axhline(0, color=ZERO, lw=0.55, zorder=0)
    ax.yaxis.set_major_locator(MaxNLocator(4))


def wave_ruler(ax):
    ax.set(xlim=LIMITS, ylim=(0, 1))
    ax.set_axis_off()
    marks = {**FEATURES, 4000: r"$4000\,\AA$"}
    align = {
        3728: "left",
        4000: "center",
        4863: "right",
        5008: "left",
        6565: "right",
        6726: "left",
    }
    for pos, name in marks.items():
        high = pos == 4000
        ax.plot([pos, pos], [0.08, 0.60 if high else 0.24], color=ZERO, lw=0.55)
        ax.annotate(
            name,
            (pos, 0.66 if high else 0.32),
            xytext=(0, 0),
            textcoords="offset points",
            fontsize=7.4,
            ha=align[pos],
            va="bottom",
        )


def write_pdf(fig, path):
    fig.savefig(
        path,
        metadata={
            "Creator": "DESI VAE manuscript figure scripts",
            "CreationDate": None,
        },
    )
    plt.close(fig)
