"""Reduce frozen interpretation outputs to arrays used directly in the figures."""

import json

import numpy as np

PROPERTIES = (
    ("observed_dn4000", r"$D_\mathrm{n}(4000)$", "cividis"),
    ("observed_halpha_nii", r"H$\alpha$+[N II] EW ($\AA$)", "viridis"),
    ("observed_oiii5007", r"[O III] 5007 EW ($\AA$)", "magma"),
)
MIN_CELL = 20
GRID_BINS = 18


def latent_maps(path, seed):
    import pyarrow.parquet as pq

    props = [p[0] for p in PROPERTIES]
    names = [f"pc{j}_{seed}" for j in (1, 2)]
    table = pq.read_table(
        path, columns=[*names, *props], filters=[("split", "=", "test")]
    )
    x, y = (table[name].to_numpy() for name in names)
    finite = np.isfinite(x) & np.isfinite(y)
    edges = np.array(
        [
            np.linspace(*np.quantile(a[finite], [0.01, 0.99]), GRID_BINS + 1)
            for a in (x, y)
        ]
    )
    inside = (
        finite
        & (x >= edges[0, 0])
        & (x <= edges[0, -1])
        & (y >= edges[1, 0])
        & (y <= edges[1, -1])
    )
    ix = np.minimum(
        np.searchsorted(edges[0], x[inside], side="right") - 1, GRID_BINS - 1
    )
    iy = np.minimum(
        np.searchsorted(edges[1], y[inside], side="right") - 1, GRID_BINS - 1
    )
    cell = iy * GRID_BINS + ix
    count = np.zeros((len(props), GRID_BINS, GRID_BINS), dtype=np.int32)
    median = np.full(count.shape, np.nan)
    iqr = np.full_like(median, np.nan)
    for j, name in enumerate(props):
        values = table[name].to_numpy()[inside]
        for k in np.unique(cell):
            usable = values[(cell == k) & np.isfinite(values)]
            row, col = divmod(k, GRID_BINS)
            count[j, row, col] = len(usable)
            if len(usable) >= MIN_CELL:
                a, b, c = np.quantile(usable, [0.25, 0.5, 0.75])
                median[j, row, col] = b
                iqr[j, row, col] = c - a
    return {
        "latent_edges": edges,
        "latent_counts": count,
        "latent_medians": median,
        "latent_iqr": iqr,
        "latent_n_test": np.array(len(table)),
        "latent_n_window": np.array(inside.sum()),
    }


def collect(root):
    shap = root / "shap"
    matches = json.loads((root / "seed_alignment.json").read_text())["matches"]
    matches = sorted(matches, key=lambda m: m["primary_pc"])
    repeat = [m["repeat_pc"] - 1 for m in matches]
    signs = np.array([m["sign"] for m in matches])[:, None]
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
    with np.load(root / "axis_spectra.npz", allow_pickle=False) as arrays:
        wave = arrays["wavelength"]
        decoder = np.stack(
            [
                [
                    arrays[f"pc{pc}_{seeds[0]}_{group}"]
                    for group in ("weak_break", "strong_break")
                ]
                for pc in range(1, 7)
            ]
        )
    return {
        "seeds": seeds,
        "shap_edges": edges,
        "shap_profile": profile,
        "shap_example": phi[case][:, [2, 3]],
        "shap_targetid": np.array(targetid),
        "decoder_wave": wave,
        "decoder_summary": decoder,
        **latent_maps(root / "latent_coordinates.parquet", seeds[0]),
    }
