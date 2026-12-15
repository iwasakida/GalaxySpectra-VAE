"""Variable-bandwidth Manifold Diffusion Geometry for pointwise tangents.

Implements Jones (2026), arXiv:2411.04100, equations (1)–(2), including
the bandlimiting used in the author's numerical experiments.
"""

from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.linalg import eigh
from scipy.sparse.linalg import eigsh
from sklearn.neighbors import NearestNeighbors


@dataclass
class Geometry:
    dimension: np.ndarray
    nonzero_gap_dimension: np.ndarray
    eigenvalues: np.ndarray
    tangent: np.ndarray
    effective_neighbors: np.ndarray
    epsilon: float
    density_dimension: float
    mass_slope_dimension: float
    eigenbasis_modes: int


def bandwidth(cost):
    grid = np.exp2(np.arange(-30.0, 10.0, 0.25))
    mass = np.array([np.exp(-cost / t).mean() for t in grid])
    slope = np.diff(np.log(mass)) / np.diff(np.log(grid))
    index = int(np.argmax(slope))
    if index in (0, len(slope) - 1):
        raise ValueError("Bandwidth optimum lies on the search-grid boundary")
    return float(grid[index]), float(2 * slope[index])


def variable_kernel(x, neighbors, bandwidth_factor):
    n = len(x)
    dist, index = NearestNeighbors(n_neighbors=neighbors + 1).fit(x).kneighbors(x)
    if not np.array_equal(index[:, 0], np.arange(n)):
        raise ValueError("Expected distinct samples and a self-neighbor")
    delta = dist**2
    pilot = np.sqrt(delta[:, 1:8].mean(axis=1))
    cost = delta / (2 * pilot[:, None] * pilot[index])
    epsilon0, dimension0 = bandwidth(cost)
    edge_rows = np.repeat(np.arange(n), index.shape[1])

    def symmetric_kernel(edge_weights):
        kernel = sparse.csr_matrix(
            (edge_weights.ravel(), (edge_rows, index.ravel())), shape=(n, n)
        )
        return (kernel + kernel.T) * 0.5

    preliminary = symmetric_kernel(np.exp(-cost / epsilon0))
    density = np.asarray(preliminary.sum(axis=1)).ravel() / pilot**dimension0
    rho = density ** (-0.5)
    rho /= np.median(rho)
    cost = delta / (4 * rho[:, None] * rho[index])
    epsilon, dimension = bandwidth(cost)
    epsilon *= bandwidth_factor
    kernel = symmetric_kernel(np.exp(-cost / epsilon))
    q = np.asarray(kernel.sum(axis=1)).ravel() / rho**dimension
    alpha = 0.5 - dimension0 / 4
    density_adjustment = sparse.diags(q ** (-alpha))
    kernel = (density_adjustment @ kernel @ density_adjustment).tocsr()
    degree = np.asarray(kernel.sum(axis=1)).ravel()
    stationary = degree * rho**2

    transition = (sparse.diags(1 / degree) @ kernel).tocsr()
    rate = 1 / (epsilon * rho**2)
    symmetric_scale = sparse.diags(stationary ** (-0.5))
    laplacian = sparse.diags(rho ** (-2)) - symmetric_scale @ kernel @ symmetric_scale
    return (
        transition,
        rate,
        laplacian.tocsr(),
        stationary,
        epsilon,
        dimension0,
        dimension,
    )


def direct_tangents(x, transition, rate, tangent_rank):
    """Use equation (1) directly, without spectral filtering of the coordinates or metric."""
    width = min(x.shape[1], np.diff(transition.indptr).max())
    values = np.zeros((len(x), width))
    tangents = np.empty((len(x), tangent_rank, x.shape[1]))
    for i in range(len(x)):
        lo, hi = transition.indptr[i : i + 2]
        w = transition.data[lo:hi]
        diff = x[transition.indices[lo:hi]] - x[i]
        z = diff * np.sqrt(w[:, None] * rate[i] * 0.5)
        if len(z) < z.shape[1]:
            eigenvalues, left = eigh(z @ z.T)
            top = eigenvalues[-tangent_rank:]
            if (top <= 0).any():
                raise ValueError("Degenerate local diffusion tangent")
            axes = z.T @ left[:, -tangent_rank:] / np.sqrt(top)
        else:
            eigenvalues, right = eigh(z.T @ z)
            axes = right[:, -tangent_rank:]
        values[i, : len(eigenvalues)] = np.maximum(eigenvalues[::-1], 0)
        tangents[i] = axes[:, ::-1].T
    return values, orthonormal_rows(tangents)


def tangent_geometry(
    x, *, neighbors=48, modes=80, bandwidth_factor=1.0, tangent_rank=3
):
    x = np.asarray(x, dtype=np.float64)
    if (
        not np.isfinite(x).all()
        or len(x) <= max(neighbors, modes)
        or x.shape[1] < tangent_rank
    ):
        raise ValueError("Incompatible point cloud, support, or tangent rank")
    transition, rate, laplacian, stationary, epsilon, d0, d1 = variable_kernel(
        x, neighbors, bandwidth_factor
    )
    if modes == 0:
        values, tangents = direct_tangents(x, transition, rate, tangent_rank)
        gaps = -np.diff(values, axis=1, prepend=1.0, append=0.0)
        return Geometry(
            np.argmax(gaps, axis=1),
            1 + np.argmax(gaps[:, 1:], axis=1),
            values,
            tangents,
            1 / np.asarray(transition.power(2).sum(axis=1)).ravel(),
            epsilon,
            d0,
            d1,
            0,
        )
    # Omit the scalar 1/epsilon from the spectral problem. A small negative
    # shift puts the shift-invert solve safely below the eigenvalue at zero.
    shift = -1e-6 * np.median(laplacian.diagonal())
    if len(x) <= 512:
        _, vec = eigh(laplacian.toarray(), subset_by_index=(0, modes - 1))
    else:
        _, vec = eigsh(
            laplacian.tocsc(),
            k=modes,
            sigma=shift,
            which="LM",
            tol=1e-7,
            v0=np.ones(len(x)),
        )
    sqrt_stationary = np.sqrt(stationary)
    # A nearly disconnected graph can yield numerically degenerate zero
    # modes. Include the analytic stationary mode and orthogonalize the
    # numerically computed modes in spectral order.
    constant = sqrt_stationary / np.linalg.norm(sqrt_stationary)
    q = np.empty_like(vec)
    q[:, 0] = constant
    count = 1
    for candidate in vec.T:
        if count == modes:
            break
        active = q[:, :count]
        remainder = candidate - active @ (active.T @ candidate)
        remainder -= active @ (active.T @ remainder)
        length = np.linalg.norm(remainder)
        if length > 1e-7:
            q[:, count] = remainder / length
            count += 1
    if count != modes:
        raise ValueError("Too few independent diffusion modes")
    smooth = q / sqrt_stationary[:, None]
    dual = q.T * sqrt_stationary
    if np.max(abs(smooth @ dual.sum(axis=1) - 1)) > 1e-4:
        raise ValueError("The retained Laplacian basis does not preserve constants")
    # Rotate the bandlimited coordinates into their nonzero column space.
    # This only removes null singular directions after the spectral filter.
    coeff = dual @ (x - (stationary @ x) / stationary.sum())
    left, singular, right = np.linalg.svd(coeff, full_matrices=False)
    keep = singular > singular[0] * 1e-10
    if keep.sum() < tangent_rank:
        raise ValueError("Too few nonconstant spectral directions")
    p = smooth @ (left[:, keep] * singular[keep])
    basis = right[keep]
    upper = np.triu_indices(p.shape[1])
    entries = np.empty((len(x), len(upper[0])), dtype=np.float64)
    for i in range(len(x)):
        lo, hi = transition.indptr[i : i + 2]
        w = transition.data[lo:hi]
        diff = p[transition.indices[lo:hi]] - p[i]
        gram = (diff.T * w) @ diff * (rate[i] * 0.5)
        entries[i] = gram[upper]
    filtered_coeff = dual @ entries
    del entries
    values = np.empty((len(x), p.shape[1]))
    tangents = np.empty((len(x), tangent_rank, x.shape[1]))
    for start in range(0, len(x), 64):
        stop = min(start + 64, len(x))
        gram = np.empty((stop - start, p.shape[1], p.shape[1]))
        triangle = smooth[start:stop] @ filtered_coeff
        gram[:, upper[0], upper[1]] = triangle
        gram[:, upper[1], upper[0]] = triangle
        eig, axes = np.linalg.eigh(gram)
        values[start:stop] = eig[:, ::-1]
        tangents[start:stop] = (
            axes[:, :, -tangent_rank:][:, :, ::-1].swapaxes(1, 2) @ basis
        )
    gaps = -np.diff(values, axis=1, prepend=1.0, append=0.0)
    if values.shape[1] < x.shape[1]:
        # Ambient null directions are omitted above but zero is still an
        # available eigenvalue in the eigengap rule.
        values_for_rank = np.sort(np.column_stack((values, np.zeros(len(x)))), axis=1)[
            :, ::-1
        ]
        gaps = -np.diff(values_for_rank, axis=1, prepend=1.0, append=0.0)
    degree_inverse = np.asarray(transition.power(2).sum(axis=1)).ravel()
    return Geometry(
        np.argmax(gaps, axis=1),
        1 + np.argmax(gaps[:, 1:], axis=1),
        values,
        tangents,
        1 / degree_inverse,
        epsilon,
        d0,
        d1,
        modes,
    )


def principal_similarity(left, right, rank):
    """Mean squared cosine of principal angles for orthonormal tangent bases."""
    cross = left[..., :rank, :] @ right[..., :rank, :].swapaxes(-1, -2)
    return np.clip(np.square(cross).sum(axis=(-1, -2)) / rank, 0, 1)


def orthonormal_rows(vectors):
    q, r = np.linalg.qr(vectors.swapaxes(-1, -2))
    diagonal = abs(np.diagonal(r, axis1=-2, axis2=-1))
    threshold = 1e-8 * diagonal.max(axis=-1, keepdims=True)
    if np.any(diagonal <= threshold):
        raise ValueError("Decoder tangent is numerically rank deficient")
    return q.swapaxes(-1, -2)
