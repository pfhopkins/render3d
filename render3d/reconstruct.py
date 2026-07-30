"""Partition-of-unity weighted reconstruction -- the ground-truth density-field
definition for this project. Design doc §1b (PERMANENT, read it before
touching this file); reproduced here for future-session/user-facing context.

At every point x, define the partition-of-unity weight of mesh-generating
point (cell) a:

    psi(x, a) = W(x - x_a, h(x)) / sum_b[ W(x - x_b, h(x)) ]

-- W is the cubic-spline SPH kernel, h(x) is the smoothing/kernel radius
EVALUATED AT THE QUERY POINT x (not at any particle), and the sum over b runs
over particles within the compact support of W(., h(x)) around x. By
construction sum_a psi(x,a) = 1 everywhere: there is no point in the domain
that belongs to zero cells (no such thing as "empty space between
particles" -- GIZMO's meshless methods are a fuzzy-edged partition of unity).

The reconstructed value of any quantity q at x is the psi-weighted sum of
each nearby cell's own LINEARLY EXTRAPOLATED value at x (not the cell's raw
value -- the gradient step is essential, and is what promotes this from a
gather-type KDE to a true reconstruction):

    q_recon(x) = sum_a [ q_a(x) * psi(x, a) ]
    q_a(x)     = rho_a + Grad(rho)_a . (x - x_a)

Grad(rho)_a is Meshoid.D(f, order=1) -- already correctly computed from ALL
neighbors within cell a's own kernel radius via kernel-weighted least
squares (exactly matching what MFM/MFV computes internally for face states).
That part does not need reinventing here. What this module adds is the
evaluation-at-an-arbitrary-point step: Meshoid.Reconstruct/InterpToGrid only
use the SINGLE nearest cell (no blending across the boundary where two
cells' extrapolations meet), which produces visible faceted/Voronoi-cell
artifacts. Blending over every nearby cell weighted by psi(x,a) removes that
artifact while remaining strictly more correct than either naive scatter
(splatting each particle by its own kernel/h_i) or a bare nearest-neighbor
lookup.

If the gradient term is dropped (q_a(x) -> rho_a), this reduces exactly to a
gather-type kernel density estimate -- hence "closer to gather than to a
naive reconstruction," but strictly more accurate than pure gather because
of the gradient term.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from numba import njit, prange
from meshoid import Meshoid
from meshoid.kernel_density import kernel3d

DEFAULT_CHUNK = 2_000_000  # target points per tree-query batch; bounds scipy cKDTree memory


@njit(parallel=True, fastmath=True, cache=True)
def _weighted_reconstruct_core(target_points, pos, f, grad_f, neighbor_idx, neighbor_dist, des_ngb):
    """Fused per-point kernel: h(x) bisection (HsmlIter's exact algorithm,
    inlined) + partition-of-unity weights + gradient-extrapolated blend, all
    in one @njit(parallel=True) pass with no large intermediate arrays --
    this is the numba-parallel rewrite of what was previously a numpy
    computation with (chunk, k) and (chunk, k, 3) temporaries per batch (the
    "let this drop" item Phil flagged not to lose: correct at 104s/256^3 on
    the forgedinfire test case, needed to be fast enough for the splat
    backend to be practical at pixel resolution).

    neighbor_idx, neighbor_dist: (M, K) precomputed via scipy cKDTree.query
    (that part is already fast/parallel via `workers=`; only the per-point
    math needed fusing).
    """
    n_target, K = neighbor_idx.shape
    out = np.empty(n_target, dtype=np.float64)
    norm = 32.0 / 3.0  # 3D HsmlIter normalization (Hopkins 2015 MNRAS 450, Eq. 26)
    bound_coeff = 1.0 / (1.0 - (2.0 * norm) ** (-1.0 / 3.0))

    for t in prange(n_target):
        upper = neighbor_dist[t, des_ngb - 1] * bound_coeff
        lower = neighbor_dist[t, 1]
        h = (upper + lower) / 2.0
        error = 1e100
        while error > 1e-6:
            h = (upper + lower) / 2.0
            n_ngb = 0.0
            for j in range(K):
                q = neighbor_dist[t, j] / h
                if q <= 1.0:
                    n_ngb += kernel3d(q)
            n_ngb *= norm
            if n_ngb > des_ngb:
                upper = h
            else:
                lower = h
            error = abs(n_ngb - des_ngb)

        wsum = 0.0
        qsum = 0.0
        for j in range(K):
            a = neighbor_idx[t, j]
            dx0 = target_points[t, 0] - pos[a, 0]
            dx1 = target_points[t, 1] - pos[a, 1]
            dx2 = target_points[t, 2] - pos[a, 2]
            r = np.sqrt(dx0 * dx0 + dx1 * dx1 + dx2 * dx2)
            q = r / h
            if q > 1.0:
                continue
            w = kernel3d(q)
            wsum += w
            q_a = f[a] + grad_f[a, 0] * dx0 + grad_f[a, 1] * dx1 + grad_f[a, 2] * dx2
            qsum += w * q_a

        out[t] = qsum / wsum if wsum > 0.0 else f[neighbor_idx[t, 0]]

    return out


def weighted_reconstruct(M: Meshoid, f: np.ndarray, target_points: np.ndarray,
                         des_ngb: int = 32, k_query: Optional[int] = None,
                         chunk_size: int = DEFAULT_CHUNK, log_space: Optional[bool] = None,
                         grad_f: Optional[np.ndarray] = None) -> np.ndarray:
    """Evaluate the design-doc-§1b partition-of-unity weighted reconstruction
    of `f` (defined at M's particle positions) at `target_points`.

    h(x) at each target point is found via meshoid's own HsmlIter algorithm
    (inlined in the numba core above) -- the same iterative solver TreeUpdate
    uses at particle positions, applied here to each query point's own
    nearest-neighbor distances, so it converges to the radius enclosing
    `des_ngb` effective neighbors (the "most accurate" h(x) choice in design
    doc §1b, option 1).

    log_space: reconstruct log10(f) and exponentiate back (default: auto,
    True iff f is strictly positive) -- required for positive-definiteness at
    high dynamic range; see design doc §1a/§1b. Reconstructing in linear
    space put 7.4% of grid cells negative on the forgedinfire test snapshot.

    The scipy cKDTree query (already fast, parallelized via `workers=`) is
    still batched in chunks of `chunk_size` to bound its own memory; the
    numba core processes each chunk's points in parallel with no per-point
    Python overhead.
    """
    if k_query is None:
        k_query = int(round(des_ngb * 1.5))

    use_log = log_space if log_space is not None else bool(np.all(f > 0))
    f_work = np.log10(f) if use_log else f

    if grad_f is None:
        grad_f = M.D(f_work, order=1)  # (N, 3), all-neighbors-within-kernel least-squares gradient

    pos = np.ascontiguousarray(M.pos, dtype=np.float64)
    f_work = np.ascontiguousarray(f_work, dtype=np.float64)
    grad_f = np.ascontiguousarray(grad_f, dtype=np.float64)

    n_target = target_points.shape[0]
    out = np.empty(n_target, dtype=np.float64)

    for start in range(0, n_target, chunk_size):
        stop = min(start + chunk_size, n_target)
        pts = np.ascontiguousarray(target_points[start:stop], dtype=np.float64)
        dists, idx = M.tree.query(pts, k=k_query, workers=M.n_jobs)
        out[start:stop] = _weighted_reconstruct_core(pts, pos, f_work, grad_f, idx, dists, des_ngb)

    return 10.0 ** out if use_log else out


def weighted_reconstruct_to_grid(M: Meshoid, f: np.ndarray, size: float, center=(0.0, 0.0, 0.0),
                                  res: int = 384, des_ngb: int = 32, k_query: Optional[int] = None,
                                  chunk_size: int = DEFAULT_CHUNK,
                                  log_space: Optional[bool] = None) -> np.ndarray:
    """weighted_reconstruct evaluated on a regular res^3 grid of cell centers,
    mirroring Meshoid.InterpToGrid's grid convention."""
    center = np.asarray(center, dtype=float)
    x = np.linspace(-size / 2, size / 2, res + 1)
    x = (x[1:] + x[:-1]) / 2
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    target_points = np.c_[X.ravel(), Y.ravel(), Z.ravel()] + center
    flat = weighted_reconstruct(M, f, target_points, des_ngb=des_ngb, k_query=k_query,
                                chunk_size=chunk_size, log_space=log_space)
    return flat.reshape(res, res, res)
