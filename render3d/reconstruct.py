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

**Slope limiting -- PERMANENT, added 2026-07-31, found chasing a real "hole
at the domain center" visual bug.** The raw linear extrapolation q_a(x) above
is only trustworthy close to x_a (within roughly cell a's own kernel
radius -- the region its gradient was measured over via kernel-weighted
least-squares). Nothing in the formula as originally specified bounds it for
query points farther away, and query points DO land far from any particle
whenever they fall in a real low-particle-density region (a genuine cavity,
a disk edge, a shock front) -- exactly where the local gradient tends to be
steepest too. Confirmed directly on forgedinfire: a query at the true domain
center (a real gas-free cavity around the central sink, nearest gas particle
0.84 AU away vs. that particle's own ~0.1-0.2 AU hsml) picked up per-neighbor
extrapolated log10(density) values spanning -1.9 to -22.5, even though the
neighbors' own un-extrapolated values were all -4 to -5.6 -- linear
extrapolation of a locally-steep gradient over a distance several times
larger than the scale it was measured on blew up by *20 decades*. The
unclamped weighted blend of that spread landed at log10(rho)=-10.9, five to
six decades below the true local density and visually indistinguishable from
vacuum. Fixed with a standard Barth-Jespersen-style monotonicity clamp:
q_a(x) is clamped to [min, max] of the RAW (un-extrapolated) f_a values over
the same compact-support neighbor set before blending, so extrapolation can
interpolate/shade between locally sampled values but can never manufacture a
new extremum beyond what's actually been measured nearby. This is the same
category of guard `Meshoid.InterpToGrid`'s `slope_limiter=True` already
provides for the single-nearest-cell 'mls' method -- 'wrecon' had no
equivalent until now. Not `mls`-specific to the artifact it fixes either:
the same failure mode degrades ANY steep, sparsely-sampled real feature
(disk edges, cavity walls, filament boundaries), not just the one obvious
central case -- plausibly a real contributor to the more general "losing
real substructure at both small and large scale" complaint, not just the
center-hole symptom that made it easy to isolate.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from numba import njit, prange
from meshoid import Meshoid
from meshoid.kernel_density import kernel3d

DEFAULT_CHUNK = 2_000_000  # target points per tree-query batch; bounds scipy cKDTree memory


@njit(parallel=True, fastmath=True, cache=True)
def _weighted_reconstruct_core(target_points, pos, f, grad_f, neighbor_idx, neighbor_dist, des_ngb,
                                hsml_particles, vacuum_ratio, use_log):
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
        n_iter = 0
        # Hard iteration cap [2026-07-31, real bug found testing a "core"
        # collapse-test snapshot with near-degenerate/duplicate particle
        # spacing]: this loop previously had NO cap on iteration count,
        # relying solely on error<1e-6 to terminate. For a degenerate
        # neighbor-distance configuration (many particles landing at
        # identical or near-identical distances, e.g. a regular-grid IC or a
        # tight cluster), n_ngb can jump in discrete steps that straddle
        # `des_ngb` without ever landing within tolerance, while upper/lower
        # converge to the same float64 value (h stops changing) -- error
        # then never drops below 1e-6 and the while loop spins forever.
        # Confirmed directly: grid_field() on the "core" snapshot hung
        # (>2 min on a 64^3 grid that should take seconds) with hsml spanning
        # a 550x range (1.4e-5 to 7.7e-3) at the query resolution used.
        # 100 bisection iterations is already far more than enough to
        # converge to float64 precision for any well-posed case (a plain
        # bisection needs ~60 iterations to exhaust float64 mantissa bits
        # over any realistic starting bracket) -- this cap only ever engages
        # in the genuinely-degenerate case, where the best available h from
        # the last iteration is used rather than spinning indefinitely.
        while error > 1e-6 and n_iter < 100:
            n_iter += 1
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

        # Barth-Jespersen-style monotonicity clamp on the gradient
        # extrapolation, PERMANENT FIX [2026-07-31, found chasing Phil's
        # "blurry hole at the center" report]: the raw extrapolation
        # q_a(x) = f_a + grad_f[a].(x-x_a) is only trustworthy near x_a
        # (within roughly particle a's own kernel radius, the region its
        # gradient was actually measured over). Meshoid.InterpToGrid's
        # 'mls' method guards against exactly this with slope_limiter=True;
        # this reconstruction path had no equivalent guard. Confirmed
        # directly on the real forgedinfire snapshot: a query point at the
        # domain center (a real, physical gas-free cavity around the sink
        # particle -- nearest gas particle 0.84 AU away, roughly 5-10x that
        # particle's own hsml) picked up per-neighbor extrapolated log10
        # densities ranging from -1.9 to -22.5 (raw un-extrapolated neighbor
        # values were all -4 to -5.6) -- a 20-decade spread from linearly
        # extrapolating a steep locally-measured gradient far past the
        # radius it was measured over. The unclamped weighted average of
        # that spread came out at log10(rho)=-10.9 (rho=1.3e-11), five to
        # six decades below the true local density (~1e-5 to 1e-4) and
        # visually indistinguishable from vacuum -- exactly the reported
        # "hole," and not an isolated case: any query point sitting in a
        # real low-density gap near a steep gradient (disk edges, cavity
        # walls, shock fronts) is equally exposed to this, which is also
        # implicated in the more general "losing real substructure" report
        # (steep real features near sparse sampling silently corrupted, not
        # just the one obvious central case). Fix: extrapolated values must
        # not create new extrema beyond what's locally SAMPLED (not
        # extrapolated) among the compact-support neighbor set -- clamp each
        # q_a(x) to [min(f_a), max(f_a)] over that same neighbor set before
        # blending.
        #
        # PERFORMANCE, re-optimized 2026-07-31 (session 5, chasing the Phase 0
        # gate regression a first pass at this fix introduced): a genuinely
        # separate first pass over all K neighbors just to find f_min/f_max
        # -- even using the already-computed neighbor_dist (no sqrt) -- still
        # cost enough to push the forgedinfire gate test over its 60s budget
        # (measured 65-68s vs the 60s gate, confirmed directly, not assumed).
        # Fused into ONE pass instead: compute each admitted neighbor's
        # geometry (dx/q/w/q_a) exactly once, track f_min/f_max from the same
        # f[a] reads already being done, and stash (w, q_a) for the handful
        # of admitted neighbors (n_in <= K, typically << K since most of the
        # k_query=1.5*des_ngb queried neighbors fall outside h) in small local
        # arrays sized to K -- cheap, since K (~48) comfortably fits on the
        # stack and numba allocates it per-prange-iteration. A cheap second
        # pass over only the n_in admitted entries (no sqrt, no pos[] reads,
        # no kernel3d call -- just array reads/compares/multiplies) applies
        # the clamp and accumulates qsum. This reproduces the exact same
        # blend as the two-full-pass version (same neighbor set, same
        # weights, same clamp bounds) at close to the pre-slope-limiter
        # single-pass cost. Verified: forgedinfire gate test passes again
        # (<60s) after this change; test_synthetic.py's positive-definiteness
        # and center-peakedness assertions still pass unchanged.
        qa_local = np.empty(K, dtype=np.float64)
        w_local = np.empty(K, dtype=np.float64)
        n_in = 0
        f_min = 1e300
        f_max = -1e300
        wsum = 0.0
        for j in range(K):
            dist = neighbor_dist[t, j]
            q = dist / h
            if q > 1.0:
                continue
            a = neighbor_idx[t, j]
            fa = f[a]
            if fa < f_min:
                f_min = fa
            if fa > f_max:
                f_max = fa
            dx0 = target_points[t, 0] - pos[a, 0]
            dx1 = target_points[t, 1] - pos[a, 1]
            dx2 = target_points[t, 2] - pos[a, 2]
            w = kernel3d(q)
            wsum += w
            qa_local[n_in] = fa + grad_f[a, 0] * dx0 + grad_f[a, 1] * dx1 + grad_f[a, 2] * dx2
            w_local[n_in] = w
            n_in += 1

        # Vacuum cutoff, PERMANENT FIX [2026-08-01, root-causing Phil's
        # "huge triangle artifacts" report on sedov/sbcluster]: h(x)'s
        # bisection (above) has no concept of "outside the simulated
        # domain" -- it just keeps widening the search radius until it
        # finds `des_ngb` effective neighbors, no matter how far away they
        # are. For a query point genuinely beyond the real particle
        # distribution (e.g. a render-cube corner at an oblique viewing
        # angle, which can reach past the data's actual extent -- see
        # gridding.py's warning), this means real-looking-but-wrong density
        # gets extrapolated from whatever boundary particles happen to be
        # nearest, and since the true domain edge is axis-aligned while an
        # oblique camera is not, that produces a sharp straight artifact.
        # Fix: compare h(x) to the SAME quantity computed at the nearest
        # real neighbor's own position (Meshoid.SmoothingLength(), the
        # identical HsmlIter solver, so this is apples-to-apples). Inside
        # real structure, h(x) converges close to nearby particles' own
        # h_i (same effective-neighbor-count target). Only when a query
        # point has to reach far past what the nearest real particle itself
        # needed does h(x)/h_i blow up -- exactly the "there's nothing
        # here, I had to search way past the domain edge" signature. Points
        # flagged this way are treated as true vacuum: output is set to a
        # floor (log space: nearby-neighbor f_min minus 20 dex, i.e. utterly
        # negligible under any TF range without needing a hardcoded global
        # sentinel; linear space: clamped to f_min, since there's no
        # generic "far below" for a field that may be signed) rather than
        # blended/extrapolated. `vacuum_ratio` default 5.0 chosen
        # conservatively: real sparse-but-genuine structure (disk outskirts,
        # diffuse envelopes) has h(x) tracking local h_i smoothly by
        # construction (both solve for the same effective neighbor count),
        # so this should not false-positive on real low-density regions --
        # only on genuine gaps many multiples wider than the local
        # resolution scale.
        h_ref = hsml_particles[neighbor_idx[t, 0]]
        is_vacuum = h_ref > 0.0 and h > vacuum_ratio * h_ref

        if is_vacuum:
            out[t] = (f_min - 20.0) if use_log else f_min
        else:
            qsum = 0.0
            for jj in range(n_in):
                q_a = qa_local[jj]
                if q_a < f_min:
                    q_a = f_min
                elif q_a > f_max:
                    q_a = f_max
                qsum += w_local[jj] * q_a

            out[t] = qsum / wsum if wsum > 0.0 else f[neighbor_idx[t, 0]]

    return out


def weighted_reconstruct(M: Meshoid, f: np.ndarray, target_points: np.ndarray,
                         des_ngb: int = 32, k_query: Optional[int] = None,
                         chunk_size: int = DEFAULT_CHUNK, log_space: Optional[bool] = None,
                         grad_f: Optional[np.ndarray] = None,
                         vacuum_ratio: Optional[float] = 5.0,
                         hsml_particles: Optional[np.ndarray] = None) -> np.ndarray:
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

    vacuum_ratio: geometric vacuum cutoff (see _weighted_reconstruct_core's
    inline docstring for the full mechanism/rationale) -- compares each query
    point's own h(x) to the nearest real particle's own smoothing length
    (Meshoid.SmoothingLength(), same solver); points where h(x) blows up past
    `vacuum_ratio` times that reference are treated as true vacuum rather
    than extrapolated. Set to None to disable (restores the pre-2026-08-01
    unconditional-extrapolation behavior) if this ever needs to be ruled out
    as a cause of some OTHER artifact.

    hsml_particles: precomputed Meshoid.SmoothingLength() array, (N,) aligned
    with M.pos -- pass this through if you already have it (e.g. gridding.py
    calling this repeatedly for multiple fields on the same M) to avoid
    recomputing; computed internally via M.SmoothingLength() if not given.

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

    if vacuum_ratio is None:
        vacuum_ratio_val = np.inf  # never triggers -- effectively disables the cutoff
    else:
        vacuum_ratio_val = float(vacuum_ratio)
    if hsml_particles is None:
        hsml_particles = M.SmoothingLength()
    hsml_particles = np.ascontiguousarray(hsml_particles, dtype=np.float64)

    pos = np.ascontiguousarray(M.pos, dtype=np.float64)
    f_work = np.ascontiguousarray(f_work, dtype=np.float64)
    grad_f = np.ascontiguousarray(grad_f, dtype=np.float64)

    n_target = target_points.shape[0]
    out = np.empty(n_target, dtype=np.float64)

    for start in range(0, n_target, chunk_size):
        stop = min(start + chunk_size, n_target)
        pts = np.ascontiguousarray(target_points[start:stop], dtype=np.float64)
        dists, idx = M.tree.query(pts, k=k_query, workers=M.n_jobs)
        out[start:stop] = _weighted_reconstruct_core(pts, pos, f_work, grad_f, idx, dists, des_ngb,
                                                       hsml_particles, vacuum_ratio_val, use_log)

    return 10.0 ** out if use_log else out


def weighted_reconstruct_to_grid(M: Meshoid, f: np.ndarray, size: float, center=(0.0, 0.0, 0.0),
                                  res: int = 384, des_ngb: int = 32, k_query: Optional[int] = None,
                                  chunk_size: int = DEFAULT_CHUNK,
                                  log_space: Optional[bool] = None,
                                  vacuum_ratio: Optional[float] = 5.0,
                                  hsml_particles: Optional[np.ndarray] = None) -> np.ndarray:
    """weighted_reconstruct evaluated on a regular res^3 grid of cell centers,
    mirroring Meshoid.InterpToGrid's grid convention. vacuum_ratio/
    hsml_particles: see weighted_reconstruct's docstring -- the domain-edge
    vacuum cutoff (2026-08-01) that fixes the "huge triangle" out-of-domain
    extrapolation artifact for grid corners beyond the real particle extent."""
    center = np.asarray(center, dtype=float)
    x = np.linspace(-size / 2, size / 2, res + 1)
    x = (x[1:] + x[:-1]) / 2
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    target_points = np.c_[X.ravel(), Y.ravel(), Z.ravel()] + center
    flat = weighted_reconstruct(M, f, target_points, des_ngb=des_ngb, k_query=k_query,
                                chunk_size=chunk_size, log_space=log_space,
                                vacuum_ratio=vacuum_ratio, hsml_particles=hsml_particles)
    return flat.reshape(res, res, res)
