"""Particle -> regular grid field, built on meshoid, with disk caching.

Design doc §1a/§1b (PERMANENT, read those sections before touching this
file): the default method here is the partition-of-unity WEIGHTED
RECONSTRUCTION in reconstruct.py (method='wrecon'), not scatter/deposit and
not a bare nearest-cell reconstruction. Two implementation passes got this
wrong before landing here:
  1. First pass defaulted to Meshoid.DepositToGrid (a conservative mass
     *deposit*, still fundamentally a scatter method) -- produced visible
     blobbiness at the high-dynamic-range scales this project exists to
     render well, the exact "quick and dirty splatting" limitation already
     in pfh_python and meshoid's own DepositToGrid.
  2. Second pass switched to Meshoid.InterpToGrid/Reconstruct (method='mls'
     here), which is a real improvement (uses gradient information) but
     evaluates from only the SINGLE nearest mesh-generating point per query
     point, with no blending across the boundary where two cells' linear
     extrapolations meet -- produced visible faceted/Voronoi-cell artifacts,
     confirmed directly on the forgedinfire render.
The fix (method='wrecon', reconstruct.weighted_reconstruct_to_grid) blends
every nearby cell's gradient-extrapolated value at each query point, weighted
by a kernel-based partition-of-unity function evaluated at an ADAPTIVE h(x)
local to the query point -- see reconstruct.py's module docstring for the
exact formula. method='mls' and method='deposit' both remain available as
explicit opt-ins (mls: cheaper preview-quality reconstruction; deposit: exact
mass conservation), never the silent default.
"""
from __future__ import annotations

import hashlib
import os
import pickle
import time
from typing import Optional

import numpy as np
from meshoid import Meshoid

from .snapshot_io import ParticleField
from .reconstruct import weighted_reconstruct_to_grid

DEFAULT_CACHE_DIR = os.path.expanduser("~/.cache/render3d")
DEFAULT_CACHE_BUDGET_BYTES = 10 * 1024**3  # 10 GB LRU cap


def _cache_key(pf: ParticleField, field: str, res: int, size: float, center, method: str,
               source_tag: str) -> str:
    h = hashlib.sha256()
    h.update(source_tag.encode())
    h.update(field.encode())
    h.update(str(res).encode())
    h.update(repr(float(size)).encode())
    h.update(np.asarray(center, dtype=float).tobytes())
    h.update(method.encode())
    h.update(pf.meta.get("rotation", np.eye(3)).tobytes())
    # meta['rotation'] alone is NOT a sufficient proxy for "these particle
    # positions" -- orientation='edgeon_cyl'/'cylindrical' deliberately
    # reuses the exact same rotation matrix as 'faceon' (see
    # snapshot_io._resolve_orientation) and then applies a nonlinear
    # post-rotation coordinate transform that changes pf.pos without
    # changing meta['rotation']. Without this, grid_field's disk cache
    # silently returned the 'faceon' cube for an 'edgeon_cyl' request (real
    # bug, found by a pixel-identical-images diff this session, 2026-07-31)
    # since both hashed to the same key. Hash the orientation string too.
    h.update(str(pf.meta.get("orientation", "")).encode())
    return h.hexdigest()[:24]


def clear_cache(cache_dir: Optional[str] = None):
    cache_dir = cache_dir or DEFAULT_CACHE_DIR
    if not os.path.isdir(cache_dir):
        return
    for fn in os.listdir(cache_dir):
        if fn.endswith(".r3dcube"):
            os.remove(os.path.join(cache_dir, fn))


def _enforce_cache_budget(cache_dir: str, budget_bytes: int):
    files = [os.path.join(cache_dir, f) for f in os.listdir(cache_dir) if f.endswith(".r3dcube")]
    if not files:
        return
    files.sort(key=os.path.getatime)
    total = sum(os.path.getsize(f) for f in files)
    i = 0
    while total > budget_bytes and i < len(files):
        total -= os.path.getsize(files[i])
        os.remove(files[i])
        i += 1


def _fix_boxsize(M: Meshoid):
    """meshoid>=1.49 regression: Meshoid.__init__ leaves self.boxsize as None
    for non-periodic data instead of the -1.0 sentinel the numba grid
    kernels (DepositToGrid/InterpToGrid) expect (see meshoid/Meshoid.py: the
    "self.boxsize = -1.0" line under `if self.boxsize is None:` is commented
    out). Patch it here rather than depend on an upstream fix landing.

    **CALL-ORDER WARNING, real bug found 2026-07-31 testing a non-FIRE
    ("core" collapse test) snapshot**: -1.0 is a meshoid-internal-numba-
    kernel-only convention, NOT scipy's own "non-periodic" sentinel (that's
    `boxsize=None`). `Meshoid.BuildTree` passes `self.boxsize` straight
    through to `scipy.spatial.cKDTree(pos, boxsize=self.boxsize)` -- so if
    this function runs BEFORE the tree has been built/cached (e.g. before
    the first `M.density`/`M.tree` access), the KDTree itself gets built
    with the literal invalid value `boxsize=-1.0`, which is not a valid
    scipy periodicity spec. Confirmed directly: this made `grid_field()`
    hang indefinitely (not error, not obviously wrong output -- just never
    return) on the "core" snapshot's `M.tree.query()` calls, isolated by
    bisecting exactly this call order (a comparable call with `M.boxsize`
    left at `None` through tree-build, or set AFTER, both completed in
    <1s). `gridding.grid_field` now only calls this AFTER `M.density`/the
    tree is already built (for 'mls', which needs meshoid's own boxsize-
    aware `InterpToGrid`), and never calls it at all for 'wrecon' (which
    never touches meshoid's own boxsize-dependent kernels, so the sentinel
    serves no purpose on that path and only risks this exact corruption).
    Any OTHER future caller of this function must preserve that ordering:
    build/cache M.tree (e.g. via M.density or an explicit M.TreeUpdate())
    before calling this, not after.
    """
    if M.boxsize is None:
        M.boxsize = -1.0


def grid_field(pf: ParticleField, field: str, res: int = 384, size: Optional[float] = None,
               center=(0.0, 0.0, 0.0), method: str = "wrecon", des_ngb: int = 32,
               slope_limiter: bool = True, smooth_floor: bool = True, log_space: Optional[bool] = None,
               cache: bool = True, cache_dir: Optional[str] = None, source_tag: str = "",
               verbose: bool = True, meshoid_instance: Optional[Meshoid] = None) -> np.ndarray:
    """Evaluate `field` (already recentered/rotated in `pf`) on a res^3 cube of
    side `size`, centered at `center` (in pf's rotated frame).

    method='wrecon' (default): partition-of-unity weighted reconstruction --
      design doc §1b, reconstruct.weighted_reconstruct_to_grid. The
      ground-truth density-field definition for this project. `log_space`
      (default: auto -- True iff the field is strictly positive) reconstructs
      log10(f) and exponentiates back, required for positive-definiteness at
      high dynamic range (confirmed: linear reconstruction put 7.4% of cells
      negative on this snapshot's Density field). For field='Density' this
      reconstructs Meshoid's own gather-density estimate (self-consistent
      with the kernel radii/gradients it derives internally via TreeUpdate,
      des_ngb neighbors), not a mass deposit.
    method='mls': bare nearest-cell reconstruction (Meshoid.InterpToGrid /
      Reconstruct, Barth-Jespersen slope limiter). Cheaper than 'wrecon' but
      visibly faceted at cell boundaries (no blending across them) -- useful
      for a fast preview, not the default for a final render.
    method='deposit': conservative mass-weighted scatter (Meshoid.DepositToGrid).
      Opt-in only -- see module docstring. Uses the snapshot's own smoothing
      lengths (pf.hsml) with a floor at half the cell size so scatter doesn't
      leave gaps between grid points (a scatter-specific mitigation; not
      needed for the reconstruction-based methods, where every grid point is
      inside *some* particle's cell by construction).
    """
    if size is None:
        size = 2.0 * np.percentile(np.max(np.abs(pf.pos - np.asarray(center)), axis=1), 90)

    if verbose:
        # Real bug found + root-caused 2026-07-31 (Phil: "obvious 0th-order
        # huge triangle artifacts in sbcluster and sedov, no physical
        # structure at all"), NOT a resolution/tuning issue (reproduced
        # identically at res=128 and res=512): a render cube of side `size`
        # viewed from an OBLIQUE (non-axis-aligned) orientation has corners
        # at distance size/2 * sqrt(3) from its center -- e.g. sedov's
        # fov=6 (== its own BoxSize) render cube reaches r=5.196 at its
        # corners, but sedov's own particles only extend to r=5.17 (99.9th
        # pct r=4.89) -- so a real, non-negligible fraction of the cube's
        # CORNER volume lies entirely outside the simulated domain (true
        # vacuum, zero particles anywhere nearby). weighted_reconstruct has
        # no notion of "outside the domain" -- design doc §1a's "there is no
        # such thing as a point in space with no particle" is correct for a
        # genuine continuous fluid interior, but not for a query point
        # beyond an idealized test problem's actual bounded extent: the
        # partition-of-unity blend just keeps querying the k_query nearest
        # particles regardless of how far away they are and extrapolates
        # from them anyway, so every corner query returns SOME (wrong,
        # over-extended) density from the nearest real boundary particles.
        # Since the true cutoff (the box's Cartesian faces) is axis-aligned
        # but the camera is rotated (e.g. the design doc's oblique-view
        # test-problem default (30,45,0)), that sharp domain-edge cutoff
        # projects as a straight diagonal line -- exactly the "huge
        # triangle" artifact. Confirmed directly: re-rendering sedov at
        # fov=3 (well inside the box, corner distance sqrt(3)*1.5=2.6 <<
        # the box's own half-width of 3) makes the triangle vanish entirely
        # (tests/gallery/diag_sedov_fov3_res128.png vs
        # diag_sedov_fov6_res128.png). This is a real, general risk for ANY
        # snapshot rendered at a FOV comparable to its own bounded extent
        # from an oblique angle, not sedov/sbcluster-specific -- flagged
        # here as a verbose warning (not silently auto-shrinking the FOV,
        # which the caller may have chosen deliberately) so it's caught
        # early rather than mistaken for lost physical structure.
        corner_r = size / 2.0 * np.sqrt(3.0)
        data_r = float(np.percentile(np.max(np.abs(pf.pos - np.asarray(center)), axis=1), 99.5))
        if corner_r > 1.05 * data_r:
            print(f"gridding: WARNING -- render cube corner distance ({corner_r:.4g}) exceeds "
                  f"the loaded particles' own 99.5th-pct extent ({data_r:.4g}) for field='{field}'. "
                  "An oblique/rotated view with fov comparable to the snapshot's own bounded size "
                  "will extrapolate real-looking but WRONG density into the cube's corners (no "
                  "particles there at all), which projects as a sharp straight-edged "
                  "triangle/wedge artifact, not real structure -- shrink fov or use an "
                  "axis-aligned orientation if this shows up in the render.")

    cache_dir = cache_dir or DEFAULT_CACHE_DIR
    key = None
    if cache:
        key = _cache_key(pf, field, res, size, center, method, source_tag)
        os.makedirs(cache_dir, exist_ok=True)
        path = os.path.join(cache_dir, key + ".r3dcube")
        if os.path.exists(path):
            if verbose:
                print(f"gridding: cache hit ({field}, res={res}, size={size:.4g}, method={method})")
            with open(path, "rb") as fh:
                return pickle.load(fh)

    t0 = time.time()
    boxsize = pf.meta.get("boxsize") if pf.meta.get("periodic") else None

    if method == "deposit":
        hsml = pf.hsml.copy()
        if smooth_floor:
            cell = size / res
            hsml = np.maximum(hsml, 0.5 * cell)
        M = meshoid_instance or Meshoid(pf.pos, m=pf.mass, kernel_radius=hsml, boxsize=boxsize)
        _fix_boxsize(M)
        if field == "Density":
            cube = M.DepositToGrid(pf.mass, size=size, center=np.asarray(center), res=res)
        else:
            f = pf[field]
            num = M.DepositToGrid(f * pf.mass, size=size, center=np.asarray(center), res=res)
            den = M.DepositToGrid(pf.mass, size=size, center=np.asarray(center), res=res)
            cube = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
    elif method in ("mls", "wrecon"):
        M = meshoid_instance or Meshoid(pf.pos, m=pf.mass, des_ngb=des_ngb, boxsize=boxsize)
        # _fix_boxsize NOT called here (moved below, mls-only) -- see its
        # docstring for a real bug found testing a non-FIRE snapshot ("core",
        # a collapse test): setting M.boxsize=-1.0 BEFORE anything triggers
        # Meshoid's lazy tree build (M.density does, via TreeUpdate) corrupts
        # the tree itself, since Meshoid.BuildTree passes M.boxsize straight
        # through to scipy.spatial.cKDTree(pos, boxsize=...) -- and -1.0 is
        # not scipy's own "non-periodic" sentinel (that's boxsize=None), it's
        # meshoid-internal-numba-kernel-only convention. Compute density
        # (which builds+caches M.tree) FIRST, while M.boxsize is still
        # whatever grid_field resolved it to (None for non-periodic, or the
        # real positive box length for periodic) -- both valid for scipy.
        f = M.density if field == "Density" else pf[field]
        use_log = log_space if log_space is not None else bool(np.all(f > 0))

        if method == "wrecon":
            # weighted_reconstruct_to_grid only ever touches M.tree/M.pos/
            # M.D() -- never meshoid's own boxsize-dependent numba kernels
            # (DepositToGrid/InterpToGrid) -- so _fix_boxsize's -1.0 sentinel
            # is never needed on this path at all, avoiding the corruption
            # risk above entirely rather than just reordering around it.
            cube = weighted_reconstruct_to_grid(M, f, size=size, center=np.asarray(center), res=res,
                                                des_ngb=des_ngb, log_space=use_log)
        else:
            # M.InterpToGrid IS one of meshoid's own boxsize-dependent numba
            # kernels -- safe to set the sentinel now since M.tree/M.density
            # are already built+cached above (from the f = M.density line),
            # so BuildTree never runs again with the corrupted value.
            _fix_boxsize(M)
            # Reconstructing a strictly-positive, high-dynamic-range field in
            # LINEAR space is numerically catastrophic: a small fractional
            # gradient error becomes an enormous absolute overshoot wherever
            # the field is large. Log-space keeps the gradient well-conditioned
            # and the result positive-definite by construction.
            f_recon = np.log10(f) if use_log else f
            cube = M.InterpToGrid(f_recon, size=size, center=np.asarray(center), res=res,
                                  order=1, slope_limiter=slope_limiter)
            if use_log:
                cube = 10.0 ** cube
    else:
        raise ValueError(f"Unknown gridding method '{method}'; choose 'wrecon' (default), 'mls', or 'deposit'")

    if verbose:
        print(f"gridding: {field} res={res} size={size:.4g} method={method} took {time.time()-t0:.1f}s")

    if cache and key is not None:
        path = os.path.join(cache_dir, key + ".r3dcube")
        with open(path, "wb") as fh:
            pickle.dump(cube, fh, protocol=4)
        _enforce_cache_budget(cache_dir, DEFAULT_CACHE_BUDGET_BYTES)

    return cube


def radial_normalize_cube(cube: np.ndarray, size: float, center=(0.0, 0.0, 0.0),
                          bins: int = 64, log_space: Optional[bool] = None) -> np.ndarray:
    """Divide a gridded field by its own spherically-averaged radial profile:
    rho(r,theta,phi) -> rho(r,theta,phi) / <rho(r)>, highlighting fluctuations
    (spiral arms, clumps, asymmetries) relative to the local mean rather than
    the overall radial falloff, which otherwise dominates the raw dynamic
    range and can visually swamp real structure at fixed radius (Phil,
    2026-08-01: "you could get even fancier ... normalize the LUT to
    log10[rho(r,theta,phi) / <rho(r)>]").

    Returns a NEW cube, same shape, strictly positive by construction (a
    ratio of positive quantities) -- feed it straight into cloud()/shells()/
    render_volume exactly like any other field; their own log-space handling
    recovers log10(rho/<rho(r)>) automatically, no special-casing needed
    downstream. This is a presentation choice (changes what the image
    encodes -- local contrast vs. absolute density), not a replacement for
    the normal cube -- opt in explicitly, do not silently substitute this
    for the real field.

    `bins`: number of radial shells for the <rho(r)> profile (linear in r
    from 0 to the cube's own corner distance); empty bins (can happen at
    large r for a small/zoomed cube) are filled by linear interpolation from
    their nearest populated neighbors so the profile stays finite everywhere
    a query might land.
    """
    res = cube.shape[0]
    x = np.linspace(-size / 2, size / 2, res + 1)
    x = (x[1:] + x[:-1]) / 2
    X, Y, Z = np.meshgrid(x, x, x, indexing="ij")
    center = np.asarray(center, dtype=float)
    r = np.sqrt((X - center[0]) ** 2 + (Y - center[1]) ** 2 + (Z - center[2]) ** 2)

    use_log = log_space if log_space is not None else bool(np.all(cube > 0))
    field = np.log10(np.clip(cube, 1e-300, None)) if use_log else cube

    r_edges = np.linspace(0.0, r.max() + 1e-10, bins + 1)
    bin_idx = np.clip(np.digitize(r.ravel(), r_edges) - 1, 0, bins - 1)
    counts = np.bincount(bin_idx, minlength=bins)
    sums = np.bincount(bin_idx, weights=field.ravel(), minlength=bins)
    with np.errstate(invalid="ignore"):
        profile = sums / np.maximum(counts, 1)
    valid = counts > 0
    if valid.sum() >= 2:
        empty = ~valid
        profile[empty] = np.interp(np.flatnonzero(empty), np.flatnonzero(valid), profile[valid])
    elif valid.sum() == 1:
        profile[:] = profile[valid][0]

    mean_field = profile[bin_idx].reshape(cube.shape)
    log_ratio = field - mean_field  # log10(rho) - log10(<rho(r)>) = log10(rho/<rho(r)>)
    return 10.0 ** log_ratio if use_log else log_ratio
