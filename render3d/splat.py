"""Particle-native rendering via direct per-ray weighted reconstruction.

Design doc §1a/§1b/§5.7 -- READ THOSE BEFORE TOUCHING THIS FILE. An earlier
version of this backend used meshoid.radiation.radtransfer as a naive
per-particle kernel-spread (scatter) emitter: each particle smeared itself
onto the image by its own smoothing length, independent of where the camera
was actually sampling. That is exactly the "quick and dirty splatting"
already available in pfh_python and in meshoid itself, and reproducing it
defeated the point of this project (see §1a). This version instead evaluates
the SAME partition-of-unity weighted reconstruction used by the raymarch
backend's gridding (reconstruct.py, §1b) directly along each camera ray, at
native pixel/step resolution, rather than pre-gridding onto one shared
fixed-resolution cube (raymarch.py). That is what gives this backend its
actual reason to exist: no dynamic-range trap tied to a single global grid
resolution, because every ray sample gets its own adaptively-sized h(x) at
the exact point being viewed, instead of being capped by a shared cube's
res^3.

Cost note (design doc §1b "Performance status"): the dominant cost is the
scipy.cKDTree neighbor search, which scales with the TOTAL number of ray
samples (pixels * pixels * n_steps) -- typically much larger than a shared
grid's res^3, since raymarch reuses one grid across the whole image while
this backend samples at full pixel resolution in all three axes. Default
pixel/step counts here are kept modest to stay practical without further
tree-query optimization (tracked, not yet done -- see design doc); raise
them deliberately and expect a corresponding cost increase.
"""
from __future__ import annotations

import time
from typing import Optional

import numpy as np
from numba import njit
from meshoid import Meshoid

from .reconstruct import weighted_reconstruct
from .transfer import TransferFunction, LUT_N
from .snapshot_io import ParticleField


@njit(fastmath=True, cache=True)
def _composite_samples(log_samples, pixels, n_steps, step_ds, lut, lut_vmin, lut_invstep,
                       shading, light_dir, ambient, fog_invlen, bg_r, bg_g, bg_b,
                       color_log_samples=None, color_lut=None, color_vmin=0.0, color_invstep=1.0):
    """Front-to-back composite of a precomputed (pixels, pixels, n_steps)
    array of already-reconstructed log-field values -- no trilinear
    interpolation needed (unlike raymarch._march's cube sampling) since each
    entry is the exact reconstruction at that ray-sample's coordinates.

    `color_log_samples`/`color_lut`: two-field mode (transfer.two_field(),
    style='phase'), mirroring raymarch._march's color_log_cube/color_lut
    pattern -- opacity/shading still come from `log_samples`+`lut`, but
    (r,g,b) come from `color_log_samples` indexed through `color_lut` when
    given. Must be given together iff the caller's TF is two-field.

    Deliberately NOT parallel=True/prange: that combination hit a numba
    parfor type-inference bug here (index variables computed via
    conditional int assignment inside a prange loop with an early `continue`
    got unified to float64 in the lowering pass -- reproducible, survived an
    if/else rewrite of the ternaries that originally seemed like the likely
    cause). The reconstruction step (reconstruct.py) dominates total cost by
    at least an order of magnitude, so serial compositing here is not the
    bottleneck; not worth further fighting the parfor lowering for now.
    Shading uses finite differences between adjacent samples in the array
    (cheap; the samples are already on a regular grid in ray-space)."""
    image = np.zeros((pixels, pixels, 4), dtype=np.float32)

    for i in range(pixels):
        for j in range(pixels):
            T = 1.0
            Cr = 0.0
            Cg = 0.0
            Cb = 0.0
            for k in range(n_steps):
                s = log_samples[i, j, k]
                idx = int((s - lut_vmin) * lut_invstep + 0.5)
                if idx < 0:
                    idx = 0
                if idx >= LUT_N:
                    idx = LUT_N - 1
                sigma = lut[idx, 3]
                if sigma <= 1e-8:
                    continue
                if color_log_samples is not None:
                    sc = color_log_samples[i, j, k]
                    cidx = int((sc - color_vmin) * color_invstep + 0.5)
                    if cidx < 0:
                        cidx = 0
                    if cidx >= LUT_N:
                        cidx = LUT_N - 1
                    r = color_lut[cidx, 0]
                    g = color_lut[cidx, 1]
                    b = color_lut[cidx, 2]
                else:
                    r = lut[idx, 0]
                    g = lut[idx, 1]
                    b = lut[idx, 2]

                if shading:
                    im1 = i
                    if i > 0:
                        im1 = i - 1
                    ip1 = i
                    if i < pixels - 1:
                        ip1 = i + 1
                    jm1 = j
                    if j > 0:
                        jm1 = j - 1
                    jp1 = j
                    if j < pixels - 1:
                        jp1 = j + 1
                    km1 = k
                    if k > 0:
                        km1 = k - 1
                    kp1 = k
                    if k < n_steps - 1:
                        kp1 = k + 1
                    # `i` (axis 0) is physical y and `j` (axis 1) is physical
                    # x after the target_points fix above -- nx/ny must use
                    # the matching axis or the shading normal gets dotted
                    # against light_dir's x/y components swapped, which
                    # would silently rotate the shading relative to the
                    # actually-requested light direction.
                    nx = -(log_samples[i, jp1, k] - log_samples[i, jm1, k])
                    ny = -(log_samples[ip1, j, k] - log_samples[im1, j, k])
                    nz = -(log_samples[i, j, kp1] - log_samples[i, j, km1])
                    nmag = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-12
                    ndotl = (nx * light_dir[0] + ny * light_dir[1] + nz * light_dir[2]) / nmag
                    if ndotl < 0.0:
                        ndotl = 0.0
                    shade = ambient + (1.0 - ambient) * ndotl
                else:
                    shade = 1.0

                if fog_invlen > 0.0:
                    dist = (k + 0.5) * step_ds
                    fog = np.exp(-dist * fog_invlen)
                else:
                    fog = 1.0

                a = 1.0 - np.exp(-sigma)  # sigma already "opacity per sample step" -- see render_splat
                w = T * a * shade * fog
                Cr += w * r
                Cg += w * g
                Cb += w * b
                T *= (1.0 - a)
                if T < 1e-4:
                    break

            image[i, j, 0] = Cr + T * bg_r
            image[i, j, 1] = Cg + T * bg_g
            image[i, j, 2] = Cb + T * bg_b
            image[i, j, 3] = 1.0 - T
    return image


def render_splat(pf: ParticleField, field: str, tf: TransferFunction, size: float,
                 pixels: int = 512, n_steps: int = 256, des_ngb: int = 32,
                 shading: bool = True, light_dir=(0.3, -0.5, 1.0), ambient: float = 0.35,
                 fog: float = 0.35, background=(0.0, 0.0, 0.0),
                 color_field: Optional[str] = None,
                 meshoid_instance: Optional[Meshoid] = None, verbose: bool = True) -> np.ndarray:
    """Render `field` from `pf` (already camera-frame, camera looking along
    +z) via direct per-ray weighted reconstruction. Returns a
    (pixels, pixels, 4) float32 RGBA image.

    `tf`'s LUT sigma (design doc: "opacity per grid cell" for raymarch) is
    reinterpreted here as "opacity per ray-sample step" -- since each ray
    step here corresponds to size/n_steps of physical length, same as
    raymarch's cell size when res==n_steps, the same TF presets give a
    comparable look across both backends at matched resolution.

    `color_field`: two-field mode (tf.is_two_field(), style='phase') --
    reconstructs a SECOND field at the same ray-sample points and composites
    color from it via tf.color_lut, opacity/structure still from `field`.
    Must be given iff tf.is_two_field(); mirrors raymarch.render_volume's
    `color_cube` parameter for the shared-cube backend.
    """
    boxsize = pf.meta.get("boxsize") if pf.meta.get("periodic") else None
    M = meshoid_instance or Meshoid(pf.pos, m=pf.mass, des_ngb=des_ngb, boxsize=boxsize)
    # The `if M.boxsize is None: M.boxsize = -1.0` sentinel patch that used to
    # be here is deliberately removed -- **real bug, found + fixed 2026-07-31**
    # (see api.py's/fieldlines.py's identical fix + the shared root-cause
    # note in gridding.py's _fix_boxsize docstring). This function only ever
    # calls M.density and reconstruct.weighted_reconstruct (M.tree/M.pos/
    # M.D()), never meshoid's own boxsize-dependent numba kernels
    # (InterpToGrid/DepositToGrid), so the sentinel was both unnecessary AND
    # actively harmful here: it ran BEFORE the very next line's `M.density`
    # first builds the tree, so it corrupted `scipy.spatial.cKDTree(pos,
    # boxsize=-1.0)` -- -1.0 is not a valid scipy periodicity spec -- for
    # every subsequent M.tree.query() in weighted_reconstruct below. Same
    # bug pattern independently duplicated in 4 places across this codebase
    # (gridding.py's now-fixed 'mls' ordering, api.py's splat branch,
    # api.py's _render_lines, fieldlines.py's integrate_lines, and this
    # inlined copy) -- all four fixed together this session.
    f = M.density if field == "Density" else pf[field]

    half = size / 2.0
    pixel_size = size / pixels
    step_ds = size / n_steps
    xs = -half + (np.arange(pixels) + 0.5) * pixel_size
    zs = -half + (np.arange(n_steps) + 0.5) * step_ds

    # Real bug fixed 2026-08-01 (same root cause as raymarch.py's _march,
    # fixed in the same pass): `np.meshgrid(xs, xs, zs, indexing="ij")`
    # varies its FIRST returned array along axis 0 (the array's ROW axis
    # once reshaped to (pixels,pixels,n_steps)) and its SECOND along axis 1
    # (COLUMN axis). The old code assigned X to the first (row-varying)
    # array and Y to the second (column-varying) one -- but output.py
    # displays images via `imshow(image, origin="lower")`, where rows are
    # the VERTICAL display axis and columns are HORIZONTAL, so physical x
    # was ending up plotted vertically and y horizontally. Swapped so rows
    # carry y (increasing row = "up") and columns carry x (increasing
    # column = "right"), matching the fixed raymarch.py convention.
    Y, X, Z = np.meshgrid(xs, xs, zs, indexing="ij")
    target_points = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1)

    if verbose:
        print(f"splat: reconstructing {target_points.shape[0]:,} ray samples "
              f"({pixels}x{pixels}x{n_steps})...")
    t0 = time.time()
    vals = weighted_reconstruct(M, f, target_points, des_ngb=des_ngb)
    if verbose:
        print(f"  reconstruction took {time.time()-t0:.1f}s")

    log_samples = np.log10(np.clip(vals, 1e-300, None)).astype(np.float32).reshape(pixels, pixels, n_steps)

    color_log_samples = None
    color_lut = None
    color_vmin = 0.0
    color_invstep = 1.0
    if tf.is_two_field():
        if color_field is None:
            raise ValueError("tf.is_two_field() is True but no color_field was given to render_splat")
        cf = M.density if color_field == "Density" else pf[color_field]
        if verbose:
            print(f"splat: reconstructing color field '{color_field}' at the same {target_points.shape[0]:,} samples...")
        t0 = time.time()
        color_vals = weighted_reconstruct(M, cf, target_points, des_ngb=des_ngb)
        if verbose:
            print(f"  color reconstruction took {time.time()-t0:.1f}s")
        color_log_samples = np.log10(np.clip(color_vals, 1e-300, None)).astype(np.float32).reshape(pixels, pixels, n_steps)
        color_lut = tf.color_lut.astype(np.float32)
        color_vmin, color_invstep = tf.color_index_scale()

    vmin, inv_step = tf.index_scale()
    fog_invlen = (1.0 / (fog * size)) if fog > 0 else 0.0
    ld = np.asarray(light_dir, dtype=np.float64)
    ld /= np.linalg.norm(ld)

    image = _composite_samples(log_samples, pixels, n_steps, step_ds,
                               tf.lut.astype(np.float32), float(vmin), float(inv_step),
                               shading, (float(ld[0]), float(ld[1]), float(ld[2])), float(ambient),
                               float(fog_invlen), float(background[0]), float(background[1]), float(background[2]),
                               color_log_samples, color_lut, float(color_vmin), float(color_invstep))
    return image
