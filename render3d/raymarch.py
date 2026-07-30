"""Front-to-back numba ray-marcher over a gridded cube.

Design doc §5.4. Camera looks along +z in the cube's local frame (this is
exactly the frame snapshot_io.load_particles rotates into via `orientation`,
so no extra camera transform is needed for the orthographic case: pixel
(i,j) maps to a ray at fixed (x,y) marching through z). Compositing:
  C += T * a * emission ;  T *= (1 - a) ;  a = 1 - exp(-sigma*ds)
with optional Lambertian shading from the field gradient, a cheap
pre-blurred-opacity ambient-occlusion term, and exponential depth fog.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from numba import njit, prange
from scipy.ndimage import gaussian_filter

from .transfer import TransferFunction, LUT_N


@njit(cache=True, fastmath=True, inline="always")
def _trilinear(cube, fx, fy, fz, res):
    ix0 = int(np.floor(fx))
    iy0 = int(np.floor(fy))
    iz0 = int(np.floor(fz))
    if ix0 < 0 or iy0 < 0 or iz0 < 0 or ix0 >= res - 1 or iy0 >= res - 1 or iz0 >= res - 1:
        return 0.0
    tx = fx - ix0
    ty = fy - iy0
    tz = fz - iz0
    c000 = cube[ix0, iy0, iz0]
    c100 = cube[ix0 + 1, iy0, iz0]
    c010 = cube[ix0, iy0 + 1, iz0]
    c001 = cube[ix0, iy0, iz0 + 1]
    c110 = cube[ix0 + 1, iy0 + 1, iz0]
    c101 = cube[ix0 + 1, iy0, iz0 + 1]
    c011 = cube[ix0, iy0 + 1, iz0 + 1]
    c111 = cube[ix0 + 1, iy0 + 1, iz0 + 1]
    c00 = c000 * (1 - tx) + c100 * tx
    c01 = c001 * (1 - tx) + c101 * tx
    c10 = c010 * (1 - tx) + c110 * tx
    c11 = c011 * (1 - tx) + c111 * tx
    c0 = c00 * (1 - ty) + c10 * ty
    c1 = c01 * (1 - ty) + c11 * ty
    return c0 * (1 - tz) + c1 * tz


@njit(parallel=True, fastmath=True, cache=True)
def _march(log_cube, ao_cube, res, size, pixels, step_ds, step_frac, lut, lut_vmin, lut_invstep,
           shading, light_dir, ambient, ao_k, fog_invlen, bg_r, bg_g, bg_b,
           color_log_cube=None, color_lut=None, color_vmin=0.0, color_invstep=1.0):
    image = np.zeros((pixels, pixels, 4), dtype=np.float32)
    half = size / 2.0
    cell = size / res
    pixel_size = size / pixels
    n_steps = int(size / step_ds) + 1
    eps = 0.5 * cell

    for i in prange(pixels):
        x = -half + (i + 0.5) * pixel_size
        gx = (x + half) / cell - 0.5
        for j in range(pixels):
            y = -half + (j + 0.5) * pixel_size
            gy = (y + half) / cell - 0.5

            T = 1.0
            Cr = 0.0
            Cg = 0.0
            Cb = 0.0
            for k in range(n_steps):
                z = -half + (k + 0.5) * step_ds
                gz = (z + half) / cell - 0.5
                s = _trilinear(log_cube, gx, gy, gz, res)
                idx = int((s - lut_vmin) * lut_invstep + 0.5)
                if idx < 0:
                    idx = 0
                if idx >= LUT_N:
                    idx = LUT_N - 1
                sigma = lut[idx, 3]
                if sigma <= 1e-8:
                    continue
                if color_log_cube is not None:
                    sc = _trilinear(color_log_cube, gx, gy, gz, res)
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
                    sxp = _trilinear(log_cube, gx + eps / cell, gy, gz, res)
                    sxm = _trilinear(log_cube, gx - eps / cell, gy, gz, res)
                    syp = _trilinear(log_cube, gx, gy + eps / cell, gz, res)
                    sym = _trilinear(log_cube, gx, gy - eps / cell, gz, res)
                    szp = _trilinear(log_cube, gx, gy, gz + eps / cell, res)
                    szm = _trilinear(log_cube, gx, gy, gz - eps / cell, res)
                    nx = -(sxp - sxm)
                    ny = -(syp - sym)
                    nz = -(szp - szm)
                    nmag = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-12
                    nx /= nmag
                    ny /= nmag
                    nz /= nmag
                    ndotl = nx * light_dir[0] + ny * light_dir[1] + nz * light_dir[2]
                    if ndotl < 0.0:
                        ndotl = 0.0
                    shade = ambient + (1.0 - ambient) * ndotl
                else:
                    shade = 1.0

                if ao_cube is not None:
                    ao_val = _trilinear(ao_cube, gx, gy, gz, res)
                    shade *= np.exp(-ao_k * ao_val)

                if fog_invlen > 0.0:
                    dist = z + half
                    fog = np.exp(-dist * fog_invlen)
                else:
                    fog = 1.0

                # lut sigma is opacity "per grid cell" (dimensionless), not per
                # unit length -- this keeps the default TF opacity_scale robust
                # to different FOV/res combinations (a fixed physical-length
                # sigma would saturate a ~res-step march through diffuse gas
                # regardless of how faint that gas nominally is per unit length).
                a = 1.0 - np.exp(-sigma * step_frac)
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


def render_volume(cube: np.ndarray, tf: TransferFunction, size: float, pixels: int = 2048,
                   supersample: int = 2, shading: bool = True, light_dir=(0.3, -0.5, 1.0),
                   ambient: float = 0.35, ao: float = 0.5, fog: float = 0.35,
                   background=(0.0, 0.0, 0.0), step_frac: float = 1.0,
                   color_cube: Optional[np.ndarray] = None,
                   verbose: bool = True) -> np.ndarray:
    """Ray-march `cube` (res^3, covering a box of side `size` centered at the
    origin, camera looking along +z) through transfer function `tf`. Returns
    a (pixels, pixels, 4) float32 RGBA image in [0,1].

    `color_cube`: for two-field TFs (tf.is_two_field(), transfer.two_field()
    / style='phase') -- a second res^3 cube (e.g. Temperature) sampled
    alongside `cube` (e.g. Density); opacity/structure still comes from
    `cube`+`tf`, but color comes from `color_cube`+`tf.color_lut`. Must be
    given iff tf.is_two_field(); ignored otherwise.
    """
    res = cube.shape[0]
    ss_pixels = pixels * supersample

    log_cube = np.full(cube.shape, tf.vmin - 10.0, dtype=np.float32)
    mask = cube > 0
    log_cube[mask] = np.log10(cube[mask])

    ao_cube = None
    if ao > 0:
        norm = cube / max(cube.max(), 1e-300)
        ao_cube = gaussian_filter(norm, sigma=4.0).astype(np.float32)

    ld = np.asarray(light_dir, dtype=np.float64)
    ld /= np.linalg.norm(ld)

    fog_invlen = (1.0 / (fog * size)) if fog > 0 else 0.0
    vmin, inv_step = tf.index_scale()
    cell = size / res
    step_ds = step_frac * cell

    color_log_cube = None
    color_lut = None
    color_vmin = 0.0
    color_invstep = 1.0
    if tf.is_two_field():
        if color_cube is None:
            raise ValueError("tf.is_two_field() is True but no color_cube was given to render_volume")
        color_log_cube = np.full(color_cube.shape, tf.color_vmin - 10.0, dtype=np.float32)
        cmask = color_cube > 0
        color_log_cube[cmask] = np.log10(color_cube[cmask])
        color_lut = tf.color_lut.astype(np.float32)
        color_vmin, color_invstep = tf.color_index_scale()

    image = _march(log_cube, ao_cube, res, float(size), ss_pixels, step_ds, float(step_frac),
                    tf.lut.astype(np.float32), float(vmin), float(inv_step),
                    shading, (float(ld[0]), float(ld[1]), float(ld[2])), float(ambient),
                    float(ao) * 5.0, float(fog_invlen),
                    float(background[0]), float(background[1]), float(background[2]),
                    color_log_cube, color_lut, float(color_vmin), float(color_invstep))

    if supersample > 1:
        image = _box_downsample(image, supersample)
    return image


def _box_downsample(image: np.ndarray, factor: int) -> np.ndarray:
    h, w, c = image.shape
    h2, w2 = h // factor, w // factor
    return image[: h2 * factor, : w2 * factor].reshape(h2, factor, w2, factor, c).mean(axis=(1, 3))
