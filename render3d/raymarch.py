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
    # Clamp into the valid interpolation domain [0, res-2] (clamp-to-edge)
    # rather than returning a sentinel 0.0 for slightly-out-of-bounds queries.
    # A caller passing e.g. log10(density) expects "no data here" to mean
    # "extend the nearest valid boundary value outward," NOT "the field is
    # exactly log10(x)=0 here" -- 0.0 is a perfectly ordinary, often
    # catastrophically WRONG value in log-space (found via a real bug: the
    # raymarch's last z-step legitimately overshoots the cube's edge by up
    # to half a step from how n_steps is computed, and every ray hitting
    # that sentinel got a false full-brightness white contribution at ITS
    # LAST step -- invisible under 'cloud' style's higher opacity since nearer
    # structure already had T~0 by then, but dominant under 'glow' style's
    # near-transparency, producing a uniform white/gray wash across the
    # entire image). Same bug class fieldlines.py's _unit_dir independently
    # guards against for RK4 substeps; fixing it here at the source covers
    # every _trilinear call site (raymarch main/shading/AO/color samples).
    if fx < 0.0:
        fx = 0.0
    elif fx > res - 1.0001:
        fx = res - 1.0001
    if fy < 0.0:
        fy = 0.0
    elif fy > res - 1.0001:
        fy = res - 1.0001
    if fz < 0.0:
        fz = 0.0
    elif fz > res - 1.0001:
        fz = res - 1.0001
    ix0 = int(np.floor(fx))
    iy0 = int(np.floor(fy))
    iz0 = int(np.floor(fz))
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
           color_log_cube=None, color_lut=None, color_vmin=0.0, color_invstep=1.0,
           emission_r=None, emission_g=None, emission_b=None, emission_sigma=None):
    image = np.zeros((pixels, pixels, 4), dtype=np.float32)
    half = size / 2.0
    cell = size / res
    pixel_size = size / pixels
    n_steps = int(size / step_ds) + 1
    eps = 0.5 * cell

    # Real bug fixed 2026-08-01, found by Phil directly comparing rendered
    # edge-on images against a raw particle scatter plot (ground truth):
    # this loop used to assign `i` (the array's first/ROW axis) to physical
    # x and `j` (second/COLUMN axis) to physical y. output.py displays the
    # final image via `imshow(image, origin="lower")`, where array axis 0
    # is the VERTICAL display axis and axis 1 is HORIZONTAL -- so with the
    # old assignment, physical x ended up plotted vertically and y
    # horizontally, a 90-degree-equivalent transposition. Confirmed via a
    # synthetic single-axis-perturbation test (an extra clump at y=+3 with
    # nothing else asymmetric): the perturbation's image-space signal
    # landed almost entirely on the COLUMN axis (old code), not the row
    # axis. Fixed by swapping which loop variable produces x vs y, so rows
    # now carry y (increasing row = increasing y = "up" under
    # origin="lower") and columns carry x (increasing column = increasing
    # x = "right") -- the standard convention, and the one splat.py and
    # mitsuba_backend.py were separately fixed to match in the same pass.
    for i in prange(pixels):
        y = -half + (i + 0.5) * pixel_size
        gy = (y + half) / cell - 0.5
        for j in range(pixels):
            x = -half + (j + 0.5) * pixel_size
            gx = (x + half) / cell - 0.5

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
                sigma_vol = lut[idx, 3]

                sigma_em = 0.0
                if emission_sigma is not None:
                    sigma_em = _trilinear(emission_sigma, gx, gy, gz, res)

                sigma = sigma_vol + sigma_em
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

                if sigma_em > 0.0:
                    # Two independently-opacity-weighted materials (the TF'd
                    # volume and self-emissive lines/sprites) sharing one
                    # step: total extinction is additive, and the emitted
                    # color at this step is the sigma-weighted blend of each
                    # material's own color -- the standard multi-component
                    # volume-rendering combination rule (design doc §4.1
                    # "occlusion mutually correct" compositing requirement).
                    er = _trilinear(emission_r, gx, gy, gz, res)
                    eg = _trilinear(emission_g, gx, gy, gz, res)
                    eb = _trilinear(emission_b, gx, gy, gz, res)
                    r = (sigma_vol * r + sigma_em * er) / sigma
                    g = (sigma_vol * g + sigma_em * eg) / sigma
                    b = (sigma_vol * b + sigma_em * eb) / sigma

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
                   emission_cube: Optional[np.ndarray] = None,
                   emission_sigma_cube: Optional[np.ndarray] = None,
                   verbose: bool = True) -> np.ndarray:
    """Ray-march `cube` (res^3, covering a box of side `size` centered at the
    origin, camera looking along +z) through transfer function `tf`. Returns
    a (pixels, pixels, 4) float32 RGBA image in [0,1].

    `color_cube`: for two-field TFs (tf.is_two_field(), transfer.two_field()
    / style='phase') -- a second res^3 cube (e.g. Temperature) sampled
    alongside `cube` (e.g. Density); opacity/structure still comes from
    `cube`+`tf`, but color comes from `color_cube`+`tf.color_lut`. Must be
    given iff tf.is_two_field(); ignored otherwise.

    `emission_cube`/`emission_sigma_cube`: self-emissive material (field
    lines, sprites -- fieldlines.py/sprites.py) sharing this cube's
    res/size, composited in the SAME march as the TF'd volume so occlusion
    is mutually correct (design doc §4.1): extinction is additive
    (sigma_vol + sigma_emission), color is the sigma-weighted blend of the
    two at each step. `emission_cube` is (res,res,res,3); `emission_sigma_cube`
    is (res,res,res). Give both together or neither.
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

    # Intuitive fog: fog=0 -> none, fog=0.4 -> gentle exp(-0.4) ~ 0.67 at back of box
    # (Unlike legacy render_volume's 1/(fog*size) where small fog=0.15 erased 98% of the back half!)
    fog_invlen = (float(fog) / float(size)) if fog > 0 else 0.0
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

    if (emission_cube is None) != (emission_sigma_cube is None):
        raise ValueError("emission_cube and emission_sigma_cube must be given together")
    emission_r = emission_g = emission_b = emission_sigma = None
    if emission_cube is not None:
        emission_r = np.ascontiguousarray(emission_cube[..., 0], dtype=np.float32)
        emission_g = np.ascontiguousarray(emission_cube[..., 1], dtype=np.float32)
        emission_b = np.ascontiguousarray(emission_cube[..., 2], dtype=np.float32)
        emission_sigma = emission_sigma_cube.astype(np.float32)

    image = _march(log_cube, ao_cube, res, float(size), ss_pixels, step_ds, float(step_frac),
                    tf.lut.astype(np.float32), float(vmin), float(inv_step),
                    shading, (float(ld[0]), float(ld[1]), float(ld[2])), float(ambient),
                    float(ao) * 5.0, float(fog_invlen),
                    float(background[0]), float(background[1]), float(background[2]),
                    color_log_cube, color_lut, float(color_vmin), float(color_invstep),
                    emission_r, emission_g, emission_b, emission_sigma)

    if supersample > 1:
        image = _box_downsample(image, supersample)
    return image


def _box_downsample(image: np.ndarray, factor: int) -> np.ndarray:
    h, w, c = image.shape
    h2, w2 = h // factor, w // factor
    return image[: h2 * factor, : w2 * factor].reshape(h2, factor, w2, factor, c).mean(axis=(1, 3))


@njit(parallel=True, fastmath=True, cache=True)
def _march_lit(log_cube, ao_cube, res, size, pixels, step_ds, step_frac,
               lut, lut_vmin, lut_invstep,
               light_dir, light_rgb, ambient, ao_k, fog_invlen,
               bg_r, bg_g, bg_b,
               shadow_steps, shadow_strength, powder,
               point_light_strength, point_light_r0, point_light_rgb,
               spec_strength, shininess, fresnel_rim,
               emissive_frac,
               color_log_cube=None, color_lut=None, color_vmin=0.0, color_invstep=1.0):
    """Volumetric ray-marcher with real shadow rays (directional + central point light),
    Beer-Powder multi-scattering, Blinn-Phong specular, and Fresnel rim glow.
    """
    image = np.zeros((pixels, pixels, 4), dtype=np.float32)
    half = size / 2.0
    cell = size / res
    pixel_size = size / pixels
    n_steps = int(size / step_ds) + 1
    center_g = 0.5 * (res - 1.0)
    r0_g = point_light_r0 / cell

    for i in prange(pixels):
        y = -half + (i + 0.5) * pixel_size
        gy = (y + half) / cell - 0.5
        for j in range(pixels):
            x = -half + (j + 0.5) * pixel_size
            gx = (x + half) / cell - 0.5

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
                if sigma <= 1e-7:
                    continue

                if color_log_cube is not None:
                    sc = _trilinear(color_log_cube, gx, gy, gz, res)
                    cidx = int((sc - color_vmin) * color_invstep + 0.5)
                    if cidx < 0:
                        cidx = 0
                    if cidx >= LUT_N:
                        cidx = LUT_N - 1
                    al_r = color_lut[cidx, 0]
                    al_g = color_lut[cidx, 1]
                    al_b = color_lut[cidx, 2]
                else:
                    al_r = lut[idx, 0]
                    al_g = lut[idx, 1]
                    al_b = lut[idx, 2]

                # Local gradient normal for directional shading, specular, Fresnel rim
                sxp = _trilinear(log_cube, gx + 1.0, gy, gz, res)
                sxm = _trilinear(log_cube, gx - 1.0, gy, gz, res)
                syp = _trilinear(log_cube, gx, gy + 1.0, gz, res)
                sym = _trilinear(log_cube, gx, gy - 1.0, gz, res)
                szp = _trilinear(log_cube, gx, gy, gz + 1.0, res)
                szm = _trilinear(log_cube, gx, gy, gz - 1.0, res)
                nx = -(sxp - sxm)
                ny = -(syp - sym)
                nz = -(szp - szm)
                nmag = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-12
                nx /= nmag
                ny /= nmag
                nz /= nmag

                # AO
                ao_factor = 1.0
                if ao_cube is not None:
                    ao_factor = np.exp(-ao_k * _trilinear(ao_cube, gx, gy, gz, res))

                # 1. Directional key light + volumetric shadow ray
                ndotl = nx * light_dir[0] + ny * light_dir[1] + nz * light_dir[2]
                if ndotl < 0.0:
                    ndotl = 0.0
                sh_dir = 1.0
                if shadow_steps > 0 and shadow_strength > 0.0:
                    tau_d = 0.0
                    ds_sh = float(res) / (shadow_steps * 2.5)
                    for st in range(1, shadow_steps + 1):
                        sx = gx + light_dir[0] * (st * ds_sh)
                        sy = gy + light_dir[1] * (st * ds_sh)
                        sz = gz + light_dir[2] * (st * ds_sh)
                        if sx < 0.0 or sy < 0.0 or sz < 0.0 or sx > res - 1.001 or sy > res - 1.001 or sz > res - 1.001:
                            break
                        ss = _trilinear(log_cube, sx, sy, sz, res)
                        sidx = int((ss - lut_vmin) * lut_invstep + 0.5)
                        if sidx < 0:
                            sidx = 0
                        if sidx >= LUT_N:
                            sidx = LUT_N - 1
                        tau_d += lut[sidx, 3] * ds_sh * shadow_strength
                        if tau_d > 6.0:
                            break
                    beer = np.exp(-tau_d)
                    multi = 0.28 * np.exp(-0.22 * tau_d)
                    if powder > 0.0:
                        pw = 1.0 - powder * np.exp(-2.0 * tau_d)
                        sh_dir = (beer * pw + multi)
                    else:
                        sh_dir = beer + multi

                lit_r = ambient * ao_factor + (0.35 + 0.65 * ndotl) * sh_dir * light_rgb[0]
                lit_g = ambient * ao_factor + (0.35 + 0.65 * ndotl) * sh_dir * light_rgb[1]
                lit_b = ambient * ao_factor + (0.35 + 0.65 * ndotl) * sh_dir * light_rgb[2]

                # 2. Optional central point-light source with radial shadow ray
                if point_light_strength > 0.0:
                    vx = center_g - gx
                    vy = center_g - gy
                    vz = center_g - gz
                    dist2 = vx * vx + vy * vy + vz * vz
                    dist_g = np.sqrt(dist2) + 1e-6
                    tau_p = 0.0
                    if shadow_steps > 0 and shadow_strength > 0.0 and dist_g > 1.5:
                        n_p = shadow_steps
                        inv_np = 1.0 / n_p
                        step_p = dist_g * inv_np
                        for st in range(1, n_p):
                            frac = st * inv_np
                            px = gx + vx * frac
                            py = gy + vy * frac
                            pz = gz + vz * frac
                            ss = _trilinear(log_cube, px, py, pz, res)
                            sidx = int((ss - lut_vmin) * lut_invstep + 0.5)
                            if sidx < 0:
                                sidx = 0
                            if sidx >= LUT_N:
                                sidx = LUT_N - 1
                            tau_p += lut[sidx, 3] * step_p * shadow_strength
                            if tau_p > 8.0:
                                break
                    atten = point_light_strength * (r0_g * r0_g) / (dist2 + r0_g * r0_g)
                    p_trans = np.exp(-tau_p) + 0.15 * np.exp(-0.25 * tau_p)
                    # Slight forward-scattering glow when looking near the core
                    lit_r += atten * p_trans * point_light_rgb[0]
                    lit_g += atten * p_trans * point_light_rgb[1]
                    lit_b += atten * p_trans * point_light_rgb[2]

                # 3. Specular highlight + Fresnel rim (view vector = (0, 0, -1))
                sp_add = 0.0
                if spec_strength > 0.0:
                    hx = light_dir[0]
                    hy = light_dir[1]
                    hz = light_dir[2] - 1.0
                    hn = np.sqrt(hx * hx + hy * hy + hz * hz) + 1e-12
                    ndoth = (nx * hx + ny * hy + nz * hz) / hn
                    if ndoth > 0.0:
                        sp_add = spec_strength * (ndoth ** shininess) * sh_dir

                rim_add = 0.0
                if fresnel_rim > 0.0:
                    ndotv = abs(nz)
                    one_m = 1.0 - ndotv
                    rim_add = fresnel_rim * (one_m * one_m * one_m)

                # Combine self-emission + lit scattering + specular + Fresnel rim
                col_r = al_r * (emissive_frac + (1.0 - emissive_frac) * lit_r) + sp_add + rim_add * (0.4 + 0.6 * al_r)
                col_g = al_g * (emissive_frac + (1.0 - emissive_frac) * lit_g) + sp_add + rim_add * (0.4 + 0.6 * al_g)
                col_b = al_b * (emissive_frac + (1.0 - emissive_frac) * lit_b) + sp_add + rim_add * (0.5 + 0.5 * al_b)

                if fog_invlen > 0.0:
                    fog = np.exp(-(z + half) * fog_invlen)
                else:
                    fog = 1.0

                a = 1.0 - np.exp(-sigma * step_frac)
                w = T * a * fog
                Cr += w * col_r
                Cg += w * col_g
                Cb += w * col_b
                T *= (1.0 - a)
                if T < 1e-4:
                    break

            image[i, j, 0] = Cr + T * bg_r
            image[i, j, 1] = Cg + T * bg_g
            image[i, j, 2] = Cb + T * bg_b
            image[i, j, 3] = 1.0 - T
    return image


def render_volume_lit(
    cube: np.ndarray, tf: TransferFunction, size: float,
    pixels: int = 1024, supersample: int = 1,
    light_dir=(0.45, 0.55, -0.70), light_rgb=(1.0, 0.96, 0.90),
    ambient: float = 0.18, ao: float = 0.4, fog: float = 0.25,
    background=(0.0, 0.0, 0.0), step_frac: float = 0.75,
    shadow_steps: int = 20, shadow_strength: float = 0.55, powder: float = 0.45,
    point_light_strength: float = 0.0, point_light_r0: Optional[float] = None,
    point_light_rgb=(1.0, 0.85, 0.55),
    spec_strength: float = 0.0, shininess: float = 28.0, fresnel_rim: float = 0.0,
    emissive_frac: float = 0.15,
    color_cube: Optional[np.ndarray] = None,
) -> np.ndarray:
    """High-craft volumetric ray-marcher with shadow rays, central point-light,
    Beer-Powder multiple scattering, Blinn-Phong specular, and Fresnel rim glow.
    """
    res = cube.shape[0]
    ss_pixels = pixels * supersample
    log_cube = np.full(cube.shape, tf.vmin - 10.0, dtype=np.float32)
    mask = cube > 0
    log_cube[mask] = np.log10(cube[mask])

    ao_cube = None
    if ao > 0:
        norm = np.clip((log_cube - tf.vmin) / max(tf.vmax - tf.vmin, 1e-30), 0.0, 1.0)
        ao_cube = gaussian_filter(norm, sigma=4.0).astype(np.float32)

    ld = np.asarray(light_dir, dtype=np.float64)
    ld /= np.linalg.norm(ld)

    # Intuitive fog: fog=0 -> none, fog=0.4 -> gentle exp(-0.4) ~ 0.67 at back of box
    # (Unlike legacy render_volume's 1/(fog*size) where small fog=0.15 erased 98% of the back half!)
    fog_invlen = (float(fog) / float(size)) if fog > 0 else 0.0
    vmin, inv_step = tf.index_scale()
    cell = size / res
    step_ds = step_frac * cell
    r0 = float(point_light_r0) if point_light_r0 is not None else 0.06 * size

    color_log_cube = None
    color_lut = None
    color_vmin = 0.0
    color_invstep = 1.0
    if tf.is_two_field():
        if color_cube is None:
            raise ValueError("tf.is_two_field() is True but no color_cube was given")
        color_log_cube = np.full(color_cube.shape, tf.color_vmin - 10.0, dtype=np.float32)
        cmask = color_cube > 0
        color_log_cube[cmask] = np.log10(color_cube[cmask])
        color_lut = tf.color_lut.astype(np.float32)
        color_vmin, color_invstep = tf.color_index_scale()

    image = _march_lit(
        log_cube, ao_cube, res, float(size), ss_pixels, step_ds, float(step_frac),
        tf.lut.astype(np.float32), float(vmin), float(inv_step),
        (float(ld[0]), float(ld[1]), float(ld[2])),
        (float(light_rgb[0]), float(light_rgb[1]), float(light_rgb[2])),
        float(ambient), float(ao) * 3.0, float(fog_invlen),
        float(background[0]), float(background[1]), float(background[2]),
        int(shadow_steps), float(shadow_strength), float(powder),
        float(point_light_strength), float(r0),
        (float(point_light_rgb[0]), float(point_light_rgb[1]), float(point_light_rgb[2])),
        float(spec_strength), float(shininess), float(fresnel_rim),
        float(emissive_frac),
        color_log_cube, color_lut, float(color_vmin), float(color_invstep),
    )
    if supersample > 1:
        image = _box_downsample(image, supersample)
    return image
