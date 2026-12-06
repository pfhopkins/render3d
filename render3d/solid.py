"""Blender-style solid / cutaway isosurface ray-marcher for render3d.

Ported and generalized from the Gizmo-K methods paper & Giant Impacts campaign
(`sty.py` / `icegiant/render_volume.py` — `taylor_copper_seq`, `impact_cutaway_glow`).
Ray-marches a gridded 3D scalar cube to a smooth isosurface with:
- Perspective or orthographic camera
- Soft shadow rays through the volume
- Pre-blurred ambient occlusion (AO)
- Blinn-Phong (dielectric or metallic) + cool camera-fill + Fresnel rim lighting
- Optional cutaway plane (slicing open the 3D structure to expose the interior)
- Optional perceptual blackbody incandescence glow driven by a second scalar cube
- Optional studio gradient backdrop or dark/black space backdrop + ground plane
"""
from __future__ import annotations

from typing import Optional, Tuple
import numpy as np
from numba import njit, prange
from scipy.ndimage import gaussian_filter, map_coordinates


@njit(cache=True, fastmath=True, inline="always")
def _tri(g, x, y, z):
    nx, ny, nz = g.shape[0], g.shape[1], g.shape[2]
    if x < 0.0 or y < 0.0 or z < 0.0 or x > nx - 1.001 or y > ny - 1.001 or z > nz - 1.001:
        return 0.0
    i = int(x)
    j = int(y)
    k = int(z)
    fx = x - i
    fy = y - j
    fz = z - k
    c00 = g[i, j, k] * (1.0 - fx) + g[i + 1, j, k] * fx
    c10 = g[i, j + 1, k] * (1.0 - fx) + g[i + 1, j + 1, k] * fx
    c01 = g[i, j, k + 1] * (1.0 - fx) + g[i + 1, j, k + 1] * fx
    c11 = g[i, j + 1, k + 1] * (1.0 - fx) + g[i + 1, j + 1, k + 1] * fx
    return (c00 * (1.0 - fy) + c10 * fy) * (1.0 - fz) + (c01 * (1.0 - fy) + c11 * fy) * fz


@njit(parallel=True, cache=True, fastmath=True)
def _march_solid(vol, iso, eye_v, dirs, t_max, step, light,
                 cut_axis, cut_val_v, cut_sign,
                 mist_strength, mist_dex,
                 hit, is_cut, pos, nrm, depth, shadow, mist_acc, mist_trans):
    """Ray-march `vol` (voxel space [0, N-1]^3) to isosurface `vol >= iso`.

    Optional cutaway: if `cut_axis` in {0, 1, 2}, voxels with
    `cut_sign * (coord[cut_axis] - cut_val_v) < 0` are clipped away, and rays
    entering the clipped solid right at the cut plane hit a crisp flat cutaway
    cross-section with exact plane normal.

    Optional translucent atmospheric mist (`mist_strength > 0`): while marching
    through the kept half-space prior to hitting the solid (or across the whole
    box on a miss), accumulates a delicate lit volumetric mist over
    `[iso - mist_dex, iso]` so a semi-structured diffuse atmosphere floats
    cleanly around and above the sculpted solid/cutaway without any hard clip.
    """
    n_rays = dirs.shape[0]
    nx, ny, nz = vol.shape[0], vol.shape[1], vol.shape[2]
    inv_mist_dex = 1.0 / max(mist_dex, 1e-4)

    for r in prange(n_rays):
        dx = dirs[r, 0]
        dy = dirs[r, 1]
        dz = dirs[r, 2]
        ex = eye_v[0]
        ey = eye_v[1]
        ez = eye_v[2]
        mist_acc[r] = 0.0
        mist_trans[r] = 1.0

        # Ray-box intersection with [0, nx-1] x [0, ny-1] x [0, nz-1]
        t0 = 0.0
        t1 = t_max
        for ax in range(3):
            o_a = ex if ax == 0 else (ey if ax == 1 else ez)
            d_a = dx if ax == 0 else (dy if ax == 1 else dz)
            hi_a = (nx - 1.002) if ax == 0 else ((ny - 1.002) if ax == 1 else (nz - 1.002))
            if abs(d_a) < 1e-12:
                if o_a < 0.0 or o_a > hi_a:
                    t1 = -1.0
                    break
            else:
                inv_d = 1.0 / d_a
                ta = (0.0 - o_a) * inv_d
                tb = (hi_a - o_a) * inv_d
                if ta > tb:
                    tmp = ta
                    ta = tb
                    tb = tmp
                if ta > t0:
                    t0 = ta
                if tb < t1:
                    t1 = tb
        if t1 <= t0:
            continue

        # If cutaway is active, clip ray interval to the kept half-space
        t_cut_entry = -1.0
        if cut_axis >= 0:
            o_c = ex if cut_axis == 0 else (ey if cut_axis == 1 else ez)
            d_c = dx if cut_axis == 0 else (dy if cut_axis == 1 else dz)
            s_start = cut_sign * (o_c + d_c * t0 - cut_val_v)
            s_end = cut_sign * (o_c + d_c * t1 - cut_val_v)
            if s_start < 0.0 and s_end < 0.0:
                continue
            if abs(d_c) > 1e-12:
                tc = (cut_val_v - o_c) / d_c
                if s_start < 0.0 and tc > t0:
                    t0 = tc
                    t_cut_entry = tc
                elif s_end < 0.0 and tc < t1:
                    t1 = tc
        if t1 <= t0:
            continue

        # Check immediate hit on the cutaway plane
        if t_cut_entry >= 0.0:
            px = ex + dx * t0
            py = ey + dy * t0
            pz = ez + dz * t0
            v0 = _tri(vol, px, py, pz)
            if v0 >= iso:
                hit[r] = True
                is_cut[r] = True
                pos[r, 0] = px
                pos[r, 1] = py
                pos[r, 2] = pz
                nrm[r, 0] = -cut_sign if cut_axis == 0 else 0.0
                nrm[r, 1] = -cut_sign if cut_axis == 1 else 0.0
                nrm[r, 2] = -cut_sign if cut_axis == 2 else 0.0
                depth[r] = t0
                # Soft shadow on cutaway face
                s = 1.5
                sh = 1.0
                while s < 250.0:
                    sx = px + light[0] * s
                    sy = py + light[1] * s
                    sz = pz + light[2] * s
                    if sx < 0 or sy < 0 or sz < 0 or sx > nx - 1.002 or sy > ny - 1.002 or sz > nz - 1.002:
                        break
                    sc = sx if cut_axis == 0 else (sy if cut_axis == 1 else sz)
                    if cut_sign * (sc - cut_val_v) >= 0.0:
                        vv = _tri(vol, sx, sy, sz)
                        if vv > iso * 0.85:
                            sh = min(sh, 0.25 + 0.75 * max(0.0, 1.0 - (vv - iso * 0.85) / (0.5 * abs(iso) + 1e-6)))
                            if sh <= 0.26:
                                break
                    s += 1.25
                shadow[r] = sh
                continue

        # Standard volumetric isosurface march (+ optional translucent mist accumulation)
        t = t0
        prev = _tri(vol, ex + dx * t, ey + dy * t, ez + dz * t)
        T_m = 1.0
        C_m = 0.0
        while t < t1:
            t_next = t + step
            px_m = ex + dx * t_next
            py_m = ey + dy * t_next
            pz_m = ez + dz * t_next
            v = _tri(vol, px_m, py_m, pz_m)
            if mist_strength > 0.0 and v < iso and v > (iso - mist_dex):
                u = (v - (iso - mist_dex)) * inv_mist_dex
                sig_m = mist_strength * (u * u) * 0.012
                a_m = 1.0 - np.exp(-sig_m * step)
                # Cheap directional tint from local gradient
                gx_m = _tri(vol, px_m + 1.5, py_m, pz_m) - _tri(vol, px_m - 1.5, py_m, pz_m)
                gy_m = _tri(vol, px_m, py_m + 1.5, pz_m) - _tri(vol, px_m, py_m - 1.5, pz_m)
                gz_m = _tri(vol, px_m, py_m, pz_m + 1.5) - _tri(vol, px_m, py_m, pz_m - 1.5)
                gn_m = np.sqrt(gx_m * gx_m + gy_m * gy_m + gz_m * gz_m) + 1e-12
                nd_m = (-gx_m * light[0] - gy_m * light[1] - gz_m * light[2]) / gn_m
                if nd_m < 0.0:
                    nd_m = 0.0
                C_m += T_m * a_m * (0.45 + 0.75 * nd_m) * (0.35 + 0.65 * u)
                T_m *= (1.0 - a_m)
            if v >= iso:
                frac = (iso - prev) / (v - prev + 1e-30)
                if frac < 0.0:
                    frac = 0.0
                elif frac > 1.0:
                    frac = 1.0
                tt = t + frac * step
                px = ex + dx * tt
                py = ey + dy * tt
                pz = ez + dz * tt
                gx = _tri(vol, px + 1.0, py, pz) - _tri(vol, px - 1.0, py, pz)
                gy = _tri(vol, px, py + 1.0, pz) - _tri(vol, px, py - 1.0, pz)
                gz = _tri(vol, px, py, pz + 1.0) - _tri(vol, px, py, pz - 1.0)
                gn = np.sqrt(gx * gx + gy * gy + gz * gz) + 1e-30
                hit[r] = True
                pos[r, 0] = px
                pos[r, 1] = py
                pos[r, 2] = pz
                nrm[r, 0] = -gx / gn
                nrm[r, 1] = -gy / gn
                nrm[r, 2] = -gz / gn
                depth[r] = tt
                # Soft shadow ray toward key light
                s = 2.0
                sh = 1.0
                while s < 250.0:
                    sx = px + light[0] * s
                    sy = py + light[1] * s
                    sz = pz + light[2] * s
                    if sx < 0 or sy < 0 or sz < 0 or sx > nx - 1.002 or sy > ny - 1.002 or sz > nz - 1.002:
                        break
                    in_kept = True
                    if cut_axis >= 0:
                        sc = sx if cut_axis == 0 else (sy if cut_axis == 1 else sz)
                        if cut_sign * (sc - cut_val_v) < 0.0:
                            in_kept = False
                    if in_kept:
                        vv = _tri(vol, sx, sy, sz)
                        if vv > iso * 0.90:
                            sh = min(sh, 0.22 + 0.78 * max(0.0, 1.0 - (vv - iso * 0.90) / (0.5 * abs(iso) + 1e-6)))
                            if sh <= 0.23:
                                break
                    s += 1.25
                shadow[r] = sh
                break
            prev = v
            t = t_next
        mist_acc[r] = C_m
        mist_trans[r] = T_m


def _sample_grid(grid: np.ndarray, pos: np.ndarray) -> np.ndarray:
    sh = pos.shape[:-1]
    p = pos.reshape(-1, 3).T
    return map_coordinates(grid, p, order=1, mode="nearest").reshape(sh)


def blackbody_rgb(T: np.ndarray) -> np.ndarray:
    """Perceptual blackbody incandescence (deep red -> orange -> yellow -> white)."""
    t = np.log10(np.clip(T, 1e3, 1e6))
    k = np.log10([2.5e3, 4.5e3, 1.0e4, 3.0e4, 1.5e5])
    r = np.interp(t, k, [0.45, 0.90, 1.00, 1.00, 1.00])
    g = np.interp(t, k, [0.02, 0.18, 0.55, 0.88, 1.00])
    b = np.interp(t, k, [0.00, 0.02, 0.08, 0.35, 0.95])
    return np.stack([r, g, b], axis=-1).astype(np.float32)


def render_solid_surface(
    cube: np.ndarray,
    size: float,
    iso_pct: float = 85.0,
    iso_value: Optional[float] = None,
    log_space: bool = True,
    smooth_sigma: float = 1.0,
    pixels: int = 1024,
    supersample: int = 1,
    perspective_fov: float = 32.0,
    cam_dist_frac: float = 1.9,
    cam_elev_deg: float = 0.0,
    cam_azim_deg: float = 0.0,
    light_dir: Tuple[float, float, float] = (0.45, 0.65, -0.60),
    albedo: Tuple[float, float, float] = (0.80, 0.48, 0.30),
    color_cube: Optional[np.ndarray] = None,
    color_cmap: str = "inferno",
    color_log: bool = True,
    color_pcts: Tuple[float, float] = (5.0, 99.0),
    glow_cube: Optional[np.ndarray] = None,
    glow_pcts: Tuple[float, float] = (80.0, 99.5),
    glow_strength: float = 1.2,
    metallic: bool = False,
    spec: float = 0.32,
    shininess: float = 36.0,
    ambient: float = 0.26,
    ao_radius: float = 3.5,
    ao_strength: float = 0.55,
    rim_strength: float = 0.22,
    rim_color: Tuple[float, float, float] = (0.75, 0.85, 1.0),
    cut_axis: Optional[int] = None,
    cut_frac: float = 0.5,
    cut_sign: float = 1.0,
    bg_top: Tuple[float, float, float] = (0.04, 0.045, 0.06),
    bg_bottom: Tuple[float, float, float] = (0.01, 0.012, 0.02),
    mist_strength: float = 0.0,
    mist_dex: float = 1.6,
    mist_color: Tuple[float, float, float] = (0.35, 0.58, 0.92),
    step_voxels: float = 0.45,
) -> np.ndarray:
    """Render a Blender-style solid/cutaway isosurface from a gridded 3D `cube`.

    Returns a (pixels, pixels, 4) float32 RGBA image in [0, 1] using render3d's
    standard origin='lower' orientation convention.
    """
    import matplotlib

    res = cube.shape[0]
    if log_space:
        vol = np.full(cube.shape, -30.0, dtype=np.float32)
        m = np.isfinite(cube) & (cube > 0)
        vol[m] = np.log10(cube[m])
        # Shift so threshold is strictly positive in voxel space (helps shadow ratio)
        finite = vol[m]
        vmin_floor = float(np.percentile(finite, 1.0)) if finite.size else -10.0
        vol = np.clip(vol - vmin_floor, 0.0, None).astype(np.float32)
    else:
        vol = np.nan_to_num(cube.astype(np.float32), nan=0.0)

    if smooth_sigma > 0:
        vol = gaussian_filter(vol, sigma=smooth_sigma).astype(np.float32)

    if iso_value is None:
        nz = vol[vol > 0]
        iso = float(np.percentile(nz, iso_pct)) if nz.size else 0.5
    else:
        # In log_space mode, iso_value is in raw log10(field) units; shift by vmin_floor
        iso = float(iso_value - vmin_floor) if log_space else float(iso_value)

    W = H = pixels * supersample

    # Camera in voxel coordinates centered at (res/2, res/2, res/2)
    # Default view looks along +z (matching render3d's orientation frame), tilted
    # by cam_elev_deg and cam_azim_deg for pleasing 3D depth.
    center_v = np.array([0.5 * (res - 1), 0.5 * (res - 1), 0.5 * (res - 1)], dtype=np.float64)
    el = np.radians(cam_elev_deg)
    az = np.radians(cam_azim_deg)
    dist_v = cam_dist_frac * res
    # Eye starts on -z side looking toward +z
    eye_offset = dist_v * np.array([
        np.cos(el) * np.sin(az),
        np.sin(el),
        -np.cos(el) * np.cos(az),
    ])
    eye_v = center_v + eye_offset
    fwd = center_v - eye_v
    fwd /= np.linalg.norm(fwd)
    # Match raymarch.py's right-handed camera convention (+x right, +y up, +z forward):
    # with fwd=(0,0,+1) and up_ref=(0,1,0), cross(up_ref, fwd) = (+1,0,0).
    # (Previous cross(fwd, up_ref) gave (-1,0,0), horizontally mirroring x.)
    up_ref = np.array([0.0, 1.0, 0.0])
    right = np.cross(up_ref, fwd)
    if np.linalg.norm(right) < 1e-6:
        up_ref = np.array([0.0, 0.0, 1.0])
        right = np.cross(up_ref, fwd)
    right /= np.linalg.norm(right)
    up = np.cross(fwd, right)

    tan_half = np.tan(np.radians(perspective_fov) * 0.5)
    # origin='lower': row 0 = bottom (-y), row H-1 = top (+y)
    xs = ((np.arange(W) + 0.5) / W * 2.0 - 1.0) * tan_half
    ys = ((np.arange(H) + 0.5) / H * 2.0 - 1.0) * tan_half
    XX, YY = np.meshgrid(xs, ys)
    dirs = fwd[None, None, :] + XX[..., None] * right + YY[..., None] * up
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    dirs_flat = np.ascontiguousarray(dirs.reshape(-1, 3), dtype=np.float64)

    # Light direction in camera-aligned world frame: (right, up, toward camera)
    L_cam = np.asarray(light_dir, dtype=np.float64)
    L_world = L_cam[0] * right + L_cam[1] * up - L_cam[2] * fwd
    L_world /= np.linalg.norm(L_world)

    n_rays = W * H
    hit = np.zeros(n_rays, dtype=np.bool_)
    is_cut = np.zeros(n_rays, dtype=np.bool_)
    pos = np.zeros((n_rays, 3), dtype=np.float64)
    nrm = np.zeros((n_rays, 3), dtype=np.float64)
    depth = np.full(n_rays, np.inf, dtype=np.float64)
    shadow = np.ones(n_rays, dtype=np.float64)
    mist_acc = np.zeros(n_rays, dtype=np.float64)
    mist_trans = np.ones(n_rays, dtype=np.float64)

    c_ax = -1 if cut_axis is None else int(cut_axis)
    c_val = float(cut_frac) * (res - 1)
    t_max = dist_v + res * 2.0

    _march_solid(
        vol, float(iso), eye_v, dirs_flat, float(t_max), float(step_voxels),
        L_world, c_ax, c_val, float(cut_sign),
        float(mist_strength), float(mist_dex),
        hit, is_cut, pos, nrm, depth, shadow, mist_acc, mist_trans,
    )

    hit2 = hit.reshape(H, W)
    pos2 = pos.reshape(H, W, 3)
    nrm2 = nrm.reshape(H, W, 3)
    sh2 = shadow.reshape(H, W)
    dirs2 = dirs.reshape(H, W, 3)
    mist_c2 = mist_acc.reshape(H, W).astype(np.float32)
    mist_t2 = mist_trans.reshape(H, W).astype(np.float32)

    # Albedo (uniform or mapped from color_cube)
    if color_cube is not None:
        if color_log:
            cvol = np.full(color_cube.shape, -30.0, dtype=np.float32)
            cm = np.isfinite(color_cube) & (color_cube > 0)
            cvol[cm] = np.log10(color_cube[cm])
        else:
            cvol = np.nan_to_num(color_cube.astype(np.float32), nan=0.0)
        cvals = _sample_grid(cvol, pos2)
        if hit2.any():
            lo, hi = np.percentile(cvals[hit2], color_pcts)
        else:
            lo, hi = 0.0, 1.0
        cnorm = np.clip((cvals - lo) / max(hi - lo, 1e-30), 0.0, 1.0)
        cmap_obj = matplotlib.colormaps[color_cmap] if isinstance(color_cmap, str) else color_cmap
        alb = cmap_obj(cnorm)[..., :3].astype(np.float32)
    else:
        alb = np.broadcast_to(np.asarray(albedo, dtype=np.float32), (H, W, 3)).copy()

    # Ambient occlusion (blurred volume along surface normal)
    if ao_radius > 0 and hit2.any():
        blur = gaussian_filter((vol >= iso).astype(np.float32), sigma=ao_radius)
        occ_out = _sample_grid(blur, pos2 + nrm2 * (ao_radius * 1.1))
        ao = np.clip(1.0 - ao_strength * occ_out, 0.30, 1.0)
    else:
        ao = np.ones((H, W), dtype=np.float32)

    # Blinn-Phong + cool camera fill + rim light
    V = -dirs2
    nd = np.clip(np.einsum("hwc,c->hw", nrm2, L_world), 0.0, 1.0) * sh2
    fill = np.clip(np.einsum("hwc,hwc->hw", nrm2, V), 0.0, 1.0)
    Hv = L_world[None, None, :] + V
    Hv /= np.linalg.norm(Hv, axis=-1, keepdims=True) + 1e-30
    sp = (np.clip(np.einsum("hwc,hwc->hw", nrm2, Hv), 0.0, 1.0) ** shininess) * sh2

    col = alb * (ambient * ao + 0.78 * nd + 0.16 * fill)[..., None]
    scol = alb if metallic else np.ones((1, 1, 3), dtype=np.float32)
    col = col + spec * sp[..., None] * scol
    rim = ((1.0 - fill) ** 3) * rim_strength
    col = col + rim[..., None] * np.asarray(rim_color, dtype=np.float32)

    # Optional incandescence glow (e.g. from Temperature or high Density)
    if glow_cube is not None and hit2.any():
        gvol = np.full(glow_cube.shape, -30.0, dtype=np.float32)
        gm = np.isfinite(glow_cube) & (glow_cube > 0)
        gvol[gm] = np.log10(glow_cube[gm])
        gvals = _sample_grid(gvol, pos2)
        glo, ghi = np.percentile(gvals[hit2], glow_pcts)
        gfrac = np.clip((gvals - glo) / max(ghi - glo, 1e-30), 0.0, 1.0) ** 1.3
        # Map gfrac [0,1] -> perceptual incandescence temperature [2500, 1.5e5]
        T_eff = 10.0 ** (np.log10(2500.0) + gfrac * (np.log10(1.5e5) - np.log10(2500.0)))
        glow_col = blackbody_rgb(T_eff)
        col = col * (1.0 - 0.65 * gfrac[..., None]) + glow_strength * gfrac[..., None] * glow_col

    # Studio gradient background (row 0 = bottom, row H-1 = top)
    y_grad = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None, None]
    bg = np.asarray(bg_bottom, dtype=np.float32) * (1.0 - y_grad) + np.asarray(bg_top, dtype=np.float32) * y_grad
    bg = np.broadcast_to(bg, (H, W, 3)).copy()

    out_rgb = np.where(hit2[..., None], np.clip(col, 0.0, 1.0), bg)
    if mist_strength > 0.0:
        mc = np.asarray(mist_color, dtype=np.float32)[None, None, :]
        out_rgb = np.clip(mist_c2[..., None] * mc + mist_t2[..., None] * out_rgb, 0.0, 1.0)
    out_a = np.where(hit2, 1.0, 1.0 - mist_t2).astype(np.float32)
    out = np.concatenate([out_rgb, out_a[..., None]], axis=-1).astype(np.float32)

    if supersample > 1:
        out = out.reshape(pixels, supersample, pixels, supersample, 4).mean(axis=(1, 3))
    return out
