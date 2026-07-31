"""RK4 streamlines on a gridded vector field, voxelized into an emissive tube
cube for the raymarch backend. Design doc §5.6/§7 ('lines'/'shells+lines'
presets).

Field lines are integrated in the SAME rotated/recentered frame `gridding`
and `raymarch` operate in (pf.pos, already rotated by orientation's R) --
so results are consistent with the volumetric backdrop built alongside them.

Frame caveat [recorded here since it affects this module directly]:
snapshot_io._resolve_field evaluates the '.x'/'.y'/'.z' field-name suffixes
in the PRE-rotation frame -- a latent inconsistency with '.mag'/'.rad',
which are rotation-invariant dot/norm operations and so unaffected by when
they're evaluated. Streamline integration needs true camera-frame vector
components (the cube it marches through is built in the rotated frame), so
this module grids each Cartesian component directly from the already-rotated
(N,3) array (`pf[field]`, requested WITHOUT a suffix) rather than going
through '.x'/'.y'/'.z' field names.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import matplotlib
from numba import njit
from meshoid import Meshoid

from .reconstruct import weighted_reconstruct_to_grid
from .raymarch import _trilinear
from .snapshot_io import ParticleField


def grid_vector_field(pf: ParticleField, M: Meshoid, field: str, res: int, size: float,
                      center=(0.0, 0.0, 0.0), des_ngb: int = 32, verbose: bool = True
                      ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Grid each Cartesian component of a (N,3) vector field (already rotated
    into the camera frame by load_particles) onto three res^3 cubes via the
    same weighted reconstruction gridding.py uses for scalars -- see its
    module docstring for why this is the ground-truth method here, not a
    bare deposit/nearest-cell lookup. Returns (Vx, Vy, Vz, Vmag) cubes."""
    vec = pf[field]
    if vec.ndim != 2 or vec.shape[1] != 3:
        raise ValueError(f"'{field}' is not a 3-vector field (shape {vec.shape}); "
                         f"request the base field name unsuffixed, not e.g. '{field}.x'")
    comps = []
    for name, col in zip("xyz", range(3)):
        if verbose:
            print(f"fieldlines: gridding {field}.{name} ({res}^3)...")
        comps.append(weighted_reconstruct_to_grid(M, vec[:, col], size=size, center=np.asarray(center),
                                                   res=res, des_ngb=des_ngb, log_space=False))
    Vx, Vy, Vz = comps
    Vmag = np.sqrt(Vx * Vx + Vy * Vy + Vz * Vz)
    return Vx, Vy, Vz, Vmag


@njit(cache=True, fastmath=True, inline="always")
def _unit_dir(Vx, Vy, Vz, gx, gy, gz, res):
    # Clamp into _trilinear's valid interpolation domain [0, res-2] before
    # sampling. Without this, an RK4 substep midpoint (k2/k3/k4) that drifts
    # a fraction of a cell past the edge -- routine near the domain boundary,
    # since substeps aren't bounds-checked the way the main step points are
    # -- silently gets a zero velocity from _trilinear's own out-of-range
    # safety return, corrupting that step's average instead of just mildly
    # extrapolating the last valid cell (found via a synthetic edge-case
    # test: a straight-line streamline near the +x edge spuriously stalled
    # after one step instead of continuing/wrapping).
    eps = 1e-4
    if gx < 0.0:
        gx = 0.0
    elif gx > res - 1.0 - eps:
        gx = res - 1.0 - eps
    if gy < 0.0:
        gy = 0.0
    elif gy > res - 1.0 - eps:
        gy = res - 1.0 - eps
    if gz < 0.0:
        gz = 0.0
    elif gz > res - 1.0 - eps:
        gz = res - 1.0 - eps
    vx = _trilinear(Vx, gx, gy, gz, res)
    vy = _trilinear(Vy, gx, gy, gz, res)
    vz = _trilinear(Vz, gx, gy, gz, res)
    vmag = np.sqrt(vx * vx + vy * vy + vz * vz)
    if vmag < 1e-300:
        return 0.0, 0.0, 0.0, 0.0
    return vx / vmag, vy / vmag, vz / vmag, vmag


@njit(cache=True, fastmath=True)
def _integrate_one(Vx, Vy, Vz, res, size, x0, y0, z0, step_ds, max_steps, vmag_floor, direction, periodic):
    """RK4 integration of dx/ds = direction * v(x)/|v(x)| (a unit-speed
    geometric curve tangent to the field, decoupled from |v| so the step
    size doesn't stall in weak-field regions or blow up in strong ones --
    standard practice for field-line visualization, not a physical
    trajectory). Stops at the cube boundary (or wraps, if `periodic`),
    `max_steps`, or where |v| falls below `vmag_floor` (a noise floor, not
    zero, since exact zeros are rare in sampled/interpolated data).

    `periodic`: wrap x/y/z into [-size/2, size/2) at each STEP boundary when
    the point leaves the cube (matching snapshot_io's own periodic wrap
    convention). Only wraps between steps, not within an RK4 step's k1-k4
    substeps -- fine as long as step_ds << size (the normal regime; a
    streamline step comparable to the box size would need substep-aware
    wrapping, not implemented)."""
    half = size / 2.0
    cell = size / res
    pts = np.empty((max_steps, 3), dtype=np.float32)
    pts[0, 0], pts[0, 1], pts[0, 2] = x0, y0, z0
    x, y, z = x0, y0, z0
    n = 1
    for k in range(1, max_steps):
        gx = (x + half) / cell - 0.5
        gy = (y + half) / cell - 0.5
        gz = (z + half) / cell - 0.5
        if gx < 0.0 or gy < 0.0 or gz < 0.0 or gx > res - 1 or gy > res - 1 or gz > res - 1:
            if not periodic:
                break
            x = ((x + half) % size) - half
            y = ((y + half) % size) - half
            z = ((z + half) % size) - half
            gx = (x + half) / cell - 0.5
            gy = (y + half) / cell - 0.5
            gz = (z + half) / cell - 0.5
        u1x, u1y, u1z, vmag = _unit_dir(Vx, Vy, Vz, gx, gy, gz, res)
        if vmag < vmag_floor:
            break

        hx = x + 0.5 * step_ds * direction * u1x
        hy = y + 0.5 * step_ds * direction * u1y
        hz = z + 0.5 * step_ds * direction * u1z
        gx2 = (hx + half) / cell - 0.5
        gy2 = (hy + half) / cell - 0.5
        gz2 = (hz + half) / cell - 0.5
        u2x, u2y, u2z, _ = _unit_dir(Vx, Vy, Vz, gx2, gy2, gz2, res)

        hx = x + 0.5 * step_ds * direction * u2x
        hy = y + 0.5 * step_ds * direction * u2y
        hz = z + 0.5 * step_ds * direction * u2z
        gx3 = (hx + half) / cell - 0.5
        gy3 = (hy + half) / cell - 0.5
        gz3 = (hz + half) / cell - 0.5
        u3x, u3y, u3z, _ = _unit_dir(Vx, Vy, Vz, gx3, gy3, gz3, res)

        hx = x + step_ds * direction * u3x
        hy = y + step_ds * direction * u3y
        hz = z + step_ds * direction * u3z
        gx4 = (hx + half) / cell - 0.5
        gy4 = (hy + half) / cell - 0.5
        gz4 = (hz + half) / cell - 0.5
        u4x, u4y, u4z, _ = _unit_dir(Vx, Vy, Vz, gx4, gy4, gz4, res)

        x += step_ds * direction * (u1x + 2 * u2x + 2 * u3x + u4x) / 6.0
        y += step_ds * direction * (u1y + 2 * u2y + 2 * u3y + u4y) / 6.0
        z += step_ds * direction * (u1z + 2 * u2z + 2 * u3z + u4z) / 6.0
        pts[n, 0], pts[n, 1], pts[n, 2] = x, y, z
        n += 1
    return pts, n


def integrate_streamlines(Vx, Vy, Vz, res, size, seeds, step_frac=0.5, max_length_frac=3.0,
                          vmag_floor_pct=1.0, periodic=False):
    """Integrate one bidirectional streamline per row of `seeds` (N,3), each
    starting from the seed and extending forward (direction=+1) and backward
    (direction=-1) then concatenated (backward-reversed + forward). Returns a
    list of (n_i, 3) float32 polylines (variable length, one per seed;
    seeds where the field is below the noise floor at start give a
    length-1 or length-0 line and should be filtered by the caller).

    `periodic`: wrap lines across the box boundary instead of stopping there
    -- pass `pf.meta['periodic']` for GIZMO snapshots (see _integrate_one)."""
    cell = size / res
    step_ds = step_frac * cell
    max_steps = max(2, int(max_length_frac * size / step_ds) // 2)
    vmag_floor = vmag_floor_pct / 100.0 * np.percentile(np.sqrt(Vx**2 + Vy**2 + Vz**2), 90)

    lines = []
    for x0, y0, z0 in seeds:
        fwd, nf = _integrate_one(Vx, Vy, Vz, res, size, x0, y0, z0, step_ds, max_steps, vmag_floor, 1.0, periodic)
        bwd, nb = _integrate_one(Vx, Vy, Vz, res, size, x0, y0, z0, step_ds, max_steps, vmag_floor, -1.0, periodic)
        line = np.concatenate([bwd[1:nb][::-1], fwd[:nf]], axis=0)
        lines.append(line)
    return lines


def seed_points(pf: ParticleField, n_lines: int = 300, mode: str = "density_weighted",
                fov: Optional[float] = None, seed_array: Optional[np.ndarray] = None,
                rng: Optional[np.random.Generator] = None, radius: Optional[float] = None,
                r_in: Optional[float] = None, r_out: Optional[float] = None,
                z_jitter_frac: float = 0.02) -> np.ndarray:
    """Pick `n_lines` streamline start points. `mode='density_weighted'`
    (default, design doc §5.6): draw from the particle positions themselves,
    weighted by mass -- a cheap, self-consistent way to concentrate seeds
    where there's actually gas to trace, with no extra density estimation.

    `mode='sphere'`: `n_lines` points uniform on a sphere of `radius`
    (default `fov/4`), centered at the origin of `pf`'s already-rotated
    frame -- fine for any orientation since a sphere has none.

    `mode='disk'`: an annulus of `n_lines` points, uniform-in-area between
    `r_in`/`r_out` (defaults `fov/8`/`fov/3`), in the CURRENT frame's xy
    plane (small Gaussian z jitter, `z_jitter_frac` x `r_out`). This matches
    the design doc's "annulus in the L-hat plane" intent ONLY for
    `orientation='faceon'` (camera looks down the angular-momentum axis, so
    xy IS the disk plane there by construction) -- for other orientations
    this seeds a literal xy-plane annulus, which won't track an inclined or
    non-disky structure's actual midplane. Pass `seed_array` explicitly for
    anything needing a real disk-plane computation at other orientations.

    Anything else: pass `seed_array` (N,3) explicitly."""
    if seed_array is not None:
        return np.asarray(seed_array, dtype=np.float64)
    rng = rng or np.random.default_rng()

    if mode == "density_weighted":
        mask = slice(None)
        if fov is not None:
            mask = np.max(np.abs(pf.pos), axis=1) < fov / 2.0
        pos = pf.pos[mask]
        w = pf.mass[mask]
        w = w / w.sum()
        idx = rng.choice(pos.shape[0], size=min(n_lines, pos.shape[0]), replace=False, p=w)
        return pos[idx]

    if mode == "sphere":
        r = radius if radius is not None else (fov / 4.0 if fov is not None else
                                               float(np.percentile(np.linalg.norm(pf.pos, axis=1), 50)))
        vec = rng.normal(size=(n_lines, 3))
        vec /= np.linalg.norm(vec, axis=1, keepdims=True)
        return vec * r

    if mode == "disk":
        ri = r_in if r_in is not None else (fov / 8.0 if fov is not None else 0.0)
        ro = r_out if r_out is not None else (fov / 3.0 if fov is not None else
                                              float(np.percentile(np.linalg.norm(pf.pos[:, :2], axis=1), 50)))
        theta = rng.uniform(0.0, 2.0 * np.pi, n_lines)
        r = np.sqrt(rng.uniform(ri * ri, ro * ro, n_lines))  # uniform-in-area, not uniform-in-radius
        x = r * np.cos(theta)
        y = r * np.sin(theta)
        z = rng.normal(scale=z_jitter_frac * ro, size=n_lines)
        return np.stack([x, y, z], axis=1)

    raise NotImplementedError(f"seed mode '{mode}' not implemented; "
                              f"use 'density_weighted'/'sphere'/'disk' or pass seed_array=")


@njit(cache=True, fastmath=True)
def _voxelize_polyline(cube_sigma, cube_rgb, res, size, pts, n, colors_rgb, radius_cells, sigma_per_point):
    half = size / 2.0
    cell = size / res
    rc = radius_cells
    inv_two_sigma2 = 1.0 / (2.0 * (0.5 * rc) ** 2)
    for p in range(n):
        x, y, z = pts[p, 0], pts[p, 1], pts[p, 2]
        gx = (x + half) / cell - 0.5
        gy = (y + half) / cell - 0.5
        gz = (z + half) / cell - 0.5
        if gx < -rc or gy < -rc or gz < -rc or gx > res - 1 + rc or gy > res - 1 + rc or gz > res - 1 + rc:
            continue
        i0 = max(int(np.floor(gx)) - rc, 0)
        i1 = min(int(np.floor(gx)) + rc + 1, res - 1)
        j0 = max(int(np.floor(gy)) - rc, 0)
        j1 = min(int(np.floor(gy)) + rc + 1, res - 1)
        k0 = max(int(np.floor(gz)) - rc, 0)
        k1 = min(int(np.floor(gz)) + rc + 1, res - 1)
        for i in range(i0, i1 + 1):
            di = i - gx
            for j in range(j0, j1 + 1):
                dj = j - gy
                for k in range(k0, k1 + 1):
                    dk = k - gz
                    d2 = di * di + dj * dj + dk * dk
                    w = np.exp(-d2 * inv_two_sigma2) * sigma_per_point
                    cube_sigma[i, j, k] += w
                    cube_rgb[i, j, k, 0] += w * colors_rgb[p, 0]
                    cube_rgb[i, j, k, 1] += w * colors_rgb[p, 1]
                    cube_rgb[i, j, k, 2] += w * colors_rgb[p, 2]


def line_colors_from_values(color_values, cmap: str = "cool", color_low_pct=1.0, color_high_pct=99.0
                            ) -> np.ndarray:
    """One RGB color per line, from one scalar per line (e.g. mean |B| along
    it) mapped through `cmap` with a percentile-clipped range -- shared by
    fieldlines.voxelize_lines (raymarch backend) and
    mitsuba_backend.py's curve/sphere-chain field-line rendering, so both
    backends color the same streamline set consistently."""
    color_values = np.asarray(color_values, dtype=float)
    lo, hi = np.percentile(color_values, [color_low_pct, color_high_pct]) if len(color_values) > 1 else (0.0, 1.0)
    if hi <= lo:
        hi = lo + 1.0
    cm = matplotlib.colormaps[cmap]
    norm = np.clip((color_values - lo) / (hi - lo), 0, 1)
    return cm(norm)[:, :3]


def voxelize_lines(lines, res: int, size: float, color_values=None, cmap: str = "cool",
                   color_low_pct=1.0, color_high_pct=99.0, radius_cells: int = 1,
                   emissive: float = 0.7) -> Tuple[np.ndarray, np.ndarray]:
    """Deposit every polyline in `lines` (as returned by integrate_streamlines)
    into a (res,res,res) opacity cube and a (res,res,res,3) emission-color
    cube -- a thin Gaussian tube (design doc: "voxelize each polyline into
    emission (+small sigma) cubes"), color from `color_values` (one scalar
    per line, e.g. mean |B| along it; defaults to uniform if omitted) mapped
    through `cmap`. Where tubes overlap, color is sigma-weighted-averaged
    (same blending rule as transfer.shells' layer compositing) so dense
    tangles don't just wash out to the colormap's edge."""
    cube_sigma = np.zeros((res, res, res), dtype=np.float64)
    cube_rgb = np.zeros((res, res, res, 3), dtype=np.float64)

    if color_values is None:
        color_values = np.ones(len(lines))
    line_colors = line_colors_from_values(color_values, cmap, color_low_pct, color_high_pct)

    sigma_per_point = emissive / max(radius_cells, 1)
    for line, color in zip(lines, line_colors):
        n = line.shape[0]
        if n < 2:
            continue
        colors_rgb = np.repeat(color[None, :], n, axis=0).astype(np.float64)
        _voxelize_polyline(cube_sigma, cube_rgb, res, size, line.astype(np.float64), n,
                           colors_rgb, radius_cells, sigma_per_point)

    safe_sigma = np.clip(cube_sigma, 1e-12, None)
    cube_rgb = cube_rgb / safe_sigma[..., None]
    return cube_rgb.astype(np.float32), cube_sigma.astype(np.float32)


def integrate_lines(pf: ParticleField, field: str, size: float, res: int = 192,
                    n_lines: int = 60, seed_mode: str = "density_weighted",
                    seed_array: Optional[np.ndarray] = None, seed_radius: Optional[float] = None,
                    seed_r_in: Optional[float] = None, seed_r_out: Optional[float] = None,
                    step_frac: float = 0.5, max_length_frac: float = 3.0, des_ngb: int = 32,
                    meshoid_instance: Optional[Meshoid] = None, verbose: bool = True):
    """Grid `field` (a vector field name, e.g. 'MagneticField') to component
    cubes, seed and integrate streamlines. Returns `(lines, color_values)` --
    `lines` a list of (n_i,3) polylines, `color_values` one scalar (mean
    |field| along each line) per line, ready for either
    `voxelize_lines()`/`render_fieldlines()` (raymarch backend) or
    mitsuba_backend.py's curve/sphere-chain rendering (mitsuba backend) --
    factored out so both backends integrate the SAME streamlines rather than
    each re-implementing seeding/integration."""
    boxsize = pf.meta.get("boxsize") if pf.meta.get("periodic") else None
    M = meshoid_instance or Meshoid(pf.pos, m=pf.mass, des_ngb=des_ngb, boxsize=boxsize)
    # _fix_boxsize(M) deliberately NOT called here -- **real bug found + fixed
    # 2026-07-31**, the actual root cause of a catastrophic (tens-of-minutes)
    # hang rendering style='lines' on the "core" snapshot, previously
    # mis-attributed to res=512 being merely "slow". grid_vector_field below
    # only ever calls weighted_reconstruct_to_grid (M.tree/M.pos/M.D()),
    # never meshoid's own boxsize-dependent numba kernels (InterpToGrid/
    # DepositToGrid) -- exactly gridding.grid_field's already-documented
    # "wrecon never needs the -1.0 sentinel" reasoning, which this function
    # had NOT been updated to match. The old `_fix_boxsize(M)` call here ran
    # BEFORE the tree was ever built (grid_vector_field's first
    # weighted_reconstruct_to_grid call is what triggers Meshoid's lazy
    # TreeUpdate), so it set M.boxsize=-1.0 -- a meshoid-internal-numba-
    # kernel-only sentinel, NOT scipy's own non-periodic sentinel
    # (boxsize=None) -- straight into `scipy.spatial.cKDTree(pos,
    # boxsize=-1.0)`, corrupting every subsequent M.tree.query() call.
    # Isolated by profiling: load_particles/Meshoid-init/M.density (tree
    # build)/M.D (gradient)/weighted_reconstruct_to_grid all completed in
    # under 2s each when called directly WITHOUT this premature
    # _fix_boxsize call, on the exact same "core" snapshot/fov that hung
    # for 70+ CPU-minutes through the real render_snapshot(style='lines')
    # path before this fix.
    Vx, Vy, Vz, Vmag = grid_vector_field(pf, M, field, res=res, size=size, des_ngb=des_ngb, verbose=verbose)

    # Only wrap streamlines at the cube edge if that edge IS the periodic
    # boundary -- a zoomed-in FOV inside a periodic box has non-periodic
    # edges (the box wraps at pf.meta['boxsize'], not at `size`), so wrapping
    # there would be wrong. Small numerical slop (0.99) guards float rounding
    # when size is computed from boxsize upstream.
    wrap = bool(pf.meta.get("periodic")) and size >= 0.99 * pf.meta.get("boxsize", np.inf)

    seeds = seed_points(pf, n_lines=n_lines, mode=seed_mode, fov=size, seed_array=seed_array,
                       radius=seed_radius, r_in=seed_r_in, r_out=seed_r_out)
    if verbose:
        print(f"fieldlines: integrating {seeds.shape[0]} streamlines (periodic wrap={wrap})...")
    lines = integrate_streamlines(Vx, Vy, Vz, res, size, seeds, step_frac=step_frac,
                                  max_length_frac=max_length_frac, periodic=wrap)

    cell = size / res
    color_values = []
    for line in lines:
        if line.shape[0] < 2:
            color_values.append(0.0)
            continue
        gi = np.clip(((line + size / 2.0) / cell - 0.5).round().astype(int), 0, res - 1)
        color_values.append(float(np.mean(Vmag[gi[:, 0], gi[:, 1], gi[:, 2]])))
    return lines, color_values


def render_fieldlines(pf: ParticleField, field: str, size: float, res: int = 192,
                      n_lines: int = 60, seed_mode: str = "density_weighted",
                      seed_array: Optional[np.ndarray] = None, seed_radius: Optional[float] = None,
                      seed_r_in: Optional[float] = None, seed_r_out: Optional[float] = None,
                      step_frac: float = 0.5,
                      max_length_frac: float = 3.0, radius_cells: int = 1, cmap: str = "cool",
                      emissive: float = 0.7, des_ngb: int = 32,
                      meshoid_instance: Optional[Meshoid] = None, verbose: bool = True
                      ) -> Tuple[np.ndarray, np.ndarray]:
    """End-to-end (raymarch backend): integrate_lines() + voxelize_lines()
    into an emission (rgb) + opacity (sigma) cube pair at the same res^3/size
    as the volumetric backdrop, ready to hand to raymarch.render_volume's
    `emission_cube`/`emission_sigma_cube`.

    `n_lines=60`/`radius_cells=1`/`emissive=0.7` [tuned 2026-07-31, deviates
    from the design doc's original n_lines=300/radius_cells=1-2 sketch]: the
    higher-line-count/thicker-tube combination visually saturated into solid
    overlapping "tubes filling the frame" rather than legible individual
    filaments, confirmed on forgedinfire at res=128-256 -- these values are
    what actually produced distinguishable streamlines with visible
    occlusion/color variation in testing. Still an early default, not a
    tuned-against-real-images Phase 4 value; revisit then.

    `cmap='cool'` [changed 2026-07-31 from 'viridis']: api.py's `style='lines'`
    pairs this with a warm `glow()` Density backdrop (`heat_redyellow`,
    black->red->yellow->white) -- viridis's own high end is also yellow-green,
    so lines and backdrop competed for the same hue and lines "blurred into
    the background" (Phil, 2026-07-31). `cool` (cyan->magenta) has no warm
    end at all, so it stays visually separated from any warm backdrop
    regardless of |field| value."""
    lines, color_values = integrate_lines(pf, field, size, res=res, n_lines=n_lines, seed_mode=seed_mode,
                                          seed_array=seed_array, seed_radius=seed_radius, seed_r_in=seed_r_in,
                                          seed_r_out=seed_r_out, step_frac=step_frac,
                                          max_length_frac=max_length_frac, des_ngb=des_ngb,
                                          meshoid_instance=meshoid_instance, verbose=verbose)
    if verbose:
        print(f"fieldlines: voxelizing {len(lines)} lines into a {res}^3 emission cube...")
    return voxelize_lines(lines, res=res, size=size, color_values=color_values, cmap=cmap,
                          radius_cells=radius_cells, emissive=emissive)
