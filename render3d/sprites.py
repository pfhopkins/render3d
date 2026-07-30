"""Star/BH point sprites, voxelized into the same emission (rgb) + opacity
(sigma) cube format fieldlines.py produces -- design doc §5.8, simplified.

The design doc's original spec calls for sprites composited post-march
against a per-pixel transmittance T(z) recorded during the volume march (true
per-sprite depth compositing at full pixel resolution). This module instead
voxelizes each sprite as a small Gaussian blob directly into the shared
emission cube, the same mechanism fieldlines.py uses for streamline tubes --
sprites then participate in the SAME march as the volume and field lines, so
occlusion is still correct (a sprite behind dense foreground gas gets
attenuated exactly like any other emissive structure at that depth), just at
cube resolution rather than per-pixel. Simpler to implement and to composite
correctly (no separate T-recording pass, no extra compositing rule), and at
the size sprites render at (a few pixels) cube-resolution voxelization is not
a visible different from a true per-pixel splat. Revisit only if real
production images (Phase 4) show this approximation actually matters.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from .fieldlines import _voxelize_polyline


def voxelize_sprites(pos: np.ndarray, size: float, res: int, luminosity: Optional[np.ndarray] = None,
                     color=(1.0, 0.95, 0.8), radius_cells: int = 2, emissive: float = 3.0,
                     lum_low_pct: float = 1.0, lum_high_pct: float = 99.0
                     ) -> Tuple[np.ndarray, np.ndarray]:
    """`pos`: (N,3) sprite positions, already recentered/rotated into the
    same camera frame as the volumetric cube (e.g. a star/BH ptype's
    pf.pos). `luminosity`: (N,) brightness weight (defaults to uniform);
    percentile-normalized so a few outliers (e.g. one dominant BH) don't
    wash out the rest. `color`: single (r,g,b) for all sprites (the common
    case -- a warm-white star/BH glow); pass per-sprite colors as an (N,3)
    array for e.g. mass- or type-colored sprites.

    Returns (emission_rgb, emission_sigma) cubes at the same (res,res,res)
    shape/size convention as fieldlines.voxelize_lines and
    raymarch.render_volume's `color_cube`, ready to combine with a field-line
    emission cube (combine_emission) or hand directly to render_volume's
    `emission_cube`/`emission_sigma_cube`.
    """
    pos = np.asarray(pos, dtype=np.float64)
    n = pos.shape[0]
    if n == 0:
        return (np.zeros((res, res, res, 3), dtype=np.float32),
                np.zeros((res, res, res), dtype=np.float32))

    if luminosity is None:
        weight = np.ones(n)
    else:
        lum = np.asarray(luminosity, dtype=float)
        lo, hi = np.percentile(lum, [lum_low_pct, lum_high_pct]) if n > 1 else (0.0, lum.max() or 1.0)
        if hi <= lo:
            hi = lo + 1.0
        weight = np.clip((lum - lo) / (hi - lo), 0.05, 1.0)  # floor so no sprite vanishes entirely

    color = np.asarray(color, dtype=np.float64)
    colors_rgb = np.tile(color, (n, 1)) if color.ndim == 1 else color

    cube_sigma = np.zeros((res, res, res), dtype=np.float64)
    cube_rgb = np.zeros((res, res, res, 3), dtype=np.float64)

    # Each sprite is a "polyline" of length 1 -- reuses the same Gaussian
    # deposit kernel fieldlines.py uses for tube segments, just one point.
    for i in range(n):
        pt = pos[i:i + 1]
        c = colors_rgb[i:i + 1]
        _voxelize_polyline(cube_sigma, cube_rgb, res, size, pt, 1, c, radius_cells,
                           emissive * float(weight[i]) / max(radius_cells, 1))

    safe_sigma = np.clip(cube_sigma, 1e-12, None)
    cube_rgb = cube_rgb / safe_sigma[..., None]
    return cube_rgb.astype(np.float32), cube_sigma.astype(np.float32)


def combine_emission(*layers: Tuple[np.ndarray, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """Combine any number of (emission_rgb, emission_sigma) cube pairs (e.g.
    field lines + sprites) into one, sigma-weighted-averaging color where
    layers overlap -- same blending rule as fieldlines.voxelize_lines and
    transfer.shells use internally."""
    layers = [l for l in layers if l is not None]
    if not layers:
        raise ValueError("combine_emission needs at least one (rgb, sigma) layer")
    total_sigma = sum(sigma for _, sigma in layers).astype(np.float64)
    total_rgb = sum(rgb.astype(np.float64) * sigma[..., None].astype(np.float64) for rgb, sigma in layers)
    safe_sigma = np.clip(total_sigma, 1e-12, None)
    return (total_rgb / safe_sigma[..., None]).astype(np.float32), total_sigma.astype(np.float32)
