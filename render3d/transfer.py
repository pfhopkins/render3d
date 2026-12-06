"""Transfer functions: scalar field value -> (r,g,b,sigma) for the ray-marcher.

Compiled to a fixed-size LUT before rendering so the numba march loop
(raymarch.py) never touches Python objects or colormaps per-sample. Design
doc §5.3: 'cloud' (monotone glowing-smoke opacity) and 'shells' (nested
translucent isosurfaces -- the yt tf.add_layers equivalent, and the direct
answer to Phil's "iso-contours with translucency" ask) are the two presets
implemented in Phase 1. 'two_field' (opacity from one field, hue from
another) lands in Phase 2 alongside the splat backend.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import matplotlib

from . import cmaps  # noqa: F401 -- import registers heat_*/ember colormaps

LUT_N = 1024


@dataclass
class TransferFunction:
    """lut: (LUT_N, 4) float32 array of (r, g, b, sigma), indexed by the
    PRIMARY (opacity-controlling) field value mapped into [0, LUT_N) over
    [vmin, vmax] in log10 space. sigma is extinction coefficient per unit
    length in cube-grid units.

    Two-field mode (design doc §5.3/§7 'phase' preset, transfer.two_field()):
    color_lut/color_vmin/color_vmax are set, and the render backends must use
    color_lut (indexed by a SEPARATE color_field sample at the same point) for
    (r,g,b) instead of lut's own (unused, zero-filled) color columns, while
    still taking sigma from lut. is_two_field() is the check to use."""

    lut: np.ndarray
    vmin: float  # log10(field) at index 0
    vmax: float  # log10(field) at index LUT_N-1
    color_lut: Optional[np.ndarray] = None    # (LUT_N, 3), indexed independently by color_field
    color_vmin: Optional[float] = None
    color_vmax: Optional[float] = None

    def index_scale(self):
        """(offset, inv_step) such that idx = clip(round((log10(x) - vmin) * inv_step), 0, LUT_N-1)."""
        inv_step = (LUT_N - 1) / max(self.vmax - self.vmin, 1e-30)
        return self.vmin, inv_step

    def is_two_field(self) -> bool:
        return self.color_lut is not None

    def color_index_scale(self):
        inv_step = (LUT_N - 1) / max(self.color_vmax - self.color_vmin, 1e-30)
        return self.color_vmin, inv_step


def _weighted_percentile(values: np.ndarray, weights: np.ndarray, percentiles) -> np.ndarray:
    order = np.argsort(values)
    v = values[order]
    w = weights[order]
    cw = np.cumsum(w)
    cw = cw / cw[-1] * 100.0
    return np.interp(percentiles, cw, v)


def volume_weights(mass: np.ndarray, density: np.ndarray) -> np.ndarray:
    """Per-particle volume (mass/density) -- the correct weight for
    percentile-based TF auto-ranging when calibrating from particle-level
    arrays. See auto_log_range's docstring for why this matters."""
    return mass / np.clip(density, 1e-300, None)


def auto_log_range(cube: np.ndarray, low_pct=1.0, high_pct=99.9, weights: Optional[np.ndarray] = None,
                   dynamic_range: Optional[float] = None):
    """Percentile-based auto-scaling over nonzero finite voxels/samples
    (design doc D8).

    `dynamic_range` (optional float, in dex — e.g. `dynamic_range=4.0`):
    anchors `hi` at `high_pct` (typically 99.995–99.999 so the true dense disk/
    cores are NOT truncated!) and sets `lo = hi - dynamic_range`. This mirrors
    `pfh_python`'s `set_dynrng` idiom and avoids the 3D volume-percentile trap
    where 99.9% of voxels sit in tenuous outer atmosphere and drown out a thin
    high-density disk occupying <0.1% of the cube volume.

    `weights`: [PHIL, 2026-07-30] REQUIRED (not optional in practice) when
    `cube` is a flat array of PARTICLE-level values rather than a uniform
    grid. A regular grid's cells all have equal volume, so an unweighted
    percentile over grid values is already volume-correct. Particle arrays
    are NOT uniform samples of the volume: GIZMO increases resolution (more,
    smaller-mass, smaller-volume particles) toward dense regions, so a plain
    percentile-by-particle-count is closer to a *mass*-weighted percentile
    (over-weighting dense regions) and on a snapshot like forgedinfire, where
    resolution scales with something like mass/distance_from_center^2, it is
    worse than that -- it skews even further toward the tiny-volume, densely
    sampled center. The result found in practice: an unweighted percentile
    calibrated a splat-backend TF so far toward high densities that ~95% of
    the image area (genuinely low-density but volumetrically dominant space)
    fell below vmin and rendered black. Pass `weights=volume_weights(mass,
    density)` (per-particle volume = mass/density, both saved in every
    snapshot) whenever `cube` is particle-level data, so the percentile
    reflects what fraction of the rendered VOLUME is above/below a given
    density threshold, not what fraction of PARTICLES are.
    """
    mask = np.isfinite(cube) & (cube > 0)
    vals = cube[mask]
    if vals.size == 0:
        return 0.0, 1.0
    logv = np.log10(vals)
    if weights is not None:
        w = np.asarray(weights)[mask]
        lo, hi = _weighted_percentile(logv, w, [low_pct, high_pct])
    else:
        lo, hi = np.percentile(logv, [low_pct, high_pct])
    if dynamic_range is not None and dynamic_range > 0:
        lo = hi - float(dynamic_range)
    if hi <= lo:
        hi = lo + 1.0
    return float(lo), float(hi)


def _sample_cmap(cmap, n=LUT_N):
    cm = matplotlib.colormaps[cmap] if isinstance(cmap, str) else cmap if isinstance(cmap, str) else cmap
    x = np.linspace(0, 1, n)
    return cm(x)[:, :3].astype(np.float32)


def cloud(vmin: Optional[float] = None, vmax: Optional[float] = None, cube: Optional[np.ndarray] = None,
          cmap: str = "inferno", alpha_scale: float = 1.0, gamma: float = 3.0,
          low_pct=50.0, high_pct=99.9, weights: Optional[np.ndarray] = None,
          dynamic_range: Optional[float] = None) -> TransferFunction:
    """Monotone opacity sigma ~ ((s-vmin)/(vmax-vmin))^gamma, colored by cmap:
    the 'glowing translucent smoke' preset.

    `sigma` (the 4th LUT column) is "opacity per grid cell", not per unit
    length -- see raymarch.py:_march. low_pct defaults to 50 (not 1) because
    a zoom-in snapshot's low-density envelope fills most of the cube by
    *volume*: with a low percentile floor, a march ray crosses hundreds of
    marginally-opaque cells and saturates to fully opaque regardless of how
    steep gamma is. Pushing vmin up to the median keeps that envelope
    genuinely transparent and reserves opacity for real structure.

    `weights`: pass `transfer.volume_weights(mass, density)` if `cube` is
    particle-level data (not a uniform grid) -- see auto_log_range's
    docstring; omitting this for particle data biases the calibration toward
    the densely-resolved center and can leave most of the image below vmin.
    """
    if vmin is None or vmax is None:
        auto_lo, auto_hi = auto_log_range(cube, low_pct, high_pct, weights=weights, dynamic_range=dynamic_range) if cube is not None else (0.0, 1.0)
        vmin = auto_lo if vmin is None else vmin
        vmax = auto_hi if vmax is None else vmax

    rgb = _sample_cmap(cmap)
    x = np.clip(np.linspace(0, 1, LUT_N), 0, 1)
    sigma = alpha_scale * np.power(x, gamma)
    lut = np.concatenate([rgb, sigma[:, None].astype(np.float32)], axis=1)
    return TransferFunction(lut=lut.astype(np.float32), vmin=vmin, vmax=vmax)


def glow(vmin: Optional[float] = None, vmax: Optional[float] = None, cube: Optional[np.ndarray] = None,
        cmap: str = "heat_redyellow", alpha_scale: float = 0.08, gamma: float = 1.0,
        low_pct=50.0, high_pct=99.9, weights: Optional[np.ndarray] = None) -> TransferFunction:
    """Design doc §7's 'glow' preset: near-transparent, low/near-linear
    opacity (sigma -> 0) so the volume reads as ADDITIVE emission with
    minimal self-occlusion -- deliberately the "current-splat look" (the
    naive-scatter aesthetic §1a replaced as the ground-truth DEFAULT) offered
    here as a cheap, fast, low-depth-cue STYLE option, not a regression: the
    underlying field is still the same 'wrecon' reconstruction (§1b), only
    this TF's opacity curve is flatter/lower than `cloud()`'s. Structurally
    identical to `cloud()` (see its docstring for sigma/vmin/vmax/weights
    semantics) with `gamma=1` (linear, not `cloud`'s default steep gamma=3
    contrast) and a low default `alpha_scale` so rays rarely fully saturate
    (T->0), letting background structure show through foreground gas --
    intentionally less of a "3D depth" read than `cloud`. Used as the faint
    backdrop behind `style='lines'` (api.py) so traced field lines read as
    the subject, not the gas.

    `cmap='heat_redyellow'` [changed 2026-07-31 from 'inferno']: 'glow's low
    occlusion means MANY optically-thin layers blend additively along each
    ray, effectively averaging color over depth rather than showing a
    near-surface value. `inferno` spans purple through yellow, so that
    average pulled toward a muddy olive/gray (complementary-ish hues
    canceling). A single-hue ramp (black -> red -> yellow -> white, Hopkins'
    vendored `heat_redyellow`, cmaps.py) only varies brightness along the
    ramp, not hue, so additive blending stays a coherent warm color instead
    of graying out -- also matches the FORGED-in-FIRE zoompic reference
    figures' actual palette more closely than inferno did."""
    return cloud(vmin=vmin, vmax=vmax, cube=cube, cmap=cmap, alpha_scale=alpha_scale, gamma=gamma,
                low_pct=low_pct, high_pct=high_pct, weights=weights)


def shells(vmin: Optional[float] = None, vmax: Optional[float] = None, cube: Optional[np.ndarray] = None,
           cmap: str = "inferno", n_layers: int = 5, width: float = 0.02,
           alpha_scale: float = 0.06, low_pct=50.0, high_pct=99.995,
           level_gamma: float = 2.0, level_range=(0.05, 0.98),
           weights: Optional[np.ndarray] = None, dynamic_range: Optional[float] = None,
           levels: Optional[list] = None, alphas: Optional[list] = None) -> TransferFunction:
    """Sum of narrow log-spaced Gaussian opacity layers, colormap-sampled at
    each layer's level: nested translucent isosurfaces (yt tf.add_layers
    equivalent). This is the 'iso-contours with translucency' preset.
    `sigma` is opacity-per-cell, same semantics/rationale as `cloud()` above.
    `weights`: see cloud()'s docstring -- pass volume_weights(mass, density)
    when calibrating from particle-level (non-grid) data.

    **Real diagnostic history, 2026-08-01 (three attempts, keep this -- the
    first two were wrong in instructive ways):**
    1. First guess: widen `low_pct`/`high_pct` from `cloud()`'s inherited
       (50.0, 99.9), reasoning that `cloud()`'s low_pct=50 exists only to
       push a smooth ramp's floor above a zoom's diffuse envelope and
       "shouldn't matter" for discrete shell levels. WRONG, confirmed by
       actually rendering it: dropping low_pct filled the ENTIRE frame with
       color, no black background anywhere, even at 40x wider FOV. Root
       cause (checked directly, not guessed): this snapshot's outer
       envelope is not a numerical near-vacuum tail -- particles at
       r>1e5 AU (650k of 962k total) span log10(density) from -20 to -7.3
       with std/mean~8, i.e. genuinely dense, richly turbulent-structured
       gas extends to large radius, not empty space. `low_pct=50` is
       exactly what was keeping the lowest shell threshold ABOVE that real
       (but visually uninteresting at this scale) extended envelope --
       lowering it let nearly every line of sight cross the faint
       threshold somewhere. Reverted low_pct back near 50.
    2. Separately real and worth keeping: `high_pct` WAS too narrow (99.9
       put every layer in the bottom of the range with none near genuinely
       dense structure) -- widened to 99.995, which does NOT hurt
       background cleanliness (a high threshold is by definition rarely
       crossed) while finally reaching real peak-density structure.
    3. `level_gamma`/`level_range` [new]: each layer's own opacity is now
       `alpha_scale * level**level_gamma` (levels in [0,1] fraction of
       [vmin,vmax]) instead of a flat `alpha_scale` for every layer --
       Phil's own proposed refinement ("you could go very faint/low-min,
       and just make that map to 0 instead of 0.15 in your plot... very
       high on the high-end"), layered on top of fix 2 once fix 1's
       over-correction was diagnosed and reverted. With `level_gamma=2`, a
       level near `level_range[0]`=0.05 gets ~0.05**2 ~ 0.0025x alpha_scale
       (near-invisible haze) while a level near `level_range[1]`=0.98 gets
       ~0.96x alpha_scale (essentially full opacity) -- graduated
       brightness by density, and a safety margin if low_pct/high_pct get
       pushed wider again in the future. `level_range` also replaces the
       old fixed (0.15, 0.9)
       placement with wider, tunable bounds now that the low end is
       self-limiting via level_gamma rather than needing to stay high to
       avoid visual clutter."""
    if vmin is None or vmax is None:
        auto_lo, auto_hi = auto_log_range(cube, low_pct, high_pct, weights=weights, dynamic_range=dynamic_range) if cube is not None else (0.0, 1.0)
        vmin = auto_lo if vmin is None else vmin
        vmax = auto_hi if vmax is None else vmax

    x = np.linspace(0, 1, LUT_N)
    if levels is None:
        frac_levels = np.linspace(level_range[0], level_range[1], n_layers)
    else:
        lvl_arr = np.asarray(levels, dtype=float)
        # If any value is outside [0, 1], interpret as physical log10(field) levels
        if np.any((lvl_arr < 0.0) | (lvl_arr > 1.0)):
            frac_levels = np.clip((lvl_arr - vmin) / max(vmax - vmin, 1e-30), 0.0, 1.0)
        else:
            frac_levels = lvl_arr
    rgb = np.zeros((LUT_N, 3), dtype=np.float32)
    sigma = np.zeros(LUT_N, dtype=np.float32)
    cm = matplotlib.colormaps[cmap] if isinstance(cmap, str) else cmap
    for i_l, lvl in enumerate(frac_levels):
        layer_alpha = float(alphas[i_l]) if alphas is not None else alpha_scale * (max(float(lvl), 0.0) ** level_gamma)
        layer_sigma = layer_alpha * np.exp(-0.5 * ((x - lvl) / width) ** 2)
        color = np.array(cm(float(lvl))[:3], dtype=np.float32)
        w = layer_sigma / np.clip(sigma + layer_sigma, 1e-12, None)
        rgb = rgb * (1 - w[:, None]) + color[None, :] * w[:, None]
        sigma += layer_sigma
    lut = np.concatenate([rgb, sigma[:, None]], axis=1)
    return TransferFunction(lut=lut.astype(np.float32), vmin=vmin, vmax=vmax)


def two_field(opacity_cube: np.ndarray, color_cube: np.ndarray,
             opacity_vmin: Optional[float] = None, opacity_vmax: Optional[float] = None,
             color_vmin: Optional[float] = None, color_vmax: Optional[float] = None,
             opacity_low_pct=50.0, opacity_high_pct=99.9, color_low_pct=1.0, color_high_pct=99.0,
             opacity_weights: Optional[np.ndarray] = None, color_weights: Optional[np.ndarray] = None,
             color_cmap: str = "RdYlBu_r", alpha_scale: float = 1.0, gamma: float = 3.0,
             dynamic_range: Optional[float] = None) -> TransferFunction:
    """Opacity (structure/brightness) from `opacity_cube` (e.g. Density),
    hue from `color_cube` (e.g. Temperature, |B|, v_rad, Mach number --
    anything) -- design doc's direct answer to "color showing temperature
    while brightness reflects density/emissivity", the pattern used
    throughout pfh_python's FORGED-in-FIRE rendering routines
    (`superzoom_rad.py`, `image_maker.py`'s `image_key='gas_Temperature'`
    etc.) and now generalized to any two fields, not a hard-coded pair.

    The two fields are independently auto-ranged (own low/high percentile,
    own optional volume `weights` -- see auto_log_range) since they generally
    span very different absolute scales and dynamic ranges; `color_cmap`
    defaults to a diverging map (cool->hot) suited to temperature-like
    fields, override freely for other quantities (e.g. a symmetric diverging
    map for a signed field like v_rad).

    Backends must sample BOTH cubes at each point: sigma/opacity from
    `opacity_cube` through this TF's primary lut, color from `color_cube`
    through `color_lut` -- see TransferFunction.is_two_field().
    """
    if opacity_vmin is None or opacity_vmax is None:
        auto_lo, auto_hi = auto_log_range(opacity_cube, opacity_low_pct, opacity_high_pct,
                                          weights=opacity_weights, dynamic_range=dynamic_range)
        opacity_vmin = auto_lo if opacity_vmin is None else opacity_vmin
        opacity_vmax = auto_hi if opacity_vmax is None else opacity_vmax
    if color_vmin is None or color_vmax is None:
        auto_lo, auto_hi = auto_log_range(color_cube, color_low_pct, color_high_pct, weights=color_weights)
        color_vmin = auto_lo if color_vmin is None else color_vmin
        color_vmax = auto_hi if color_vmax is None else color_vmax

    x = np.clip(np.linspace(0, 1, LUT_N), 0, 1)
    sigma = alpha_scale * np.power(x, gamma)
    rgb_unused = np.zeros((LUT_N, 3), dtype=np.float32)  # backends must use color_lut instead, not this
    lut = np.concatenate([rgb_unused, sigma[:, None].astype(np.float32)], axis=1)
    color_lut = _sample_cmap(color_cmap)

    return TransferFunction(lut=lut.astype(np.float32), vmin=opacity_vmin, vmax=opacity_vmax,
                            color_lut=color_lut.astype(np.float32), color_vmin=color_vmin, color_vmax=color_vmax)


PRESETS = {"cloud": cloud, "shells": shells, "phase": two_field, "glow": glow}


def build(style: str, **kwargs) -> TransferFunction:
    if style not in PRESETS:
        raise ValueError(f"Unknown transfer-function style '{style}'; choose from {list(PRESETS)}")
    return PRESETS[style](**kwargs)
