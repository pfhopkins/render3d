"""Production visual styles & settled presets for render3d.

All presets here are scale-invariant (density thresholds are anchored
automatically to the 99.999th percentile of positive cube values) so they
cross-apply cleanly across accretion disks, galaxies, giant impacts, and
turbulent boxes without hand-tuned absolute density bounds.

Settled visual lineages:
- Lineage A (`clouds_warm`, `clouds_blue`): Mitsuba 3D roiling volumetric clouds
  with tight density windows and high optical depth for real foreground shadows.
- Lineage B (`spectral_rt`): Multi-band spectral dust radiative transfer in
  muted dusty-rose / slate-blue with a structured logarithmic outer veil.
- Lineage C (`oblique_relief`, `oblique_relief_violet`): Multi-scale height +
  depth-shaded oblique relief with masked diffuse outer halo.
- Lineage D (`shells_crystal`, `shells_hybrid`, `shells_oblique`): Dex-spaced
  translucent nested isosurface shells (edge-on glassy crystal contours and
  oblique 5.5-dex transparent gradient-rim shells).
- Lineage E (`cutaway_obsidian`, `cutaway_mist`, `cutaway_copper`,
  `cutaway_amber`, `cutaway_solid`): Blender-style solid midplane cutaway with
  blackbody interior glow and mutually-occluded atmospheric mist.
"""
from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
from PIL import Image, ImageFilter
from scipy.ndimage import gaussian_filter, rotate, zoom


_REF_ANCHOR = -5.542824  # Reference log10(rho) p99.999 calibration point


def _log_density(cube: np.ndarray) -> np.ndarray:
    out = np.full(cube.shape, -30.0, dtype=np.float32)
    mask = np.isfinite(cube) & (cube > 0)
    if np.any(mask):
        out[mask] = np.log10(cube[mask]).astype(np.float32)
    return out


def _density_anchor(logrho: np.ndarray) -> float:
    pos = logrho[logrho > -29.0]
    if pos.size == 0:
        return _REF_ANCHOR
    return float(np.percentile(pos, 99.999))


def _smoothstep(lo: float, hi: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - lo) / max(hi - lo, 1.0e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _tonemap(rgb: np.ndarray, exposure: float = 1.0, gamma: float = 0.92,
             floor: Tuple[float, float, float] = (0.002, 0.003, 0.008)) -> np.ndarray:
    x = np.maximum(rgb * exposure, 0.0)
    x = x / (1.0 + x)
    x = np.power(np.clip(x, 0.0, 1.0), gamma)
    floor_arr = np.asarray(floor, dtype=np.float32)
    return np.clip(floor_arr + (1.0 - floor_arr) * x, 0.0, 1.0)


def _filmic(rgb: np.ndarray, exposure: float, gamma: float = 0.78,
            floor: Tuple[float, float, float] = (0.0015, 0.0025, 0.0060)) -> np.ndarray:
    x = np.maximum(rgb * exposure, 0.0)
    x = x * (2.51 * x + 0.03) / np.maximum(x * (2.43 * x + 0.59) + 0.14, 1.0e-8)
    x = np.power(np.clip(x, 0.0, 1.0), gamma)
    floor_arr = np.asarray(floor, dtype=np.float32)
    return np.clip(floor_arr + (1.0 - floor_arr) * x, 0.0, 1.0)


def _finalize_rgba(rgb_xy: np.ndarray, pixels: int, sharpen: float = 0.0) -> np.ndarray:
    """Convert (nx, ny, 3) float [0,1] into (pixels, pixels, 4) float32 RGBA
    in render3d's bottom-up (origin='lower') convention."""
    # Transpose (x, y, c) -> (y, x, c) with row 0 = bottom
    rgb_yx = np.transpose(np.clip(rgb_xy, 0.0, 1.0), (1, 0, 2))
    im = Image.fromarray((rgb_yx * 255.0 + 0.5).astype(np.uint8), mode="RGB")
    if im.size != (pixels, pixels):
        im = im.resize((pixels, pixels), Image.Resampling.LANCZOS)
    if sharpen > 0:
        im = im.filter(ImageFilter.UnsharpMask(radius=1.25, percent=int(100 * sharpen), threshold=2))
    arr = np.asarray(im, dtype=np.float32) / 255.0
    alpha = np.ones(arr.shape[:2] + (1,), dtype=np.float32)
    return np.concatenate([arr, alpha], axis=-1)


# ---------------------------------------------------------------------------
# Lineage B: Multi-Band Spectral Dust RT + Logarithmic Bottom-Layer Outer Tail
# ---------------------------------------------------------------------------

def render_spectral_rt(
    cube: np.ndarray,
    pixels: int = 1024,
    exposure: float = 3.9,
    gamma: float = 0.82,
    logtail_dex: float = 3.0,
    logtail_strength: float = 0.38,
    logtail_color: Tuple[float, float, float] = (0.38, 0.50, 0.78),
    sharpen: float = 0.55,
) -> np.ndarray:
    """Lineage B (`B0-logtail-3.0dex`): multi-band spectral dust RT in muted
    dusty-rose / slate-blue with a structured logarithmic outer veil below the
    main floor so faint plumes fade smoothly into black without brightening or
    color-shifting existing dense structures.

    Returns (pixels, pixels, 4) float32 RGBA in [0, 1] (origin='lower').
    """
    logrho_raw = _log_density(cube)
    anchor = _density_anchor(logrho_raw)
    logrho = logrho_raw + (_REF_ANCHOR - anchor)

    n = logrho.shape[0]
    coord = (np.arange(n, dtype=np.float32) + 0.5) / n - 0.5
    xx, yy = np.meshgrid(coord, coord, indexing="ij")
    core = np.exp(-(xx**2 + (1.7 * yy) ** 2) / (2.0 * 0.105**2)).astype(np.float32)
    rgb = np.zeros((n, n, 3), dtype=np.float32)
    trans = np.ones((n, n, 3), dtype=np.float32)
    kappa = np.array([1.55, 0.88, 0.42], dtype=np.float32)

    for iz in range(n):
        s = logrho[:, :, iz]
        atm = _smoothstep(-8.55, -7.35, s)
        warm = _smoothstep(-7.30, -5.75, s)
        hot = _smoothstep(-5.85, -4.55, s)
        local = np.clip((s - gaussian_filter(s, 1.15)) * 0.28 + 1.0, 0.45, 1.65)
        emit = (
            atm[..., None] * np.array([0.025, 0.075, 0.16], dtype=np.float32)
            + warm[..., None] * np.array([0.52, 0.105, 0.014], dtype=np.float32)
            + hot[..., None] * np.array([1.75, 0.92, 0.24], dtype=np.float32)
        ) * local[..., None] * 0.012
        z = (iz + 0.5) / n - 0.5
        emit += (core * np.exp(-(z / 0.125) ** 2) * hot)[..., None] * np.array(
            [0.36, 0.42, 0.62], dtype=np.float32
        )
        dust = (0.0020 * warm + 0.0060 * hot) * 0.72
        dtrans = np.exp(-dust[..., None] * kappa)
        source = emit * (1.0 - dtrans) / np.maximum(dust[..., None] * kappa, 1.0e-5)
        rgb += trans * source
        trans *= dtrans

    rgb += (1.0 - trans) * np.array([0.002, 0.004, 0.012], dtype=np.float32)
    b0_mapped = _tonemap(rgb, exposure=exposure, gamma=gamma, floor=(0.0015, 0.002, 0.006))
    rgba = _finalize_rgba(b0_mapped, pixels=pixels, sharpen=sharpen)

    if logtail_dex > 0.0 and logtail_strength > 0.0:
        hi = -8.55
        lo = hi - float(logtail_dex)
        in_band = _smoothstep(lo - 0.25, lo + 0.25, logrho) * (
            1.0 - _smoothstep(hi - 0.15, hi + 0.35, logrho)
        )
        lin = np.where(
            in_band > 0.0,
            (10.0 ** np.clip(logrho - hi, -float(logtail_dex) - 1.0, 0.0)) * in_band,
            0.0,
        )
        col = np.mean(lin, axis=2)
        pos = col[col > 0.0]
        if pos.size > 0:
            c_lo = float(np.percentile(pos, 18.0))
            c_hi = float(np.percentile(pos, 99.5))
            logc = np.log10(np.maximum(col, c_lo * 0.1))
            t = np.clip(
                (logc - np.log10(c_lo)) / max(np.log10(c_hi) - np.log10(c_lo), 1.0e-6),
                0.0,
                1.0,
            )
            val = (t ** 1.45) * float(logtail_strength)
            # Transpose to match origin='lower' (y, x)
            val_yx = np.clip(val.T, 0.0, 1.0)
            im_val = Image.fromarray((val_yx * 255.0).astype(np.uint8)).resize(
                (pixels, pixels), Image.Resampling.BICUBIC
            )
            v = np.asarray(im_val, dtype=np.float32) / 255.0
            b0_rgb = rgba[..., :3]
            b0_lum = 0.2126 * b0_rgb[..., 0] + 0.7152 * b0_rgb[..., 1] + 0.0722 * b0_rgb[..., 2]
            behind_mask = np.clip(1.0 - b0_lum / 0.12, 0.0, 1.0) ** 1.5
            tail = v[..., None] * np.asarray(logtail_color, dtype=np.float32)[None, None, :]
            rgba[..., :3] = np.clip(b0_rgb + behind_mask[..., None] * tail, 0.0, 1.0)

    return rgba


# ---------------------------------------------------------------------------
# Lineage C: Oblique Multi-Scale Relief with Masked Diffuse Halo
# ---------------------------------------------------------------------------

def render_oblique_relief(
    cube: np.ndarray,
    pixels: int = 1024,
    palette: str = "icy_blue",
    haze_strength: float = 0.145,
    highlight_gain: float = 0.0,
    dynamic_range: float = 4.65,
    exposure: float | None = None,
    gamma: float | None = None,
    post_tilt_deg: float = -24.0,
    sharpen: float = 0.70,
) -> np.ndarray:
    """Lineage C (`C-haze-bold`): multi-scale column + depth-normal relief.

    `palette='icy_blue'` reproduces the crisp icy-blue / silver-gold relief
    (`C-haze-bold` on `2821`), applying a post-grid `-24 deg` pitch when
    `post_tilt_deg != 0`.
    `palette='violet_gold'` reproduces the deep violet-gold relief + deep-indigo
    outer halo (`C-haze-bold` on `1662`, best paired with `tilt_deg=24` at
    particle-load time and `post_tilt_deg=0`).
    """
    logrho_raw = _log_density(cube)
    anchor = _density_anchor(logrho_raw)

    if palette == "violet_gold":
        q = np.clip((logrho_raw - (anchor - dynamic_range)) / dynamic_range, 0.0, 1.0)
        inner = _smoothstep(0.38, 0.98, q)
        weights = np.power(inner, 2.15)
        column = np.sum(weights, axis=2)
        zcoord = np.arange(logrho_raw.shape[2], dtype=np.float32)[None, None, :]
        depth = np.sum(weights * zcoord, axis=2) / np.maximum(column, 1.0e-6)
        peak = np.max(q, axis=2)
        relief = 0.76 * np.log1p(column) + 0.24 * gaussian_filter(depth / logrho_raw.shape[2], 0.70)
        hx, hy = np.gradient(gaussian_filter(relief, 0.38))
        nx, ny, nz = -1.70 * hx, -1.70 * hy, np.ones_like(hx)
        norm = np.sqrt(nx * nx + ny * ny + nz * nz)
        nx, ny, nz = nx / norm, ny / norm, nz / norm
        key = np.clip(-0.46 * nx + 0.57 * ny + 0.68 * nz, 0.0, 1.0)
        fill = np.clip(0.32 * nx - 0.10 * ny + 0.94 * nz, 0.0, 1.0)
        rim = np.power(np.clip(1.0 - nz, 0.0, 1.0), 1.12)
        atmosphere = _smoothstep(0.34, 0.64, peak)
        arms = _smoothstep(0.60, 0.96, peak)
        core = _smoothstep(0.89, 1.00, peak)
        pal = (
            atmosphere[..., None] * np.array([0.026, 0.095, 0.230], dtype=np.float32)
            + arms[..., None] * np.array([0.60, 0.105, 0.010], dtype=np.float32)
            + np.power(core, 1.7)[..., None] * np.array([1.24, 0.56, 0.095], dtype=np.float32)
        )
        intensity = np.clip(np.log1p(column) / 3.05, 0.0, 1.0)
        rgb = pal * intensity[..., None] * (0.30 + 0.90 * key[..., None] + 0.19 * fill[..., None])
        rgb += rim[..., None] * intensity[..., None] * np.array([0.070, 0.30, 0.54], dtype=np.float32)
        if haze_strength > 0.0:
            diffuse = _smoothstep(0.00, 0.34, q) * (1.0 - _smoothstep(0.40, 0.58, q))
            haze_col = 1.0 - np.exp(-np.sum(diffuse, axis=2) / 58.0)
            haze_detail = np.max(_smoothstep(0.05, 0.42, q), axis=2)
            halo = gaussian_filter(haze_col, 1.7) * (0.45 + 0.55 * gaussian_filter(haze_detail, 1.0))
            dense_mask = 1.0 - 0.72 * _smoothstep(0.55, 0.88, peak)
            rgb += haze_strength * (halo * dense_mask)[..., None] * np.array(
                [0.014, 0.032, 0.110], dtype=np.float32
            )
        mapped = _filmic(
            rgb,
            exposure=2.58 if exposure is None else exposure,
            gamma=0.82 if gamma is None else gamma,
            floor=(0.0008, 0.0012, 0.0030),
        )
        return _finalize_rgba(mapped, pixels=pixels, sharpen=sharpen)

    # Default palette == "icy_blue" (C0 + C-haze-bold)
    logrho = logrho_raw + (_REF_ANCHOR - anchor)
    if abs(post_tilt_deg) > 1.0e-3:
        work = zoom(logrho, 0.75, order=1, prefilter=False) if logrho.shape[0] > 256 else logrho
        tilted = rotate(
            work, angle=post_tilt_deg, axes=(1, 2), reshape=False, order=1,
            mode="constant", cval=-12.0, prefilter=False,
        )
    else:
        tilted = logrho
    n = tilted.shape[0]
    dense = _smoothstep(-7.9, -4.7, tilted)
    weights = np.power(dense, 2.2)
    column = np.sum(weights, axis=2)
    zcoord = np.arange(n, dtype=np.float32)[None, None, :]
    depth = np.sum(weights * zcoord, axis=2) / np.maximum(column, 1.0e-5)
    peak = np.max(tilted, axis=2)
    h = 0.72 * np.log1p(column) + 0.28 * gaussian_filter(depth / n, 1.0)
    hx, hy = np.gradient(gaussian_filter(h, 0.7))
    nx, ny, nz = -1.8 * hx, -1.8 * hy, np.ones_like(hx)
    nn = np.sqrt(nx * nx + ny * ny + nz * nz)
    nx, ny, nz = nx / nn, ny / nn, nz / nn
    key = np.clip(-0.42 * nx + 0.58 * ny + 0.69 * nz, 0.0, 1.0)
    rim = np.power(np.clip(1.0 - nz, 0.0, 1.0), 1.4)
    low = _smoothstep(-8.3, -6.9, peak)
    high = _smoothstep(-6.6, -4.65, peak)
    color = (
        low[..., None] * np.array([0.065, 0.19, 0.30], dtype=np.float32)
        + high[..., None] * np.array([0.72, 0.23, 0.035], dtype=np.float32)
        + np.power(high, 2.7)[..., None] * np.array([0.95, 0.80, 0.38], dtype=np.float32)
    )
    intensity = np.clip(np.log1p(column) / 2.9, 0.0, 1.0)
    rgb = color * intensity[..., None] * (0.26 + 0.92 * key[..., None])
    rgb += rim[..., None] * intensity[..., None] * np.array([0.10, 0.29, 0.43], dtype=np.float32)
    if highlight_gain > 0.0:
        filament = _smoothstep(-7.0, -5.45, peak) * (1.0 - _smoothstep(-5.25, -4.65, peak))
        rgb += highlight_gain * rim[..., None] * filament[..., None] * np.array(
            [0.38, 0.24, 0.10], dtype=np.float32
        )
    if haze_strength > 0.0:
        faint = _smoothstep(-9.45, -8.15, tilted) * (1.0 - _smoothstep(-7.85, -7.15, tilted))
        haze = 1.0 - np.exp(-np.sum(faint, axis=2) / 44.0)
        coord = (np.arange(n, dtype=np.float32) + 0.5 - 0.5 * n) / (0.5 * n)
        cx, cy = np.meshgrid(coord, coord, indexing="ij")
        outer = 0.25 + 0.75 * _smoothstep(0.12, 0.42, np.sqrt(cx * cx + cy * cy))
        haze *= (1.0 - _smoothstep(-7.30, -6.55, peak)) * outer
        rgb += haze_strength * haze[..., None] * np.array([0.065, 0.19, 0.30], dtype=np.float32)
    rgb = gaussian_filter(rgb, sigma=(0.20, 0.20, 0.0))
    mapped = _tonemap(
        rgb,
        exposure=2.75 if exposure is None else exposure,
        gamma=0.84 if gamma is None else gamma,
        floor=(0.002, 0.004, 0.007),
    )
    return _finalize_rgba(mapped, pixels=pixels, sharpen=sharpen)


# ---------------------------------------------------------------------------
# Lineage D-Oblique: 5.5-dex Translucent Gradient-Rim Nested Shells (D4b-gamma-high)
# ---------------------------------------------------------------------------

_D4_SOFT_COLORS = np.array(
    [
        [0.028, 0.040, 0.130],
        [0.100, 0.075, 0.310],
        [0.080, 0.480, 0.600],
        [0.650, 0.320, 0.120],
        [0.950, 0.740, 0.300],
    ],
    dtype=np.float32,
)


def render_oblique_shells(
    cube: np.ndarray,
    pixels: int = 1024,
    span_dex: float = 5.50,
    gamma: float = 0.61,
    outer_gain: float = 3.20,
    inner_gain: float = 1.00,
    rim_scale: float = 1.08,
    alpha_scale: float = 0.32,
    halo_scale: float = 0.45,
    exposure: float = 3.55,
    sharpen: float = 0.70,
) -> np.ndarray:
    """Lineage D-Oblique (`D4b-gamma-high`): 5.5-dex transparent gradient-rim
    isosurface shells (purple -> emerald/cyan -> gold) preserving nested
    see-through depth and dark vacuum gaps."""
    logrho = _log_density(cube)
    vmax = _density_anchor(logrho)
    levels = np.linspace(vmax - span_dex, vmax - 0.06, 5, dtype=np.float32)
    base_alphas = np.array([0.008, 0.015, 0.032, 0.084, 0.185], dtype=np.float32)
    lift = np.array(
        [outer_gain, 0.72 * outer_gain + 0.28, 0.36 * outer_gain + 0.64, inner_gain, inner_gain],
        dtype=np.float32,
    )
    alphas = base_alphas * lift * alpha_scale
    widths = np.array([0.070, 0.060, 0.050, 0.041, 0.035], dtype=np.float32)

    n = logrho.shape[0]
    rgb = np.zeros((n, n, 3), dtype=np.float32)
    trans = np.ones((n, n), dtype=np.float32)
    gx, gy, gz = np.gradient(gaussian_filter(logrho, 0.48))
    edge = np.clip(np.sqrt(gx * gx + gy * gy + gz * gz) / 0.40, 0.0, 1.0)
    del gx, gy, gz

    for iz in range(n):
        s = logrho[:, :, iz]
        layer_a = np.zeros((n, n), dtype=np.float32)
        layer_rgb = np.zeros((n, n, 3), dtype=np.float32)
        for i, (level, color, alpha, width) in enumerate(
            zip(levels, _D4_SOFT_COLORS, alphas, widths)
        ):
            shell = np.exp(-0.5 * ((s - level) / width) ** 2)
            rim_gain = 0.52 + rim_scale * (1.10 + 0.16 * i) * edge[:, :, iz]
            a = alpha * shell * rim_gain
            layer_rgb += a[..., None] * color
            layer_a += a
        layer_a = np.clip(layer_a, 0.0, 0.48)
        layer_color = layer_rgb / np.maximum(layer_a[..., None], 1.0e-8)
        rgb += trans[..., None] * layer_a[..., None] * layer_color
        trans *= 1.0 - layer_a

    halo = np.mean(_smoothstep(levels[0] - 0.60, levels[0] + 0.18, logrho), axis=2)
    rgb += (
        trans[..., None]
        * halo[..., None]
        * np.array([0.010, 0.020, 0.060], dtype=np.float32)
        * outer_gain
        * halo_scale
    )
    dense_tail = _smoothstep(levels[-2] - 0.45, levels[-1] + 0.11, logrho)
    gold = 1.0 - np.exp(-np.sum(np.power(dense_tail, 3.2), axis=2) / 6.8)
    mapped = _filmic(rgb, exposure=exposure, gamma=gamma)
    gold_display = np.clip((0.72 + 0.18 * inner_gain) * gold, 0.0, 0.30)[..., None]
    out = mapped * (1.0 - gold_display) + gold_display * np.array([1.00, 0.78, 0.34], dtype=np.float32)
    return _finalize_rgba(out, pixels=pixels, sharpen=sharpen)


# ---------------------------------------------------------------------------
# Settled Preset Registry (Lineages A-E)
# ---------------------------------------------------------------------------

PRESETS: Dict[str, Dict[str, Any]] = {
    # Lineage A — Mitsuba 3D Painterly Clouds
    "clouds_warm": dict(
        engine="mitsuba",
        style="cloud",
        cmap="hot",
        high_pct=99.99,
        dynamic_range=2.2,
        gamma=2.7,
        alpha_scale=1.0,
        sigma_scale=0.75,
        albedo_scale=0.30,
        phase_g=0.35,
        max_depth=8,
        ambient_radiance=0.42,
        ambient_color=(0.98, 0.97, 0.95),
        central_source_radiance=9000.0,
        central_source_radius_frac=0.014,
        central_source_color=(1.0, 0.86, 0.50),
        directional_irradiance=2.8,
        directional_dir=(0.50, -0.55, 0.66),
        directional_color=(1.0, 0.96, 0.90),
        firefly_clamp=3.5,
        spp=96,
        pixels=640,
        stretch_mode="arcsinh",
        stretch_beta=5.5,
    ),
    "clouds_blue": dict(
        engine="mitsuba",
        style="phase",
        color_field="Temperature",
        color_cmap="RdYlBu_r",
        high_pct=99.99,
        dynamic_range=2.2,
        gamma=2.7,
        alpha_scale=1.0,
        color_low_pct=5.0,
        color_high_pct=95.0,
        sigma_scale=0.85,
        albedo_scale=0.95,
        phase_g=0.45,
        max_depth=8,
        ambient_radiance=0.55,
        ambient_color=(0.98, 0.99, 1.0),
        central_source_radiance=4500.0,
        central_source_radius_frac=0.016,
        central_source_color=(1.0, 0.90, 0.65),
        directional_irradiance=2.8,
        directional_dir=(0.50, -0.55, 0.66),
        directional_color=(1.0, 0.98, 0.95),
        firefly_clamp=3.5,
        spp=96,
        pixels=640,
        stretch_mode="arcsinh",
        stretch_beta=5.5,
    ),
    # Lineage B — Multi-Band Spectral Dust RT + Logarithmic Outer Veil
    "spectral_rt": dict(
        engine="spectral_rt",
        pixels=1024,
        exposure=3.9,
        gamma=0.82,
        logtail_dex=3.0,
        logtail_strength=0.38,
        sharpen=0.55,
        stretch_mode="linear",
    ),
    # Lineage C — Oblique Multi-Scale Relief
    "oblique_relief": dict(
        engine="oblique_relief",
        palette="icy_blue",
        haze_strength=0.145,
        post_tilt_deg=-24.0,
        pixels=1024,
        stretch_mode="linear",
    ),
    "oblique_relief_violet": dict(
        engine="oblique_relief",
        palette="violet_gold",
        haze_strength=0.22,
        dynamic_range=4.65,
        post_tilt_deg=0.0,
        tilt_deg=24.0,
        pixels=1024,
        stretch_mode="linear",
    ),
    # Lineage D — Dex-Spaced Translucent Isosurface Shells
    "shells_crystal": dict(
        engine="raymarch_lit",
        style="shells",
        cmap="shells_hybrid",
        high_pct=99.999,
        dynamic_range=4.8,
        n_layers=5,
        width=0.009,
        alphas=[0.005, 0.013, 0.032, 0.085, 0.24],
        light_dir=(0.50, 0.55, -0.65),
        ambient=0.20,
        spec_strength=0.30,
        shininess=36.0,
        fresnel_rim=0.38,
        emissive_frac=0.34,
        shadow_steps=16,
        shadow_strength=0.15,
        fog=0.05,
        pixels=1024,
        supersample=1,
        stretch_mode="arcsinh",
        stretch_beta=2.8,
    ),
    "shells_hybrid": dict(
        engine="raymarch",
        style="shells",
        cmap="shells_hybrid",
        high_pct=99.999,
        dynamic_range=4.8,
        n_layers=5,
        width=0.02,
        alphas=[0.018, 0.045, 0.11, 0.24, 0.48],
        fog=0.08,
        pixels=1024,
        supersample=1,
        stretch_mode="arcsinh",
        stretch_beta=6.0,
    ),
    "shells_oblique": dict(
        engine="oblique_shells",
        tilt_deg=24.0,
        span_dex=5.50,
        gamma=0.61,
        outer_gain=3.20,
        inner_gain=1.00,
        rim_scale=1.08,
        alpha_scale=0.32,
        halo_scale=0.45,
        pixels=1024,
        stretch_mode="linear",
    ),
    # Lineage E — Blender-Style Solid Cutaway + Atmospheric Mist
    "cutaway_obsidian": dict(
        engine="solid",
        iso_offset_dex=2.65,
        smooth_sigma=0.50,
        pixels=1024,
        supersample=1,
        perspective_fov=30.0,
        cam_dist_frac=1.95,
        cam_elev_deg=14.0,
        cam_azim_deg=10.0,
        light_dir=(0.72, 0.55, -0.42),
        albedo=(0.24, 0.28, 0.36),
        metallic=False,
        glow_pcts=(52.0, 99.95),
        glow_strength=1.90,
        spec=0.50,
        shininess=44.0,
        ambient=0.14,
        ao_radius=4.0,
        ao_strength=0.68,
        rim_strength=0.80,
        rim_color=(0.62, 0.86, 1.0),
        cut_axis=2,
        cut_frac=0.50,
        cut_sign=1.0,
        bg_top=(0.01, 0.014, 0.026),
        bg_bottom=(0.003, 0.005, 0.010),
        mist_strength=1.10,
        mist_dex=2.0,
        mist_color=(0.32, 0.58, 0.98),
        stretch_mode="linear",
    ),
    "cutaway_mist": dict(
        engine="solid",
        iso_offset_dex=2.65,
        smooth_sigma=0.55,
        pixels=1024,
        supersample=1,
        perspective_fov=30.0,
        cam_dist_frac=1.95,
        cam_elev_deg=14.0,
        cam_azim_deg=10.0,
        light_dir=(0.45, 0.65, -0.60),
        albedo=(0.42, 0.48, 0.60),
        metallic=False,
        glow_pcts=(55.0, 99.96),
        glow_strength=1.60,
        spec=0.36,
        shininess=28.0,
        ambient=0.38,
        ao_radius=3.2,
        ao_strength=0.42,
        rim_strength=0.50,
        rim_color=(0.72, 0.86, 1.0),
        cut_axis=2,
        cut_frac=0.50,
        cut_sign=1.0,
        bg_top=(0.02, 0.03, 0.055),
        bg_bottom=(0.006, 0.01, 0.02),
        mist_strength=1.05,
        mist_dex=1.8,
        mist_color=(0.36, 0.60, 0.96),
        stretch_mode="linear",
    ),
    "cutaway_copper": dict(
        engine="solid",
        iso_offset_dex=2.65,
        smooth_sigma=0.55,
        pixels=1024,
        supersample=1,
        perspective_fov=30.0,
        cam_dist_frac=1.95,
        cam_elev_deg=14.0,
        cam_azim_deg=10.0,
        light_dir=(0.45, 0.65, -0.60),
        albedo=(0.76, 0.44, 0.24),
        metallic=True,
        glow_pcts=(55.0, 99.96),
        glow_strength=1.65,
        spec=0.58,
        shininess=38.0,
        ambient=0.28,
        ao_radius=3.5,
        ao_strength=0.52,
        rim_strength=0.55,
        rim_color=(0.45, 0.72, 1.0),
        cut_axis=2,
        cut_frac=0.50,
        cut_sign=1.0,
        bg_top=(0.015, 0.024, 0.048),
        bg_bottom=(0.005, 0.008, 0.018),
        mist_strength=1.05,
        mist_dex=1.9,
        mist_color=(0.30, 0.56, 0.96),
        stretch_mode="linear",
    ),
    "cutaway_amber": dict(
        engine="solid",
        iso_offset_dex=2.65,
        smooth_sigma=0.55,
        pixels=1024,
        supersample=1,
        perspective_fov=30.0,
        cam_dist_frac=1.95,
        cam_elev_deg=14.0,
        cam_azim_deg=10.0,
        light_dir=(0.45, 0.65, -0.60),
        albedo=(0.36, 0.40, 0.48),
        metallic=False,
        glow_pcts=(55.0, 99.96),
        glow_strength=1.65,
        spec=0.38,
        shininess=30.0,
        ambient=0.32,
        ao_radius=3.2,
        ao_strength=0.45,
        rim_strength=0.55,
        rim_color=(1.0, 0.80, 0.52),
        cut_axis=2,
        cut_frac=0.50,
        cut_sign=1.0,
        bg_top=(0.025, 0.016, 0.012),
        bg_bottom=(0.008, 0.005, 0.004),
        mist_strength=1.05,
        mist_dex=1.9,
        mist_color=(0.95, 0.58, 0.24),
        stretch_mode="linear",
    ),
    "cutaway_solid": dict(
        engine="solid",
        iso_offset_dex=3.30,
        smooth_sigma=0.55,
        pixels=1024,
        supersample=1,
        perspective_fov=30.0,
        cam_dist_frac=1.95,
        cam_elev_deg=14.0,
        cam_azim_deg=10.0,
        light_dir=(0.45, 0.65, -0.60),
        albedo=(0.42, 0.48, 0.60),
        metallic=False,
        glow_pcts=(55.0, 99.96),
        glow_strength=1.55,
        spec=0.35,
        shininess=28.0,
        ambient=0.38,
        ao_radius=3.0,
        ao_strength=0.42,
        rim_strength=0.45,
        rim_color=(0.72, 0.86, 1.0),
        cut_axis=2,
        cut_frac=0.50,
        cut_sign=1.0,
        bg_top=(0.02, 0.03, 0.055),
        bg_bottom=(0.006, 0.01, 0.02),
        mist_strength=0.0,
        stretch_mode="linear",
    ),
}


def list_presets() -> list[str]:
    """Return all registered preset names for render_snapshot(..., preset=...)."""
    return list(PRESETS.keys())
