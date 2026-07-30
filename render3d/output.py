"""Stretch a float RGBA render to a saveable image, with zoompic-style annotation.

Design doc §5.10: arcsinh stretch by default (mirrors pfh_python's
make_threeband_image_process_bandmaps band-scaling behavior), matplotlib
annotation laid on top of the array (never baked into the render itself).
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import matplotlib
import matplotlib.pyplot as plt


def stretch_to_uint8(image: np.ndarray, mode: str = "arcsinh", scale="auto",
                     auto_percentile: float = 99.5, beta: float = 5.0) -> np.ndarray:
    """image: (H,W,4) float RGBA in [0, ~few]. Returns (H,W,4) uint8.

    scale='auto' (default): normalize by the `auto_percentile`-th percentile
    of nonzero RGB brightness before stretching, so exposure is consistent
    across presets/fields with very different absolute TF amplitudes (a
    fixed absolute scale that looks right for one style badly under- or
    over-exposes another -- see render3d design notes on the 'cloud' vs
    'shells' exposure mismatch found during Phase 1 review). Pass a numeric
    scale to opt out of auto-exposure and use it as an arcsinh/log softening
    parameter directly, as before.
    """
    rgb = image[..., :3]
    alpha = np.clip(image[..., 3], 0, 1)

    if scale == "auto":
        nz = rgb[rgb > 0]
        norm = float(np.percentile(nz, auto_percentile)) if nz.size else 1.0
        norm = max(norm, 1e-30)
        x = rgb / norm
        k = beta
    else:
        x = rgb
        k = float(scale)

    if mode == "arcsinh":
        stretched = np.arcsinh(x * k) / np.arcsinh(k)
    elif mode == "log":
        stretched = np.log1p(x * k) / np.log1p(k)
    else:
        stretched = x
    stretched = np.clip(stretched, 0, 1)
    out = np.empty(image.shape[:2] + (4,), dtype=np.uint8)
    out[..., :3] = (stretched * 255).astype(np.uint8)
    out[..., 3] = (alpha * 255).astype(np.uint8)
    return out


def save_image(image: np.ndarray, fname: str, mode: str = "arcsinh", scale="auto",
               scalebar: Optional[dict] = None, panel_label: Optional[str] = None,
               background: str = "black", dpi: int = 200):
    """Save a float RGBA render array to `fname` (PNG/JPG/PDF), with an
    optional zoompic-style scale bar and panel label drawn on top."""
    rgb8 = stretch_to_uint8(image, mode=mode, scale=scale)
    h, w = rgb8.shape[:2]

    fig = plt.figure(figsize=(w / dpi, h / dpi), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_facecolor(background)
    ax.imshow(rgb8[..., :3], origin="lower", extent=(0, w, 0, h))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")

    if scalebar:
        _draw_scalebar(ax, w, h, **scalebar)
    if panel_label:
        ax.text(0.03, 0.95, panel_label, transform=ax.transAxes, color="white",
                fontsize=14, fontweight="bold", va="top", ha="left")

    fig.savefig(fname, dpi=dpi, facecolor=background, transparent=False,
                bbox_inches=None, pad_inches=0)
    plt.close(fig)


def _draw_scalebar(ax, w, h, length_px, label, color="white", y_frac=0.06, x_frac=0.05):
    x0 = x_frac * w
    y0 = y_frac * h
    ax.plot([x0, x0 + length_px], [y0, y0], color=color, linewidth=3, solid_capstyle="butt")
    ax.text(x0, y0 + 0.015 * h, label, color=color, fontsize=13, va="bottom", ha="left")


def auto_scalebar(size: float, pixels: int, unit: str = "") -> dict:
    """Pick a round-number scale-bar length (in the same units as `size`) that
    spans roughly 1/4 of the field of view, and convert it to pixels."""
    target = size / 4.0
    if target <= 0:
        return {}
    exponent = np.floor(np.log10(target))
    mantissa = target / 10**exponent
    nice = min([1, 2, 5, 10], key=lambda m: abs(m - mantissa))
    length = nice * 10**exponent
    length_px = pixels * (length / size)
    label = (f"1e{int(exponent)}" if nice == 1 else f"{nice:g}e{int(exponent)}") + (f" {unit}" if unit else "")
    return dict(length_px=length_px, label=label)
