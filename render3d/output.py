"""Stretch a float RGBA render to a saveable image, with zoompic-style annotation.

Design doc §5.10: arcsinh stretch by default (mirrors pfh_python's
make_threeband_image_process_bandmaps band-scaling behavior), matplotlib
annotation laid on top of the array (never baked into the render itself).
"""
from __future__ import annotations

import os
from typing import Optional

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patheffects as path_effects

# A dark stroke around white label text keeps it legible regardless of what's
# under it -- found necessary once the mitsuba backend's bright ambient-sky
# background made plain white text nearly invisible (Phil, 2026-07-31: caught
# from an intermediate/archived render, not the final one -- exactly why
# saving iteration images along the way matters). Barely visible against the
# raymarch/splat convention's black background, so safe as a universal default.
_TEXT_OUTLINE = [path_effects.withStroke(linewidth=2.5, foreground="black")]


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
               background: str = "black", dpi: int = 200, also_save_plain: bool = True,
               plain_suffix: str = "_plain", beta: float = 5.0,
               auto_percentile: float = 99.5):
    """Save a float RGBA render array to `fname` (PNG/JPG/PDF), with an
    optional zoompic-style scale bar and panel label drawn on top.

    `also_save_plain=True` (default): whenever `scalebar`/`panel_label` add
    any overlay, ALSO save a bare version (same stretch/exposure, no text/bar)
    at `fname` with `plain_suffix` inserted before the extension (e.g.
    'foo.png' -> 'foo_plain.png') -- essentially free (reuses the already-
    stretched array, no second matplotlib figure) [Phil, 2026-07-31]: PNGs
    have no vector layer a user can strip labels from later the way a PDF's
    would, so there needs to always be a labels-free option available, not
    just the annotated one.

    Text rendering is scoped to `text.usetex=False` regardless of the
    caller's global matplotlib rcParams [found 2026-07-31]: this machine's
    matplotlibrc sets `text.usetex=True`/`font.family=serif` (Phil's
    preferred style for hand-authored publication figures), but running
    arbitrary dynamic strings (field names, orientation labels, etc.)
    through a real LaTeX compiler is fragile -- an unescaped '|' in a
    panel_label like 'MagneticField.mag shells' silently garbled into
    em-dashes ('|B| shells' -> '--B-- shells') instead of erroring, which is
    worse than the fragility itself. `mathtext.fontset='cm'` keeps a
    LaTeX-like serif/italic look for math text without needing a LaTeX
    install, so the rendered style still reads close to the zoompic
    reference figures this annotation is modeled on. `savefig.bbox` is ALSO
    globally 'tight' on this machine, which silently grows the saved canvas
    to fit any text overflowing the image bounds (the "huge black space to
    the right" bug, Phil 2026-07-31, reported directly from opening a
    rendered PNG) -- forced back to 'standard' here so the saved image is
    always exactly (w,h) pixels; label font sizes below are chosen to
    actually fit within that width for a typical label, not just avoid the
    canvas-growing symptom."""
    rgb8 = stretch_to_uint8(image, mode=mode, scale=scale, beta=beta,
                            auto_percentile=auto_percentile)
    h, w = rgb8.shape[:2]

    if also_save_plain and (scalebar or panel_label):
        plain_fname = _insert_suffix(fname, plain_suffix)
        plt.imsave(plain_fname, rgb8[..., :3])

    with matplotlib.rc_context({"text.usetex": False, "font.family": "sans-serif",
                                "mathtext.fontset": "cm", "savefig.bbox": "standard"}):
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
            # Scale font size with both figure width and label length so long
            # titles never clip at the right edge of the canvas.
            fs_w = max(6.5, min(11.0, (w / dpi) * 2.6))
            len_scale = min(1.0, 42.0 / max(len(panel_label), 1))
            fs = max(5.5, fs_w * len_scale)
            ax.text(0.03, 0.96, panel_label, transform=ax.transAxes, color="white",
                    fontsize=fs, fontweight="bold", va="top", ha="left", clip_on=True,
                    path_effects=_TEXT_OUTLINE)

        # bbox_inches=None (not 'tight') -- explicitly defers to the rcParam
        # override above rather than matplotlib's own bbox_inches=None default
        # semantics, which is also "defer to rcParams['savefig.bbox']" but
        # worth being explicit about given that rcParam is what caused the bug.
        fig.savefig(fname, dpi=dpi, facecolor=background, transparent=False,
                    bbox_inches=None, pad_inches=0)
        plt.close(fig)


def _insert_suffix(fname: str, suffix: str) -> str:
    stem, ext = os.path.splitext(fname)
    return f"{stem}{suffix}{ext}"


def _draw_scalebar(ax, w, h, length_px, label, color="white", y_frac=0.06, x_frac=0.05):
    """Zoompic-style: a solid filled bar (not a thin ruled line -- matched
    against the actual reference figures, `zoompics_tiled.jpg`), no
    end-cap ticks, label directly above the bar's left edge."""
    x0 = x_frac * w
    y0 = y_frac * h
    bar_h = 0.008 * h
    ax.add_patch(plt.Rectangle((x0, y0), length_px, bar_h, facecolor=color, linewidth=1.2,
                               edgecolor="black" if color != "black" else "white"))
    fs_sb = max(7.0, min(11.0, (w / 200.0) * 2.8))
    ax.text(x0, y0 + bar_h + 0.008 * h, label, color=color, fontsize=fs_sb, va="bottom", ha="left", clip_on=True,
           path_effects=_TEXT_OUTLINE)


def build_panel_label(field: Optional[str] = None, style: Optional[str] = None,
                      color_field: Optional[str] = None, orientation=None,
                      fov: Optional[float] = None, unit: str = "", backend: Optional[str] = None) -> str:
    """Assemble a terse, coherent panel label from render parameters --
    zoompic-caption style ('Circumgalactic Medium', not a debug dump of
    every kwarg). Used as the default `panel_label` by api.py's
    render_snapshot when the caller doesn't supply one, so out-of-the-box
    renders (design doc D8's "zero-argument call looks decent" bar) get a
    sensible label instead of none -- and so ad hoc test/experiment scripts
    don't each invent their own inconsistent one-off label format (mixing in
    debug params like pixel counts or n_lines, using literal '|B|' pipes
    that read oddly, etc. -- all things found across this session's own
    scratch renders before this helper existed)."""
    parts = []
    if field:
        parts.append(f"{field} x {color_field}" if color_field else field)
    if style:
        parts.append(style)
    label = ", ".join(parts) if parts else ""

    detail = []
    if orientation is not None:
        detail.append(orientation if isinstance(orientation, str) else "custom view")
    if fov is not None:
        detail.append(f"fov={fov:g}" + (f" {unit}" if unit else ""))
    if backend and backend != "raymarch":
        detail.append(backend)
    if detail:
        label += " (" + ", ".join(detail) + ")"
    return label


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
