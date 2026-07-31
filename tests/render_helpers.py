"""Shared helpers for render3d experiment scripts: archive prior gallery
images before writing new ones (so progress across iterations stays
comparable), and render edge-on/face-on pairs in one call since both are
cheap once the field is cached per orientation.

[PHIL, 2026-07-30]: always stash old images into tests/gallery/archive/NNN_label/
before generating new ones; always generate edge-on + face-on together when
it's cheap to do so.
"""
from __future__ import annotations

import os
import shutil
from typing import Optional

GALLERY = os.path.join(os.path.dirname(__file__), "gallery")
ARCHIVE = os.path.join(GALLERY, "archive")


def archive_gallery(label: str = "session") -> Optional[str]:
    """Move every image currently in tests/gallery/ into a fresh numbered
    subdirectory under tests/gallery/archive/, so the next batch of renders
    doesn't overwrite what's there. No-op if the gallery is empty."""
    if not os.path.isdir(GALLERY):
        return None
    files = [f for f in os.listdir(GALLERY) if f.lower().endswith((".png", ".jpg", ".jpeg"))]
    if not files:
        return None
    os.makedirs(ARCHIVE, exist_ok=True)
    existing = [d for d in os.listdir(ARCHIVE) if d[:3].isdigit()]
    n = len(existing) + 1
    dest = os.path.join(ARCHIVE, f"{n:03d}_{label}")
    os.makedirs(dest, exist_ok=True)
    for f in files:
        shutil.move(os.path.join(GALLERY, f), os.path.join(dest, f))
    return dest


def render_pair(snapshot, field, style, fov, res=512, pixels=1024, ptype=0,
                rcut_factor=3, prefix="render", backend="raymarch", verbose=True,
                center="auto", **tf_kwargs):
    """Render both edge-on and face-on views of `field` at the same FOV,
    reusing the same cache mechanism grid_field already has (each
    orientation grids once; re-running the same call is free).

    `res=512` [changed 2026-07-31 from 256, PERMANENT FIX -- see api.py's
    render_snapshot docstring for the full res=384->512 story]: res=256 was
    this helper's own separate, even-lower-than-api.py's-old-384-default
    value, and every gallery image generated via render_pair (i.e. most of
    this project's own test/exploration images, including all of the "item5
    new snapshot" renders Phil reviewed and called "blob"/smooth/structure-
    less) was built at this severely under-resolved cube size. Confirmed
    directly: bumping to res=512 on forgedinfire_midres at fov=5000 AU turns
    a smooth blobby spiral into one with genuine resolved filamentary/braided
    substructure -- the SAME underlying reconstruction, just no longer
    discarded by an overly coarse output grid before it reaches the transfer
    function."""
    from render3d import load_particles, grid_field
    from render3d import transfer, output
    from render3d.raymarch import render_volume

    os.makedirs(GALLERY, exist_ok=True)
    results = {}
    for orient in ("edgeon", "faceon"):
        pf = load_particles(snapshot, ptype=ptype, fields=[field], center=center,
                            orientation=orient, rcut=rcut_factor * fov, verbose=verbose)
        cube = grid_field(pf, field, res=res, size=fov, center=(0, 0, 0), verbose=verbose)
        tf = transfer.build(style, cube=cube, **tf_kwargs)
        img = render_volume(cube, tf, size=fov, pixels=pixels, supersample=2, verbose=False)
        sb = output.auto_scalebar(fov, pixels, unit="AU")
        fname = os.path.join(GALLERY, f"{prefix}_{orient}.png")
        output.save_image(img, fname, scalebar=sb,
                          panel_label=f"{field}, {style} ({orient}, fov={fov:g} AU)")
        results[orient] = img
        if verbose:
            print(f"saved {fname}")
    return results
