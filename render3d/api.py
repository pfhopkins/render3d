"""render_snapshot(): the one-call convenience wrapper (design doc §7).

Phase 1 scope: 'cloud' and 'shells' styles on the raymarch backend for a
single scalar field. Two-field ('phase'), the splat backend, lines, shells,
and sprites land in Phases 2-3.
"""
from __future__ import annotations

from typing import Optional

import numpy as np

from .snapshot_io import load_particles, ParticleField
from .gridding import grid_field
from . import transfer
from .raymarch import render_volume
from . import output
from . import cmaps


def render_snapshot(source, snum=0, field="Density", ptype=0, style="cloud",
                     center="auto", orientation="edgeon", view_dir=None, up=None,
                     fov=None, pixels=2048, res=384, supersample=2,
                     backend="raymarch", cmap=None, vmin=None, vmax=None,
                     shading=True, ambient=0.35, ao=0.5, fog=0.35,
                     light=(0.3, -0.5, 1.0), background=(0.0, 0.0, 0.0),
                     fname=None, scalebar="auto", panel_label=None,
                     return_scene=False, verbose=True, **kwargs) -> np.ndarray:
    if backend != "raymarch":
        raise NotImplementedError(f"backend='{backend}' is not implemented yet (Phase 1 scope)")
    if style not in transfer.PRESETS:
        raise NotImplementedError(f"style='{style}' is not implemented yet; available: {list(transfer.PRESETS)}")

    pf = load_particles(source, snum=snum, ptype=ptype, fields=[field], center=center,
                         orientation=orientation, view_dir=view_dir, up=up,
                         rcut=(3 * fov if fov else None), verbose=verbose)

    if fov is None:
        fov = 2.0 * np.percentile(np.max(np.abs(pf.pos), axis=1), 90) * 1.5

    cube = grid_field(pf, field, res=res, size=fov, center=(0, 0, 0), verbose=verbose)

    tf_cmap = cmap or cmaps.FIELD_DEFAULT_CMAP.get(field, "inferno")
    tf = transfer.build(style, cube=cube, cmap=tf_cmap, vmin=vmin, vmax=vmax)

    image = render_volume(cube, tf, size=fov, pixels=pixels, supersample=supersample,
                           shading=shading, light_dir=light, ambient=ambient, ao=ao, fog=fog,
                           background=background, verbose=verbose)

    if fname:
        sb = None
        if scalebar == "auto":
            sb = output.auto_scalebar(fov, pixels)
        elif isinstance(scalebar, dict):
            sb = scalebar
        output.save_image(image, fname, scalebar=sb, panel_label=panel_label,
                           background="black" if background == (0, 0, 0) else background)

    if return_scene:
        return image, dict(pf=pf, cube=cube, tf=tf, fov=fov)
    return image
