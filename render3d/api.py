"""render_snapshot(): the one-call convenience wrapper (design doc §7).

Wires together everything the individual modules can now do, past Phase 1's
single-field/raymarch-only scope: backend='raymarch'|'splat', two-field
rendering (color_field=, style='phase'), and volume-weighted TF calibration
when the backend samples particle-level data (splat) rather than a uniform
grid (raymarch) -- see transfer.py's auto_log_range docstring for why that
distinction matters. Lines/shells-as-mesh/sprites/mitsuba stay Phase 3-5
scope (design doc §8); this module's job is to keep pace with what
gridding.py/raymarch.py/splat.py/transfer.py already support, not to add new
backend capability itself.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from meshoid import Meshoid

from .snapshot_io import load_particles, ParticleField
from .gridding import grid_field, _fix_boxsize
from . import transfer
from .raymarch import render_volume
from .splat import render_splat
from . import output
from . import cmaps
from . import fieldlines as _fieldlines
from . import sprites as _sprites

_BACKENDS = ("raymarch", "splat")
_LINE_STYLES = ("lines", "shells+lines")


def _auto_fov(pf: ParticleField) -> float:
    return 2.0 * np.percentile(np.max(np.abs(pf.pos), axis=1), 90) * 1.5


def _build_tf(style, cube, color_cube, cmap, color_cmap, vmin, vmax, color_vmin, color_vmax,
              low_pct, high_pct, color_low_pct, color_high_pct, weights, color_weights, extra):
    """Dispatch to transfer.cloud/shells/two_field with only the kwargs each
    one actually accepts -- two_field's signature (opacity_cube, color_cube,
    opacity_*/color_* percentiles) differs from cloud/shells' (cube, vmin,
    vmax, low_pct, high_pct), so this can't be a single flat kwarg dict."""
    if style == "phase":
        if color_cube is None:
            raise ValueError("style='phase' requires color_field= (default 'Temperature' if unset upstream)")
        kw = dict(opacity_vmin=vmin, opacity_vmax=vmax, color_vmin=color_vmin, color_vmax=color_vmax,
                  opacity_weights=weights, color_weights=color_weights, color_cmap=color_cmap)
        if low_pct is not None:
            kw["opacity_low_pct"] = low_pct
        if high_pct is not None:
            kw["opacity_high_pct"] = high_pct
        if color_low_pct is not None:
            kw["color_low_pct"] = color_low_pct
        if color_high_pct is not None:
            kw["color_high_pct"] = color_high_pct
        kw.update(extra)
        return transfer.two_field(cube, color_cube, **kw)

    kw = dict(vmin=vmin, vmax=vmax, cube=cube, cmap=cmap, weights=weights)
    if low_pct is not None:
        kw["low_pct"] = low_pct
    if high_pct is not None:
        kw["high_pct"] = high_pct
    kw.update(extra)
    return transfer.build(style, **kw)


def render_snapshot(source, snum=0, field="Density", ptype=0, color_field=None, style="cloud",
                     center="auto", orientation="edgeon", view_dir=None, up=None,
                     fov=None, pixels=None, res=384, supersample=2, n_steps=256,
                     backend="raymarch", cmap=None, color_cmap="RdYlBu_r",
                     vmin=None, vmax=None, color_vmin=None, color_vmax=None,
                     low_pct=None, high_pct=None, color_low_pct=None, color_high_pct=None,
                     des_ngb=32, shading=True, ambient=0.35, ao=0.5, fog=0.35,
                     light=(0.3, -0.5, 1.0), background=(0.0, 0.0, 0.0),
                     fname=None, scalebar="auto", panel_label=None,
                     return_scene=False, verbose=True, **tf_kwargs) -> np.ndarray:
    """`pixels=None` (default) picks a backend-appropriate default: 2048 for
    raymarch (cheap once gridded/cached), 512 for splat (every ray sample is
    its own reconstruction query -- see splat.py's cost note; do not blindly
    inherit raymarch's default here). `**tf_kwargs` forwards to the TF
    builder for style-specific knobs (alpha_scale/gamma for 'cloud'/'phase',
    n_layers/width for 'shells') -- see transfer.py.
    """
    if backend not in _BACKENDS:
        raise NotImplementedError(f"backend='{backend}' is not implemented yet; available: {list(_BACKENDS)}")
    if style not in transfer.PRESETS and style not in _LINE_STYLES:
        raise NotImplementedError(f"style='{style}' is not implemented yet; "
                                  f"available: {list(transfer.PRESETS) + list(_LINE_STYLES)}")
    if style == "phase" and color_field is None:
        color_field = "Temperature"

    if style in _LINE_STYLES:
        return _render_lines(source, snum, field, ptype, style, center, orientation, view_dir, up,
                             fov, pixels, res, supersample, backend, cmap, des_ngb,
                             vmin, vmax, low_pct, high_pct, shading, ambient, ao, fog, light, background,
                             fname, scalebar, panel_label, return_scene, verbose, tf_kwargs)

    fields = [field] + ([color_field] if color_field else [])
    pf = load_particles(source, snum=snum, ptype=ptype, fields=fields, center=center,
                         orientation=orientation, view_dir=view_dir, up=up,
                         rcut=(3 * fov if fov else None), verbose=verbose)

    if fov is None:
        fov = _auto_fov(pf)

    tf_cmap = cmap or cmaps.FIELD_DEFAULT_CMAP.get(field, "inferno")

    if backend == "raymarch":
        if pixels is None:
            pixels = 2048

        cube = grid_field(pf, field, res=res, size=fov, center=(0, 0, 0), des_ngb=des_ngb, verbose=verbose)
        color_cube = None
        if color_field:
            color_cube = grid_field(pf, color_field, res=res, size=fov, center=(0, 0, 0),
                                     des_ngb=des_ngb, verbose=verbose)

        tf = _build_tf(style, cube, color_cube, tf_cmap, color_cmap, vmin, vmax, color_vmin, color_vmax,
                       low_pct, high_pct, color_low_pct, color_high_pct,
                       weights=None, color_weights=None, extra=tf_kwargs)

        image = render_volume(cube, tf, size=fov, pixels=pixels, supersample=supersample,
                               shading=shading, light_dir=light, ambient=ambient, ao=ao, fog=fog,
                               background=background, color_cube=color_cube, verbose=verbose)
        scene = dict(pf=pf, cube=cube, color_cube=color_cube, tf=tf, fov=fov)

    else:  # backend == "splat"
        if pixels is None:
            pixels = 512

        boxsize = pf.meta.get("boxsize") if pf.meta.get("periodic") else None
        M = Meshoid(pf.pos, m=pf.mass, des_ngb=des_ngb, boxsize=boxsize)
        _fix_boxsize(M)

        # TF must be calibrated on the SAME quantity that gets reconstructed
        # and sampled (splat.py's "TF/field calibration mismatch" note) and,
        # since this is particle-level data rather than a uniform grid, with
        # per-particle VOLUME weights, not an unweighted percentile -- see
        # transfer.auto_log_range's docstring. GIZMO's resolution increases
        # toward dense regions, so an unweighted percentile over particle
        # values skews toward the densely-sampled center regardless of field.
        weights = transfer.volume_weights(pf.mass, M.density)
        f_calib = M.density if field == "Density" else pf[field]
        color_calib = None
        if color_field:
            color_calib = M.density if color_field == "Density" else pf[color_field]

        tf = _build_tf(style, f_calib, color_calib, tf_cmap, color_cmap, vmin, vmax, color_vmin, color_vmax,
                       low_pct, high_pct, color_low_pct, color_high_pct,
                       weights=weights, color_weights=weights, extra=tf_kwargs)

        image = render_splat(pf, field, tf, size=fov, pixels=pixels, n_steps=n_steps, des_ngb=des_ngb,
                             shading=shading, light_dir=light, ambient=ambient, fog=fog,
                             background=background, color_field=color_field,
                             meshoid_instance=M, verbose=verbose)
        scene = dict(pf=pf, meshoid=M, tf=tf, fov=fov)

    if fname:
        sb = None
        if scalebar == "auto":
            sb = output.auto_scalebar(fov, pixels, unit="AU")
        elif isinstance(scalebar, dict):
            sb = scalebar
        label = panel_label if panel_label is not None else output.build_panel_label(
            field=field, style=style, color_field=color_field, orientation=orientation,
            fov=fov, unit="AU", backend=backend)
        output.save_image(image, fname, scalebar=sb, panel_label=label,
                           background="black" if background == (0, 0, 0) else background)

    if return_scene:
        return image, scene
    return image


def _render_lines(source, snum, field, ptype, style, center, orientation, view_dir, up,
                  fov, pixels, res, supersample, backend, cmap, des_ngb,
                  vmin, vmax, low_pct, high_pct, shading, ambient, ao, fog, light, background,
                  fname, scalebar, panel_label, return_scene, verbose, tf_kwargs):
    """style='lines' / 'shells+lines' (design doc §7 table): `field` is a
    VECTOR field name (e.g. 'MagneticField'), traced as streamlines and
    voxelized into an emission cube (fieldlines.py) composited alongside a
    scalar backdrop in the SAME raymarch pass, so occlusion between the
    tangle and the backdrop is correct. 'lines': faint Density-style cloud
    backdrop (or `backdrop_field=` override). 'shells+lines': |field| shells
    backdrop instead (the design table's #27-style layered composite) -- no
    separate backdrop field needed since it's the traced field's own
    magnitude. Raymarch-only: lines/sprites voxelize into a shared cube,
    which the splat backend has no equivalent of (design doc §4.1's
    "occlusion mutually correct" compositing is specifically a raymarch-cube
    property).

    tf_kwargs recognized here (popped, not forwarded further):
    backdrop_field (str, 'lines' only, default 'Density'), backdrop_alpha_scale
    (float, 'lines' only, default transfer.glow's -- keeps the backdrop faint
    so the lines read as the subject, not the gas), sprite_ptype (int,
    optional -- voxelize this ptype's positions as emissive sprites into the
    same cube, luminosity from mass), line_* (any fieldlines.render_fieldlines
    kwarg, e.g. line_n_lines, line_radius_cells, line_cmap, line_emissive),
    plus whatever's left over is forwarded to the backdrop TF builder
    (shells' n_layers/width, etc).
    """
    if backend != "raymarch":
        raise NotImplementedError(f"style='{style}' is raymarch-only (field lines/sprites voxelize into "
                                  f"the shared cube backend -- see this function's docstring); got backend='{backend}'")
    if pixels is None:
        pixels = 2048

    backdrop_field = tf_kwargs.pop("backdrop_field", "Density")
    # Dimmer than glow()'s own general-purpose default (0.08): here the
    # backdrop's whole job is to stay a faint contextual glow BEHIND the
    # traced lines, not compete with them for attention -- found by direct
    # visual comparison (Phil, 2026-07-31: lines "blur into the background
    # colors" at glow's own default). Only applies to style='lines' (the
    # style='shells+lines' branch builds its backdrop via transfer.shells,
    # which doesn't take this parameter).
    backdrop_alpha_scale = tf_kwargs.pop("backdrop_alpha_scale", 0.045)
    sprite_ptype = tf_kwargs.pop("sprite_ptype", None)
    line_kwargs = {k[len("line_"):]: tf_kwargs.pop(k) for k in list(tf_kwargs) if k.startswith("line_")}

    load_fields = [field, backdrop_field] if style == "lines" else [field, f"{field}.mag"]
    pf = load_particles(source, snum=snum, ptype=ptype, fields=load_fields, center=center,
                         orientation=orientation, view_dir=view_dir, up=up,
                         rcut=(3 * fov if fov else None), verbose=verbose)
    if fov is None:
        fov = _auto_fov(pf)

    boxsize = pf.meta.get("boxsize") if pf.meta.get("periodic") else None
    M = Meshoid(pf.pos, m=pf.mass, des_ngb=des_ngb, boxsize=boxsize)
    _fix_boxsize(M)

    emission_rgb, emission_sigma = _fieldlines.render_fieldlines(
        pf, field, size=fov, res=res, des_ngb=des_ngb, meshoid_instance=M, verbose=verbose, **line_kwargs)

    if sprite_ptype is not None:
        spf = load_particles(source, snum=snum, ptype=sprite_ptype, fields=[], center=center,
                             orientation=orientation, view_dir=view_dir, up=up,
                             rcut=(3 * fov if fov else None), verbose=verbose)
        srgb, ssigma = _sprites.voxelize_sprites(spf.pos, size=fov, res=res, luminosity=spf.mass)
        emission_rgb, emission_sigma = _sprites.combine_emission((emission_rgb, emission_sigma), (srgb, ssigma))

    if style == "lines":
        backdrop_cube = grid_field(pf, backdrop_field, res=res, size=fov, center=(0, 0, 0),
                                   des_ngb=des_ngb, verbose=verbose)
        backdrop_cmap = cmap or cmaps.FIELD_DEFAULT_CMAP.get(backdrop_field, "inferno")
        glow_kw = dict(cube=backdrop_cube, cmap=backdrop_cmap, vmin=vmin, vmax=vmax,
                      low_pct=low_pct if low_pct is not None else 50.0,
                      high_pct=high_pct if high_pct is not None else 99.9, **tf_kwargs)
        if backdrop_alpha_scale is not None:
            glow_kw["alpha_scale"] = backdrop_alpha_scale
        backdrop_tf = transfer.glow(**glow_kw)
    else:  # 'shells+lines'
        backdrop_cube = grid_field(pf, f"{field}.mag", res=res, size=fov, center=(0, 0, 0),
                                   des_ngb=des_ngb, verbose=verbose)
        backdrop_cmap = cmap or "viridis"
        backdrop_tf = transfer.shells(cube=backdrop_cube, cmap=backdrop_cmap, vmin=vmin, vmax=vmax,
                                      low_pct=low_pct if low_pct is not None else 50.0,
                                      high_pct=high_pct if high_pct is not None else 99.9, **tf_kwargs)

    image = render_volume(backdrop_cube, backdrop_tf, size=fov, pixels=pixels, supersample=supersample,
                          shading=shading, light_dir=light, ambient=ambient, ao=ao, fog=fog,
                          background=background, emission_cube=emission_rgb,
                          emission_sigma_cube=emission_sigma, verbose=verbose)

    if fname:
        sb = None
        if scalebar == "auto":
            sb = output.auto_scalebar(fov, pixels, unit="AU")
        elif isinstance(scalebar, dict):
            sb = scalebar
        label = panel_label if panel_label is not None else output.build_panel_label(
            field=field, style=style, orientation=orientation, fov=fov, unit="AU", backend=backend)
        output.save_image(image, fname, scalebar=sb, panel_label=label,
                          background="black" if background == (0, 0, 0) else background)

    if return_scene:
        return image, dict(pf=pf, cube=backdrop_cube, tf=backdrop_tf,
                           emission_rgb=emission_rgb, emission_sigma=emission_sigma, fov=fov)
    return image
