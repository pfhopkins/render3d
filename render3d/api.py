"""render_snapshot(): the one-call convenience wrapper (design doc §7).

Wires together backend='raymarch'|'splat'|'mitsuba', two-field rendering
(color_field=, style='phase'), volume-weighted TF calibration for
particle-level backends (splat), field lines (style='lines'/'shells+lines'),
and mitsuba's lighting/mesh-shell options. This module's job is to keep pace
with what gridding.py/raymarch.py/splat.py/transfer.py/mitsuba_backend.py
already support, not to add new backend capability itself.

================================================================
STARTING POINTS -- runnable one-liners, technically verified working
================================================================
These are technically-working parameter combinations, checked directly
(regression suite + visual inspection that the intended structure is
actually present, not an artifact) -- NOT a claim that any of them is the
final "correct-looking" image for a given snapshot. Aesthetic tuning from
here (which colormap, how bright, how many shells, how separated) is
explicitly Phil's call, not something to keep iterating on via Claude --
the parameters below are exactly the knobs to hand-tune yourself, in a
plain Python REPL or script, no AI harness needed. Every TF-style-specific
keyword (n_layers, width, alpha_scale, gamma, level_gamma, level_range,
low_pct, high_pct, ...) is a real, independently tunable parameter -- see
transfer.py's cloud()/shells()/two_field() docstrings for what each one
does before guessing at values.

1. Basic density render, any GIZMO-family snapshot, zero tuning::

    from render3d import render_snapshot
    render_snapshot("/path/to/snapshot.hdf5", field="Density", style="cloud",
                     orientation="edgeon", fname="out.png")

2. Nested translucent density shells (style='shells') -- as of 2026-08-01,
   `low_pct`/`high_pct` default to (50.0, 99.995) and each layer's own
   opacity scales with its density level (level_gamma=2.0) rather than one
   flat opacity for every layer -- see transfer.py:shells()'s docstring for
   the two wrong turns that led here before landing on this default. If the
   render still doesn't separate into distinct shells the way you want
   (e.g. reads as one solid blob instead of a few well-separated colored
   layers), the knobs to hand-tune are `n_layers` (more/fewer shells),
   `width` (how narrow/sharp each shell boundary is -- smaller is crisper),
   and `level_gamma`/`level_range` (how steeply opacity ramps with density,
   and what fraction of [vmin,vmax] the layers span). Example, forgedinfire
   at a disk-scale FOV::

    render_snapshot(SNAP, field="Density", style="shells", orientation="faceon",
                     fov=5000.0, res=256, pixels=512,
                     fname="shells.png")
    # to tune: add n_layers=8, width=0.01, level_gamma=1.0, etc. and re-run --
    # cheap once the cube is cached (repeat calls with the same
    # snapshot/field/fov/res/center/orientation hit the disk cube cache).

2a. Same style, raising `low_pct` further and using more/narrower layers --
    matched directly (side-by-side, not from memory) against the specific
    render Phil called out as looking genuinely good in an earlier session
    (`tests/gallery/archive/020_item2_item3_verification_done/
    item3_shells_fov5000_faceon_plain.png`): fine-threaded nested-contour
    texture with a dark, internally-structured core (NOT a single flat
    bright blob -- a first attempt at just raising low_pct alone produced
    exactly that flat-blob failure, fixed by ALSO widening `high_pct`
    enough that the innermost cells don't all clip to one top-of-range
    color, and lowering `alpha_scale`/adding more, narrower layers so nested
    structure stays visible in the dense interior instead of saturating)::

    render_snapshot(SNAP, field="Density", style="shells", orientation="faceon",
                     fov=5000.0, res=256, pixels=768, low_pct=97.5, high_pct=99.995,
                     level_gamma=1.0, alpha_scale=0.02, n_layers=8, width=0.015,
                     fname="shells_highpct.png")
    # `pixels=768` matters here too -- this is a genuinely denser/finer-grained
    # look than 2's pixels=512, not just a percentile difference.

3. Idealized test-problem snapshots (sedov, sbcluster, ...) -- these often
   have a large near-uniform AMBIENT background filling most of the box
   (verified directly on sedov: density is flat to <0.01 dex from the 30th
   to 95th percentile -- that's the real unshocked medium, not noise), so
   the SAME percentile that works for a turbulent zoom snapshot can land
   right in that flat plateau and trace numerical noise instead of real
   structure. Check the field's own percentile ladder first (see
   transfer.py's `auto_log_range`) rather than assuming a default::

    render_snapshot(SEDOV, field="Density", style="shells", orientation=(30,45,0),
                     fov=6.0, res=192, pixels=512,
                     fname="sedov_shells.png")
    # if fov is comparable to the snapshot's own bounded extent from an
    # oblique angle, watch for gridding.py's corner-extrapolation warning
    # (fixed 2026-08-01 via reconstruct.py's vacuum cutoff, but shrinking
    # fov or using an axis-aligned orientation is the other way to avoid it).

4. Mitsuba, a genuinely lit (not self-emissive) scattering medium plus a
   real light source -- **Phil-CONFIRMED good, 2026-08-01** ("GREAT... close
   enough to lock those as the 'good' demo parameters"), matched one
   parameter at a time against the actual reference file
   (`tests/gallery/archive/012_pre_axis_fix_MISALIGNED/
   texture_B_low_albedo_harder_plain.png` -- NOT `lighting_B_central_source`,
   an earlier session's wrong-file guess that was explicitly corrected).
   Two real, non-obvious things made the difference, beyond just
   `albedo_scale=0.3` (the one knob the filename itself documents):
   (a) `ambient_radiance=1.0` -- current code's real default is 0.0 (a
   deliberate, correct fix elsewhere: unconditional ambient fill washes out
   true empty space), but that means a "no lighting args" mitsuba call is
   literally BLACK -- there is no self-emission in this medium (see
   mitsuba_backend.py's module docstring) and nothing else was illuminating
   it. `ambient_radiance=1.0` is not a stray tuning value, it's the minimum
   needed for the scene to be lit at all with this preset; (b)
   `sigma_scale=0.4` -- default (1.0) opacity integrated over this cloud's
   full physical depth was too optically thick: dense INTERIOR structure
   was correctly lit but invisible, buried under a diffuse outer envelope
   that alone accumulated enough optical depth to read as opaque. Lowering
   sigma_scale (not albedo_scale, not the TF's own low_pct/gamma -- those
   were tried first and didn't fix it) let light reach through the envelope
   into the interior. `cmap="hot"` (matplotlib's actual built-in black/red/
   yellow/white ramp) matters too -- `inferno`'s dark-purple low end doesn't
   match this reference at all, and neither does either vendored Hopkins
   `heat_*` map (tried and rejected first, per Phil: "the red one also
   clearly used a map like 'hot' in the original... if we're trying to
   reproduce, use the one we used before")::

    render_snapshot(SNAP, field="Density", style="cloud", backend="mitsuba",
                     orientation="edgeon", fov=5000.0, res=128, pixels=512,
                     central_source_radiance=2000.0, central_source_radius=100.0,
                     ambient_radiance=1.0, albedo_scale=0.3, sigma_scale=0.4,
                     cmap="hot", spp=64, fname="mitsuba_central_source.png")
    # other lighting options: directional_irradiance=, particle_light_n=
    # (embed a weighted subsample of gas particles as small lights),
    # envmap_path= (HDRI backdrop) -- see mitsuba_backend.py.

4a. Same setup, `phase_g=0.85` (forward-scattering anisotropy) on top --
    another Phil-praised combination from an earlier session ("by far the
    most dramatic result -- much darker background, tightly concentrated
    glowing core, strong point highlights... more '3D-popping'"), matched
    directly against `tests/gallery/archive/012_pre_axis_fix_MISALIGNED/
    texture_C_forward_scatter_plain.png`::

    render_snapshot(SNAP, field="Density", style="cloud", backend="mitsuba",
                     orientation="edgeon", fov=5000.0, res=128, pixels=512,
                     central_source_radiance=2000.0, central_source_radius=100.0,
                     ambient_radiance=1.0, phase_g=0.85, spp=64,
                     fname="mitsuba_forward_scatter.png")
    # albedo_scale= (push toward absorption vs. multi-scattering) and
    # max_depth= (fewer bounces = sharper) are the other texture knobs from
    # the same round -- see mitsuba_backend.py.

4b. Mitsuba `style='phase'` (two-field: opacity from Density, hue from
    Temperature) -- **Phil-CONFIRMED good, 2026-08-01**, matched against
    `tests/gallery/archive/011_mitsuba_unreadable_labels/
    phase5_mitsuba_phase.png`. Same root cause as example 4's initial black
    render: with NO light source at all (current `ambient_radiance` default
    is 0.0, and this medium has no self-emission -- see mitsuba_backend.py's
    module docstring), the image is literally black, not just dim.
    `ambient_radiance=1.0` alone (no `sigma_scale`/`albedo_scale` needed
    here -- Phil explicitly preferred the un-thinned version for THIS style,
    unlike example 4's `style='cloud'` case) reproduces the reference's
    navy-blue puffy cloud texture and warm-white background closely. The
    two_field TF's default `color_cmap='RdYlBu_r'` was already right --
    Phil: "the colormap for the blue temp/phase clouds look good," no
    change needed there::

    render_snapshot(SNAP, field="Density", color_field="Temperature", style="phase",
                     backend="mitsuba", orientation="edgeon", fov=7000.0,
                     ambient_radiance=1.0, fname="mitsuba_phase.png")
    # fov=7000 (vs. the reference's possibly-wider framing, not fully
    # matched -- Phil: "good, move on") shows the full cloud with a little
    # headroom; res/pixels/spp left at render_snapshot's own defaults.

5. Real solid/translucent isosurface mesh (mitsuba only -- genuinely
   different from style='shells', which is a TF trick, not geometry; see
   shells.py's module docstring). A single HIGH-threshold translucent shell
   is a Phil-praised way to isolate just the densest clumps without the
   diffuse envelope cluttering the view ("a clean, legible way to show just
   the densest clumps"). Matched against `tests/gallery/archive/
   014_fov_scout_and_pre_disk_iteration/wrap_C_highthresh_translucent_plain.png`
   -- a first attempt (tan/beige color, one big connected translucent mass
   filling the frame) looked NOTHING like that reference (deep saturated
   red, several separated rounded lobes with visible gaps and 3D shading,
   compact in frame); closer after raising `mesh_shell_level_pct` well
   past 95 (95 alone still traces a single connected surface -- only a
   higher, more selective threshold isolates individual dense clumps into
   separate lobes), shrinking `fov`, and switching to a deep red
   `mesh_shell_color`. Still not a pixel-perfect match (the reference's
   lobes are more distinctly separated) -- a real, closer starting point
   to keep tuning from, not a final answer::

    render_snapshot(SNAP, field="Density", backend="mitsuba", style="cloud",
                     orientation="faceon", fov=1200.0, res=128, pixels=512,
                     mesh_shell_field=True, mesh_shell_level_pct=99.3,
                     mesh_shell_opacity=0.9, mesh_shell_color=(0.9, 0.15, 0.05),
                     mesh_shell_emissive=0.3, sigma_scale=0.02,
                     directional_irradiance=6.0, spp=48,
                     fname="mesh_shell.png")
    # mesh_shell_n_layers>1 + mesh_shell_level_pcts=(60,80,95) gives nested
    # shells instead of one surface. sigma_scale<1 suppresses the
    # volumetric backdrop so the mesh itself is the dominant subject.

6. Field lines (vector field, e.g. MagneticField), traced and voxelized
   over a faint density backdrop::

    render_snapshot(SNAP, field="MagneticField", style="lines", orientation="edgeon",
                     fov=5000.0, res=192, pixels=512,
                     fname="lines.png")
    # n_lines=, radius_cells=, seed=('density_weighted'|'disk'|'sphere') are
    # the tuning knobs (fieldlines.py) -- defaults were tuned for one
    # snapshot's res/scale and may need adjusting for another.
================================================================
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from meshoid import Meshoid

from .snapshot_io import load_particles, ParticleField
from .gridding import grid_field, _fix_boxsize
from . import transfer
from .raymarch import render_volume, render_volume_lit
from .splat import render_splat
from . import output
from . import cmaps
from . import styles as _styles
from . import fieldlines as _fieldlines
from . import sprites as _sprites

_BACKENDS = ("raymarch", "splat", "mitsuba")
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


def _pop_mitsuba_lighting_kwargs(tf_kwargs):
    """Shared by render_snapshot's mitsuba branch and _render_lines so both
    recognize the SAME lighting/texture kwarg names (design doc §5.9's
    composable light sources -- see mitsuba_backend.py's module docstring)
    rather than each inventing/duplicating its own subset."""
    kw = {}
    kw["spp"] = tf_kwargs.pop("spp", 128)
    kw["sigma_scale"] = tf_kwargs.pop("sigma_scale", 1.0)
    kw["albedo_scale"] = tf_kwargs.pop("albedo_scale", 1.0)
    kw["phase_g"] = tf_kwargs.pop("phase_g", 0.0)
    kw["max_depth"] = tf_kwargs.pop("max_depth", 16)
    # ambient_radiance default is 0.0, not a visible fill light -- 'constant'
    # is an INFINITE emitter that paints the whole background at this value,
    # not just illuminating structure (found from a real background/exposure
    # bug, Phil 2026-07-31). Use directional_irradiance for illumination that
    # doesn't flat-paint empty space, or a low ambient_radiance deliberately.
    kw["ambient_radiance"] = tf_kwargs.pop("ambient_radiance", 0.0)
    kw["ambient_color"] = tf_kwargs.pop("ambient_color", (1.0, 1.0, 1.0))
    kw["directional_irradiance"] = tf_kwargs.pop("directional_irradiance", None)
    kw["directional_dir"] = tf_kwargs.pop("directional_dir", (0.3, -0.5, 1.0))
    kw["directional_color"] = tf_kwargs.pop("directional_color", (1.0, 1.0, 1.0))
    kw["rim_irradiance"] = tf_kwargs.pop("rim_irradiance", None)
    kw["rim_dir"] = tf_kwargs.pop("rim_dir", (-0.4, 0.5, -0.8))
    kw["rim_color"] = tf_kwargs.pop("rim_color", (0.75, 0.85, 1.0))
    kw["firefly_clamp"] = tf_kwargs.pop("firefly_clamp", None)
    kw["envmap_path"] = tf_kwargs.pop("envmap_path", None)
    kw["envmap_scale"] = tf_kwargs.pop("envmap_scale", 1.0)
    kw["mitsuba_variant"] = tf_kwargs.pop("mitsuba_variant", "llvm_ad_rgb")
    # central bright source: physically motivated for an accreting-BH snapshot.
    kw["central_source_radiance"] = tf_kwargs.pop("central_source_radiance", None)
    kw["central_source_pos"] = tf_kwargs.pop("central_source_pos", (0.0, 0.0, 0.0))
    kw["central_source_radius"] = tf_kwargs.pop("central_source_radius", None)
    kw["central_source_color"] = tf_kwargs.pop("central_source_color", (1.0, 0.9, 0.7))
    # star/BH ptype sprites -- a whole ptype, no subsampling.
    kw["sprite_ptype"] = tf_kwargs.pop("sprite_ptype", None)
    kw["star_scale"] = tf_kwargs.pop("star_scale", 5.0)
    kw["star_color"] = tf_kwargs.pop("star_color", (1.0, 0.95, 0.8))
    kw["star_radius"] = tf_kwargs.pop("star_radius", None)
    # gas-particle-swarm fake-emission lights: weighted subsample, weight from
    # a named field -- 'Masses' (default) or e.g. 'PhotonEnergy' (RHD snapshots).
    kw["particle_light_n"] = tf_kwargs.pop("particle_light_n", 0)
    kw["particle_weight_field"] = tf_kwargs.pop("particle_weight_field", "Masses")
    kw["particle_radius"] = tf_kwargs.pop("particle_radius", None)
    kw["particle_color"] = tf_kwargs.pop("particle_color", (1.0, 0.8, 0.5))
    kw["particle_scale"] = tf_kwargs.pop("particle_scale", 2.0)
    # marching-cubes shell mesh (design doc §5.5/§5.9); mesh_shell_field
    # (which fields is gridded) is popped separately by the caller since
    # resolving it needs a grid_field() call, not just a passthrough value.
    kw["mesh_shell_color"] = tf_kwargs.pop("mesh_shell_color", (1.0, 1.0, 1.0))
    kw["mesh_shell_emissive"] = tf_kwargs.pop("mesh_shell_emissive", None)
    kw["mesh_shell_bsdf"] = tf_kwargs.pop("mesh_shell_bsdf", None)
    kw["mesh_shell_level"] = tf_kwargs.pop("mesh_shell_level", None)
    kw["mesh_shell_level_pct"] = tf_kwargs.pop("mesh_shell_level_pct", 90.0)
    kw["mesh_shell_log_space"] = tf_kwargs.pop("mesh_shell_log_space", None)
    kw["mesh_shell_obj_path"] = tf_kwargs.pop("mesh_shell_obj_path", None)
    kw["mesh_shell_opacity"] = tf_kwargs.pop("mesh_shell_opacity", 1.0)
    kw["mesh_shell_n_layers"] = tf_kwargs.pop("mesh_shell_n_layers", 1)
    kw["mesh_shell_level_pcts"] = tf_kwargs.pop("mesh_shell_level_pcts", (60.0, 80.0, 95.0))
    kw["mesh_shell_obj_dir"] = tf_kwargs.pop("mesh_shell_obj_dir", None)
    return kw


def _load_mitsuba_star_and_particle_lights(source, snum, ptype, center, orientation, view_dir, up, fov,
                                           pf, sprite_ptype, particle_light_n, particle_weight_field, verbose):
    """Shared by render_snapshot's mitsuba branch and _render_lines: resolve
    `sprite_ptype=`/`particle_light_n=` into actual (pos, weight) arrays for
    mitsuba_backend.render_mitsuba's star_pos/particle_pos params."""
    star_pos = star_lum = None
    if sprite_ptype is not None:
        spf = load_particles(source, snum=snum, ptype=sprite_ptype, fields=[], center=center,
                             orientation=orientation, view_dir=view_dir, up=up,
                             rcut=(3 * fov if fov else None), verbose=verbose)
        star_pos, star_lum = spf.pos, spf.mass

    particle_pos = particle_weight = None
    if particle_light_n > 0:
        from .mitsuba_backend import sum_rhd_bands
        if particle_weight_field == "Masses":
            pw = pf.mass
        elif particle_weight_field in pf:
            pw = pf[particle_weight_field]
        else:
            # Not already loaded -- a small extra snapshot read for this one
            # field, same ptype, only when the caller asks for a non-default
            # weight (e.g. 'PhotonEnergy' on an RHD snapshot).
            wpf = load_particles(source, snum=snum, ptype=ptype, fields=[particle_weight_field],
                                 center=center, orientation=orientation, view_dir=view_dir, up=up,
                                 rcut=(3 * fov if fov else None), verbose=False)
            pw = wpf[particle_weight_field]
        particle_pos, particle_weight = pf.pos, sum_rhd_bands(pw)
    return star_pos, star_lum, particle_pos, particle_weight


def _apply_tilt(pf: ParticleField, tilt_deg: float) -> ParticleField:
    """Apply an additional pitch rotation around the horizontal x-axis (in degrees)
    so oblique views (e.g. tilt_deg=24.0) grid directly without post-grid blur."""
    if not tilt_deg or abs(float(tilt_deg)) < 1.0e-6:
        return pf
    th = np.deg2rad(float(tilt_deg))
    c, s = float(np.cos(th)), float(np.sin(th))
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)
    new_pos = (pf.pos @ Rx.T).astype(pf.pos.dtype)
    new_fields = {
        k: ((v @ Rx.T).astype(v.dtype) if isinstance(v, np.ndarray) and v.ndim == 2 and v.shape[1] == 3 else v)
        for k, v in pf.fields.items()
    }
    new_meta = dict(pf.meta)
    if "rotation" in new_meta and new_meta["rotation"] is not None:
        new_meta["rotation"] = Rx @ np.asarray(new_meta["rotation"], dtype=np.float64)
    new_meta["orientation"] = f"{pf.meta.get('orientation', 'custom')}_tilt{float(tilt_deg):g}"
    return ParticleField(pos=new_pos, mass=pf.mass, hsml=pf.hsml, fields=new_fields, meta=new_meta)


def _render_preset(preset, source, snum, field, ptype, color_field, center, orientation,
                   view_dir, up, tilt_deg, fov, pixels, res, supersample, cmap, color_cmap,
                   des_ngb, background, periodic, fname, scalebar, panel_label,
                   return_scene, verbose, overrides):
    """Execute one of the settled production presets in render3d.styles.PRESETS."""
    if preset not in _styles.PRESETS:
        raise ValueError(f"Unknown preset '{preset}'. Available presets: {_styles.list_presets()}")
    cfg = dict(_styles.PRESETS[preset])
    engine = cfg.pop("engine")
    stretch_mode = cfg.pop("stretch_mode", "linear")
    stretch_beta = cfg.pop("stretch_beta", 5.0)
    preset_tilt = cfg.pop("tilt_deg", 0.0)
    eff_tilt = float(tilt_deg) if tilt_deg is not None else float(preset_tilt)
    eff_pixels = int(pixels) if pixels is not None else int(cfg.pop("pixels", 1024))
    cfg.pop("pixels", None)
    eff_color_field = color_field if color_field is not None else cfg.pop("color_field", None)
    cfg.pop("color_field", None)
    # Apply explicit caller overrides on top of preset defaults
    cfg.update(overrides)
    if cmap is not None:
        cfg["cmap"] = cmap
    if color_cmap != "RdYlBu_r":
        cfg["color_cmap"] = color_cmap

    fields = [field] + ([eff_color_field] if eff_color_field else [])
    pf = load_particles(source, snum=snum, ptype=ptype, fields=fields, center=center,
                        orientation=orientation, view_dir=view_dir, up=up, periodic=periodic,
                        rcut=(3 * fov if fov else None), verbose=verbose)
    if fov is None:
        fov = _auto_fov(pf)
    pf = _apply_tilt(pf, eff_tilt)

    cube = grid_field(pf, field, res=res, size=fov, center=(0, 0, 0), des_ngb=des_ngb, verbose=verbose)
    color_cube = None
    if eff_color_field:
        color_cube = grid_field(pf, eff_color_field, res=res, size=fov, center=(0, 0, 0),
                                des_ngb=des_ngb, verbose=verbose)

    scene = dict(pf=pf, cube=cube, color_cube=color_cube, fov=fov, preset=preset)

    if engine == "spectral_rt":
        image = _styles.render_spectral_rt(cube, pixels=eff_pixels, **cfg)
    elif engine == "oblique_relief":
        image = _styles.render_oblique_relief(cube, pixels=eff_pixels, **cfg)
    elif engine == "oblique_shells":
        image = _styles.render_oblique_shells(cube, pixels=eff_pixels, **cfg)
    elif engine == "solid":
        from .solid import render_solid_surface
        iso_offset = cfg.pop("iso_offset_dex", 2.65)
        iso_val = cfg.pop("iso_value", None)
        if iso_val is None:
            pos = cube[np.isfinite(cube) & (cube > 0)]
            log_max = float(np.log10(np.percentile(pos, 99.999))) if pos.size else 0.0
            iso_val = log_max - float(iso_offset)
        cfg.setdefault("glow_cube", cube)
        cfg.setdefault("supersample", supersample if supersample is not None else 1)
        image = render_solid_surface(cube, size=fov, iso_value=iso_val, log_space=True,
                                     pixels=eff_pixels, **cfg)
    elif engine == "raymarch_lit":
        tf_style = cfg.pop("style", "shells")
        tf_keys = ("cmap", "high_pct", "low_pct", "dynamic_range", "n_layers", "width",
                   "alphas", "levels", "alpha_scale", "gamma", "level_gamma", "level_range")
        tf_kw = {k: cfg.pop(k) for k in list(cfg) if k in tf_keys}
        tf = transfer.build(tf_style, cube=cube, **tf_kw)
        cfg.setdefault("supersample", 1)
        image = render_volume_lit(cube, tf, size=fov, pixels=eff_pixels, color_cube=color_cube, **cfg)
        scene["tf"] = tf
    elif engine == "raymarch":
        tf_style = cfg.pop("style", "shells")
        tf_keys = ("cmap", "high_pct", "low_pct", "dynamic_range", "n_layers", "width",
                   "alphas", "levels", "alpha_scale", "gamma", "level_gamma", "level_range")
        tf_kw = {k: cfg.pop(k) for k in list(cfg) if k in tf_keys}
        tf = transfer.build(tf_style, cube=cube, **tf_kw)
        cfg.setdefault("supersample", 1)
        image = render_volume(cube, tf, size=fov, pixels=eff_pixels, color_cube=color_cube,
                              verbose=verbose, **cfg)
        scene["tf"] = tf
    elif engine == "mitsuba":
        from .mitsuba_backend import render_mitsuba
        tf_style = cfg.pop("style", "cloud")
        r_frac = cfg.pop("central_source_radius_frac", None)
        if r_frac is not None and "central_source_radius" not in cfg:
            cfg["central_source_radius"] = float(r_frac) * float(fov)
        if tf_style == "phase":
            tf = transfer.two_field(
                opacity_cube=cube, color_cube=color_cube,
                color_cmap=cfg.pop("color_cmap", "RdYlBu_r"),
                opacity_high_pct=cfg.pop("high_pct", 99.99),
                dynamic_range=cfg.pop("dynamic_range", 2.2),
                color_low_pct=cfg.pop("color_low_pct", 5.0),
                color_high_pct=cfg.pop("color_high_pct", 95.0),
                alpha_scale=cfg.pop("alpha_scale", 1.0),
                gamma=cfg.pop("gamma", 2.7),
            )
        else:
            tf = transfer.cloud(
                cube=cube, cmap=cfg.pop("cmap", "hot"),
                high_pct=cfg.pop("high_pct", 99.99),
                dynamic_range=cfg.pop("dynamic_range", 2.2),
                alpha_scale=cfg.pop("alpha_scale", 1.0),
                gamma=cfg.pop("gamma", 2.7),
            )
        rgb = render_mitsuba(cube, tf, size=fov, color_cube=color_cube, pixels=eff_pixels,
                             verbose=verbose, **cfg)
        image = np.concatenate([rgb, np.ones(rgb.shape[:2] + (1,), dtype=np.float32)], axis=-1)
        scene["tf"] = tf
    else:
        raise ValueError(f"Unsupported preset engine '{engine}'")

    if fname:
        unit = pf.meta.get("unit_label", "code units")
        sb = None
        if scalebar == "auto":
            sb = output.auto_scalebar(fov, eff_pixels, unit=unit)
        elif isinstance(scalebar, dict):
            sb = scalebar
        label = panel_label if panel_label is not None else output.build_panel_label(
            field=field, style=preset, color_field=eff_color_field,
            orientation=orientation, fov=fov, unit=unit, backend=engine)
        save_kw = dict(mode=stretch_mode, scale=(1.0 if stretch_mode == "linear" else "auto"))
        if stretch_mode == "arcsinh":
            save_kw["beta"] = stretch_beta
            save_kw["auto_percentile"] = 99.6
        output.save_image(image, fname, scalebar=sb, panel_label=label,
                          background="black" if background == (0, 0, 0) else background,
                          **save_kw)

    if return_scene:
        return image, scene
    return image


def render_snapshot(source, snum=0, field="Density", ptype=0, color_field=None, style="cloud",
                     center="auto", orientation="edgeon", view_dir=None, up=None,
                     fov=None, pixels=None, res=512, supersample=2, n_steps=256,
                     backend="raymarch", cmap=None, color_cmap="RdYlBu_r",
                     vmin=None, vmax=None, color_vmin=None, color_vmax=None,
                     low_pct=None, high_pct=None, color_low_pct=None, color_high_pct=None,
                     des_ngb=32, shading=True, ambient=0.35, ao=0.5, fog=0.35,
                     light=(0.3, -0.5, 1.0), background=(0.0, 0.0, 0.0), periodic=None,
                     fname=None, scalebar="auto", panel_label=None,
                     return_scene=False, verbose=True, preset=None, tilt_deg=None, **tf_kwargs) -> np.ndarray:
    """`pixels=None` (default) picks a backend-appropriate default: 2048 for
    raymarch (cheap once gridded/cached), 512 for splat (every ray sample is
    its own reconstruction query -- see splat.py's cost note; do not blindly
    inherit raymarch's default here). `**tf_kwargs` forwards to the TF
    builder for style-specific knobs (alpha_scale/gamma for 'cloud'/'phase',
    n_layers/width for 'shells') -- see transfer.py.

    `res=512` [changed 2026-07-31 from 384, real bug/deficiency found chasing
    Phil's "much more real substructure evident in the snapshot than in your
    renders" + "even higher-res forgedinfire looks basically the same as
    lowres" complaints]: the gridded cube's own resolution, not pixel count,
    is what caps how much spatial detail a raymarch render can show -- no
    amount of `pixels=`/`supersample=` can recover structure finer than one
    cube cell, since the march only ever trilinear-interpolates the cube.
    Measured directly on forgedinfire: at the fov=5000 AU used throughout
    prior sessions' galleries, cell size at res=256 (the value every
    prior-session test script actually used via render_helpers.render_pair's
    own separate res=256 default, even lower than this function's old
    res=384) is 19.5 AU, vs. the MEDIAN particle's own smoothing length of
    7.1 AU (primary snapshot) / 1.4 AU (forgedinfire_midres, ~10x more
    particles) -- i.e. the grid was coarser than the typical particle's own
    native resolution by 3-14x, and coarser than the best-resolved (p10) gas
    by 100-300x. Confirmed empirically, not just from the hsml numbers: at
    matched fov=5000 AU, res=256 forgedinfire_midres renders as a smooth
    blobby spiral (visually barely different from the lower-particle-count
    forgedinfire_lowres at the same res -- exactly Phil's complaint), while
    res=512 (this new default) resolves fine braided/filamentary sub-
    structure in the same region that was completely invisible at res=256 --
    real structure the reconstruction had already correctly computed but the
    coarse output cube was discarding before it ever reached the transfer
    function. res=512 matches the design doc §5.2 cap (itself never actually
    used by any prior session's own test scripts) and costs ~170-210s per
    field per orientation on the ~1-10M particle test snapshots at this FOV
    -- a real cost, but the structure-recovery is large and directly
    falsifiable (see HANDOFF.md's item-2 session-6 entry for the side-by-side
    images). Even res=512 is still coarser than the median particle's hsml on
    forgedinfire_midres by ~7x -- there is real headroom for an even higher
    default or an adaptive/nested-cube scheme (design doc §5.2 mitigation
    (c), still spec-only) if cost allows; not pushed further past 512 this
    session given the existing 512^3 cap and per-render cost already
    measured.

    `periodic=None` (default: snapshot_io's heuristic; True/False overrides
    it) -- **real gap found and fixed 2026-07-31**: design doc §5.1 requires
    this be overridable, and `load_particles` already supported a `periodic=`
    kwarg, but `render_snapshot` never accepted or forwarded one -- the
    escape hatch existed but was unreachable from the one-call API. Found
    testing a real "blob" (cloud-crushing) snapshot: a periodic transverse
    box (x,y) with a much-longer-than-boxsize open flow axis (z spans ~3x
    BoxSize) is a real, not-hypothetical case that needs this override --
    meshoid's periodic `cKDTree` requires ALL 3 axes' data in `[0, boxsize)`
    with one scalar boxsize, which is fundamentally incompatible with mixed
    per-axis periodicity (out of scope to fix generally this session -- see
    HANDOFF.md) and even for a genuinely uniform periodic box, render3d
    recenters particles into `[-fov/2, fov/2)` around the region of interest
    before gridding, which is not `[0, boxsize)` either. For any FOV-limited
    local zoom (FOV well under the box size, this project's primary use
    case per design doc §5.1's rcut note "skipped when periodic and
    FOV~box"), forcing `periodic=False` is the correct, safe choice -- no
    wraparound is expected or needed within a small sub-region away from the
    box edges.
    """
    if preset is not None:
        return _render_preset(
            preset=preset, source=source, snum=snum, field=field, ptype=ptype,
            color_field=color_field, center=center, orientation=orientation,
            view_dir=view_dir, up=up, tilt_deg=tilt_deg, fov=fov, pixels=pixels,
            res=res, supersample=supersample, cmap=cmap, color_cmap=color_cmap,
            des_ngb=des_ngb, background=background, periodic=periodic,
            fname=fname, scalebar=scalebar, panel_label=panel_label,
            return_scene=return_scene, verbose=verbose, overrides=tf_kwargs,
        )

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
                             periodic, fname, scalebar, panel_label, return_scene, verbose, tf_kwargs)

    fields = [field] + ([color_field] if color_field else [])
    pf = load_particles(source, snum=snum, ptype=ptype, fields=fields, center=center,
                         orientation=orientation, view_dir=view_dir, up=up, periodic=periodic,
                         rcut=(3 * fov if fov else None), verbose=verbose)
    if tilt_deg:
        pf = _apply_tilt(pf, tilt_deg)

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

    elif backend == "mitsuba":
        if pixels is None:
            pixels = 512

        mkw = _pop_mitsuba_lighting_kwargs(tf_kwargs)
        sprite_ptype = mkw.pop("sprite_ptype")
        particle_light_n = mkw.pop("particle_light_n")
        particle_weight_field = mkw.pop("particle_weight_field")
        mitsuba_variant = mkw.pop("mitsuba_variant")
        # marching-cubes shell mesh (design doc §5.5/§5.9): None (default,
        # off), True (mesh the primary `field`'s own cube -- no extra grid),
        # or a different field name (gridded separately, one extra read/grid
        # only if it wasn't already loaded for `field`/`color_field`).
        mesh_shell_field = tf_kwargs.pop("mesh_shell_field", None)

        cube = grid_field(pf, field, res=res, size=fov, center=(0, 0, 0), des_ngb=des_ngb, verbose=verbose)
        color_cube = None
        if color_field:
            color_cube = grid_field(pf, color_field, res=res, size=fov, center=(0, 0, 0),
                                     des_ngb=des_ngb, verbose=verbose)

        tf = _build_tf(style, cube, color_cube, tf_cmap, color_cmap, vmin, vmax, color_vmin, color_vmax,
                       low_pct, high_pct, color_low_pct, color_high_pct,
                       weights=None, color_weights=None, extra=tf_kwargs)

        star_pos, star_lum, particle_pos, particle_weight = _load_mitsuba_star_and_particle_lights(
            source, snum, ptype, center, orientation, view_dir, up, fov, pf,
            sprite_ptype, particle_light_n, particle_weight_field, verbose)

        mesh_shell_cube = None
        if mesh_shell_field is True or mesh_shell_field == field:
            mesh_shell_cube = cube
        elif mesh_shell_field == color_field:
            mesh_shell_cube = color_cube
        elif mesh_shell_field:
            mesh_shell_cube = grid_field(pf, mesh_shell_field, res=res, size=fov, center=(0, 0, 0),
                                         des_ngb=des_ngb, verbose=verbose)

        from .mitsuba_backend import render_mitsuba
        rgb = render_mitsuba(cube, tf, size=fov, color_cube=color_cube, pixels=pixels,
                             star_pos=star_pos, star_luminosity=star_lum,
                             particle_pos=particle_pos, particle_weight=particle_weight, particle_n=particle_light_n,
                             mesh_shell_cube=mesh_shell_cube,
                             variant=mitsuba_variant, verbose=verbose, **mkw)
        image = np.concatenate([rgb, np.ones(rgb.shape[:2] + (1,), dtype=np.float32)], axis=-1)
        scene = dict(pf=pf, cube=cube, color_cube=color_cube, tf=tf, fov=fov)

    else:  # backend == "splat"
        if pixels is None:
            pixels = 512

        boxsize = pf.meta.get("boxsize") if pf.meta.get("periodic") else None
        M = Meshoid(pf.pos, m=pf.mass, des_ngb=des_ngb, boxsize=boxsize)
        # _fix_boxsize(M) deliberately NOT called here [real bug found + fixed
        # 2026-07-31, chasing a catastrophic (tens-of-minutes, not just slow)
        # field-lines hang on the "core" snapshot -- see fieldlines.py's
        # integrate_lines and gridding.py's _fix_boxsize docstring for the
        # full mechanism]: this splat path only ever calls M.density and
        # reconstruct.weighted_reconstruct (M.tree/M.pos/M.D()), never
        # meshoid's own boxsize-dependent numba kernels (InterpToGrid/
        # DepositToGrid) -- exactly the same "wrecon never needs the -1.0
        # sentinel" reasoning gridding.grid_field's 'wrecon' branch already
        # documents. Calling _fix_boxsize(M) here (as this line used to)
        # set M.boxsize=-1.0 BEFORE the tree was built (the next real
        # M.density access, a few lines below), which corrupts
        # scipy.spatial.cKDTree(pos, boxsize=-1.0) for every subsequent
        # M.tree.query() -- -1.0 is a meshoid-internal-numba-kernel-only
        # sentinel, not a valid scipy periodicity spec.
        #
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
        # real bug fix, 2026-07-31 [Phil: "dont assume everything has AU
        # units, they dont"]: unit comes from THIS snapshot's own header
        # (pf.meta['unit_label'], derived in snapshot_io._derive_unit_label
        # from UnitLength_In_CGS/cosmological/HubbleParam), not a hardcoded
        # "AU" -- was wrong for every non-forgedinfire test snapshot (e.g.
        # fire_m11i's "AU" label on a genuinely comoving-kpc/h snapshot).
        unit = pf.meta.get("unit_label", "code units")
        sb = None
        if scalebar == "auto":
            sb = output.auto_scalebar(fov, pixels, unit=unit)
        elif isinstance(scalebar, dict):
            sb = scalebar
        label = panel_label if panel_label is not None else output.build_panel_label(
            field=field, style=style, color_field=color_field, orientation=orientation,
            fov=fov, unit=unit, backend=backend)
        output.save_image(image, fname, scalebar=sb, panel_label=label,
                           background="black" if background == (0, 0, 0) else background)

    if return_scene:
        return image, scene
    return image


def _render_lines(source, snum, field, ptype, style, center, orientation, view_dir, up,
                  fov, pixels, res, supersample, backend, cmap, des_ngb,
                  vmin, vmax, low_pct, high_pct, shading, ambient, ao, fog, light, background,
                  periodic, fname, scalebar, panel_label, return_scene, verbose, tf_kwargs):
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

    `periodic=None` [now threaded through, 2026-07-31 -- real bug fix, hit
    directly this session]: previously `_render_lines` never accepted or
    forwarded a `periodic=` override at all (only `render_snapshot`'s main
    branch did), even though its docstring already flagged this as a known
    gap ("Not yet threaded through _render_lines's load_particles calls").
    Hit for real on the `core` snapshot (`style='lines'`, `field=
    'MagneticField'`): `core`'s periodicity heuristic fires True (it's a
    genuinely periodic collapse-test box), so `_render_lines` built its
    `Meshoid` with `boxsize=0.15` while `pf.pos` was recentered into
    `[-fov*rcut_factor/2, +fov*rcut_factor/2)` (not `[0, boxsize)`, which is
    what scipy's periodic `cKDTree` requires) -- `weighted_reconstruct_to_grid`
    raised `ValueError: Negative input data are outside of the periodic
    box.` immediately on the first vector-component grid. Same root cause
    and same fix as `render_snapshot`'s main branch's own `periodic=`
    passthrough (see its docstring): for any FOV-limited local zoom, forcing
    `periodic=False` is correct regardless of whether the box is genuinely
    periodic, since render3d's own recentering convention is incompatible
    with scipy's periodic-KDTree convention either way.

    tf_kwargs recognized here (popped, not forwarded further):
    backdrop_field (str, 'lines' only, default 'Density'), backdrop_alpha_scale
    (float, 'lines' only, default transfer.glow's -- keeps the backdrop faint
    so the lines read as the subject, not the gas), line_* (any
    fieldlines.render_fieldlines/integrate_lines kwarg, e.g. line_n_lines,
    line_cmap; line_radius_cells/line_emissive are raymarch-voxelization-only).

    backend='raymarch': lines/sprites voxelize into a shared emission cube,
    composited in the same march as the backdrop (design doc §4.1). Also
    recognizes sprite_ptype (voxelize this ptype as emissive sprites).

    backend='mitsuba': lines render as either a chain of small emissive
    spheres or real (non-emitting) curve geometry -- see mitsuba_backend.py's
    render_mitsuba `field_line_mode`/`field_line_*` params, recognized here
    directly (unprefixed). Also recognizes the same lighting kwargs as
    render_snapshot's main mitsuba branch (_pop_mitsuba_lighting_kwargs) --
    sprite_ptype/particle_light_n add REAL emissive spheres here (not
    voxelized), since mitsuba has no shared cube to voxelize into.
    """
    if backend not in ("raymarch", "mitsuba"):
        raise NotImplementedError(f"style='{style}' supports backend='raymarch'/'mitsuba' only "
                                  f"(field lines need either a shared voxelizable cube or mitsuba geometry); "
                                  f"got backend='{backend}'")
    if pixels is None:
        pixels = 2048 if backend == "raymarch" else 512

    backdrop_field = tf_kwargs.pop("backdrop_field", "Density")
    # Dimmer than glow()'s own general-purpose default (0.08): here the
    # backdrop's whole job is to stay a faint contextual glow BEHIND the
    # traced lines, not compete with them for attention -- found by direct
    # visual comparison (Phil, 2026-07-31: lines "blur into the background
    # colors" at glow's own default). Only applies to style='lines' (the
    # style='shells+lines' branch builds its backdrop via transfer.shells,
    # which doesn't take this parameter).
    backdrop_alpha_scale = tf_kwargs.pop("backdrop_alpha_scale", 0.045)

    if backend == "raymarch":
        sprite_ptype = tf_kwargs.pop("sprite_ptype", None)
        line_kwargs = {k[len("line_"):]: tf_kwargs.pop(k) for k in list(tf_kwargs) if k.startswith("line_")}
    else:  # mitsuba
        mkw = _pop_mitsuba_lighting_kwargs(tf_kwargs)
        sprite_ptype = mkw.pop("sprite_ptype")
        particle_light_n = mkw.pop("particle_light_n")
        particle_weight_field = mkw.pop("particle_weight_field")
        mitsuba_variant = mkw.pop("mitsuba_variant")
        line_kwargs = {k[len("line_"):]: tf_kwargs.pop(k) for k in list(tf_kwargs) if k.startswith("line_")}
        line_cmap = line_kwargs.pop("cmap", "cool")
        line_kwargs.pop("radius_cells", None)  # raymarch-voxelization-only, not meaningful here
        line_kwargs.pop("emissive", None)
        field_line_mode = tf_kwargs.pop("field_line_mode", "emissive_spheres")
        field_line_radius = tf_kwargs.pop("field_line_radius", None)
        field_line_emissive = tf_kwargs.pop("field_line_emissive", 3.0)
        field_line_stride = tf_kwargs.pop("field_line_stride", 2)
        field_line_bsdf = tf_kwargs.pop("field_line_bsdf", None)
        field_line_curve_dir = tf_kwargs.pop("field_line_curve_dir", None)

    load_fields = [field, backdrop_field] if style == "lines" else [field, f"{field}.mag"]
    pf = load_particles(source, snum=snum, ptype=ptype, fields=load_fields, center=center,
                         orientation=orientation, view_dir=view_dir, up=up, periodic=periodic,
                         rcut=(3 * fov if fov else None), verbose=verbose)
    if fov is None:
        fov = _auto_fov(pf)

    boxsize = pf.meta.get("boxsize") if pf.meta.get("periodic") else None
    M = Meshoid(pf.pos, m=pf.mass, des_ngb=des_ngb, boxsize=boxsize)
    # _fix_boxsize(M) deliberately NOT called here -- see the identical note
    # in render_snapshot's splat branch above, and gridding.py's/fieldlines.py's
    # _fix_boxsize docstrings for the full mechanism. This `M` is only ever
    # used by fieldlines.py's grid_vector_field (weighted_reconstruct_to_grid,
    # never meshoid's boxsize-dependent kernels), so setting M.boxsize=-1.0
    # here served no purpose and, worse, corrupted the KDTree the first time
    # M.tree/M.density was touched downstream (before this fix, this was THE
    # root cause of a real, reproduced catastrophic hang -- tens of minutes,
    # not just "slow" -- rendering style='lines' on the "core" snapshot,
    # 2026-07-31; isolated by profiling identical load_particles/Meshoid/
    # M.density/M.D/weighted_reconstruct_to_grid calls in isolation, all of
    # which completed in under 2s each with _fix_boxsize never called).
    if backend == "raymarch":
        emission_rgb, emission_sigma = _fieldlines.render_fieldlines(
            pf, field, size=fov, res=res, des_ngb=des_ngb, meshoid_instance=M, verbose=verbose, **line_kwargs)
        if sprite_ptype is not None:
            spf = load_particles(source, snum=snum, ptype=sprite_ptype, fields=[], center=center,
                                 orientation=orientation, view_dir=view_dir, up=up,
                                 rcut=(3 * fov if fov else None), verbose=verbose)
            srgb, ssigma = _sprites.voxelize_sprites(spf.pos, size=fov, res=res, luminosity=spf.mass)
            emission_rgb, emission_sigma = _sprites.combine_emission((emission_rgb, emission_sigma), (srgb, ssigma))
    else:  # mitsuba
        lines, color_values = _fieldlines.integrate_lines(
            pf, field, size=fov, res=res, des_ngb=des_ngb, meshoid_instance=M, verbose=verbose, **line_kwargs)
        line_colors = _fieldlines.line_colors_from_values(color_values, cmap=line_cmap)
        star_pos, star_lum, particle_pos, particle_weight = _load_mitsuba_star_and_particle_lights(
            source, snum, ptype, center, orientation, view_dir, up, fov, pf,
            sprite_ptype, particle_light_n, particle_weight_field, verbose)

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

    if backend == "raymarch":
        image = render_volume(backdrop_cube, backdrop_tf, size=fov, pixels=pixels, supersample=supersample,
                              shading=shading, light_dir=light, ambient=ambient, ao=ao, fog=fog,
                              background=background, emission_cube=emission_rgb,
                              emission_sigma_cube=emission_sigma, verbose=verbose)
    else:  # mitsuba
        from .mitsuba_backend import render_mitsuba
        rgb = render_mitsuba(backdrop_cube, backdrop_tf, size=fov, pixels=pixels,
                             star_pos=star_pos, star_luminosity=star_lum,
                             particle_pos=particle_pos, particle_weight=particle_weight, particle_n=particle_light_n,
                             field_lines=lines, field_line_colors=line_colors, field_line_mode=field_line_mode,
                             field_line_radius=field_line_radius, field_line_emissive=field_line_emissive,
                             field_line_stride=field_line_stride, field_line_bsdf=field_line_bsdf,
                             field_line_curve_dir=field_line_curve_dir, variant=mitsuba_variant,
                             verbose=verbose, **mkw)
        image = np.concatenate([rgb, np.ones(rgb.shape[:2] + (1,), dtype=np.float32)], axis=-1)

    if fname:
        unit = pf.meta.get("unit_label", "code units")  # see render_snapshot's identical fix above
        sb = None
        if scalebar == "auto":
            sb = output.auto_scalebar(fov, pixels, unit=unit)
        elif isinstance(scalebar, dict):
            sb = scalebar
        label = panel_label if panel_label is not None else output.build_panel_label(
            field=field, style=style, orientation=orientation, fov=fov, unit=unit, backend=backend)
        output.save_image(image, fname, scalebar=sb, panel_label=label,
                          background="black" if background == (0, 0, 0) else background)

    if return_scene:
        extra = dict(emission_rgb=emission_rgb, emission_sigma=emission_sigma) if backend == "raymarch" \
            else dict(lines=lines, line_colors=line_colors)
        return image, dict(pf=pf, cube=backdrop_cube, tf=backdrop_tf, fov=fov, **extra)
    return image
