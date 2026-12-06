"""Mitsuba 3 hero-render backend (design doc §5.9, D4). Physically-based
volumetric ray tracing over the SAME cube/TF this project's raymarch backend
uses -- real self-shadowing and multiple scattering instead of raymarch's
emission/absorption approximation, which is the actual payoff of this
backend (design doc: "at least one hero image that visibly beats the
raymarch equivalent (self-shadowing/GI)").

**Deviation from the original design doc sketch, recorded here permanently
[2026-07-31]:** §5.9 planned `emission = TF color x bias` (a self-emissive
medium, directly analogous to raymarch's glowing-gas look). Verified
directly against this project's installed mitsuba (3.9.0) and the official
plugin reference (readthedocs) that the `heterogeneous` medium plugin has
NO emission parameter (only `albedo`/`sigma_t`/`scale`/`phase`/
`sample_emitters`), and mitsuba's emitter plugins have no volumetric/
participating-media emitter type either -- self-emissive fog/fire is not a
built-in mitsuba 3 capability without a custom plugin, which is out of scope
here. Instead of one fixed workaround, this backend exposes several REAL
light sources a caller can mix and match (Phil, 2026-07-31 -- these aren't
mutually exclusive, compose freely):

- `ambient_radiance`: flat constant/environment fill light -- simple,
  reliable, the "something is illuminating this" baseline.
- `central_source_radiance`: a single bright emissive sphere at (by default)
  the scene origin -- physically motivated for an accreting-BH snapshot
  specifically (the real accretion disk/corona IS a dominant central light
  source in these systems), not just an aesthetic default.
- `particle_pos`/`particle_weight`: a swarm of small emissive spheres at a
  weighted SUBSAMPLE of gas particle positions -- the "fake emission via
  embedded lights" approach, offered deliberately as an option (not a
  silent default) since it's genuinely useful for some cases (e.g. showing
  where mass/luminosity actually concentrates) even though it isn't a true
  re-derivation of radiative transfer. `particle_weight` can be plain mass,
  OR (see `mass_or_rhd_weight` in api.py / this module's `sum_rhd_bands`)
  a snapshot's own on-the-fly RHD solve output (`PhotonEnergy`, summed
  across bands) when available -- NOT re-solving transport, just reusing
  real information the sim already computed as a lighting-weight heuristic.
  Not every GIZMO snapshot has RHD fields; falls back to mass if absent.
- `star_pos`/`star_luminosity`: the original design-doc "stars as small
  emissive spheres" (§5.9) -- distinct from `particle_pos` in that these are
  meant for actual star/BH PARTICLES (a whole ptype, no subsampling needed
  since there are far fewer of them), not a heuristic gas-particle swarm.

Texture/"3D pop" controls (Phil, 2026-07-31: the default look is soft/hazy,
more "impressionist" than crisply 3D -- wanted real knobs to vary that, not
just accept the default): `phase_g` (Henyey-Greenstein anisotropy, -1..1,
0=isotropic/default -- forward-scattering g>0 concentrates light into
tighter glowing streaks around bright sources, sharper-reading; strong
backscatter g<0 reads harder-edged/smokier) and `albedo_scale` (<1 pushes
the medium toward absorption-dominated -- harder silhouettes, more contrast,
less soft glow; >1 pushes toward multiple-scattering-dominated -- softer,
brighter, hazier). `max_depth` also matters here: low depth caps how much
multi-scatter haze can build up (sharper, more single-scatter-dominated);
high depth is smoother/softer. The TF's own `gamma`/`alpha_scale` (already
exposed via cloud()/phase()) ALSO affect this by reshaping sigma_t's density
contrast -- steeper gamma = sharper transitions -- so "sharpness" isn't one
knob, it's several that compose; no single "sharpness=" convenience wrapper
is provided since the design doc's "every knob cheap to reach, don't bake in
one correct answer" principle (§5a) applies here too.

Environment: mitsuba 3.9.0 installs cleanly on this project's Python 3.14
stack (`llvm_ad_rgb`/`scalar_rgb` CPU variants both verified working) --
the design doc's py3.12-venv-plus-subprocess fallback (D4) was NOT needed.
"""
from __future__ import annotations

import os
from typing import Optional, Tuple

import numpy as np

from .transfer import TransferFunction, LUT_N

_MITSUBA_VARIANT_SET = False


def _ensure_mitsuba(variant: str = "llvm_ad_rgb"):
    global _MITSUBA_VARIANT_SET
    import mitsuba as mi
    if not _MITSUBA_VARIANT_SET:
        mi.set_variant(variant)
        _MITSUBA_VARIANT_SET = True
    return mi


def sum_rhd_bands(field_array: np.ndarray) -> np.ndarray:
    """Sum a multi-band RHD quantity (e.g. `pf['PhotonEnergy']`, shape (N,
    n_bands)) down to one scalar per particle -- the natural per-particle
    "how much radiation is actually here" weight for `particle_weight=`,
    sourced from the snapshot's own on-the-fly RHD solve rather than a
    heuristic like mass. Not every GIZMO snapshot has this; the caller
    should check `'PhotonEnergy' in pf` (or equivalent) before using it and
    fall back to mass otherwise -- this is a heuristic re-use of real
    simulation output as a lighting weight, not a re-derivation of transport."""
    arr = np.asarray(field_array)
    return arr.sum(axis=-1) if arr.ndim > 1 else arr


def _lut_lookup(log_cube: np.ndarray, vmin: float, inv_step: float, lut: np.ndarray) -> np.ndarray:
    """Vectorized version of raymarch._march's per-sample LUT indexing,
    applied once per VOXEL instead of once per ray-sample -- cheap even at
    384^3 since it's a single vectorized numpy pass, no need for numba."""
    idx = np.clip(np.round((log_cube - vmin) * inv_step).astype(np.int64), 0, LUT_N - 1)
    return lut[idx]


def cube_to_medium(cube: np.ndarray, tf: TransferFunction, size: float,
                   color_cube: Optional[np.ndarray] = None, sigma_scale: float = 1.0,
                   albedo_scale: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    """Map a gridded cube + TransferFunction to (sigma_t, albedo) grids for a
    mitsuba `heterogeneous` medium. `sigma_t` is converted from raymarch's
    "opacity per grid cell" convention to mitsuba's "absorption per unit
    world-space length" (divide by cell size) -- these are NOT the same
    units, and skipping this conversion makes the medium wildly too opaque
    or too transparent depending on `size`/`res`. `albedo` comes directly
    from the TF's color (or `tf.color_lut`, for two-field 'phase' TFs) --
    see this module's docstring for why there's no separate emission term.
    `albedo_scale`: texture/"3D pop" knob, see module docstring."""
    res = cube.shape[0]
    cell = size / res
    log_cube = np.full(cube.shape, tf.vmin - 10.0, dtype=np.float64)
    mask = cube > 0
    log_cube[mask] = np.log10(cube[mask])
    vmin, inv_step = tf.index_scale()
    rgba = _lut_lookup(log_cube, vmin, inv_step, tf.lut)
    sigma_t = (rgba[..., 3] / cell) * sigma_scale

    if tf.is_two_field():
        if color_cube is None:
            raise ValueError("tf.is_two_field() is True but no color_cube was given to cube_to_medium")
        clog = np.full(color_cube.shape, tf.color_vmin - 10.0, dtype=np.float64)
        cmask = color_cube > 0
        clog[cmask] = np.log10(color_cube[cmask])
        cvmin, cinv = tf.color_index_scale()
        albedo = _lut_lookup(clog, cvmin, cinv, tf.color_lut)
    else:
        albedo = rgba[..., :3]

    return sigma_t.astype(np.float32), np.clip(albedo * albedo_scale, 0.0, 1.0).astype(np.float32)


def _orthographic_sensor(mi, size: float, pixels: int):
    """Camera looking along +z through the cube's local frame -- same
    convention as raymarch/splat (established by snapshot_io's orientation
    rotation): the cube already sits in the frame the caller wants viewed,
    so the mitsuba camera just needs to look along +z at a fixed oblique
    tilt-free view, same as the other two backends. mitsuba's orthographic
    sensor spans exactly [-1,1] in local x/y before `to_world` (verified
    empirically against this mitsuba build, not assumed from docs) -- scale
    by `size/2` to cover the same physical box raymarch/splat render."""
    half = size / 2.0
    to_world = (mi.ScalarTransform4f.look_at(origin=[0, 0, -2.0 * half], target=[0, 0, 0], up=[0, 1, 0])
               @ mi.ScalarTransform4f.scale([half, half, 1.0]))
    return {
        "type": "orthographic",
        "to_world": to_world,
        "film": {"type": "hdrfilm", "width": pixels, "height": pixels, "pixel_format": "rgb"},
        "sampler": {"type": "independent"},
    }


def _add_sphere_lights(mi, scene_dict, prefix, pos, weight, radius, color, scale):
    """Shared by `star_pos`/`particle_pos`: small emissive spheres at given
    positions, radiance ~ weight (percentile-normalized with a floor so no
    light vanishes entirely) x scale x color."""
    pos = np.asarray(pos, dtype=float)
    n = len(pos)
    if n == 0:
        return
    if weight is None:
        w = np.ones(n)
    else:
        weight = np.asarray(weight, dtype=float)
        lo, hi = np.percentile(weight, [1, 99]) if n > 1 else (0.0, weight.max() or 1.0)
        w = np.clip((weight - lo) / max(hi - lo, 1e-30), 0.05, 1.0)
    for i in range(n):
        scene_dict[f"{prefix}{i}"] = {
            "type": "sphere", "center": pos[i].tolist(), "radius": radius,
            "emitter": {"type": "area", "radiance": {"type": "rgb",
                        "value": [scale * float(w[i]) * c for c in color]}},
        }


def _add_fieldline_sphere_chains(mi, scene_dict, lines, colors, radius, emissive_scale, stride=2):
    """Field lines as a CHAIN of small emissive spheres along each polyline
    (every `stride`-th point, to bound the light count) -- a proven-working
    substitute for the design doc's original "linearcurve with emissive
    BSDF" plan. Verified directly: mitsuba's `linearcurve`/`bsplinecurve`
    shapes raise `Shape::pdf_position(): not implemented!` when given an
    `area` emitter (curves can't be importance-sampled as light sources in
    this mitsuba build) -- not a guess, an actual RuntimeError reproduced
    and confirmed. This reuses the same sphere-emitter mechanism already
    proven for star/particle lights instead of fighting that limitation."""
    all_pos, all_color = [], []
    for line, color in zip(lines, colors):
        pts = line[::stride]
        if len(pts) < 1:
            continue
        all_pos.append(pts)
        all_color.append(np.tile(color, (len(pts), 1)))
    if not all_pos:
        return
    pos = np.concatenate(all_pos, axis=0)
    color = np.concatenate(all_color, axis=0)
    for i in range(len(pos)):
        scene_dict[f"fieldline_sphere{i}"] = {
            "type": "sphere", "center": pos[i].tolist(), "radius": radius,
            "emitter": {"type": "area", "radiance": {"type": "rgb",
                        "value": [emissive_scale * c for c in color[i]]}},
        }


def _add_fieldline_curves(mi, scene_dict, lines, colors, radius, curve_dir, bsdf=None):
    """Field lines as PASSIVE (non-self-emitting) `linearcurve` geometry --
    real thin tube geometry, lit by whatever other light sources are in the
    scene (no self-glow; see `_add_fieldline_sphere_chains` for that look).
    One curve-control-point file per line (mitsuba's linearcurve plugin is
    file-based only -- no direct array/tensor scene-dict parameter, per the
    plugin reference). `bsdf` defaults to a diffuse material tinted by each
    line's color; pass e.g. `{'type': 'conductor'}` for a metallic look."""
    import os
    os.makedirs(curve_dir, exist_ok=True)
    for i, (line, color) in enumerate(zip(lines, colors)):
        if line.shape[0] < 2:
            continue
        path = os.path.join(curve_dir, f"fieldline_{i}.txt")
        with open(path, "w") as f:
            for p in line:
                f.write(f"{p[0]} {p[1]} {p[2]} {radius}\n")
        line_bsdf = bsdf or {"type": "diffuse", "reflectance": {"type": "rgb", "value": [float(c) for c in color]}}
        scene_dict[f"fieldline_curve{i}"] = {"type": "linearcurve", "filename": path, "bsdf": line_bsdf}


def _shell_bsdf(color, bsdf, opacity):
    """`opacity<1.0` wraps the surface bsdf in mitsuba's `mask` plugin --
    stochastic partial transmission (some fraction of rays pass straight
    through as if the surface weren't there), the actual mechanism for
    "let light leak through a translucent shell/light-wrap" rather than a
    fully opaque isosurface (Phil, 2026-07-31: "almost no bloom/wrap...
    the bulk of it is still black" -- a fully opaque mesh blocks everything
    behind it categorically; this is the fix, not just an exposure tweak).
    Verified this `mask`+nested-bsdf-as-arbitrary-child-key dict form loads
    and renders correctly in this mitsuba build before relying on it."""
    inner = bsdf or {"type": "diffuse", "reflectance": {"type": "rgb", "value": [float(c) for c in color]}}
    if opacity >= 1.0:
        return inner
    return {"type": "mask", "opacity": float(opacity), "nested": inner}


def _add_shell_mesh(scene_dict, cube, size, obj_path, color=(1.0, 1.0, 1.0), emissive=None,
                    bsdf=None, opacity=1.0, level=None, level_pct=90.0, log_space=None):
    """Design doc §5.5/§5.9: a REAL marching-cubes isosurface mesh (unlike
    curves, mesh shapes DO support `area` emitters properly in this mitsuba
    build -- verified directly, no `pdf_position` limitation here). `emissive`
    given -> self-glowing surface (a real alternative to the raymarch `shells`
    style's translucent-layer look); `bsdf` (used regardless of `emissive` --
    a shape can be both self-emitting AND have a surface bsdf controlling how
    incident light scatters/transmits) defaults to opaque diffuse; `opacity<1`
    (see `_shell_bsdf`) lets background/interior light leak through instead."""
    from .shells import marching_cubes_mesh, write_obj
    verts, faces = marching_cubes_mesh(cube, size, level=level, level_pct=level_pct, log_space=log_space)
    write_obj(obj_path, verts, faces)
    shape = {"type": "obj", "filename": obj_path, "bsdf": _shell_bsdf(color, bsdf, opacity)}
    if emissive:
        shape["emitter"] = {"type": "area", "radiance": {"type": "rgb", "value": [emissive * c for c in color]}}
    scene_dict["shell_mesh"] = shape
    return verts.shape[0], faces.shape[0]


def _add_nested_shell_meshes(scene_dict, cube, size, obj_dir, colors=None, emissive_scale=3.0,
                             bsdf=None, opacities=None, level_pcts=(60.0, 80.0, 95.0), log_space=None):
    """Multiple isosurfaces (shells.nested_marching_cubes_shells), OUTER
    (lowest level_pct, largest/faintest) to INNER (highest level_pct,
    smallest/densest/brightest) -- addresses "so little structure visible,
    very difficult to parse" by giving the render actual depth layers
    instead of one flat blob. Defaults: brightness scales UP with level_pct
    (denser cores glow more), opacity scales DOWN with level_pct (outer,
    larger, lower-density layers are more translucent so inner structure and
    background light show through them -- "more light able to leak through"
    for the big foreground clumps specifically, biasing visibility toward
    the denser inner cores per Phil's 2026-07-31 request) unless the caller
    passes explicit `colors`/`opacities` lists (same length as `level_pcts`)."""
    from .shells import nested_marching_cubes_shells, write_obj
    import os
    os.makedirs(obj_dir, exist_ok=True)
    shells = nested_marching_cubes_shells(cube, size, level_pcts=level_pcts, log_space=log_space)
    n = len(shells)
    total_verts = total_faces = 0
    for idx, (verts, faces, lp) in enumerate(shells):
        frac = idx / max(n - 1, 1)  # 0 (outer/faint) -> 1 (inner/dense)
        color = colors[idx] if colors else (1.0, 0.35 + 0.5 * frac, 0.1 + 0.3 * frac)
        opacity = opacities[idx] if opacities else max(0.15, 1.0 - 0.7 * (1.0 - frac))
        emissive = emissive_scale * (0.4 + 0.6 * frac)
        path = os.path.join(obj_dir, f"shell_{idx}.obj")
        write_obj(path, verts, faces)
        scene_dict[f"shell_mesh{idx}"] = {
            "type": "obj", "filename": path, "bsdf": _shell_bsdf(color, bsdf, opacity),
            "emitter": {"type": "area", "radiance": {"type": "rgb", "value": [emissive * c for c in color]}},
        }
        total_verts += verts.shape[0]
        total_faces += faces.shape[0]
    return total_verts, total_faces


def render_mitsuba(cube: np.ndarray, tf: TransferFunction, size: float,
                   color_cube: Optional[np.ndarray] = None, pixels: int = 512, spp: int = 128,
                   sigma_scale: float = 1.0, albedo_scale: float = 1.0, phase_g: float = 0.0,
                   max_depth: int = 16,
                   ambient_radiance: float = 0.0, ambient_color=(1.0, 1.0, 1.0),
                   directional_irradiance: Optional[float] = None, directional_dir=(0.3, -0.5, 1.0),
                   directional_color=(1.0, 1.0, 1.0),
                   rim_irradiance: Optional[float] = None, rim_dir=(-0.4, 0.5, -0.8),
                   rim_color=(0.75, 0.85, 1.0),
                   envmap_path: Optional[str] = None, envmap_scale: float = 1.0,
                   central_source_radiance: Optional[float] = None, central_source_pos=(0.0, 0.0, 0.0),
                   central_source_radius: Optional[float] = None, central_source_color=(1.0, 0.9, 0.7),
                   firefly_clamp: Optional[float] = None,
                   star_pos: Optional[np.ndarray] = None, star_luminosity: Optional[np.ndarray] = None,
                   star_radius: Optional[float] = None, star_color=(1.0, 0.95, 0.8), star_scale: float = 5.0,
                   particle_pos: Optional[np.ndarray] = None, particle_weight: Optional[np.ndarray] = None,
                   particle_n: int = 200, particle_radius: Optional[float] = None,
                   particle_color=(1.0, 0.8, 0.5), particle_scale: float = 2.0,
                   field_lines: Optional[list] = None, field_line_colors: Optional[np.ndarray] = None,
                   field_line_mode: str = "emissive_spheres", field_line_radius: Optional[float] = None,
                   field_line_emissive: float = 3.0, field_line_stride: int = 2,
                   field_line_bsdf: Optional[dict] = None, field_line_curve_dir: Optional[str] = None,
                   mesh_shell_cube: Optional[np.ndarray] = None, mesh_shell_color=(1.0, 1.0, 1.0),
                   mesh_shell_emissive: Optional[float] = None, mesh_shell_bsdf: Optional[dict] = None,
                   mesh_shell_opacity: float = 1.0,
                   mesh_shell_level: Optional[float] = None, mesh_shell_level_pct: float = 90.0,
                   mesh_shell_log_space: Optional[bool] = None, mesh_shell_obj_path: Optional[str] = None,
                   mesh_shell_n_layers: int = 1, mesh_shell_level_pcts=(60.0, 80.0, 95.0),
                   mesh_shell_obj_dir: Optional[str] = None,
                   rng: Optional[np.random.Generator] = None,
                   variant: str = "llvm_ad_rgb", verbose: bool = True
                   ) -> np.ndarray:
    """Ray-trace `cube` (res^3, side `size`, camera looking along +z --
    same convention as raymarch.render_volume) through mitsuba's `volpathmis`
    integrator. Returns a (pixels, pixels, 3) float32 linear-radiance image
    (NOT RGBA/pre-exposed -- feed through output.py's stretch_to_uint8 after
    padding an alpha=1 channel, or tonemap directly).

    Lighting and texture parameters are documented in this module's
    docstring -- four composable light-source options (ambient, central
    source, star sprites, particle-swarm) and two texture/"3D pop" knobs
    (`phase_g`, `albedo_scale`) beyond the existing `sigma_scale`/`max_depth`.

    `particle_pos`/`particle_weight`: full-resolution arrays (e.g. `pf.pos`,
    `pf.mass` or `sum_rhd_bands(pf['PhotonEnergy'])`) -- this function
    subsamples to `particle_n` lights itself (weighted by `particle_weight`,
    without replacement) since embedding hundreds of thousands of point
    lights is impractically slow; pass a `rng` for reproducible subsampling.

    `field_lines`/`field_line_colors`: streamlines from
    `fieldlines.integrate_lines()` (a list of (n_i,3) polylines) + one RGB
    per line (`fieldlines.line_colors_from_values()`), design doc §5.9's
    "field-lines-as-emissive-curves" -- with a caveat found via direct
    testing, not assumed: mitsuba's `linearcurve` shape can't act as an
    `area` emitter in this build (`Shape::pdf_position(): not implemented!`).
    `field_line_mode='emissive_spheres'` (default) works around this with a
    chain of small emissive spheres along each line (glowing look, proven
    mechanism, costs like `particle_pos` -- more lines/`field_line_stride`
    density = slower). `field_line_mode='curve'` uses REAL curve geometry
    instead (thinner, smoother) but is NOT self-emitting -- it's lit by
    whatever other light sources are in the scene, tinted by each line's
    color via `field_line_bsdf` (default a diffuse material); needs
    `field_line_curve_dir` (a directory for the per-line control-point files
    mitsuba's curve plugin requires -- file-based only, no in-memory array
    option) or defaults to `~/.cache/render3d/curves/`.

    `mesh_shell_cube`: a separate gridded scalar cube (e.g. |B|) to extract a
    REAL marching-cubes isosurface mesh from (shells.py, requires the
    optional scikit-image `[mesh]` extra), design doc §5.5/§5.9's "true
    surfaces with specular response" mitsuba deliverable -- unlike field-line
    curves, mesh shapes DO support `area` emitters properly (verified
    directly), so `mesh_shell_emissive` gives a genuinely self-glowing
    isosurface; omit it for a lit, non-emitting surface via `mesh_shell_bsdf`
    (e.g. a metallic `{'type': 'conductor'}` isosurface -- something
    raymarch's translucent-layer `shells` style can't do at all).
    `mesh_shell_level`/`mesh_shell_level_pct`/`mesh_shell_log_space`: see
    shells.marching_cubes_mesh. `mesh_shell_obj_path` defaults to
    `~/.cache/render3d/meshes/shell.obj` (mitsuba's `obj` shape plugin is
    file-based, same pattern as the curve plugins).

    `mesh_shell_opacity<1.0`: light-wrap/leak-through control (Phil,
    2026-07-31: a single fully-opaque shell reads as "almost no bloom/wrap,
    bulk still black" -- it categorically blocks everything behind it).
    Wraps the surface bsdf in mitsuba's `mask` plugin (stochastic partial
    transmission); e.g. 0.3-0.5 lets background/interior light bleed through
    a translucent-looking shell instead of a hard opaque silhouette.

    `mesh_shell_n_layers>1`: NESTED shells at `mesh_shell_level_pcts`
    (outer/faint/large -> inner/bright/dense, see
    shells.nested_marching_cubes_shells) instead of one single-level mesh --
    gives the render actual depth structure (an isosurface alone showed
    "hints of structure... very difficult to parse"; nested layers with
    brightness increasing and opacity decreasing toward the dense inner
    cores let the denser clumps read as glowing through the surrounding
    envelope rather than one flat uniform blob). `mesh_shell_obj_dir`
    (default `~/.cache/render3d/meshes/`) holds one file per layer.
    """
    mi = _ensure_mitsuba(variant)
    res = cube.shape[0]
    half = size / 2.0

    if verbose:
        print(f"mitsuba: mapping cube (res={res}) -> (sigma_t, albedo) grids...")
    sigma_t, albedo = cube_to_medium(cube, tf, size, color_cube=color_cube,
                                     sigma_scale=sigma_scale, albedo_scale=albedo_scale)

    vol_to_world = mi.ScalarTransform4f.translate([-half, -half, -half]) @ mi.ScalarTransform4f.scale([size, size, size])

    phase = {"type": "isotropic"} if abs(phase_g) < 1e-6 else {"type": "hg", "g": phase_g}

    # mitsuba's gridvolume reads a numpy array with REVERSED spatial axis
    # order relative to this project's (i,j,k)=(x,y,z) convention (established
    # via reconstruct.py's meshgrid(indexing='ij') and used consistently by
    # raymarch.py) -- i.e. array axis 0 is read as world Z, axis 2 as world X.
    # Verified directly, not assumed: queried a gridvolume texture built from
    # a distinctly-index-encoded test array at known world coordinates and
    # confirmed the exact reversal. Every POINT-based light in this module
    # (spheres, curves) places `center`/control points directly at raw (x,y,z)
    # world coordinates with no such reversal, so without this transpose the
    # volumetric medium renders with its axes silently permuted relative to
    # every star/particle/field-line light and the camera-frame convention
    # the rest of render3d shares -- found from a real, reproducible bug
    # report (Phil, 2026-07-31): field lines and the gas backdrop appeared
    # systematically misaligned/rotated relative to each other in mitsuba
    # renders, despite both being built from the same rotated particle frame.
    sigma_t_mi = np.ascontiguousarray(sigma_t[..., None].transpose(2, 1, 0, 3))
    albedo_mi = np.ascontiguousarray(albedo.transpose(2, 1, 0, 3))

    scene_dict = {
        "type": "scene",
        "integrator": {"type": "volpathmis", "max_depth": max_depth},
        "sensor": _orthographic_sensor(mi, size, pixels),
        "medium1": {
            "type": "heterogeneous",
            "sigma_t": {"type": "gridvolume", "grid": mi.VolumeGrid(sigma_t_mi), "to_world": vol_to_world},
            "albedo": {"type": "gridvolume", "grid": mi.VolumeGrid(albedo_mi), "to_world": vol_to_world},
            "phase": phase,
        },
        "shape1": {
            "type": "cube",
            "to_world": mi.ScalarTransform4f.scale([half, half, half]),
            "bsdf": {"type": "null"},
            "interior": {"type": "ref", "id": "medium1"},
        },
    }

    if envmap_path:
        # An HDRI background (starfield/nebula/whatever) instead of a flat
        # constant fill -- richer, directional lighting for a genuinely
        # different look, without hand-deriving a sun/sky model that doesn't
        # fit this domain anyway (mitsuba's 'sunsky' plugin is an atmospheric
        # outdoor-scene model; not a good physical fit for a gas cloud in
        # space, so deliberately not wired up here). `envmap_path` takes
        # precedence over `ambient_radiance` -- use one or the other.
        scene_dict["ambient"] = {"type": "envmap", "filename": envmap_path, "scale": envmap_scale}
    elif ambient_radiance > 0:
        # `constant` is an INFINITE emitter -- every camera ray that doesn't
        # hit the medium/a light escapes to this same flat color, so it
        # directly PAINTS THE BACKGROUND at `ambient_radiance`, not just
        # illuminating the medium. Found the hard way (Phil, 2026-07-31):
        # with the default (formerly 1.0) this made empty space read as
        # bright/white -- visually indistinguishable from "very dense,
        # saturated to white" under a colormap that also tops out white, and
        # nothing like the reference images' convention (dark background,
        # only illuminated structure visible). Default is now 0.0 (off);
        # `directional_irradiance` below is the recommended way to light the
        # medium WITHOUT flat-painting empty space, since a directional
        # light only becomes visible where it actually scatters off real
        # material -- true vacuum stays dark regardless of `sigma_t=0` there.
        scene_dict["ambient"] = {"type": "constant",
                                 "radiance": {"type": "rgb", "value": [ambient_radiance * c for c in ambient_color]}}

    if directional_irradiance:
        d = np.asarray(directional_dir, dtype=float)
        d = d / np.linalg.norm(d)
        scene_dict["sun"] = {"type": "directional", "direction": d.tolist(),
                             "irradiance": {"type": "rgb",
                                            "value": [directional_irradiance * c for c in directional_color]}}

    if rim_irradiance:
        d = np.asarray(rim_dir, dtype=float)
        d = d / np.linalg.norm(d)
        scene_dict["rim"] = {"type": "directional", "direction": d.tolist(),
                             "irradiance": {"type": "rgb",
                                            "value": [rim_irradiance * c for c in rim_color]}}

    if central_source_radiance:
        r = central_source_radius if central_source_radius is not None else 0.02 * size
        scene_dict["central_source"] = {
            "type": "sphere", "center": list(central_source_pos), "radius": r,
            "emitter": {"type": "area", "radiance": {"type": "rgb",
                        "value": [central_source_radiance * c for c in central_source_color]}},
        }

    if star_pos is not None and len(star_pos) > 0:
        r = star_radius if star_radius is not None else 0.01 * size
        _add_sphere_lights(mi, scene_dict, "star", star_pos, star_luminosity, r, star_color, star_scale)

    if particle_pos is not None and len(particle_pos) > 0:
        rng = rng or np.random.default_rng()
        n_total = len(particle_pos)
        n_pick = min(particle_n, n_total)
        if particle_weight is not None:
            # Sample in LOG space, not linear -- found necessary via a real
            # comparison, not assumed: 'PhotonEnergy' (an RHD field some
            # snapshots carry, see sum_rhd_bands) spans ~8 orders of
            # magnitude near an SMBH (vs. ~3-4 for mass), so a linear-weighted
            # choice degenerates to picking the same handful of
            # highest-weight particles almost every time -- all `particle_n`
            # lights cluster in one spot instead of usefully spreading. Same
            # failure mode this project already hit for Density (needed
            # log-space reconstruction) and TF percentile calibration (needed
            # volume weighting) -- high-dynamic-range astrophysical fields
            # need log treatment by default, not as a special case.
            w = np.clip(np.asarray(particle_weight, dtype=float), 0, None)
            logw = np.log10(np.clip(w, 1e-30, None))
            logw -= logw.min()
            p = logw / logw.sum() if logw.sum() > 0 else None
        else:
            p = None
        idx = rng.choice(n_total, size=n_pick, replace=False, p=p)
        r = particle_radius if particle_radius is not None else 0.006 * size
        pw = None if particle_weight is None else np.asarray(particle_weight)[idx]
        _add_sphere_lights(mi, scene_dict, "plight", np.asarray(particle_pos)[idx], pw, r,
                           particle_color, particle_scale)
        if verbose:
            print(f"mitsuba: added {n_pick} particle-swarm lights (of {n_total} candidates)")

    if field_lines:
        r = field_line_radius if field_line_radius is not None else 0.004 * size
        colors = field_line_colors if field_line_colors is not None else \
            np.tile([1.0, 1.0, 1.0], (len(field_lines), 1))
        if field_line_mode == "emissive_spheres":
            _add_fieldline_sphere_chains(mi, scene_dict, field_lines, colors, r, field_line_emissive,
                                         stride=field_line_stride)
        elif field_line_mode == "curve":
            curve_dir = field_line_curve_dir or os.path.expanduser("~/.cache/render3d/curves")
            _add_fieldline_curves(mi, scene_dict, field_lines, colors, r, curve_dir, bsdf=field_line_bsdf)
        else:
            raise ValueError(f"field_line_mode='{field_line_mode}' unknown; use 'emissive_spheres' or 'curve'")
        if verbose:
            print(f"mitsuba: added {len(field_lines)} field lines (mode={field_line_mode})")

    if mesh_shell_cube is not None and mesh_shell_n_layers > 1:
        obj_dir = mesh_shell_obj_dir or os.path.expanduser("~/.cache/render3d/meshes")
        pcts = mesh_shell_level_pcts if len(mesh_shell_level_pcts) == mesh_shell_n_layers else \
            np.linspace(60.0, 95.0, mesh_shell_n_layers).tolist()
        n_verts, n_faces = _add_nested_shell_meshes(scene_dict, mesh_shell_cube, size, obj_dir,
                                                    bsdf=mesh_shell_bsdf, level_pcts=pcts, log_space=mesh_shell_log_space)
        if verbose:
            print(f"mitsuba: added {mesh_shell_n_layers} nested shell meshes ({n_verts} verts, {n_faces} faces total)")
    elif mesh_shell_cube is not None:
        obj_path = mesh_shell_obj_path or os.path.expanduser("~/.cache/render3d/meshes/shell.obj")
        n_verts, n_faces = _add_shell_mesh(scene_dict, mesh_shell_cube, size, obj_path,
                                           color=mesh_shell_color, emissive=mesh_shell_emissive,
                                           bsdf=mesh_shell_bsdf, opacity=mesh_shell_opacity, level=mesh_shell_level,
                                           level_pct=mesh_shell_level_pct, log_space=mesh_shell_log_space)
        if verbose:
            print(f"mitsuba: added marching-cubes shell mesh ({n_verts} verts, {n_faces} faces)")

    if verbose:
        print(f"mitsuba: rendering {pixels}x{pixels} at spp={spp} (variant={variant})...")
    scene = mi.load_dict(scene_dict)
    image = mi.render(scene, spp=spp)
    arr = np.array(image, dtype=np.float32)
    # Real bug fixed 2026-08-01, found by Phil directly comparing a mitsuba
    # render against the same field's raymarch render and a raw particle
    # scatter (ground truth) -- confirmed empirically with a synthetic
    # single-axis (+y only) perturbation test, not just theorized: mitsuba's
    # film has row 0 = the TOP of the rendered image (world +y, given this
    # module's `up=[0,1,0]` camera setup), but output.py always displays via
    # `imshow(image, origin="lower")`, which puts array row 0 at the BOTTOM
    # of the plot. Left unflipped, a +y perturbation that mitsuba correctly
    # rendered near its own row 0 (top of ITS frame) would display near the
    # BOTTOM of the saved PNG -- a real vertical flip, not a style
    # difference (this is very likely what Phil described as a mitsuba
    # render being "flipped vertically" relative to a reference). raymarch/
    # splat were separately fixed in the same pass so their OWN row 0 is
    # already "low y" (bottom) -- flipping here makes mitsuba match that
    # same convention rather than picking an arbitrary third one.
    #
    # SECOND, separate real bug found in the same investigation: a clean
    # visual test (a single compact clump placed at +x only, nothing else
    # asymmetric) showed the clump on the RIGHT in raymarch (correct) but
    # the LEFT in mitsuba (`tests/gallery/xcheck_raymarch.png` vs.
    # `xcheck_mitsuba.png`) -- a genuine horizontal mirror, independent of
    # the vertical-flip bug above (Mike Grudic's meshoid/this project's own
    # mitsuba integration has a documented history of axis-order bugs, see
    # HANDOFF.md's "Real bug #3" for the earlier medium-vs-point-light
    # permutation fix; this is a different, newly-found one, in the
    # camera/film convention itself rather than the volume grid). Fixed the
    # same way: flip the returned array's column axis too, correcting
    # world x -> image column direction to match raymarch/splat without
    # having to unpick exactly which part of mitsuba's sensor convention
    # caused it.
    arr = arr[::-1, ::-1, :]
    if firefly_clamp is not None and firefly_clamp > 1.0:
        from scipy.ndimage import median_filter
        lum = 0.2126 * arr[..., 0] + 0.7152 * arr[..., 1] + 0.0722 * arr[..., 2]
        med_lum = median_filter(lum, size=3)
        spikes = lum > (firefly_clamp * np.maximum(med_lum, 1e-6))
        if np.any(spikes):
            for c in range(3):
                med_c = median_filter(arr[..., c], size=3)
                arr[..., c] = np.where(spikes, med_c, arr[..., c])
    if verbose:
        print(f"mitsuba: done, radiance range [{arr.min():.4g}, {arr.max():.4g}]")
    return arr
