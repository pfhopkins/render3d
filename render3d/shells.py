"""Isosurface shells: sharp translucent layers for raymarch (already the
default `style='shells'` via `transfer.shells()` -- see that module), REAL
marching-cubes MESH geometry for mitsuba (design doc §5.5/§5.9: "marching_cubes
mesh path (scikit-image, [mesh] extra) only for the mitsuba backend where
true surfaces with specular response pay off"). A mesh is genuinely different
from raymarch's translucent-layer approximation -- a real solid surface that
can reflect/refract/emit, not a summed stack of Gaussian opacity layers --
which is the actual payoff of building this specifically for mitsuba.

Requires the optional `[mesh]` extra (scikit-image) -- NOT a core dependency
(not in pyproject.toml's base `dependencies`), imported lazily here so the
rest of the package works without it installed.
"""
from __future__ import annotations

import os
from typing import Optional, Tuple

import numpy as np


def marching_cubes_mesh(cube: np.ndarray, size: float, level: Optional[float] = None,
                        level_pct: float = 90.0, log_space: Optional[bool] = None
                        ) -> Tuple[np.ndarray, np.ndarray]:
    """Extract an isosurface mesh from a gridded scalar `cube` (res^3, side
    `size` -- same convention as gridding.grid_field/raymarch.render_volume:
    camera looks along +z, box spans [-size/2, size/2]). `level` (auto: the
    `level_pct`-th percentile of the field, in LOG space by default for a
    strictly-positive field -- same rationale as reconstruct.py/transfer.py's
    log-space handling of high-dynamic-range astrophysical fields; a linear
    percentile would put the isosurface somewhere physically meaningless for
    a 6+ dex quantity like Density). Returns `(vertices, faces)`: vertices
    already in the SAME physical frame the volumetric cube/camera use (not
    voxel-index space), faces as an (M,3) int index array."""
    from skimage.measure import marching_cubes
    res = cube.shape[0]

    use_log = log_space if log_space is not None else bool(np.all(cube > 0))
    field = np.log10(np.clip(cube, 1e-300, None)) if use_log else cube

    if level is None:
        finite = field[np.isfinite(field)]
        level = float(np.percentile(finite, level_pct))

    verts, faces, normals, values = marching_cubes(field, level=level)
    # voxel-index space [0, res-1] -> physical [-size/2, size/2] (matches
    # gridding.grid_field's cell-center convention closely enough for a
    # visual isosurface; not sub-voxel-precise, not needed for that purpose).
    verts_phys = (verts / (res - 1)) * size - size / 2.0
    return verts_phys.astype(np.float64), faces.astype(np.int64)


def nested_marching_cubes_shells(cube: np.ndarray, size: float, level_pcts=(60.0, 80.0, 95.0),
                                 log_space: Optional[bool] = None) -> list:
    """Multiple isosurfaces at different percentile thresholds -- the mesh
    analogue of transfer.shells()'s nested-layers concept, but as real
    geometry instead of stacked Gaussian opacity layers (design doc §5.5:
    "true surfaces ... where the mitsuba backend pays off"). One level alone
    reads as a single opaque blob with almost no internal structure visible
    (Phil, 2026-07-31: "so little... very difficult" to parse); nested
    shells at increasing density thresholds give real depth layers -- an
    outer, larger, LOWER-density surface (the bulk of what's above the
    weakest threshold) and inner, smaller, denser cores nested within it,
    each paired with its own opacity/brightness by the caller (see
    mitsuba_backend.py's `mesh_shell_levels=` -- typically fainter/more
    translucent outer layers, brighter/more opaque inner cores, so light
    from the dense cores can read as glowing through the surrounding
    envelope rather than everything being one flat uniform-brightness blob).
    Returns a list of `(vertices, faces, level_pct)` tuples, one per level,
    outermost (lowest level_pct) first."""
    return [(*marching_cubes_mesh(cube, size, level_pct=lp, log_space=log_space), lp)
            for lp in sorted(level_pcts)]


def write_obj(path: str, vertices: np.ndarray, faces: np.ndarray):
    """Minimal Wavefront OBJ writer. mitsuba's `obj` shape plugin loads
    triangle meshes from a standard file -- same file-based pattern this
    project already uses for field-line curves (mitsuba_backend.py), not a
    new convention."""
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(path, "w") as f:
        for v in vertices:
            f.write(f"v {v[0]} {v[1]} {v[2]}\n")
        for face in faces:
            f.write(f"f {face[0] + 1} {face[1] + 1} {face[2] + 1}\n")
