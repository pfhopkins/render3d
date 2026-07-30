# render3d

Static "looks-3D" volumetric renders of GIZMO-family SPH/particle simulation
snapshots — occlusion, translucency, shading, and depth fog in a single
publication-quality 2D image. Not interactive, not stereoscopic: a rendering
tool for pretty pictures, built on top of [meshoid](https://github.com/mikegrudic/meshoid).

Status: early development (Phase 0 — data layer + gridding). See
`docs/DESIGN.md` for the full design/implementation plan.

## Install

```
pip install -e .
```

Requires Python >=3.10, numpy, scipy, numba, h5py, matplotlib, meshoid>=1.50.
Optional extras: `pip install -e .[mitsuba]`, `pip install -e .[mesh]`.

## Quick look (current API surface)

```python
from render3d import load_particles, grid_field

pf = load_particles("/path/to/snapshot.hdf5", ptype=0,
                     fields=["Density", "Temperature", "MagneticField"],
                     center="auto", orientation="edgeon")
cube = grid_field(pf, "Density", res=256, size=2e4)
```

The full `render_snapshot(...)` one-call rendering API lands in later phases.
