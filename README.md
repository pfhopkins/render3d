# render3d

Static "looks-3D" volumetric renders of GIZMO-family SPH/particle simulation
snapshots — occlusion, translucency, shading, and depth fog in a single
publication-quality 2D image. Not interactive, not stereoscopic: a rendering
tool for pretty pictures, built on top of [meshoid](https://github.com/mikegrudic/meshoid).

**Design goal: this is a plain Python tool you drive yourself from a script
or REPL, not something that requires an AI assistant in the loop.** The
worked examples below (and the longer set in `render3d/api.py`'s module
docstring) are real, runnable one-liners to start tuning from directly.
Bug-fixing/backend work happens in code + `HANDOFF.md` (git-ignored, session
history); how an image should actually *look* is your call to make by
editing these parameters yourself, not something to route through Claude.

Status: Phases 0-5 built (raymarch + splat + mitsuba backends; cloud/shells/
phase/lines/mesh-shell styles). Phase 4 (generality hardening across
snapshot types, production tuning) in progress. See `docs/DESIGN.md` for the
full design/implementation plan and `HANDOFF.md` for current session state.

## Install

```
pip install -e .
```

Requires Python >=3.10, numpy, scipy, numba, h5py, matplotlib, meshoid>=1.50.
Optional extras: `pip install -e .[mitsuba]`, `pip install -e .[mesh]`.

## Quickstart

```python
from render3d import render_snapshot

render_snapshot("/path/to/snapshot.hdf5", field="Density", style="cloud",
                 orientation="edgeon", fname="out.png")
```

That's the whole API surface for a first look. `render3d/api.py`'s module
docstring has six more worked-and-verified starting points (nested density
shells, idealized-test-problem gotchas, a lit mitsuba medium with a real
light source, a real solid isosurface mesh, and field lines) — read it with
`python -c "import render3d.api; help(render3d.api)"` or just open the file.
Every example there is meant to be copy-pasted into your own script and
hand-tuned from — the specific numeric parameters (percentiles, opacity
curves, shell counts) are starting points, not final answers.

For lower-level control (reuse a loaded particle set/grid across several
renders, or work with raw arrays instead of a snapshot file):

```python
from render3d import load_particles, grid_field

pf = load_particles("/path/to/snapshot.hdf5", ptype=0,
                     fields=["Density", "Temperature", "MagneticField"],
                     center="auto", orientation="edgeon")
cube = grid_field(pf, "Density", res=256, size=2e4)
```

## A few things worth knowing before you start tuning

- **Percentile defaults are not universal across snapshot types.** A
  turbulent/self-gravitating zoom snapshot and an idealized test problem
  (Sedov blast, uniform-box collapse test) have very differently-shaped
  density distributions — a percentile choice tuned for one can land in a
  near-degenerate flat plateau on the other and trace numerical noise
  instead of real structure. Check `render3d.transfer.auto_log_range`'s
  output (or just `np.percentile` the field yourself) before assuming a
  default `low_pct`/`high_pct` is right for a new snapshot.
- **`style='shells'` is a transfer-function trick (discrete opacity spikes
  at density thresholds), not real geometry** — it can look ragged if the
  underlying field has any small-scale noise, since it's tracing raw
  threshold crossings everywhere in the volume, not one connected surface.
  For real solid/translucent geometry, use the mitsuba backend's
  `mesh_shell_*` options (`shells.py`'s marching-cubes path) instead.
- **`res=` (the gridded cube resolution) is what caps real spatial detail
  for the raymarch backend, not `pixels=`.** No amount of supersampling
  recovers structure finer than one cube cell.
- **`orientation='edgeon_cyl'`/`'cylindrical'` is disabled** (raises
  `NotImplementedError`) — a confirmed real coordinate-fold artifact, not
  yet replaced with a correct implementation. See `snapshot_io.py`.
