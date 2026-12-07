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
from render3d import render_snapshot, list_presets

# See all built-in scale-invariant presets:
print(list_presets())

# Render any GIZMO snapshot with a one-liner preset:
render_snapshot("/path/to/snapshot.hdf5", preset="cutaway_obsidian",
                orientation="edgeon", fov=1000.0, fname="out.png")
```

Every preset below is **scale-invariant** (density thresholds anchor automatically to the 99.999th percentile of the gridded cube) and every underlying parameter can be overridden via keyword arguments (e.g., `tilt_deg=24.0`, `logtail_dex=2.0`, `cam_elev_deg=22.0`, `res=384`, `pixels=1024`).

---

## Worked Examples & Built-In Presets

### 1. Solid Cutaway + Atmospheric Mist (`cutaway_obsidian`, `cutaway_copper`, `cutaway_mist`, `cutaway_amber`, `cutaway_solid`)
Blender-style ray-marched midplane cutaway with soft shadows, ambient occlusion, blackbody interior incandescence, and mutually-occluded volumetric mist (`render3d/solid.py`).

| `preset="cutaway_obsidian"` | `preset="cutaway_copper"` |
| :---: | :---: |
| ![cutaway_obsidian](docs/examples/example_cutaway_obsidian.png) | ![cutaway_copper](docs/examples/example_cutaway_copper.png) |

```python
# Dark obsidian surface + high AO + ice rim + magma interior + blue mist
render_snapshot(SNAP, preset="cutaway_obsidian", orientation="edgeon", fov=1000.0, res=384, fname="cutaway_obsidian.png")

# Companion surface/mist palettes: "cutaway_copper", "cutaway_mist", "cutaway_amber", "cutaway_solid" (sculpted solid atmosphere, no mist)
render_snapshot(SNAP, preset="cutaway_copper", orientation="edgeon", fov=1000.0, res=384, fname="cutaway_copper.png")
```

### 2. Dex-Spaced Translucent Isosurface Shells (`shells_crystal`, `shells_oblique`, `shells_hybrid`)
Nested see-through density contours spanning 4.8–5.5 orders of magnitude so interior filaments shine directly through outer translucent shells.

| `preset="shells_crystal"` (edge-on glassy) | `preset="shells_oblique"` (`+24°` 5.5-dex nested) |
| :---: | :---: |
| ![shells_crystal](docs/examples/example_shells_crystal.png) | ![shells_oblique](docs/examples/example_shells_oblique.png) |

```python
# Razor-thin edge-on glassy contours with Fresnel rim lighting
render_snapshot(SNAP, preset="shells_crystal", orientation="edgeon", fov=1000.0, res=384, fname="shells_crystal.png")

# +24° oblique 5.5-dex transparent gradient-rim shells (auto-applies tilt_deg=24.0)
render_snapshot(SNAP, preset="shells_oblique", orientation="edgeon", fov=1000.0, res=384, fname="shells_oblique.png")

# Classic edge-on hybrid shells (or swap cmap="shells_navy_cyan_gold" / "plasma")
render_snapshot(SNAP, preset="shells_hybrid", orientation="edgeon", fov=1000.0, res=384, fname="shells_hybrid.png")
```

### 3. Oblique Multi-Scale Relief (`oblique_relief`, `oblique_relief_violet`)
Column + depth-normal shaded oblique relief with a separately masked diffuse outer halo.

| `preset="oblique_relief"` (icy-blue / silver-gold) | `preset="oblique_relief_violet"` (violet-gold + deep-indigo halo) |
| :---: | :---: |
| ![oblique_relief](docs/examples/example_oblique_relief.png) | ![oblique_relief_violet](docs/examples/example_oblique_relief_violet.png) |

```python
# Icy-blue / silver-gold oblique relief with bold diffuse outer haze
render_snapshot(SNAP, preset="oblique_relief", orientation="edgeon", fov=1000.0, res=384, fname="oblique_relief.png")

# Violet-gold oblique relief + deep-indigo halo (great for ringed tori / cavities)
render_snapshot(SNAP, preset="oblique_relief_violet", orientation="edgeon", fov=20000.0, res=384, fname="oblique_relief_violet.png")
```

### 4. Spectral Dust Radiative Transfer (`spectral_rt`)
Fast multi-band spectral dust RT in muted dusty-rose / slate-blue with a structured logarithmic outer veil (`logtail_dex=3.0`) below the main density floor so faint plumes fade smoothly into black without brightening or shifting the dense disk.

| `preset="spectral_rt"` |
| :---: |
| ![spectral_rt](docs/examples/example_spectral_rt.png) |

```python
render_snapshot(SNAP, preset="spectral_rt", orientation="edgeon", fov=1000.0, res=384,
                logtail_dex=3.0, fname="spectral_rt.png")
```

### 5. Mitsuba 3D Painterly Volumetric Clouds (`clouds_warm`, `clouds_blue`)
Path-traced 3D roiling cumulus clouds (`pip install -e .[mitsuba]`) using tight density windows and high optical depth so foreground clouds cast genuine 3D shadows over an internal central source.

| `preset="clouds_warm"` (warm dark-key 3D clouds) | `preset="clouds_blue"` (Density × Temperature blue cumulus) |
| :---: | :---: |
| ![clouds_warm](docs/examples/example_clouds_warm.png) | ![clouds_blue](docs/examples/example_clouds_blue.png) |

```python
# Warm dark-key 3D clouds with buried central glow
render_snapshot(SNAP, preset="clouds_warm", orientation="edgeon", fov=1000.0, res=384, spp=96, fname="clouds_warm.png")

# Blue Density x Temperature roiling 3D cumulus clouds
render_snapshot(SNAP, preset="clouds_blue", orientation="edgeon", fov=1000.0, res=384, spp=96, fname="clouds_blue.png")
```

---

## Cross-Regime, Viewing-Angle & Multi-Scale Examples (Zero Tuning)

Because every preset anchors density thresholds automatically to `p99.999`, the exact same one-liner cross-applies across **>15 orders of magnitude in physical scale** (from planetary collisions to cosmological galaxies), multiple viewing angles (`edgeon`, `tilt_deg=35`, `faceon`), and multi-scale FOV zooms without hand-tuning:

| Inner Funnel (`fov=300 AU`, `cutaway_obsidian`) | Outer Torus (`fov=4000 AU`, `cutaway_obsidian`) | Face-On Vortex (`orientation="faceon"`, `shells_crystal`) |
| :---: | :---: | :---: |
| ![300 AU cutaway](docs/examples/cross_fov_300AU_obsidian.png) | ![4000 AU cutaway](docs/examples/cross_fov_4000AU_obsidian.png) | ![face-on shells](docs/examples/cross_faceon_shells_crystal.png) |

| High-Eddington Disk (`oblique_relief_violet`) | High-Eddington Disk (`cutaway_obsidian`) | FIRE Cosmological Galaxy (`140 kpc`, `shells_crystal`) |
| :---: | :---: | :---: |
| ![snap819 spiral](docs/examples/cross_snap819_violet_spiral.png) | ![snap819 obsidian](docs/examples/cross_snap819_obsidian.png) | ![FIRE galaxy shells](docs/examples/cross_fire_galaxy_shells.png) |

| FIRE Galaxy (`140 kpc`, `cutaway_obsidian`) | Ice Giant Impact (`shells_crystal`) | Ice Giant Impact (`cutaway_copper`) |
| :---: | :---: | :---: |
| ![FIRE galaxy obsidian](docs/examples/cross_fire_galaxy_obsidian.png) | ![Giant impact shells](docs/examples/cross_giant_impact_shells.png) | ![Giant impact copper](docs/examples/cross_giant_impact_copper.png) |

```python
# Multi-scale FOV zoom & viewing-angle sweep (zero parameter changes)
render_snapshot(DISK_SNAP, preset="cutaway_obsidian", orientation="edgeon", fov=300.0, fname="zoom_300AU.png")
render_snapshot(DISK_SNAP, preset="cutaway_obsidian", orientation="edgeon", fov=4000.0, fname="zoom_4000AU.png")
render_snapshot(DISK_SNAP, preset="shells_crystal", orientation="faceon", fov=1000.0, fname="faceon_shells.png")

# Cross-regime one-liners (galaxies & planetary impacts)
render_snapshot(FIRE_GALAXY, preset="shells_crystal", orientation="faceon", fov=140.0, res=256, fname="fire_shells.png")
render_snapshot(GIANT_IMPACT, preset="cutaway_copper", orientation="faceon", fov=1.2e10, res=256, fname="gi_copper.png")
```

---

## Lower-Level API & Custom Tuning

`render3d/api.py`'s module docstring has additional low-level starting points (custom transfer functions, idealized-test-problem gotchas, marching-cubes isosurface meshes, and magnetic field lines) — read it with `python -c "import render3d.api; help(render3d.api)"` or open the file.

For reusing a loaded particle set/grid across several renders, or working with raw arrays instead of a snapshot file:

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
