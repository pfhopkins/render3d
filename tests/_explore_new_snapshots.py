"""Exploratory rendering pass over the 6 new test snapshots Phil provided
(2026-07-31), item 5 of his feedback. Not a permanent regression test --
one-off exploration/hardening script. Symlinks under
/Users/phopkins/Downloads/sims_quicklook/snaps_for_imagetesting/ are broken
(relative targets that don't resolve from that directory); resolved to their
real location on the external volume directly below.
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from render_helpers import GALLERY
from render3d import render_snapshot

os.makedirs(GALLERY, exist_ok=True)

SNAPS = {
    "blob": "/Volumes/phopkins_gamesandmore/more_projects_2025/gizmo_vscode/gpu_bench_new.worktrees/gpu_kokkos_unified/test/blob/output/snapshot_004.hdf5",
    "core": "/Volumes/phopkins_gamesandmore/more_projects_2025/gizmo_vscode/gpu_bench_new.worktrees/gpu_kokkos_unified/test/core/output/snapshot_040.hdf5",
    "fire_m11i": "/Volumes/phopkins_gamesandmore/more_projects_2025/gizmo_vscode/gpu_bench_new.worktrees/modeA_perfopts/test/fire/snapshot_045.hdf5",
    "forgedinfire_lowres": "/Volumes/phopkins_gamesandmore/more_projects_2025/gizmo_vscode/gpu_bench_new.worktrees/gpu_kokkos_unified_testprobs2/test/forgedinfire/snapshot_000.hdf5",
    "forgedinfire_midres": "/Users/phopkins/Downloads/sims_quicklook/snaps_for_imagetesting/forgedinfire_midres/snapshot_2821.hdf5",
    "sbcluster": "/Volumes/phopkins_gamesandmore/more_projects_2025/gizmo_vscode/gpu_bench_new.worktrees/gpu_kokkos_unified/test/sbcluster/output/snapshot_006.hdf5",
    "sedov": "/Volumes/phopkins_gamesandmore/more_projects_2025/gizmo_vscode/gpu_bench_new.worktrees/gpu_kokkos_unified/test/sedov/output/snapshot_011.hdf5",
}

which = sys.argv[1] if len(sys.argv) > 1 else None

def do(name, **kwargs):
    if which and not name.startswith(which):
        return
    print(f"\n=== {name} ===")
    try:
        render_snapshot(fname=os.path.join(GALLERY, f"{name}.png"), **kwargs)
        print(f"  OK -> {name}.png")
    except Exception as e:
        print(f"  FAILED: {type(e).__name__}: {e}")


# --- sedov: spherical blast, box=6, centered at (3,3,3), no rotation/disk.
do("sedov_faceon", source=SNAPS["sedov"], field="Density", style="cloud",
   center=(3, 3, 3), orientation=(30, 45, 0), fov=6.0, res=256, pixels=768,
   periodic=False, low_pct=10.0, verbose=True)

# --- core: small-scale collapsing core, box=0.15, has B field too.
do("core_density", source=SNAPS["core"], field="Density", style="cloud",
   center="auto", orientation=(30, 45, 0), fov=0.12, res=256, pixels=768,
   periodic=False, low_pct=30.0, verbose=True)

# --- sbcluster: star-cluster formation, gas+collisionless, box=1.
do("sbcluster_density", source=SNAPS["sbcluster"], field="Density", style="cloud",
   center="auto", orientation=(30, 45, 0), fov=0.6, res=256, pixels=768,
   periodic=False, low_pct=30.0, verbose=True)

# --- blob: cloud-crushing wind tunnel, box 2000 (x,y) x much-longer z.
do("blob_density", source=SNAPS["blob"], field="Density", style="cloud",
   center="auto", orientation=(30, 45, 0), fov=800.0, res=256, pixels=768,
   periodic=False, low_pct=30.0, verbose=True)

# --- fire_m11i: real cosmological zoom, has a real disk -- try faceon/edgeon.
do("fire_m11i_faceon", source=SNAPS["fire_m11i"], field="Density", style="cloud",
   ptype=0, center="auto", orientation="faceon", fov=15.0, res=256, pixels=768,
   periodic=False, low_pct=70.0, verbose=True)
do("fire_m11i_edgeon", source=SNAPS["fire_m11i"], field="Density", style="cloud",
   ptype=0, center="auto", orientation="edgeon", fov=15.0, res=256, pixels=768,
   periodic=False, low_pct=70.0, verbose=True)
do("fire_m11i_faceon_wide", source=SNAPS["fire_m11i"], field="Density", style="cloud",
   ptype=0, center="auto", orientation="faceon", fov=200.0, res=256, pixels=768,
   periodic=False, low_pct=50.0, verbose=True)

# --- forgedinfire_lowres: same object as the primary test snapshot, different
# (later) snapshot number -- sanity check the pipeline on a second snapshot
# of the already-validated object.
do("forgedinfire_lowres_faceon", source=SNAPS["forgedinfire_lowres"], field="Density", style="cloud",
   center="auto", orientation="faceon", fov=5000.0, res=256, pixels=768,
   periodic=False, low_pct=98.0, verbose=True)
do("forgedinfire_lowres_edgeon", source=SNAPS["forgedinfire_lowres"], field="Density", style="cloud",
   center="auto", orientation="edgeon", fov=5000.0, res=256, pixels=768,
   periodic=False, low_pct=98.0, verbose=True)

# --- forgedinfire_midres: higher-res version -- direct cross-check of item 2
# (structure recovery) at higher fidelity, same object/scale as the primary
# test snapshot.
do("forgedinfire_midres_faceon", source=SNAPS["forgedinfire_midres"], field="Density", style="cloud",
   center="auto", orientation="faceon", fov=5000.0, res=256, pixels=768,
   periodic=False, low_pct=98.0, verbose=True)
do("forgedinfire_midres_edgeon", source=SNAPS["forgedinfire_midres"], field="Density", style="cloud",
   center="auto", orientation="edgeon", fov=5000.0, res=256, pixels=768,
   periodic=False, low_pct=98.0, verbose=True)
do("forgedinfire_midres_faceon_2000", source=SNAPS["forgedinfire_midres"], field="Density", style="cloud",
   center="auto", orientation="faceon", fov=2000.0, res=256, pixels=768,
   periodic=False, low_pct=95.0, verbose=True)

print("\nDONE")
