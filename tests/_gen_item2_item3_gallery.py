"""Generate item-2 (structure-loss / hole fix verification) and item-3
(shells style, never shown before) gallery renders on forgedinfire, per
Phil's 2026-07-31 feedback. Not a permanent test -- a one-off gallery
generation script, kept only as long as useful (mirrors the pattern of
tests/_gen_edgeon_cyl_gallery.py from the prior session).
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from render_helpers import render_pair

SNAP = "/Users/phopkins/Documents/work/code/gizmo/gizmo_vscode/gpu_bench_new.worktrees/gpu_kokkos_unified_testprobs2/test/forgedinfire/forgedinfire_ics.hdf5"

# --- Item 2: cloud renders at a range of FOVs, using the corrected low_pct
# per FOV (from the prior session's disk-visibility finding), now with the
# reconstruct.py slope-limiter fix in place -- verify no center hole and
# check for recovered small/large-scale substructure.
for fov, low_pct in [(2000.0, 95.0), (5000.0, 98.0), (50000.0, 99.0)]:
    render_pair(SNAP, "Density", "cloud", fov, res=256, pixels=768,
                prefix=f"item2_cloud_fov{int(fov)}", low_pct=low_pct, center="auto")

# --- Item 3: shells renders, both orientations, a couple FOVs -- never
# shown to Phil before despite being implemented since Phase 1.
for fov, low_pct in [(2000.0, 95.0), (5000.0, 98.0)]:
    render_pair(SNAP, "Density", "shells", fov, res=256, pixels=768,
                prefix=f"item3_shells_fov{int(fov)}", low_pct=low_pct, center="auto")

print("DONE")
