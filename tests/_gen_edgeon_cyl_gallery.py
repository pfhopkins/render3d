"""One-off gallery-generation script for HANDOFF RESUME-HERE items 1+2
(2026-07-31 follow-up session): re-test plain Cartesian edge-on with the
corrected low_pct (item 7's fix), and confirm the new orientation='edgeon_cyl'
cylindrical unwrap alongside it. Not a permanent test -- plain script,
mirrors render_helpers.render_pair's style but needs a third orientation
render_pair doesn't support.

Run: $P tests/_gen_edgeon_cyl_gallery.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
from render_helpers import GALLERY

from render3d import render_snapshot
from render3d import output

SNAP = ("/Users/phopkins/Documents/work/code/gizmo/gizmo_vscode/gpu_bench_new.worktrees/"
        "gpu_kokkos_unified_testprobs2/test/forgedinfire/forgedinfire_ics.hdf5")

os.makedirs(GALLERY, exist_ok=True)

# low_pct per-FOV, matching the item-7 diagnostic sweep's finding that a
# wider FOV needs a HIGHER low_pct (proportionally more diffuse-envelope
# volume in frame) -- see HANDOFF.md item 7 and diag_lowpct_*/
# diag_fov5000_lowpct_*.png (archived this session).
CASES = [
    (2000.0, 95.0),
    (5000.0, 98.0),
]

for fov, low_pct in CASES:
    for orientation, tag in [("faceon", "faceon"), ("edgeon", "edgeon"), ("edgeon_cyl", "edgeoncyl")]:
        fname = os.path.join(GALLERY, f"retest_{tag}_fov{int(fov)}_lowpct{low_pct:g}.png")
        img = render_snapshot(SNAP, ptype=0, field="Density", style="cloud",
                              center="ptype3", orientation=orientation,
                              fov=fov, res=256, pixels=1024, supersample=2,
                              low_pct=low_pct, backend="raymarch",
                              fname=fname, verbose=True)
        print("saved", fname)

print("done")
