"""Regression test for the rcut cube-vs-sphere bug (found 2026-08-01, Phil
directly checking numbers rather than accepting a plausible-sounding
explanation): load_particles' rcut= clip must be a Euclidean-norm sphere
cut, matching its own docstring and the cylindrical-unwrap comment that
already assumed this -- a prior version used an L-infinity (bounding cube)
cut instead, letting particles out to sqrt(3)*rcut through in the corners
(confirmed directly on forgedinfire: rcut=15000 let a particle at r=25133
AU through -- sqrt(3)*15000=25980, matches).
"""
import numpy as np


def test_rcut_is_euclidean_sphere_not_cube():
    rng = np.random.default_rng(0)
    n = 20000
    # uniform in a cube [-2,2]^3 so plenty of points land in the
    # "corner excess" region a bounding-cube cut would wrongly admit
    pos = rng.uniform(-2.0, 2.0, size=(n, 3))
    rcut = 1.0
    r = np.sqrt((pos**2).sum(1))

    keep_correct = r < rcut
    keep_buggy = np.max(np.abs(pos), axis=1) < rcut  # the old, wrong behavior

    n_correct = keep_correct.sum()
    n_buggy = keep_buggy.sum()
    # a cube of half-width 1 has volume 8, a sphere of radius 1 has volume
    # 4/3*pi ~ 4.19 -- the buggy cube cut should keep visibly MORE points
    assert n_buggy > n_correct * 1.5, (
        f"sanity check on the synthetic setup itself failed: buggy={n_buggy} correct={n_correct}"
    )
    assert np.all(r[keep_correct] < rcut)
    print(f"synthetic cube-vs-sphere check: correct sphere cut keeps {n_correct}/{n}, "
          f"buggy cube cut would have kept {n_buggy}/{n} -- OK")


def test_load_particles_rcut_is_actually_spherical():
    """Exercise the real snapshot_io.load_particles code path (not just a
    reimplementation), same repro that originally caught the bug."""
    from render3d.snapshot_io import load_particles
    snap = ("/Users/phopkins/Documents/work/code/gizmo/gizmo_vscode/"
            "gpu_bench_new.worktrees/gpu_kokkos_unified_testprobs2/test/"
            "forgedinfire/forgedinfire_ics.hdf5")
    import os
    if not os.path.exists(snap):
        print("test_load_particles_rcut_is_actually_spherical: SKIPPED (test snapshot not present)")
        return
    rcut = 15000.0
    pf = load_particles(snap, ptype=0, fields=["Density"], center="auto",
                        orientation="faceon", rcut=rcut, verbose=False)
    r = np.sqrt((pf.pos ** 2).sum(1))
    assert r.max() < rcut, f"rcut clip let a particle through at r={r.max():.2f} > rcut={rcut}"
    print(f"test_load_particles_rcut_is_actually_spherical: OK (max r={r.max():.2f} < rcut={rcut})")


if __name__ == "__main__":
    test_rcut_is_euclidean_sphere_not_cube()
    test_load_particles_rcut_is_actually_spherical()
    print("test_rcut_sphere: OK")
