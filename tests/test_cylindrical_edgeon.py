"""Regression test for orientation='edgeon_cyl' (design doc / HANDOFF item 1,
2026-07-31 session): the signed-cylindrical-radius "unwrap" ported from
pfh_python's FIRE zoom-analysis convention (superzoom_rad.py's
examine_torques/torque_map/szoom_inner_explore, mm_coordinates.py's
coordinates_rotate(coordinates_cylindrical=1)) -- see
render3d/snapshot_io.py:_cylindrical_unwrap's docstring for the full
derivation this test checks against.

Three levels: (1) a pure unit test of `_cylindrical_unwrap` on synthetic
face-on-frame points with known, hand-computed expected output (no snapshot
needed); (2) an end-to-end check against the real forgedinfire snapshot that
'edgeon_cyl' positions are exactly the expected nonlinear function of
'faceon' positions -- catches any drift in how the two orientations'
rotation matrices relate (e.g. if a future edit accidentally added the extra
90-degree twist to the cylindrical path, or changed which axis is used for
depth) that a pure unit test of `_cylindrical_unwrap` alone couldn't catch;
(3) a regression test for a REAL bug found while building this feature (see
below).
"""
import numpy as np

from render3d.snapshot_io import _cylindrical_unwrap


def test_cylindrical_unwrap_signed_radius_and_axes():
    # Four points in a face-on frame [x_disk, y_disk, z_L]:
    #   A: near side (x>0), on-axis in y  -> R=3, sign=+1
    #   B: near side (x>0), off-axis in y -> R=5, sign=+1
    #   C: far side (x<0), same |x|,|y| as B -> R=5, sign=-1
    #   D: x exactly 0 (edge case) -> sign convention must not crash / must pick +1
    pos_faceon = np.array([
        [3.0, 0.0, 1.0],
        [3.0, 4.0, -2.0],
        [-3.0, 4.0, -2.0],
        [0.0, 4.0, 0.5],
    ])
    out = _cylindrical_unwrap(pos_faceon)
    assert out.shape == (4, 3)

    horizontal, vertical, depth = out[:, 0], out[:, 1], out[:, 2]

    # Horizontal = sign(x_disk) * sqrt(x_disk^2 + y_disk^2)
    assert np.isclose(horizontal[0], 3.0)
    assert np.isclose(horizontal[1], 5.0)
    assert np.isclose(horizontal[2], -5.0)   # far side: same radius, opposite sign
    assert np.isclose(horizontal[3], 4.0)    # x==0 edge case: sign(0) treated as +1, R=sqrt(0+16)=4

    # Vertical = -z_L (matches plain 'edgeon's sign convention)
    assert np.allclose(vertical, -pos_faceon[:, 2])

    # Depth (line-of-sight / occlusion axis) = y_disk, unchanged
    assert np.allclose(depth, pos_faceon[:, 1])

    # B and C share the same physical cylindrical radius (5) but land on
    # opposite/mirrored horizontal positions -- this is the whole point of
    # the "signed by which side of the angular-momentum axis" convention.
    assert np.isclose(abs(horizontal[1]), abs(horizontal[2]))
    assert np.sign(horizontal[1]) != np.sign(horizontal[2])


def test_cylindrical_unwrap_matches_faceon_by_hand(forgedinfire_path=None):
    """**Updated 2026-07-31: orientation='edgeon_cyl'/'cylindrical' is now
    disabled** (see snapshot_io.load_particles's NotImplementedError and
    _cylindrical_unwrap's updated docstring for the full, numerically-verified
    root-cause finding -- the position-warp transform has a genuine jump
    discontinuity and a Jacobian-collapse caustic, confirmed directly on real
    particle data, not a rendering-side bug). This test now just confirms the
    feature stays cleanly disabled (raises NotImplementedError, does not
    silently fall through to some other orientation) rather than checking its
    old (now-removed) end-to-end numerical behavior. The pure-math check that
    `_cylindrical_unwrap` itself still computes the documented (still
    mathematically correct, just not safe to use pre-reconstruction) transform
    remains in test_cylindrical_unwrap_signed_radius_and_axes above.
    """
    import os
    from render3d.snapshot_io import load_particles

    path = forgedinfire_path or (
        "/Users/phopkins/Documents/work/code/gizmo/gizmo_vscode/gpu_bench_new.worktrees/"
        "gpu_kokkos_unified_testprobs2/test/forgedinfire/forgedinfire_ics.hdf5"
    )
    for orientation in ("edgeon_cyl", "cylindrical"):
        raised = False
        try:
            load_particles(path, ptype=0, fields=[], center="ptype3", orientation=orientation,
                            rcut=5000.0, verbose=False)
        except NotImplementedError:
            raised = True
        assert raised, f"orientation={orientation!r} should raise NotImplementedError (disabled 2026-07-31)"
    print("test_cylindrical_unwrap_matches_faceon_by_hand: OK "
          "(edgeon_cyl/cylindrical confirmed disabled, raises NotImplementedError)")


def test_gridding_cache_key_distinguishes_faceon_from_edgeon_cyl():
    """Real bug, found this session: orientation='edgeon_cyl' deliberately
    reuses the exact same rotation matrix as 'faceon' (see
    _resolve_orientation -- the nonlinear unwrap needs x_disk/y_disk
    together, so it can't apply the extra 90-degree twist). gridding.py's
    disk-cache key used to hash ONLY meta['rotation'] as a proxy for "these
    particle positions," which is a valid shortcut for every OTHER
    orientation (a pure linear rotation fully determines pos_r given a fixed
    center/rcut) but silently wrong here: the cylindrical unwrap changes
    pf.pos via a nonlinear post-rotation transform that meta['rotation']
    does not capture. Caught directly, not guessed: the first real
    'edgeon_cyl' gallery render came back byte-identical to the 'faceon'
    render at the same FOV (confirmed via a pixel diff, max abs diff ==
    0.0) -- grid_field's cache silently returned the cached 'faceon' cube
    for the 'edgeon_cyl' request. Fixed by also recording `orientation` in
    ParticleField.meta and hashing it in _cache_key. This test reproduces
    the exact collision condition directly against `_cache_key` (no
    snapshot needed) so it can never silently regress.
    """
    from render3d.snapshot_io import ParticleField
    from render3d.gridding import _cache_key

    rng = np.random.default_rng(0)
    pos_faceon = rng.normal(0, 100.0, size=(500, 3))
    R = np.eye(3)  # 'faceon' and 'edgeon_cyl' share this exact rotation

    pf_faceon = ParticleField(pos=pos_faceon, mass=np.ones(500), hsml=np.ones(500),
                              fields={}, meta=dict(rotation=R, orientation="faceon"))
    pf_cyl = ParticleField(pos=_cylindrical_unwrap(pos_faceon), mass=np.ones(500), hsml=np.ones(500),
                           fields={}, meta=dict(rotation=R, orientation="edgeon_cyl"))

    key_faceon = _cache_key(pf_faceon, "Density", res=64, size=10.0, center=(0, 0, 0),
                            method="wrecon", source_tag="test")
    key_cyl = _cache_key(pf_cyl, "Density", res=64, size=10.0, center=(0, 0, 0),
                         method="wrecon", source_tag="test")
    assert key_faceon != key_cyl, (
        "gridding cache key collided between orientation='faceon' and "
        "'edgeon_cyl' despite identical rotation matrices but DIFFERENT "
        "particle positions -- this is the exact bug found 2026-07-31 "
        "(edgeon_cyl render came back identical to faceon)."
    )


if __name__ == "__main__":
    test_cylindrical_unwrap_signed_radius_and_axes()
    print("test_cylindrical_unwrap_signed_radius_and_axes: OK")
    test_cylindrical_unwrap_matches_faceon_by_hand()
    print("test_cylindrical_unwrap_matches_faceon_by_hand: OK")
    test_gridding_cache_key_distinguishes_faceon_from_edgeon_cyl()
    print("test_gridding_cache_key_distinguishes_faceon_from_edgeon_cyl: OK")
