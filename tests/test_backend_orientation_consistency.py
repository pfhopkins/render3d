"""Regression test for two real orientation bugs found 2026-08-01 (Phil
directly comparing rendered images against a raw particle scatter plot,
"the easiest reference to be sure are correct"):

1. raymarch.py/splat.py: the 2D image array's row/column axes were swapped
   relative to physical x/y (row carried x, column carried y), so output.py's
   `imshow(image, origin="lower")` displayed physical x vertically and y
   horizontally -- a 90-degree-equivalent transposition. Fixed by swapping
   which loop/meshgrid axis produces x vs y.
2. mitsuba_backend.py: TWO independent flips relative to raymarch/splat --
   mitsuba's film has row 0 = top (needs a vertical flip to match
   `origin="lower"`'s row-0-is-bottom convention) AND a separate horizontal
   mirror in its camera/film convention (a +x perturbation rendered on the
   LEFT instead of the RIGHT). Fixed by flipping both axes of the returned
   array.

This test builds a synthetic, deliberately asymmetric density field (a
single compact clump offset along +x only, nothing else asymmetric) and
checks that ALL THREE backends place it on the same side (the "expected"
side, matching a plain physical convention: +x -> right column, +y -> top
row under origin="lower" display).
"""
import numpy as np

from render3d.snapshot_io import particle_field_from_arrays
from render3d.gridding import grid_field, clear_cache
from render3d.transfer import cloud
from render3d.raymarch import render_volume
from render3d.splat import render_splat
from render3d.mitsuba_backend import render_mitsuba


def _make_pf(offset):
    rng = np.random.default_rng(0)
    base = rng.normal(0, 1.0, size=(20000, 3))
    clump = rng.normal(offset, 0.3, size=(8000, 3))
    pos = np.vstack([base, clump]).astype(np.float64)
    mass = np.ones(len(pos))
    r2 = (pos ** 2).sum(1)
    dens = np.exp(-r2 / 4) + 0.1
    return particle_field_from_arrays(pos, mass=mass, fields={"Density": dens}, center="origin")


def _centroid_of_positive_diff(img_base, img_pert):
    d = np.clip(img_pert[..., :3].sum(-1) - img_base[..., :3].sum(-1), 0, None)
    rows, cols = d.shape
    ii, jj = np.mgrid[0:rows, 0:cols]
    wsum = d.sum()
    assert wsum > 0, "no detectable signal from the perturbation -- test setup itself is broken"
    return (ii * d).sum() / wsum, (jj * d).sum() / wsum, rows, cols


def test_raymarch_plus_x_appears_on_the_right():
    clear_cache()
    pf_base = _make_pf([100, 0, 0])  # placeholder far away, effectively no clump in frame
    pf_x = _make_pf([3, 0, 0])
    cube_base = grid_field(pf_base, "Density", res=48, size=10.0, cache=False, verbose=False)
    cube_x = grid_field(pf_x, "Density", res=48, size=10.0, cache=False, verbose=False)
    tf = cloud(cube=cube_x, low_pct=1.0, high_pct=99.0)
    img_base = render_volume(cube_base, tf, size=10.0, pixels=128, verbose=False)
    img_x = render_volume(cube_x, tf, size=10.0, pixels=128, verbose=False)
    _, cj, _, cols = _centroid_of_positive_diff(img_base, img_x)
    assert cj > cols / 2, f"raymarch: +x clump centroid at col={cj:.1f}/{cols}, expected RIGHT half"
    print("test_raymarch_plus_x_appears_on_the_right: OK")


def test_raymarch_plus_y_appears_on_top():
    clear_cache()
    pf_base = _make_pf([100, 0, 0])
    pf_y = _make_pf([0, 3, 0])
    cube_base = grid_field(pf_base, "Density", res=48, size=10.0, cache=False, verbose=False)
    cube_y = grid_field(pf_y, "Density", res=48, size=10.0, cache=False, verbose=False)
    tf = cloud(cube=cube_y, low_pct=1.0, high_pct=99.0)
    img_base = render_volume(cube_base, tf, size=10.0, pixels=128, verbose=False)
    img_y = render_volume(cube_y, tf, size=10.0, pixels=128, verbose=False)
    ci, _, rows, _ = _centroid_of_positive_diff(img_base, img_y)
    assert ci > rows / 2, f"raymarch: +y clump centroid at row={ci:.1f}/{rows}, expected TOP half (high row, origin='lower')"
    print("test_raymarch_plus_y_appears_on_top: OK")


def test_mitsuba_matches_raymarch_orientation():
    clear_cache()
    pf_base = _make_pf([100, 0, 0])
    pf_x = _make_pf([3, 0, 0])
    cube_base = grid_field(pf_base, "Density", res=48, size=10.0, cache=False, verbose=False)
    cube_x = grid_field(pf_x, "Density", res=48, size=10.0, cache=False, verbose=False)
    tf = cloud(cube=cube_x, low_pct=1.0, high_pct=99.0)
    rgb_base = render_mitsuba(cube_base, tf, size=10.0, pixels=128, spp=128, ambient_radiance=0.3, verbose=False)
    rgb_x = render_mitsuba(cube_x, tf, size=10.0, pixels=128, spp=128, ambient_radiance=0.3, verbose=False)
    img_base = np.concatenate([rgb_base, np.ones(rgb_base.shape[:2] + (1,), dtype=np.float32)], -1)
    img_x = np.concatenate([rgb_x, np.ones(rgb_x.shape[:2] + (1,), dtype=np.float32)], -1)
    _, cj, _, cols = _centroid_of_positive_diff(img_base, img_x)
    assert cj > cols / 2, f"mitsuba: +x clump centroid at col={cj:.1f}/{cols}, expected RIGHT half (matching raymarch)"
    print("test_mitsuba_matches_raymarch_orientation: OK")


def test_splat_matches_raymarch_orientation():
    clear_cache()
    pf_base = _make_pf([100, 0, 0])
    pf_x = _make_pf([3, 0, 0])
    cube_x = grid_field(pf_x, "Density", res=48, size=10.0, cache=False, verbose=False)
    tf = cloud(cube=cube_x, low_pct=1.0, high_pct=99.0)
    img_base = render_splat(pf_base, "Density", tf, size=10.0, pixels=96, n_steps=48, verbose=False)
    img_x = render_splat(pf_x, "Density", tf, size=10.0, pixels=96, n_steps=48, verbose=False)
    _, cj, _, cols = _centroid_of_positive_diff(img_base, img_x)
    assert cj > cols / 2, f"splat: +x clump centroid at col={cj:.1f}/{cols}, expected RIGHT half"
    print("test_splat_matches_raymarch_orientation: OK")


if __name__ == "__main__":
    test_raymarch_plus_x_appears_on_the_right()
    test_raymarch_plus_y_appears_on_top()
    test_mitsuba_matches_raymarch_orientation()
    test_splat_matches_raymarch_orientation()
    print("test_backend_orientation_consistency: OK")
