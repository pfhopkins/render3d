"""Regression test: the mitsuba volumetric medium and any point-based light
(star/particle/central-source/field-line) must render CONSISTENTLY aligned
in world space. Caught from a real bug report (Phil, 2026-07-31): field
lines and the gas backdrop appeared systematically rotated/misaligned
relative to each other in mitsuba renders, despite both being built from the
same rotated particle frame.

Root cause: mitsuba's `gridvolume` plugin reads a numpy array with REVERSED
spatial axis order relative to this project's (i,j,k)=(x,y,z) convention
(confirmed by directly querying a gridvolume texture built from a distinctly
index-encoded test array, see the diagnostic session this test is derived
from) -- array axis 0 was being read as world Z, axis 2 as world X. Every
point-based light in mitsuba_backend.py places `center`/control points at
raw (x,y,z) world coordinates with no such reversal, so the medium and any
point light were silently built in two different, inconsistent coordinate
conventions. Fixed by transposing the spatial axes before constructing
`mi.VolumeGrid` (render_mitsuba, just before the gridvolume dict is built).

Skipped (prints a message, exit 0) if mitsuba isn't installed -- an optional
`[mitsuba]` extra, not a core dependency of this package.
"""
import numpy as np


def test_volume_and_point_light_share_world_orientation():
    from render3d import transfer
    from render3d.mitsuba_backend import render_mitsuba

    res = 24
    size = 10.0
    half = size / 2.0
    cube = np.full((res, res, res), 1e-3)
    cube[res // 2:, :, :] = 5.0  # bright for physical x > 0, our (i,j,k)=(x,y,z) convention
    tf = transfer.cloud(vmin=-4, vmax=1, cmap="inferno", alpha_scale=2.0)

    img = render_mitsuba(cube, tf, size=size, pixels=48, spp=24, ambient_radiance=0.4,
                         verbose=False,
                         star_pos=np.array([[half * 0.7, 0.0, 0.0]]), star_luminosity=np.array([1.0]),
                         star_color=(0, 1, 0), star_scale=30.0, star_radius=0.4)

    r, g = img[..., 0], img[..., 1]
    w = img.shape[1]
    left_r, right_r = r[:, : w // 2].mean(), r[:, w // 2:].mean()
    density_bright_side_is_right = right_r > left_r

    g_col = np.unravel_index(np.argmax(g), g.shape)[1]
    marker_is_right = g_col >= w // 2

    assert density_bright_side_is_right == marker_is_right, (
        "volumetric medium and a point light at a known world position landed on "
        "OPPOSITE sides of the frame -- mitsuba's gridvolume axis order and "
        "point-light world coordinates are inconsistent again"
    )


if __name__ == "__main__":
    try:
        import mitsuba  # noqa: F401
    except ImportError:
        print("mitsuba not installed -- skipping test_mitsuba_axis_alignment.py")
    else:
        test_volume_and_point_light_share_world_orientation()
        print("test_volume_and_point_light_share_world_orientation: OK")
