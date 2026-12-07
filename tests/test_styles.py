"""Fast synthetic unit tests for render3d.styles and preset wiring."""
import numpy as np
import pytest

import render3d
from render3d import list_presets, PRESETS
from render3d.styles import (
    render_spectral_rt,
    render_oblique_relief,
    render_oblique_shells,
)
from render3d.api import _apply_tilt
from render3d.snapshot_io import ParticleField


def _synthetic_disk_cube(n=48):
    c = np.linspace(-1.0, 1.0, n, dtype=np.float32)
    x, y, z = np.meshgrid(c, c, c, indexing="ij")
    r2 = x * x + z * z
    # Disk in x-z plane (edge-on along z, vertical along y) + central peak + clumps
    rho = 1e-6 * np.exp(-r2 / 0.18 - (y * y) / 0.015) + 1e-9 * np.exp(-(r2 + y * y) / 0.7)
    rho += 2e-6 * np.exp(-((x - 0.25) ** 2 + (y - 0.03) ** 2 + z ** 2) / 0.008)
    return rho.astype(np.float32)


def test_list_presets_contains_all_settled_lineages():
    names = set(list_presets())
    expected = {
        "clouds_warm", "clouds_blue",
        "spectral_rt",
        "oblique_relief", "oblique_relief_violet",
        "shells_crystal", "shells_hybrid", "shells_oblique",
        "cutaway_obsidian", "cutaway_mist", "cutaway_copper", "cutaway_amber", "cutaway_solid",
    }
    assert expected.issubset(names)
    assert set(PRESETS.keys()) == names


def test_render_spectral_rt_scale_invariance():
    cube = _synthetic_disk_cube(40)
    img1 = render_spectral_rt(cube, pixels=96, logtail_dex=3.0)
    img2 = render_spectral_rt(cube * 1e-5, pixels=96, logtail_dex=3.0)
    assert img1.shape == (96, 96, 4)
    assert np.all(np.isfinite(img1))
    assert float(img1[..., :3].max()) > 0.15
    # Must be scale-invariant across 5 orders of magnitude in density
    assert np.allclose(img1[..., :3], img2[..., :3], atol=0.02)


@pytest.mark.parametrize("palette", ["icy_blue", "violet_gold"])
def test_render_oblique_relief_palettes(palette):
    cube = _synthetic_disk_cube(40)
    img = render_oblique_relief(cube, pixels=96, palette=palette, post_tilt_deg=(-24.0 if palette == "icy_blue" else 0.0))
    assert img.shape == (96, 96, 4)
    assert np.all(np.isfinite(img))
    assert float(img[..., :3].max()) > 0.1


def test_render_oblique_shells():
    cube = _synthetic_disk_cube(40)
    img = render_oblique_shells(cube, pixels=96)
    assert img.shape == (96, 96, 4)
    assert np.all(np.isfinite(img))
    assert float(img[..., :3].max()) > 0.1


def test_apply_tilt_preserves_norms_and_updates_meta():
    pos = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    pf = ParticleField(
        pos=pos,
        mass=np.ones(3),
        hsml=np.ones(3),
        fields={"Density": np.ones(3), "Velocities": pos.copy()},
        meta={"orientation": "edgeon", "rotation": np.eye(3)},
    )
    tilted = _apply_tilt(pf, 24.0)
    assert np.allclose(np.linalg.norm(tilted.pos, axis=1), 1.0)
    assert np.allclose(tilted.pos[0], [1.0, 0.0, 0.0])  # x-axis unchanged
    assert "tilt24" in tilted.meta["orientation"]


def test_unknown_preset_raises_helpful_error():
    with pytest.raises(ValueError, match="Unknown preset"):
        render3d.render_snapshot("nonexistent.hdf5", preset="does_not_exist")
