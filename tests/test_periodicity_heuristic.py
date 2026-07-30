"""Regression test: a zoom-in snapshot with a vestigial small BoxSize (particles
spanning orders of magnitude more than the box) must NOT be classified as
periodic. Caught during the Phase 0 gate against the real forgedinfire
snapshot (BoxSize=1 AU header value, particles spanning ~1e5 AU) -- an
earlier version of the heuristic only checked span > 0.9*boxsize, which is
trivially true whenever boxsize is tiny relative to the real extent, and
wrongly wrapped every particle into the box.
"""
import numpy as np

from render3d.snapshot_io import _is_periodic


class _FakeReader:
    def __init__(self, boxsize):
        self.boxsize = boxsize


def test_vestigial_small_boxsize_is_not_periodic():
    pos = np.random.default_rng(0).normal(0, 3e4, size=(1000, 3))
    reader = _FakeReader(boxsize=1.0)
    assert _is_periodic(reader, pos, periodic=None) is False


def test_genuine_periodic_box_is_detected():
    rng = np.random.default_rng(0)
    boxsize = 100.0
    pos = rng.uniform(0, boxsize, size=(1000, 3))
    reader = _FakeReader(boxsize=boxsize)
    assert _is_periodic(reader, pos, periodic=None) is True


def test_zoom_in_clipped_to_small_region_is_not_periodic():
    rng = np.random.default_rng(0)
    boxsize = 100.0
    pos = rng.normal(0, 1.0, size=(1000, 3))  # tiny region deep inside a big box
    reader = _FakeReader(boxsize=boxsize)
    assert _is_periodic(reader, pos, periodic=None) is False


def test_explicit_override_wins():
    pos = np.random.default_rng(0).normal(0, 3e4, size=(1000, 3))
    reader = _FakeReader(boxsize=1.0)
    assert _is_periodic(reader, pos, periodic=True) is True
    assert _is_periodic(reader, pos, periodic=False) is False


if __name__ == "__main__":
    test_vestigial_small_boxsize_is_not_periodic()
    print("test_vestigial_small_boxsize_is_not_periodic: OK")
    test_genuine_periodic_box_is_detected()
    print("test_genuine_periodic_box_is_detected: OK")
    test_zoom_in_clipped_to_small_region_is_not_periodic()
    print("test_zoom_in_clipped_to_small_region_is_not_periodic: OK")
    test_explicit_override_wins()
    print("test_explicit_override_wins: OK")
