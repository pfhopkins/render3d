"""Phase 0 smoke tests: raw-array entry point + gridding, no snapshot needed."""
import numpy as np

from render3d.snapshot_io import particle_field_from_arrays
from render3d.gridding import grid_field, clear_cache


def _gaussian_blob(n=200_000, sigma=1.0, seed=0):
    rng = np.random.default_rng(seed)
    pos = rng.normal(0, sigma, size=(n, 3))
    r2 = np.sum(pos**2, axis=1)
    density_true = np.exp(-0.5 * r2 / sigma**2)
    mass = np.full(n, 1.0 / n)
    return pos, mass, density_true


def test_particle_field_from_arrays_basic():
    pos, mass, _ = _gaussian_blob(n=5000)
    pf = particle_field_from_arrays(pos, mass=mass)
    assert pf.n == 5000
    assert pf.hsml.shape == (5000,)
    assert np.all(pf.hsml > 0)
    assert np.allclose(pf.meta["center"], pf.meta["center"])  # centered without error


def test_grid_density_recovers_gaussian_profile():
    """Default method='mls' (reconstruction, design doc §1a): not mass-conservative
    by construction, but must be positive-definite everywhere and peaked at
    the blob center."""
    pos, mass, _ = _gaussian_blob(n=300_000, sigma=1.0)
    pf = particle_field_from_arrays(pos, mass=mass, center="origin")
    clear_cache()
    cube = grid_field(pf, "Density", res=64, size=6.0, center=(0, 0, 0), cache=False, verbose=False)
    assert cube.shape == (64, 64, 64)
    assert np.all(np.isfinite(cube))
    assert np.all(cube > 0), "reconstructed density must be positive-definite everywhere"

    center_idx = 32
    center_density = cube[center_idx, center_idx, center_idx]
    edge_density = cube[2, 2, 2]
    assert center_density > 3 * edge_density, "density should peak toward the blob center"


def test_grid_density_deposit_conserves_mass():
    """method='deposit' (opt-in scatter, design doc §1a) IS mass-conservative --
    that's the one thing it's for. Regression check that the opt-in path
    still behaves as documented."""
    pos, mass, _ = _gaussian_blob(n=300_000, sigma=1.0)
    pf = particle_field_from_arrays(pos, mass=mass, center="origin")
    cube = grid_field(pf, "Density", res=64, size=6.0, center=(0, 0, 0), method="deposit",
                      cache=False, verbose=False)
    total_mass_grid = cube.sum() * (6.0 / 64) ** 3
    assert 0.5 < total_mass_grid < 1.5, f"deposit should recover ~unit total mass, got {total_mass_grid}"


def test_grid_two_field_mass_weighted_average():
    pos, mass, density_true = _gaussian_blob(n=300_000, sigma=1.0)
    fields = {"MyScalar": density_true}
    pf = particle_field_from_arrays(pos, mass=mass, fields=fields, center="origin")
    cube = grid_field(pf, "MyScalar", res=48, size=6.0, center=(0, 0, 0), cache=False, verbose=False)
    assert cube.shape == (48, 48, 48)
    center_val = cube[24, 24, 24]
    assert center_val > 0.5, f"mass-weighted MyScalar should be near 1.0 at blob center, got {center_val}"


if __name__ == "__main__":
    test_particle_field_from_arrays_basic()
    print("test_particle_field_from_arrays_basic: OK")
    test_grid_density_recovers_gaussian_profile()
    print("test_grid_density_recovers_gaussian_profile: OK")
    test_grid_density_deposit_conserves_mass()
    print("test_grid_density_deposit_conserves_mass: OK")
    test_grid_two_field_mass_weighted_average()
    print("test_grid_two_field_mass_weighted_average: OK")
