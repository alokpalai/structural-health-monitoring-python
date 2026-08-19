import numpy as np
import pytest

from shm.simulation import Structure, stiffness_matrix, modal_properties, simulate


def test_stiffness_matrix_is_tridiagonal_with_a_free_top():
    K = stiffness_matrix(Structure.uniform(3, 1.0, 1.0))
    expected = np.array([[2.0, -1.0, 0.0],
                         [-1.0, 2.0, -1.0],
                         [0.0, -1.0, 1.0]])
    assert np.allclose(K, expected)


def test_frequencies_match_the_closed_form():
    """A uniform shear frame has an exact solution - use it as the reference."""
    n, mass, stiffness = 5, 2.0e5, 4.0e8
    freqs, _ = modal_properties(Structure.uniform(n, mass, stiffness))

    r = np.arange(1, n + 1)
    exact = (2 * np.sqrt(stiffness / mass)
             * np.sin((2 * r - 1) * np.pi / (2 * (2 * n + 1))) / (2 * np.pi))

    assert np.allclose(freqs, exact, rtol=1e-10)


def test_damage_lowers_every_frequency():
    healthy = Structure.uniform(5, 2.0e5, 4.0e8)
    f_healthy, _ = modal_properties(healthy)
    f_damaged, _ = modal_properties(healthy.with_damage(0, 0.20))

    assert np.all(f_damaged < f_healthy)


def test_with_damage_leaves_the_original_alone():
    healthy = Structure.uniform(5, 2.0e5, 4.0e8)
    before = healthy.stiffnesses.copy()
    healthy.with_damage(2, 0.5)

    assert np.array_equal(healthy.stiffnesses, before)


def test_severity_must_be_a_fraction():
    with pytest.raises(ValueError):
        Structure.uniform(3, 1.0, 1.0).with_damage(0, 1.0)


def test_mismatched_array_lengths_are_rejected():
    with pytest.raises(ValueError):
        Structure(np.ones(3), np.ones(4))


def test_simulate_is_reproducible():
    building = Structure.uniform(3, 2.0e5, 4.0e8)
    _, first = simulate(building, duration=5.0, seed=7)
    _, second = simulate(building, duration=5.0, seed=7)

    assert np.array_equal(first, second)