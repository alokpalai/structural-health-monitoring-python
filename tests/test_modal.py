import numpy as np

from shm.simulation import Structure, modal_properties, simulate
from shm.preprocessing import condition
from shm.modal import fdd, mode_shape, mac, modal_drift, drift_index
from shm.features import MODE_BANDS


def test_mac_ignores_scale():
    shape = np.array([0.3, 0.6, 0.8, 0.95, 1.0])
    assert mac(shape, shape) == 1.0
    assert abs(mac(shape, 5 * shape) - 1.0) < 1e-12


def test_mac_of_orthogonal_shapes_is_zero():
    assert mac([1.0, 0.0], [0.0, 1.0]) == 0.0


def test_modal_drift_assumes_a_fixed_base():
    assert np.allclose(modal_drift([0.4, 1.0]), [0.4, 0.6])


def test_fdd_recovers_the_theoretical_mode_shapes():
    """Mode shapes out of ambient response should match the eigenvectors."""
    building = Structure.uniform(5, 2.0e5, 4.0e8)
    _, theory = modal_properties(building)

    _, accel = simulate(building, duration=120.0, seed=3)
    f, s1, U = fdd(condition(accel, 200.0), 200.0)

    for m in range(2):
        assert mac(mode_shape(f, s1, U, MODE_BANDS[m]), theory[:, m]) > 0.99


def test_drift_index_points_at_the_damaged_storey():
    """Run on theoretical shapes so the test is deterministic, not statistical."""
    healthy = Structure.uniform(5, 2.0e5, 4.0e8)
    _, h = modal_properties(healthy)
    _, d = modal_properties(healthy.with_damage(2, 0.20))

    index = drift_index([h[:, m] for m in range(3)], [d[:, m] for m in range(3)])
    assert int(np.argmax(index)) == 2