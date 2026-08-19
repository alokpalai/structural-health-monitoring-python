"""Lumped-mass shear frame model used to generate synthetic SHM data."""

import numpy as np
from dataclasses import dataclass
from scipy.linalg import eigh, lu_factor, lu_solve

@dataclass
class Structure:
    """A shear-frame building: N floor masses joined by N storey springs.

    Storey i is the connection between floor i and floor i+1.
    Storey 0 is the ground storey, sitting on the foundation.
    """
    masses: np.ndarray          # kg, one per floor
    stiffnesses: np.ndarray     # N/m, one per storey
    damping_ratio: float = 0.02

    def __post_init__(self):
        self.masses = np.asarray(self.masses, dtype=float)
        self.stiffnesses = np.asarray(self.stiffnesses, dtype=float)
        if len(self.masses) != len(self.stiffnesses):
            raise ValueError("need one stiffness per floor")
        

    @property
    def n_floors(self):
        return len(self.masses)

    @classmethod
    def uniform(cls, n_floors, mass, stiffness, damping_ratio=0.02):
        """Every floor identical - the usual starting point."""
        return cls(np.full(n_floors, mass),
                   np.full(n_floors, stiffness),
                   damping_ratio)

    def with_damage(self, storey, severity):
        """Return a damaged copy. severity=0.2 means that storey lost 20% of its stiffness."""
        if not 0.0 <= severity < 1.0:
            raise ValueError("severity must be in [0, 1)")
        k = self.stiffnesses.copy()
        k[storey] *= 1.0 - severity
        return Structure(self.masses, k, self.damping_ratio)


def mass_matrix(structure):
    return np.diag(structure.masses)


def stiffness_matrix(structure):
    k = structure.stiffnesses
    n = structure.n_floors
    K = np.zeros((n, n))
    for i in range(n):
        K[i, i] = k[i]
        if i + 1 < n:
            K[i, i] += k[i + 1]
            K[i, i + 1] = -k[i + 1]
            K[i + 1, i] = -k[i + 1]
    return K


def modal_properties(structure):
    """Natural frequencies in Hz and their mode shapes."""
    M = mass_matrix(structure)
    K = stiffness_matrix(structure)
    eigenvalues, modes = eigh(K, M)
    freqs = np.sqrt(eigenvalues) / (2 * np.pi)

    # eigenvector scaling is arbitrary, so pin the biggest entry of each mode
    # to 1.0 - otherwise comparing shapes between runs is meaningless
    for j in range(modes.shape[1]):
        modes[:, j] /= modes[np.argmax(np.abs(modes[:, j])), j]

    return freqs, modes


    
def rayleigh_damping(structure, mode_a=0, mode_b=1):
    """C = a0*M + a1*K, tuned to hit the target damping ratio at two modes."""
    freqs, _ = modal_properties(structure)
    wa = 2 * np.pi * freqs[mode_a]
    wb = 2 * np.pi * freqs[mode_b]
    z = structure.damping_ratio

    a0 = 2 * z * wa * wb / (wa + wb)
    a1 = 2 * z / (wa + wb)
    return a0 * mass_matrix(structure) + a1 * stiffness_matrix(structure)


def newmark(structure, ground_accel, dt, gamma=0.5, beta=0.25):
    """Average-acceleration Newmark integration under base excitation.

    Returns displacement, velocity and acceleration relative to the ground.
    """
    M = mass_matrix(structure)
    K = stiffness_matrix(structure)
    C = rayleigh_damping(structure)
    n = structure.n_floors
    steps = len(ground_accel)

    u = np.zeros((steps, n))
    v = np.zeros((steps, n))
    a = np.zeros((steps, n))

    # base shaking acts like a force -m*ag on every floor
    p = -np.outer(ground_accel, M @ np.ones(n))
    a[0] = np.linalg.solve(M, p[0] - C @ v[0] - K @ u[0])

    c1 = 1.0 / (beta * dt ** 2)
    c2 = 1.0 / (beta * dt)
    c3 = 1.0 / (2 * beta) - 1.0
    d1 = gamma / (beta * dt)
    d2 = gamma / beta - 1.0
    d3 = dt * (gamma / (2 * beta) - 1.0)

    lu = lu_factor(K + d1 * C + c1 * M)

    for i in range(steps - 1):
        rhs = (p[i + 1]
               + M @ (c1 * u[i] + c2 * v[i] + c3 * a[i])
               + C @ (d1 * u[i] + d2 * v[i] + d3 * a[i]))
        u[i + 1] = lu_solve(lu, rhs)
        a[i + 1] = c1 * (u[i + 1] - u[i]) - c2 * v[i] - c3 * a[i]
        v[i + 1] = v[i] + dt * ((1 - gamma) * a[i] + gamma * a[i + 1])

    return u, v, a



def simulate(structure, duration=120.0, fs=200.0, excitation=0.01,
             noise_level=0.02, seed=None):
    """Ambient vibration record. Returns time vector and absolute floor accelerations."""
    rng = np.random.default_rng(seed)
    dt = 1.0 / fs
    t = np.arange(0.0, duration, dt)

    ground = excitation * rng.standard_normal(len(t))
    _, _, a_rel = newmark(structure, ground, dt)

    # a sensor moves with the floor, so it sees the base motion too
    a_abs = a_rel + ground[:, None]
    a_abs += noise_level * a_abs.std() * rng.standard_normal(a_abs.shape)
    return t, a_abs


if __name__ == "__main__":
    from scipy.signal import welch

    mass, stiffness = 2.0e5, 4.0e8
    building = Structure.uniform(5, mass, stiffness)
    freqs, modes = modal_properties(building)

    # closed-form solution for a uniform shear frame, used as a check
    n = building.n_floors
    r = np.arange(1, n + 1)
    omega = 2 * np.sqrt(stiffness / mass) * np.sin((2 * r - 1) * np.pi / (2 * (2 * n + 1)))
    exact = omega / (2 * np.pi)

    print("mode   computed (Hz)    exact (Hz)")
    for i in range(n):
        print(f"{i + 1:4d} {freqs[i]:14.6f} {exact[i]:13.6f}")

    damaged = building.with_damage(0, 0.20)
    f_damaged, _ = modal_properties(damaged)
    drop = 100 * (f_damaged[0] - freqs[0]) / freqs[0]
    print(f"\nf1: {freqs[0]:.4f} Hz healthy -> {f_damaged[0]:.4f} Hz damaged ({drop:+.2f}%)")

    t, accel = simulate(building, duration=120.0, fs=200.0, seed=1)
    print(f"\nrecord: {accel.shape[0]} samples x {accel.shape[1]} floors")
    print(f"top floor RMS: {accel[:, -1].std():.4f} m/s2")

    f, psd = welch(accel[:, -1], fs=200.0, nperseg=4096)
    print(f"strongest response at {f[np.argmax(psd)]:.3f} Hz (mode 1 is {freqs[0]:.3f} Hz)")
