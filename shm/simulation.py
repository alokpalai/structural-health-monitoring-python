"""Lumped-mass shear frame model used to generate synthetic SHM data."""

import numpy as np
from dataclasses import dataclass
from scipy.linalg import eigh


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
