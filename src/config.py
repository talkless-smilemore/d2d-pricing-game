"""Configuration objects for the D2D simulation."""

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class SimulationConfig:
    """All physical, algorithmic, and reproducibility parameters.

    Power is measured in watt, bandwidth in MHz, and rates in Mbit/s.
    Channel power gains are dimensionless.
    """

    N: int = 8
    P_max: float = 0.2
    P_c: float = 0.2
    B: float = 1.0
    sigma2: float = 1e-10
    c_p: float = 2.0
    I_th: float = 2e-10
    eta: float = 0.03
    beta: float = 0.25
    max_iter: int = 3000
    tol: float = 1e-7
    alpha: float = 3.5
    area_size: float = 500.0
    d2d_min_distance: float = 10.0
    d2d_max_distance: float = 50.0
    pathloss_constant: float = 1e-3
    seed: int = 42

    def validated(self) -> "SimulationConfig":
        """Return this configuration after checking parameter ranges."""
        if self.N < 1:
            raise ValueError("N must be at least 1")
        if self.P_max <= 0 or self.P_c < 0 or self.B <= 0 or self.sigma2 <= 0:
            raise ValueError("Power, bandwidth, and noise parameters are invalid")
        if self.c_p < 0 or self.I_th <= 0 or self.eta < 0:
            raise ValueError("Cost, threshold, and step size must be non-negative")
        if not 0 < self.beta <= 1 or self.max_iter < 1 or self.tol <= 0:
            raise ValueError("Algorithm parameters are invalid")
        if self.alpha <= 0 or self.area_size <= 0:
            raise ValueError("Geometry parameters are invalid")
        if not 0 < self.d2d_min_distance <= self.d2d_max_distance:
            raise ValueError("D2D distance range is invalid")
        return self

    def updated(self, **kwargs) -> "SimulationConfig":
        """Create a validated copy with selected fields replaced."""
        return replace(self, **kwargs).validated()
