"""Port of AthenaK's units::Units (units/units.cpp), evaluated on the host in double
precision in the same operation order."""
from __future__ import annotations

from dataclasses import dataclass

ATOMIC_MASS_UNIT_CGS = 1.660538921e-24
K_BOLTZMANN_CGS = 1.3806488e-16


@dataclass(frozen=True)
class Units:
    length_cgs: float
    mass_cgs: float
    time_cgs: float
    mu: float

    # Python float arithmetic is IEEE double evaluated left to right, like AthenaK's host
    # code (x86-64 gcc without FMA contraction).
    def velocity_cgs(self) -> float:
        return self.length_cgs / self.time_cgs

    def density_cgs(self) -> float:
        return self.mass_cgs / (self.length_cgs * self.length_cgs * self.length_cgs)

    def energy_cgs(self) -> float:
        return self.mass_cgs * self.velocity_cgs() * self.velocity_cgs()

    def pressure_cgs(self) -> float:
        return self.energy_cgs() / (self.length_cgs * self.length_cgs * self.length_cgs)

    def temperature_cgs(self) -> float:
        return (self.velocity_cgs() * self.velocity_cgs() * self.mu * ATOMIC_MASS_UNIT_CGS
                / K_BOLTZMANN_CGS)

    def n_unit(self) -> float:
        """density_cgs/mu/atomic_mass_unit_cgs, as in SourceTerms::ISMCooling."""
        return self.density_cgs() / self.mu / ATOMIC_MASS_UNIT_CGS

    def cooling_unit(self) -> float:
        """pressure_cgs/time_cgs/n_unit/n_unit, as in SourceTerms::ISMCooling."""
        n = self.n_unit()
        return self.pressure_cgs() / self.time_cgs / n / n

    def heating_unit(self) -> float:
        """pressure_cgs/time_cgs/n_unit, as in SourceTerms::ISMCooling."""
        return self.pressure_cgs() / self.time_cgs / self.n_unit()
