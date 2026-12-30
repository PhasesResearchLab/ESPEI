"""
Equilibria at fixed conditions, which residuals solve again for each set of parameters.

Only the energies depend on the values of the parameters. A Workspace sets up the Models, the phase records and the
conditions once, and an evaluation only updates the phase records and solves.
"""

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
from pycalphad import Workspace, variables as v
from pycalphad.codegen.phase_record_factory import PhaseRecordFactory
from pycalphad.core.condition_rows import equilibrium_problem
from pycalphad.core.conditions import Conditions
from pycalphad.core.equilibrium_system import Equilibrium
from pycalphad.core.global_minimization import global_equilibrium
from pycalphad.core.grid import Grid
from pycalphad.core.sampling import sample_phase_record
from pycalphad.property_framework import ComputableProperty

from espei.utils import update_phase_record_parameters


def starting_grid(phase_record_factory: PhaseRecordFactory, *phases: str) -> Grid:
    """Return the starting grid of the phases, which does not depend on the conditions or the parameters."""
    return Grid(phase_record_factory, {name: sample_phase_record(phase_record_factory[name]) for name in phases})


class PointEquilibrium:
    """
    The global equilibrium of the phases of a starting grid at one point of the conditions.

    Parameters
    ----------
    wks : Workspace
        Workspace with the phase records of the grid. It sets the limits of the conditions.
    grid : Grid
        Starting grid, which points with the same phases can share.
    point : dict[v.StateVariable, float]
        Conditions of the point.
    """
    def __init__(self, wks: Workspace, grid: Grid, point: dict[v.StateVariable, float]):
        conditions = Conditions(wks)
        conditions.update(point)
        self.conditions = dict(conditions.items())
        self.phase_record_factory = wks.phase_record_factory
        self.problem = equilibrium_problem(self.conditions, self.phase_record_factory)
        self.grid = grid

    def solve(self) -> Equilibrium:
        """Return the equilibrium at the parameters of the phase records, without composition sets and with NaN chemical potentials if it did not converge."""
        grid = self.grid.at(self.problem.fixed_statevar_values)
        equilibrium = global_equilibrium([], self.problem, grid)
        if not equilibrium.converged and equilibrium.composition_sets:
            # TODO: a phase alone whose compositions are on a line, e.g. Mg2Ni (Mg)2(Cu,Ni)1, can start from the grid at
            # chemical potentials of about 1e12 J/mol along the direction that it leaves undetermined, and rounding then
            # fails the convergence test. A restart from the composition sets starts at their tangent plane.
            equilibrium = global_equilibrium(equilibrium.composition_sets, self.problem, grid)
        if equilibrium.converged:
            return equilibrium
        return Equilibrium([], self.problem, np.full_like(equilibrium.chemical_potentials, np.nan), False)


def point_equilibria(wks: Workspace, points: Sequence[dict[v.StateVariable, float]]) -> list[PointEquilibrium]:
    """Return the equilibria of the phases of a Workspace at points of the conditions."""
    grid = starting_grid(wks.phase_record_factory, *wks.phases)
    return [PointEquilibrium(wks, grid, point) for point in points]


def calculate_properties(points: Sequence[PointEquilibrium], properties: Sequence[ComputableProperty], parameters: npt.NDArray) -> list[npt.NDArray]:
    """
    Return each property at the equilibrium of each point, with one row for each point.

    The points must have the same phase records, and the parameters are in the order of their names.
    """
    update_phase_record_parameters(points[0].phase_record_factory, parameters)
    rows = []
    for point in points:
        equilibrium = point.solve()
        rows.append([prop.compute_property(equilibrium.composition_sets, point.conditions, equilibrium.chemical_potentials) for prop in properties])
    return [np.array(values, dtype=np.float64) for values in zip(*rows)]
