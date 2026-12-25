"""
Calculate error due to measured activities.

The activity of a component is ``exp((MU - MU_ref)/(R*T))``, with the chemical potential of the component at the
equilibrium of the sample, ``MU``, and at the equilibrium of the reference state, ``MU_ref``. The residual of an activity
is the calculated ``MU - MU_ref`` minus the measured ``R*T*ln(activity)``.
"""

import logging
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import numpy.typing as npt
import tinydb
from pycalphad import Database, Model, Workspace, variables as v
from pycalphad.core.condition_rows import equilibrium_problem
from pycalphad.core.global_minimization import global_equilibrium
from pycalphad.core.grid import Grid
from pycalphad.core.sampling import sample_phase_record
from pycalphad.core.utils import filter_phases, unpack_species
from pycalphad.plot.eqplot import _map_coord_to_variable

from espei._parameter_sensitivities import ParameterGradient
from espei.core_utils import ravel_conditions
from espei.error_functions.residual_base import ResidualFunction, Residuals, concatenate_residuals, gaussian_log_likelihood, residual_function_registry
from espei.phase_models import PhaseModelSpecification
from espei.typing import SymbolName
from espei.utils import PickleableTinyDB, database_symbols_to_fit, update_phase_record_parameters

_log = logging.getLogger(__name__)

CHEMICAL_POTENTIAL_STD_DEVIATION = 500  # J/mol


class EquilibriumChemicalPotentials:
    """
    The chemical potential of a component at the global equilibrium of each point.

    Only the energies depend on the values of the parameters, so the Models, the phase records, the starting grid and the
    problem of each point are built once.

    Parameters
    ----------
    dbf : Database
    components : Sequence[str]
    phases : Sequence[str]
        Candidate phases. Phases that the components cannot form are left out.
    model : dict[str, type[Model]] | None
        Mapping of phase names to pycalphad Model classes.
    symbols : Sequence[SymbolName]
        Names of the fitted parameters.
    component : str
    points : Sequence[dict[v.StateVariable, float]]
        The conditions of each point. All the points must have the same conditions, with any values.
    """
    def __init__(self, dbf: Database, components: Sequence[str], phases: Sequence[str], model: dict[str, type[Model]] | None,
                 symbols: Sequence[SymbolName], component: str, points: Sequence[dict[v.StateVariable, float]]):
        # The phase records take the names of the parameters from the Workspace, not their values
        wks = Workspace(dbf, components, phases, points[0], models=model, parameters=dict.fromkeys(symbols, 0.0))
        self.phase_records = wks.phase_record_factory
        self.grid = Grid(self.phase_records, {name: sample_phase_record(self.phase_records[name]) for name in wks.phases})
        self.points = []
        for point in points:
            wks.conditions = point
            conditions = dict(wks.conditions.items())
            self.points.append((conditions, equilibrium_problem(conditions, self.phase_records)))
        self.chemical_potential = v.MU(component)
        self.gradient = ParameterGradient([self.chemical_potential], symbols)
        self._sorted_order = np.argsort(symbols)  # the phase records sort the parameters by name

    def calculate(self, parameters: npt.NDArray, jacobian: bool = False) -> tuple[npt.NDArray, npt.NDArray | None]:
        """
        Return the chemical potential at each point and, with ``jacobian``, its derivatives with respect to the parameters,
        shape (points, parameters). Both are NaN at a point without a converged equilibrium.
        """
        update_phase_record_parameters(self.phase_records, parameters[self._sorted_order])
        chemical_potentials, gradients = [], []
        for conditions, problem in self.points:
            equilibrium = global_equilibrium([], problem, self.grid.at(problem.fixed_statevar_values))
            state = (equilibrium.composition_sets if equilibrium.converged else [], conditions, equilibrium.chemical_potentials)
            chemical_potentials.append(self.chemical_potential.compute_property(*state))
            if jacobian:
                gradients.append(self.gradient.compute_property(*state))
        return np.concatenate(chemical_potentials), np.concatenate(gradients) if jacobian else None


class ActivityData(NamedTuple):
    """The measured ``R*T*ln(activity)`` of a dataset, their standard deviations and the equilibria that they compare to."""
    samples: EquilibriumChemicalPotentials
    reference_state: EquilibriumChemicalPotentials
    measured: npt.NDArray
    scales: npt.NDArray
    reference: str


def get_activity_data(dbf: Database, comps: Sequence[str], phases: Sequence[str], datasets: PickleableTinyDB,
                      symbols: Sequence[SymbolName] = (), model: dict[str, type[Model]] | None = None,
                      data_weight: float = 1.0) -> list[ActivityData]:
    """
    Return the ActivityData of each activity dataset in the components.

    The phases are the candidate phases of the equilibria of the samples, the symbols are the names of the parameters to
    fit, and the data weight divides the standard deviation of every dataset.
    """
    activity_datasets = datasets.search(
        (tinydb.where('output').test(lambda x: 'ACR' in x)) &
        (tinydb.where('components').test(lambda x: set(x).issubset(comps))))

    activity_data = []
    for ds in activity_datasets:
        component = ds['output'].split('_')[1]
        activities = np.ravel(ds['values'])
        # Each value has its own mole fractions, which are at the same index in every composition condition
        conditions = {v.N: np.ones(activities.size)}
        for name in sorted(ds['conditions'].keys() - {'P', 'T'}):
            conditions[v.P], conditions[v.T], conditions[_map_coord_to_variable(name)] = \
                ravel_conditions(ds['values'], ds['conditions']['P'], ds['conditions']['T'], ds['conditions'][name])
        points = [dict(zip(conditions, values)) for values in zip(*conditions.values())]
        reference_state = ds['reference_state']
        reference_point = {v.N: 1, **{_map_coord_to_variable(name): value for name, value in reference_state['conditions'].items()}}
        activity_data.append(ActivityData(
            EquilibriumChemicalPotentials(dbf, ds['components'], phases, model, symbols, component, points),
            EquilibriumChemicalPotentials(dbf, ds['components'], reference_state['phases'], model, symbols, component, [reference_point]),
            float(v.R) * conditions[v.T] * np.log(activities),
            np.full(activities.shape, CHEMICAL_POTENTIAL_STD_DEVIATION / data_weight / ds.get('weight', 1.0)),
            ds.get('reference', '')))
    return activity_data


def calculate_activity_residuals(activity_data: Sequence[ActivityData], parameters: npt.NDArray, jacobian: bool = False) -> Residuals:
    """Return the residuals of all the activity data. The parameters and the columns of the Jacobian are in the order of the symbols of the data."""
    dataset_residuals = []
    for data in activity_data:
        chemical_potentials, gradients = data.samples.calculate(parameters, jacobian)
        reference_potential, reference_gradient = data.reference_state.calculate(parameters, jacobian)
        residuals = chemical_potentials - (data.measured + reference_potential)
        _log.debug('Chemical potential differences: %s, reference: %s', residuals, data.reference)
        dataset_residuals.append(Residuals(residuals, data.scales, gradients - reference_gradient if jacobian else None))
    return concatenate_residuals(dataset_residuals, parameters.size, jacobian)


def calculate_activity_error(dbf, comps, phases, datasets, parameters=None, phase_models=None, callables=None, data_weight=1.0) -> float:
    """
    Return the log-likelihood of the activity data, which is -inf if an equilibrium does not converge.

    ``parameters`` maps the symbols to fit to their values and ``phase_models`` maps phase names to pycalphad Model
    classes. ``callables`` is not used.
    """
    parameters = parameters if parameters is not None else {}
    activity_data = get_activity_data(dbf, comps, phases, datasets, list(parameters), phase_models, data_weight)
    return gaussian_log_likelihood(calculate_activity_residuals(activity_data, np.array(list(parameters.values()), dtype=np.float64)))


class ActivityResidual(ResidualFunction):
    def __init__(
        self,
        database: Database,
        datasets: PickleableTinyDB,
        phase_models: PhaseModelSpecification | None,
        symbols_to_fit: list[SymbolName] | None = None,
        weight: dict[str, float] | None = None,
        ):
        super().__init__(database, datasets, phase_models, symbols_to_fit, weight)

        self.weight = weight.get("ACR", 1.0) if weight is not None else 1.0
        if phase_models is not None:
            comps = sorted(phase_models.components)
            model_dict = phase_models.get_model_dict()
        else:
            comps = sorted(database.elements)
            model_dict = dict()
        phases = sorted(filter_phases(database, unpack_species(database, comps), database.phases.keys()))
        if symbols_to_fit is None:
            symbols_to_fit = database_symbols_to_fit(database)
        self.activity_data = get_activity_data(database, comps, phases, datasets, symbols_to_fit, model_dict, self.weight)

    def get_residuals(self, parameters: npt.ArrayLike, jacobian: bool = False) -> Residuals:
        return calculate_activity_residuals(self.activity_data, np.asarray(parameters, dtype=np.float64), jacobian)


residual_function_registry.register(ActivityResidual)
