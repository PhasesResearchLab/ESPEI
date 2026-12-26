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
from pycalphad.core.utils import filter_phases, unpack_species
from pycalphad.plot.eqplot import _map_coord_to_variable
from scipy.stats import norm

from espei.core_utils import ravel_conditions
from espei.error_functions.point_equilibrium import PointEquilibrium, calculate_properties, point_equilibria
from espei.error_functions.residual_base import ResidualFunction, residual_function_registry
from espei.phase_models import PhaseModelSpecification
from espei.typing import SymbolName
from espei.utils import PickleableTinyDB, database_symbols_to_fit

_log = logging.getLogger(__name__)

CHEMICAL_POTENTIAL_STD_DEVIATION = 500  # J/mol


class ActivityData(NamedTuple):
    """The measured ``R*T*ln(activity)`` of a dataset, their standard deviations and the equilibria that they compare to."""
    samples: list[PointEquilibrium]
    reference_state: list[PointEquilibrium]  # one point
    chemical_potential: v.ChemicalPotential
    measured: npt.NDArray
    scales: npt.NDArray
    reference: str


def get_activity_data(dbf: Database, comps: Sequence[str], phases: Sequence[str], datasets: PickleableTinyDB,
                      symbols: Sequence[SymbolName] = (), model: dict[str, type[Model]] | None = None,
                      data_weight: float = 1.0) -> list[ActivityData]:
    """
    Return the ActivityData of each activity dataset in the components.

    The phases are the candidate phases of the equilibria of the samples, the symbols are the sorted names of the
    parameters to fit, and the data weight divides the standard deviation of every dataset.
    """
    def equilibria(components, phases, points):
        # The phase records take the names of the parameters from the Workspace, not their values
        wks = Workspace(dbf, components, phases, points[0], models=model, parameters=dict.fromkeys(symbols, 0.0))
        return point_equilibria(wks, points)

    activity_datasets = datasets.search(
        (tinydb.where('output').test(lambda x: 'ACR' in x)) &
        (tinydb.where('components').test(lambda x: set(x).issubset(comps))))

    activity_data = []
    for ds in activity_datasets:
        # Each value has its own mole fractions, which are at the same index in every composition condition
        activities = np.ravel(ds['values'])
        conditions = {v.N: np.ones(activities.size)}
        for name in sorted(ds['conditions'].keys() - {'P', 'T'}):
            conditions[v.P], conditions[v.T], conditions[_map_coord_to_variable(name)] = \
                ravel_conditions(ds['values'], ds['conditions']['P'], ds['conditions']['T'], ds['conditions'][name])
        points = [dict(zip(conditions, values)) for values in zip(*conditions.values())]
        reference_state = ds['reference_state']
        reference_point = {v.N: 1, **{_map_coord_to_variable(name): value for name, value in reference_state['conditions'].items()}}
        activity_data.append(ActivityData(
            equilibria(ds['components'], phases, points),
            equilibria(ds['components'], reference_state['phases'], [reference_point]),
            v.MU(ds['output'].split('_')[1]),
            float(v.R) * conditions[v.T] * np.log(activities),
            np.full(activities.shape, CHEMICAL_POTENTIAL_STD_DEVIATION / data_weight / ds.get('weight', 1.0)),
            ds.get('reference', '')))
    return activity_data


def calculate_activity_residuals(activity_data: Sequence[ActivityData], parameters: npt.NDArray) -> tuple[npt.NDArray, npt.NDArray]:
    """Return the residuals of all the activity data and their standard deviations. The parameters are in the order of their names."""
    residuals = []
    for data in activity_data:
        samples, = calculate_properties(data.samples, [data.chemical_potential], parameters)
        reference_state, = calculate_properties(data.reference_state, [data.chemical_potential], parameters)
        dataset_residuals = np.ravel(samples) - (data.measured + np.ravel(reference_state))
        _log.debug('Chemical potential differences: %s, reference: %s', dataset_residuals, data.reference)
        residuals.append(dataset_residuals)
    return np.concatenate([np.zeros(0)] + residuals), np.concatenate([np.zeros(0)] + [data.scales for data in activity_data])


def activity_likelihood(activity_data: Sequence[ActivityData], parameters: npt.NDArray) -> float:
    """Return the log-likelihood of the activity data, which is -inf if an equilibrium does not converge."""
    residuals, scales = calculate_activity_residuals(activity_data, parameters)
    if not np.all(np.isfinite(residuals)):
        return -np.inf
    return float(np.sum(norm.logpdf(residuals, loc=0, scale=scales)))


def calculate_activity_error(dbf, comps, phases, datasets, parameters=None, phase_models=None, callables=None, data_weight=1.0) -> float:
    """
    Return the log-likelihood of the activity data, which is -inf if an equilibrium does not converge.

    ``parameters`` maps the symbols to fit to their values and ``phase_models`` maps phase names to pycalphad Model
    classes. ``callables`` is not used.
    """
    parameters = dict(sorted(parameters.items())) if parameters is not None else {}
    activity_data = get_activity_data(dbf, comps, phases, datasets, list(parameters), phase_models, data_weight)
    return activity_likelihood(activity_data, np.array(list(parameters.values()), dtype=np.float64))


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
        self.activity_data = get_activity_data(database, comps, phases, datasets, sorted(symbols_to_fit), model_dict, self.weight)
        # parameters are given in the order of symbols_to_fit; the phase records sort them by name
        self._sorted_order = np.argsort(symbols_to_fit)

    def get_residuals(self, parameters: npt.ArrayLike) -> tuple[list[float], list[float]]:
        residuals, weights = calculate_activity_residuals(self.activity_data, np.asarray(parameters)[self._sorted_order])
        return residuals.tolist(), weights.tolist()

    def get_likelihood(self, parameters: npt.ArrayLike) -> float:
        return activity_likelihood(self.activity_data, np.asarray(parameters)[self._sorted_order])


residual_function_registry.register(ActivityResidual)
