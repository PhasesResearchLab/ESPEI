"""
Calculate driving_force due to ZPF tielines.

The general approach is similar to the PanOptimizer rough search method.

1. Calculate the chemical potentials of each tieline endpoint of known composition
   from the phase of that endpoint alone at its composition (its tangent plane).
   Done in ``estimate_hyperplane``.
2. Calculate the target chemical potentials, which are the average chemical
   potentials of all of the current chemical potentials at the tieline endpoints.
3. Calculate the current chemical potentials of the desired single phases
4. The error is the difference between these chemical potentials

There's some special handling for tieline endpoints where we do not know the
composition conditions to calculate chemical potentials at.
"""

import logging
from dataclasses import dataclass
from functools import cache, partial
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Type, Union

import numpy as np
from numpy.typing import ArrayLike
from pycalphad import Database, Model, Workspace, variables as v
from pycalphad.core.composition_set import CompositionSet
from pycalphad.core.compset_refinement import refine
from pycalphad.core.condition_rows import equilibrium_problem
from pycalphad.core.constants import COMPOSITION_RESOLUTION
from pycalphad.core.equilibrium_system import Equilibrium
from pycalphad.core.grid import Grid
from pycalphad.core.minimizer import local_equilibrium
from pycalphad.core.problem import EquilibriumProblem
from pycalphad.core.utils import filter_phases, instantiate_models, potential_sum, unpack_species
from pycalphad.codegen.phase_record_factory import PhaseRecordFactory
from pycalphad.property_framework.computed_property import parameter_sensitivities
import tinydb

from espei._parameter_sensitivities import chemical_potentials_are_determined, property_partials
from espei.phase_models import PhaseModelSpecification
from espei.typing import SymbolName
from espei.utils import PickleableTinyDB, database_symbols_to_fit, update_phase_record_parameters
from .point_equilibrium import PointEquilibrium, starting_grid
from .residual_base import ResidualFunction, Residuals, concatenate_residuals, gaussian_log_likelihood, residual_function_registry

_log = logging.getLogger(__name__)


HYPERPLANE = '__HYPERPLANE__'  # The name of a vertex that is a composition of the system rather than a phase


@dataclass(eq=False)
class RegionVertex:
    phase_name: str
    composition: ArrayLike  # 1D of size (number nonvacant pure elements)
    comp_conds: Dict[v.X, float]
    grid: Grid  # The starting grid of the phase alone, or of all the phases for a __HYPERPLANE__ vertex
    equilibrium: Optional[PointEquilibrium]  # The equilibrium of the grid at the composition, None for an unknown composition

    @property
    def has_missing_comp_cond(self) -> bool:
        return self.equilibrium is None

@dataclass
class PhaseRegion:
    hyperplane_vertices: List[RegionVertex]  # Vertices used to estimate the target hyperplane
    vertices: List[RegionVertex]  # Vertices to compute driving forces
    potential_conds: Dict[v.StateVariable, float]
    problem: EquilibriumProblem  # The problem of the potential conditions and the absent elements (_absent_elements)

    def __str__(self):
        phase_compositions = ', '.join(f'{vtx.phase_name}: {vtx.comp_conds}' for vtx in self.vertices)
        return f"conds: ({self.potential_conds}), comps: ({phase_compositions})"


def _disordered_phase(dbf: Database, phase_name: str) -> Optional[str]:
    """Return the disordered phase of an order-disorder model that can disorder, which is the energy of its disordered configurations, otherwise None."""
    hints = dbf.phases[phase_name].model_hints
    return None if hints.get('never_disorder') else hints.get('disordered_phase')


def _vertex_phase(dbf: Database, phase_name: str, flag: Sequence[str]) -> str:
    """Return the phase that gives the energy of a vertex, which is the disordered phase if the vertex has the flag "disordered"."""
    if list(flag) != ["disordered"]:
        return phase_name
    disordered_phase = _disordered_phase(dbf, phase_name)
    if disordered_phase is None:
        raise ValueError(f'{phase_name} is "disordered" in a ZPF dataset, but it has no disordered phase that it can disorder to')
    return disordered_phase


def _vertex_composition(comp_conds: Dict[v.X, float], pure_elements: Sequence[str]) -> np.ndarray:
    """Composition of the pure elements, with unknown mole fractions as NaN and the dependent element by mass balance (N=1)."""
    composition = np.array([comp_conds.get(v.X(el)) for el in pure_elements], dtype=np.float64)
    if np.isnan(composition).sum() == 1:
        composition[np.isnan(composition)] = 1 - np.nansum(composition)
    return composition


def _absent_elements(vertices: Sequence[RegionVertex], elements: Sequence[str], models: Dict[str, Model]) -> List[str]:
    """
    The elements that no vertex of known composition holds, where the phase of one of these vertices can hold the element,
    e.g. Ni in a tie-line of the Cu-Mg liquid in a Cu-Mg-Ni dataset. A vertex whose phase cannot hold an element (CUMG2
    for Ni) does not show if the element is in the phase region. A __HYPERPLANE__ vertex is a composition of the system,
    which can hold every element.
    """
    known = [vtx for vtx in vertices if not vtx.has_missing_comp_cond]
    def can_hold(phase_name, element):
        return phase_name not in models or any(element in species.constituents for sublattice in models[phase_name].constituents for species in sublattice)
    return [el for idx, el in enumerate(elements)
            if all(vtx.composition[idx] < COMPOSITION_RESOLUTION for vtx in known) and any(can_hold(vtx.phase_name, el) for vtx in known)]


def get_zpf_data(dbf: Database, comps: Sequence[str], phases: Sequence[str], datasets: PickleableTinyDB, parameters: Dict[str, float], model: Optional[Dict[str, Type[Model]]] = None):
    """
    Return the ZPF data used in the calculation of ZPF error

    Parameters
    ----------
    comps : list
        List of active component names
    phases : list
        List of phases to consider
    datasets : espei.utils.PickleableTinyDB
        Datasets that contain single phase data
    parameters : dict
        Dictionary mapping symbols to optimize to their initial values
    model : Optional[Dict[str, Type[Model]]]
        Dictionary phase names to pycalphad Model classes.

    Returns
    -------
    list
        List of data dictionaries with keys ``weight``, ``phase_regions`` and ``dataset_references``.

    Raises
    ------
    ValueError
        If a phase composition is "disordered" for a phase without a disordered phase.
    """
    wks = Workspace(dbf, sorted(set(comps) | {'VA'}), phases, parameters=parameters)
    # Disordered phases, e.g. FCC_A1 of FCC_L12, are phases of the system even though pycalphad hides them with their ordered phase
    modeled_phases = set(wks.phases) | {_disordered_phase(dbf, name) for name in wks.phases} - {None}
    desired_data = datasets.search((tinydb.where('output') == 'ZPF') &
                                   (tinydb.where('components').test(lambda x: set(x).issubset(comps))) &
                                   (tinydb.where('phases').test(lambda x: set(x).issubset(modeled_phases))))
    return [_build_dataset(data, dbf, phases, parameters, model) for data in desired_data]  # 1:1 correspondence with each dataset


def _build_dataset(data: tinydb.database.Document, dbf: Database, phases: Sequence[str], parameters: Dict[str, float],
                   model: Optional[Dict[str, Type[Model]]]) -> Dict[str, Any]:
    """Return the data dictionary of a ZPF dataset."""
    components = sorted(set(data['components']) | {'VA'})
    conditions = {getattr(v, key): value for key, value in data['conditions'].items()}
    active_phases = filter_phases(dbf, unpack_species(dbf, components), phases)
    # The system's phases, and the disordered phases of the dataset's phases for their disordered phase compositions
    model_phases = set(active_phases) | {_disordered_phase(dbf, name) or name for name in data['phases']}
    models = instantiate_models(dbf, components, sorted(model_phases), model=model, parameters=parameters)
    phase_record_factory = PhaseRecordFactory(dbf, components, conditions, models, parameters=parameters)
    wks = Workspace(dbf, components, active_phases, models=models, phase_record_factory=phase_record_factory, parameters=parameters)
    grid_of = cache(partial(starting_grid, phase_record_factory))
    phase_regions = []
    # Each phase_region is one set of phases in equilibrium (on a tie-line),
    # e.g. [["ALPHA", ["B"], [0.25]], ["BETA", ["B"], [0.5]]]
    for idx, phase_region in enumerate(data['values']):
        # Conditions are one value for the dataset or one value for each phase region
        potential_conds = {key: float(np.atleast_1d(value)[idx if np.size(value) > 1 else 0]) for key, value in conditions.items()}
        phase_regions.append(_build_region(phase_region, {v.N: 1.0, **potential_conds}, dbf, wks, grid_of))
    return {
        'weight': data.get('weight', 1.0),
        'phase_regions': phase_regions,
        'dataset_reference': data.get('reference', ''),
        'phase_record_factory': phase_record_factory,
    }


def _build_region(phase_region: Sequence, potential_conds: Dict[v.StateVariable, float], dbf: Database, wks: Workspace,
                  grid_of: Callable[..., Grid]) -> PhaseRegion:
    """Return the PhaseRegion of the phase compositions of a tie-line, where ``grid_of(*phases)`` is the starting grid of the phases."""
    pure_elements = wks.phase_record_factory.nonvacant_elements

    def build_vertex(phase_name, phases, comp_conds):
        grid = grid_of(*phases)
        composition = _vertex_composition(comp_conds, pure_elements)
        known = not np.any(np.isnan(composition))
        return RegionVertex(phase_name, composition, comp_conds, grid, PointEquilibrium(wks, grid, {**comp_conds, **potential_conds}) if known else None)

    vertices, hyperplane_vertices = [], []
    for phase_name, components, fractions, *flag in phase_region:
        comp_conds = dict(zip(map(v.X, map(str.upper, components)), fractions))
        if phase_name.upper() == HYPERPLANE:
            hyperplane_vertices.append(build_vertex(HYPERPLANE, wks.phases, comp_conds))
        else:
            phase_name = _vertex_phase(dbf, phase_name, flag)
            vertices.append(build_vertex(phase_name, [phase_name], comp_conds))
    absent = _absent_elements(hyperplane_vertices + vertices, pure_elements, wks.phase_record_factory.models)
    if len(hyperplane_vertices) == 0:
        # The vertices define the hyperplane. pycalphad hides a disordered phase with its ordered phase, so a vertex of
        # the disordered phase counts as a composition of the system.
        hyperplane_vertices = [vtx if vtx.phase_name in wks.phases else build_vertex(HYPERPLANE, wks.phases, vtx.comp_conds)
                               for vtx in vertices]
    problem = equilibrium_problem({**potential_conds, **{v.X(el): 0 for el in absent}}, wks.phase_record_factory)
    return PhaseRegion(hyperplane_vertices, vertices, potential_conds, problem)


def estimate_hyperplane(phase_region: PhaseRegion, equilibria: Dict[RegionVertex, Equilibrium], jacobian: bool = False
                        ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Calculate the chemical potentials for the target hyperplane, one vertex at a time

    Returns the chemical potentials and, with ``jacobian``, their derivatives
    with respect to the parameters, shape (elements, parameters).

    Notes
    -----
    This takes just *one* set of phase equilibria, a phase region, e.g. a dataset point of
    [['FCC_A1', ['CU'], [0.1]], ['LAVES_C15', ['CU'], [0.3]]]
    and the equilibria of its vertices of known composition. The equilibrium of
    a vertex is of the phase of the vertex alone at its composition, which gives
    the tangent plane of that phase. Then the average chemical potentials of
    each end point are taken as the target hyperplane for the given equilibria.

    The phase of the vertex alone, rather than a global equilibrium of all the
    phases at the composition of the vertex, keeps the hyperplane a smooth function
    of the parameters: a global equilibrium changes its set of stable phases where
    the composition of a vertex crosses a calculated phase boundary, which puts
    kinks in the residuals exactly where a good fit puts the data. A vertex given
    as ``__HYPERPLANE__`` is a composition rather than a phase, and its chemical
    potentials come from the global equilibrium there.

    The chemical potential of an element that is absent from the phase region
    (``_absent_elements``) is -inf, as in pycalphad, so the driving forces are those
    of the subsystem without the element.

    """
    determined = [equilibria[vertex] for vertex in phase_region.hyperplane_vertices if vertex in equilibria
                  and equilibria[vertex].converged and chemical_potentials_are_determined(equilibria[vertex])]
    if len(determined) == 0:
        _log.trace('No vertex determines the target hyperplane of the phase region %s', phase_region)
        return np.full(phase_region.problem.num_elements, np.nan), None
    absent = np.isin(np.arange(phase_region.problem.num_elements), phase_region.problem.absent_element_indices)
    # An element absent from a vertex has the chemical potential -inf, which does not determine the chemical potential of
    # the element in the phase region, unless the element is absent from the phase region too
    chempots = np.array([equilibrium.chemical_potentials for equilibrium in determined])
    chempots[np.isneginf(chempots) & ~absent] = np.nan
    target_hyperplane = np.nanmean(chempots, axis=0)
    if not jacobian:
        return target_hyperplane, None
    counted = ~np.isnan(chempots)
    gradients = np.array([parameter_sensitivities(equilibrium)[0] for equilibrium in determined])
    with np.errstate(invalid='ignore'):
        target_jacobian = np.where(counted[..., np.newaxis], gradients, 0).sum(axis=0) / counted.sum(axis=0)[:, np.newaxis]
    target_jacobian[absent] = 0
    return target_hyperplane, target_jacobian


def largest_driving_force(grid: Grid, problem: EquilibriumProblem, chemical_potentials: np.ndarray) -> Tuple[float, CompositionSet]:
    """
    The largest driving force of the phase of a grid to the hyperplane of the chemical potentials, and the composition set
    of the phase there. The driving force is at the minimum of G - mu.N that pycalphad refines from the configuration with
    the largest driving force. A configuration that holds an absent element of the problem has no driving force.
    """
    grid = grid.at(problem.fixed_statevar_values)
    (phase_name, phase_record), = grid.phase_records.items()
    points = grid.phase_slices[phase_name]
    compositions = grid.compositions[points]
    holds_absent = compositions[:, np.asarray(problem.absent_element_indices)].sum(axis=1) > COMPOSITION_RESOLUTION
    driving_forces = compositions @ problem.internal_potentials(chemical_potentials) - grid.energies[points]
    best = points.start + np.argmax(np.where(holds_absent, -np.inf, driving_forces))
    compset = CompositionSet(phase_record)
    compset.update(grid.site_fractions[best, :phase_record.phase_dof], 1.0, grid.state_variables)
    return refine(compset, problem, chemical_potentials), compset


def driving_force_to_hyperplane(target_hyperplane: np.ndarray, target_jacobian: Optional[np.ndarray], phase_region: PhaseRegion,
                                vertex: RegionVertex, equilibrium: Optional[Equilibrium]) -> Tuple[float, Optional[np.ndarray]]:
    """
    Calculate the driving force from the phase of a vertex to the target hyperplane.

    Returns the driving force and, given the Jacobian of the target hyperplane, its gradient with respect to the
    parameters. Both are NaN if the phase has no equilibrium at the composition of the vertex.
    """
    # The driving force is x.MU - GM(phase), with the phase at its largest driving force or its constrained minimum.
    # GM's derivatives at that configuration are those of GM itself, at the constrained minimum because it
    # is GM's minimum (envelope theorem), and at the largest driving force because the maximum moves with the
    # configuration it is at (Danskin's theorem).
    if vertex.has_missing_comp_cond:
        # Can happen if one of the composition conditions is unknown or if the phase is
        # stoichiometric and the user did not specify a valid phase composition.
        driving_force, compset = largest_driving_force(vertex.grid, phase_region.problem, target_hyperplane)
        composition = np.asarray(compset.X)
    else:
        # One composition set, also where the phase alone has a miscibility gap
        isolated_phase = local_equilibrium(equilibrium.composition_sets[:1], equilibrium.problem)
        composition = vertex.composition
        if isolated_phase.converged:
            compset, = isolated_phase.composition_sets
            driving_force = float(potential_sum(target_hyperplane, composition) - compset.energy)
        else:
            driving_force = np.nan
    if target_jacobian is None:
        return driving_force, None
    if not np.isfinite(driving_force):
        return driving_force, np.full(target_jacobian.shape[1], np.nan)
    return driving_force, composition @ target_jacobian - property_partials(compset.phase_record, compset.dof, 'GM')


def _region_driving_forces(phase_region: PhaseRegion, num_parameters: int, jacobian: bool) -> Tuple[List[float], List[Optional[np.ndarray]]]:
    """
    Driving forces of the vertices of a phase region and, with ``jacobian``, their gradients.

    They are NaN if the phase of a vertex of the target hyperplane has no equilibrium at the composition of the vertex, e.g.
    a compound off its stoichiometry, and zero if the vertices do not determine the target hyperplane.
    """
    vertices = dict.fromkeys(phase_region.hyperplane_vertices + phase_region.vertices)  # each vertex once
    equilibria = {vertex: vertex.equilibrium.solve() for vertex in vertices if not vertex.has_missing_comp_cond}
    if any(vertex in equilibria and vertex.phase_name != HYPERPLANE and not equilibria[vertex].converged for vertex in phase_region.hyperplane_vertices):
        return [np.nan] * len(phase_region.vertices), [np.full(num_parameters, np.nan)] * len(phase_region.vertices)
    target_hyperplane, target_jacobian = estimate_hyperplane(phase_region, equilibria, jacobian)
    if np.any(np.isnan(target_hyperplane)):
        return [0.0] * len(phase_region.vertices), [np.zeros(num_parameters)] * len(phase_region.vertices)
    driving_forces, gradients = zip(*(driving_force_to_hyperplane(target_hyperplane, target_jacobian, phase_region, vertex, equilibria.get(vertex))
                                      for vertex in phase_region.vertices))
    return list(driving_forces), list(gradients)


def _driving_forces_by_dataset(zpf_data: Sequence[Dict[str, Any]], parameters: np.ndarray, short_circuit: bool, jacobian: bool
                               ) -> List[Tuple[List[float], List[float], List[Optional[np.ndarray]]]]:
    """Driving forces, weights and, with ``jacobian``, gradients of the vertices of each dataset."""
    by_dataset = []
    for data in zpf_data:
        update_phase_record_parameters(data['phase_record_factory'], parameters)
        data_driving_forces, data_gradients = [], []
        for phase_region in data['phase_regions']:
            driving_forces, gradients = _region_driving_forces(phase_region, np.size(parameters), jacobian)
            _log.debug('Equilibria: (%s), driving forces: %s, reference: %s', phase_region, driving_forces, data['dataset_reference'])
            if short_circuit and not np.all(np.isfinite(driving_forces)):
                return [([np.inf], [np.inf], [np.full(np.size(parameters), np.nan)])]
            data_driving_forces.extend(driving_forces)
            data_gradients.extend(gradients)
        by_dataset.append((data_driving_forces, [data['weight']] * len(data_driving_forces), data_gradients))
    return by_dataset


def calculate_zpf_driving_forces(zpf_data: Sequence[Dict[str, Any]],
                                 parameters: ArrayLike = None,
                                 approximate_equilibrium: bool = False,
                                 short_circuit: bool = False
                                 ) -> Tuple[List[List[float]], List[List[float]]]:
    """
    Calculate error due to phase equilibria data

    zpf_data : Sequence[Dict[str, Any]]
        Datasets that contain single phase data
    parameters : ArrayLike
        Array of parameters to calculate the error with.
    approximate_equilibrium : bool
        Whether or not to use an approximate version of equilibrium that does
        not refine the solution and uses ``starting_point`` instead.
    short_circuit: bool
        If True, immediately return a size 1 array with a driving force of
        ``np.nan`` (failed hyperplane) or ``np.inf`` (failed driving force).
        Can save computational time if the caller will aggregate driving forces.

    Returns
    -------
    Tuple[List[List[float]], List[List[float]]]
        Driving forces and weights as ragged 2D arrays with shape
        ``(len(zpf_data), len(vertices in each zpf_data))``

    Notes
    -----
    The physical picture of the standard deviation is that we've measured a ZPF
    line. That line corresponds to some equilibrium chemical potentials. The
    standard deviation is the standard deviation of those 'measured' chemical
    potentials.

    """
    if parameters is None:
        parameters = np.array([])
    by_dataset = _driving_forces_by_dataset(zpf_data, parameters, short_circuit, jacobian=False)
    return [driving_forces for driving_forces, _, _ in by_dataset], [weights for _, weights, _ in by_dataset]


def calculate_zpf_residuals(zpf_data: Sequence[Dict[str, Any]],
                            parameters: ArrayLike = None,
                            data_weight: float = 1.0,
                            jacobian: bool = False) -> Residuals:
    """
    Driving forces of all the vertices, their standard deviations and, with ``jacobian``, their Jacobian.

    Short circuits at the first infinite driving force. For detailed
    documentation, see ``calculate_zpf_driving_forces``
    """
    if parameters is None:
        parameters = np.array([])
    num_params = np.size(parameters)
    by_dataset = _driving_forces_by_dataset(zpf_data, parameters, short_circuit=True, jacobian=jacobian)
    residuals = concatenate_residuals([Residuals(np.asarray(driving_forces, dtype=np.float64), 1000/data_weight/np.asarray(weights, dtype=np.float64),
                                                 np.reshape(gradients, (len(driving_forces), num_params)) if jacobian else None)
                                       for driving_forces, weights, gradients in by_dataset], num_params, jacobian)
    _log.debug('Data weight: %s, driving forces: %s, standard deviations: %s', data_weight, residuals.residuals, residuals.scales)
    return residuals


def calculate_zpf_error(zpf_data: Sequence[Dict[str, Any]],
                        parameters: np.ndarray = None,
                        data_weight: int = 1.0,
                        approximate_equilibrium: bool = False) -> float:
    """
    Calculate the likelihood due to phase equilibria data.

    For detailed documentation, see ``calculate_zpf_driving_forces``

    Returns
    -------
    float
        Log probability of ZPF driving forces

    """
    return gaussian_log_likelihood(calculate_zpf_residuals(zpf_data, parameters, data_weight))


class ZPFResidual(ResidualFunction):
    def __init__(
        self,
        database: Database,
        datasets: PickleableTinyDB,
        phase_models: Union[PhaseModelSpecification, None],
        symbols_to_fit: Optional[List[SymbolName]] = None,
        weight: Optional[Dict[str, float]] = None,
        ):
        super().__init__(database, datasets, phase_models, symbols_to_fit, weight)
        if weight is not None:
            self.weight = weight.get("ZPF", 1.0)
        else:
            self.weight = 1.0
        if phase_models is not None:
            comps = sorted(phase_models.components)
            model_dict = phase_models.get_model_dict()
        else:
            comps = sorted(database.elements)
            model_dict = dict()
        phases = sorted(filter_phases(database, unpack_species(database, comps), database.phases.keys()))
        if symbols_to_fit is None:
            symbols_to_fit = database_symbols_to_fit(database)
        # okay if parameters are initialized to zero, we only need the symbol names
        parameters = dict(zip(symbols_to_fit, [0]*len(symbols_to_fit)))
        self.zpf_data = get_zpf_data(database, comps, phases, datasets, parameters, model_dict)
        # parameters are given in the order of symbols_to_fit; the phase records sort them by name
        self._sorted_order = np.argsort(symbols_to_fit)
        self._unsorted_order = np.argsort(self._sorted_order)

    def get_residuals(self, parameters: ArrayLike, jacobian: bool = False) -> Residuals:
        sorted_parameters = np.asarray(parameters)[self._sorted_order]
        residuals = calculate_zpf_residuals(self.zpf_data, sorted_parameters, data_weight=self.weight, jacobian=jacobian)
        return residuals._replace(jacobian=residuals.jacobian[:, self._unsorted_order]) if jacobian else residuals


residual_function_registry.register(ZPFResidual)