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
from collections import OrderedDict
from typing import Sequence, Dict, Any, Union, List, Tuple, Type, Optional

import numpy as np
from numpy.typing import ArrayLike
from pycalphad import Database, Model, Workspace, variables as v
from pycalphad.property_framework import IsolatedPhase
from pycalphad.core.composition_set import CompositionSet
from pycalphad.core.compset_refinement import refine
from pycalphad.core.condition_rows import equilibrium_problem
from pycalphad.core.constants import COMPOSITION_RESOLUTION
from pycalphad.core.grid import Grid
from pycalphad.core.problem import EquilibriumProblem
from pycalphad.core.sampling import sample_phase_record
from pycalphad.core.utils import filter_phases, instantiate_models, potential_sum, unpack_species
from pycalphad.codegen.phase_record_factory import PhaseRecordFactory
import tinydb

from espei import _parameter_sensitivities as sensitivities
from espei.phase_models import PhaseModelSpecification
from espei.typing import SymbolName
from espei.utils import PickleableTinyDB, database_symbols_to_fit, update_phase_record_parameters
from .residual_base import ResidualFunction, Residuals, concatenate_residuals, gaussian_log_likelihood, residual_function_registry

_log = logging.getLogger(__name__)


@dataclass
class RegionVertex:
    phase_name: str
    composition: ArrayLike  # 1D of size (number nonvacant pure elements)
    comp_conds: Dict[v.X, float]
    phase_record_factory: PhaseRecordFactory
    has_missing_comp_cond: bool
    configurations: Optional[np.ndarray] = None  # The starting grid of the phase, for its largest driving force

@dataclass
class PhaseRegion:
    hyperplane_vertices: Sequence[RegionVertex]  # Vertices used to estimate the target hyperplane
    vertices: Sequence[RegionVertex]  # Vertices to compute driving forces
    potential_conds: Dict[v.StateVariable, float]
    species: Sequence[v.Species]
    phases: Sequence[str]
    models: Dict[str, Model]
    problem: EquilibriumProblem  # The problem of the potential conditions and the absent elements (_absent_elements)

    def eq_str(self):
        phase_compositions = ', '.join(f'{vtx.phase_name}: {vtx.comp_conds}' for vtx in self.vertices)
        return f"conds: ({self.potential_conds}), comps: ({phase_compositions})"


def _disordered_phase(dbf: Database, phase_name: str) -> Optional[str]:
    """Return the disordered phase of an order-disorder model that can disorder, which is the energy of its disordered configurations, otherwise None."""
    hints = dbf.phases[phase_name].model_hints
    return None if hints.get('never_disorder') else hints.get('disordered_phase')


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

    zpf_data = []  # 1:1 correspondence with each dataset
    for data in desired_data:
        current_wks = wks.copy()
        data_comps = list(set(data['components']).union({'VA'}))
        pure_elements = sorted(set(data_comps) - {'VA'})
        all_regions = data['values']
        conditions = data['conditions']
        current_wks.components = data_comps
        current_wks.conditions = conditions
        current_wks.phases = phases
        # The system's phases, and the disordered phases of the dataset's phases for their disordered phase compositions
        model_phases = set(current_wks.phases) | {_disordered_phase(dbf, name) or name for name in data['phases']}
        models = instantiate_models(dbf, current_wks.components, sorted(model_phases), model=model, parameters=current_wks.parameters)
        phase_record_factory = PhaseRecordFactory(dbf, current_wks.components, current_wks.conditions, models, parameters=current_wks.parameters)
        phase_regions = []
        # Each phase_region is one set of phases in equilibrium (on a tie-line),
        # e.g. [["ALPHA", ["B"], [0.25]], ["BETA", ["B"], [0.5]]]
        for idx, phase_region in enumerate(all_regions):
            # Conditions are one value for the dataset or one value for each phase region
            pot_conds = {getattr(v, key): float(np.atleast_1d(value)[idx if np.size(value) > 1 else 0]) for key, value in conditions.items()}
            pot_conds.setdefault(v.N, 1.0) # Add v.N condition, if missing
            # Extract all the phases and compositions from the tie-line points
            vertices = []
            hyperplane_vertices = []
            for phase_name, components, fractions, *flag in phase_region:
                comp_conds = dict(zip(map(v.X, map(str.upper, components)), fractions))
                if flag == ["disordered"]:
                    if _disordered_phase(dbf, phase_name) is None:
                        raise ValueError(f'{phase_name} is "disordered" in values[{idx}] of the ZPF dataset "{data.get("reference", "")}", but it has no disordered phase that it can disorder to')
                    phase_name = _disordered_phase(dbf, phase_name)
                # Composition of the pure elements, with unknown mole fractions as NaN and the dependent element by mass balance (N=1)
                composition = np.array([comp_conds.get(v.X(el)) for el in pure_elements], dtype=np.float64)
                if np.isnan(composition).sum() == 1:
                    composition[np.isnan(composition)] = 1 - np.nansum(composition)
                vtx = RegionVertex(phase_name, composition, comp_conds, phase_record_factory, bool(np.any(np.isnan(composition))))
                if vtx.has_missing_comp_cond and phase_name in models:
                    vtx.configurations = sample_phase_record(phase_record_factory[phase_name])
                # TODO: should maybe have different types of RegionVertex that are semantic for __HYPERPLANE__, known phase composition, unknown phase composition
                if phase_name.upper() == '__HYPERPLANE__':
                    hyperplane_vertices.append(vtx)
                else:
                    vertices.append(vtx)
            if len(hyperplane_vertices) == 0:
                # Define the hyperplane at the vertices of the ZPF points
                hyperplane_vertices = vertices
            absent = _absent_elements(hyperplane_vertices + vertices, pure_elements, models)
            region = PhaseRegion(hyperplane_vertices, vertices, pot_conds, current_wks.components, current_wks.phases, models,
                                 equilibrium_problem({**pot_conds, **{v.X(el): 0 for el in absent}}, phase_record_factory))
            phase_regions.append(region)

        data_dict = {
            'weight': data.get('weight', 1.0),
            'phase_regions': phase_regions,
            'dataset_reference': data.get('reference', ''),
            'dbf': dbf,  # TODO: not ideal to ship databases across the wire, but we can accept it for now.
            'parameter_dict': parameters
        }
        zpf_data.append(data_dict)
    return zpf_data


def _nanmean_gradient(chempots: Sequence, chempot_gradients: Sequence, num_params: int) -> np.ndarray:
    """Gradient of the nanmean of the vertices' chemical potentials, shape (elements, parameters)."""
    if len(chempot_gradients) == 0:
        return np.full((0, num_params), np.nan)
    counted = ~np.isnan(np.asarray(chempots, dtype=np.float64))
    total = np.where(counted[..., np.newaxis], np.asarray(chempot_gradients, dtype=np.float64), 0.0).sum(axis=0)
    with np.errstate(invalid='ignore', divide='ignore'):
        return total / counted.sum(axis=0)[:, np.newaxis]


class VertexWithoutEquilibrium(Exception):
    """The phase of a ZPF vertex of known composition has no equilibrium at that composition (e.g. a compound off its
    stoichiometry), so the driving force of the vertex does not exist."""


def estimate_hyperplane(phase_region: PhaseRegion, dbf: Database, parameters: np.ndarray, approximate_equilibrium: bool = False,
                        jacobian: bool = False) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """
    Calculate the chemical potentials for the target hyperplane, one vertex at a time

    Returns the chemical potentials and, with ``jacobian``, their derivatives
    with respect to the parameters, shape (elements, parameters).

    Notes
    -----
    This takes just *one* set of phase equilibria, a phase region, e.g. a dataset point of
    [['FCC_A1', ['CU'], [0.1]], ['LAVES_C15', ['CU'], [0.3]]]
    and calculates the chemical potentials of each vertex from the phase of the
    vertex alone at its composition, the tangent plane of that phase. Then the
    average chemical potentials of each end point are taken as the target
    hyperplane for the given equilibria.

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

    Raises ``VertexWithoutEquilibrium`` if the phase of a vertex has no equilibrium
    at the composition of the vertex.

    """
    target_hyperplane_chempots = []
    target_hyperplane_gradients = []
    species = phase_region.species
    phases = phase_region.phases
    models = phase_region.models
    param_keys = list(models.values())[0]._parameters_arg
    parameters_dict = dict(zip(sorted(map(str, param_keys)), parameters))
    names = list(parameters_dict.keys())
    for vertex in phase_region.hyperplane_vertices:
        update_phase_record_parameters(vertex.phase_record_factory, parameters)
        cond_dict = {**vertex.comp_conds, **phase_region.potential_conds}
        if vertex.has_missing_comp_cond:
            # This composition is unknown -- it doesn't contribute to hyperplane estimation
            pass
        else:
            # The tangent plane of the phase of the vertex alone at its composition, or, for a __HYPERPLANE__
            # vertex, the global equilibrium of all the phases there
            vertex_phases = [vertex.phase_name] if vertex.phase_name in phases else phases
            wks = Workspace(database=dbf, components=species, phases=vertex_phases, models=models, phase_record_factory=vertex.phase_record_factory, conditions=cond_dict, parameters=parameters_dict)
            # TODO: active_pure_elements should be replaced with wks.components when wks.components no longer includes phase constituent Species
            active_pure_elements = [list(x.constituents.keys()) for x in species]
            active_pure_elements = sorted(set(el.upper() for constituents in active_pure_elements for el in constituents) - {"VA"})
            chempots = [v.MU(comp) for comp in active_pure_elements]
            gradient = [sensitivities.ParameterGradient(chempots, names)] if jacobian else []
            # one get computes the equilibrium's composition sets once for every property
            values = list(wks.get_dict(*chempots, sensitivities.DeterminedChemicalPotentials(), *gradient).values())
            # An element absent from the vertex has the chemical potential -inf, which does not determine the chemical
            # potential of the element in the phase region, unless the element is absent from the phase region too
            absent_from_region = np.isin(np.arange(len(chempots)), phase_region.problem.absent_element_indices)
            MU_values = np.where(np.isneginf(values[:len(chempots)]) & ~absent_from_region, np.nan, values[:len(chempots)])
            if vertex.phase_name in phases and np.isnan(values[len(chempots)]):
                raise VertexWithoutEquilibrium(f'{vertex.phase_name} has no equilibrium at {vertex.comp_conds} in {phase_region.eq_str()}')
            if values[len(chempots)] == 0:
                _log.trace("The equilibrium computed at the vertex for %s with composition conditions %s in the phase region %s has underdetermined chemical potentials and will not be considered in the target hyperplane", vertex.phase_name, vertex.comp_conds, phase_region.eq_str())
                target_hyperplane_chempots.append(np.full_like(MU_values, np.nan))
                target_hyperplane_gradients.append(np.full((len(active_pure_elements), len(names)), np.nan))
            else:
                if np.any(np.isnan(MU_values)):
                    _log.info("The equilibrium computed at the vertex for %s with composition conditions %s in the phase region %s has NaN chemical potentials %s", vertex.phase_name, vertex.comp_conds, phase_region.eq_str(), np.asarray(MU_values))
                target_hyperplane_chempots.append(MU_values)
                if jacobian:
                    target_hyperplane_gradients.append(values[-1])
    target_hyperplane_mean_chempots = np.nanmean(target_hyperplane_chempots, axis=0, dtype=np.float64)
    if jacobian:
        target_hyperplane_jacobian = _nanmean_gradient(target_hyperplane_chempots, target_hyperplane_gradients, len(names))
        target_hyperplane_jacobian[np.asarray(phase_region.problem.absent_element_indices)] = 0
        return target_hyperplane_mean_chempots, target_hyperplane_jacobian
    return target_hyperplane_mean_chempots, None


def largest_driving_force(phase_record, configurations: np.ndarray, problem: EquilibriumProblem, state_variables: np.ndarray,
                          chemical_potentials: np.ndarray) -> Tuple[float, CompositionSet]:
    """
    The largest driving force of a phase to the hyperplane of the chemical potentials, and the composition set of the
    phase there. The driving force is at the minimum of G - mu.N that pycalphad refines from the configuration with the
    largest driving force. A configuration that holds an absent element of the problem has no driving force.
    """
    phase_name = phase_record.phase_name
    grid = Grid({phase_name: phase_record}, {phase_name: configurations}).at(state_variables)
    points = grid.phase_slices[phase_name]
    compositions = grid.compositions[points]
    holds_absent = compositions[:, np.asarray(problem.absent_element_indices)].sum(axis=1) > COMPOSITION_RESOLUTION
    driving_forces = compositions @ problem.internal_potentials(chemical_potentials) - grid.energies[points]
    best = points.start + np.argmax(np.where(holds_absent, -np.inf, driving_forces))
    compset = CompositionSet(phase_record)
    compset.update(grid.site_fractions[best, :phase_record.phase_dof], 1.0, state_variables)
    return refine(compset, problem, chemical_potentials), compset


def driving_force_to_hyperplane(target_hyperplane_chempots: np.ndarray,
                                phase_region: PhaseRegion, dbf: Database, parameter_dict, vertex: RegionVertex,
                                parameters: np.ndarray, approximate_equilibrium: bool = False,
                                target_hyperplane_jacobian: Optional[np.ndarray] = None,
                                ) -> Tuple[float, Optional[np.ndarray]]:
    """Calculate the integrated driving force between the current hyperplane and target hyperplane.

    Returns the driving force and, given the Jacobian of the target hyperplane,
    its gradient with respect to the parameters.
    """
    species = phase_region.species
    models = phase_region.models
    param_keys = list(models.values())[0]._parameters_arg
    parameters_dict = dict(zip(sorted(map(str, param_keys)), parameters))
    names = list(parameters_dict.keys())
    current_phase = vertex.phase_name
    cond_dict = {**phase_region.potential_conds, **vertex.comp_conds}
    phase_record_factory = vertex.phase_record_factory
    # The state variables that the functions of the phase records take, which need not be all the potential conditions (N)
    str_statevar_dict = OrderedDict((str(key), cond_dict[key]) for key in phase_record_factory.state_variables)
    update_phase_record_parameters(phase_record_factory, parameters)
    # The driving force is x.MU - GM(phase), with the phase at its largest driving force or its constrained minimum.
    # GM's derivatives at that configuration are those of GM itself, at the constrained minimum because it
    # is GM's minimum (envelope theorem); other properties of an isolated phase would need
    # sensitivities.ParameterGradient, as the phase relaxes.
    if vertex.has_missing_comp_cond:
        # Without the phase composition, the driving force is the largest driving force of the phase.
        # Can happen if one of the composition conditions is unknown or if the phase is
        # stoichiometric and the user did not specify a valid phase composition.
        state_variables = np.array([str_statevar_dict[str(sv)] for sv in phase_record_factory.state_variables], dtype=np.float64)
        driving_force, compset = largest_driving_force(phase_record_factory[current_phase], vertex.configurations, phase_region.problem,
                                                       state_variables, np.asarray(target_hyperplane_chempots, dtype=np.float64))
        # Danskin's theorem: the maximum moves with the configuration it is at
        composition, site_fractions = compset.X, compset.dof[len(compset.phase_record.state_variables):]
    else:
        wks = Workspace(database=dbf, components=species, phases=current_phase, models=models, phase_record_factory=phase_record_factory, conditions=cond_dict, parameters=parameters_dict)
        isolated_phase = IsolatedPhase(current_phase, wks=wks)
        constrained_energy = wks.get(isolated_phase('GM'))
        driving_force = float(np.squeeze(potential_sum(np.squeeze(target_hyperplane_chempots), vertex.composition) - constrained_energy))
        # IsolatedPhase minimizes its CompositionSet in place. It has none, and the driving force is NaN, if the phase has no equilibrium.
        compset = isolated_phase._compset
        composition, site_fractions = vertex.composition, None if compset is None else compset.dof[len(compset.phase_record.state_variables):]
    if target_hyperplane_jacobian is None:
        return driving_force, None
    if not np.isfinite(driving_force):
        return driving_force, np.full(len(names), np.nan)
    phase_record = phase_record_factory[current_phase]
    dof = np.concatenate([[float(np.squeeze(str_statevar_dict[str(sv)])) for sv in phase_record.state_variables], site_fractions[:phase_record.phase_dof]])
    return driving_force, np.asarray(composition) @ target_hyperplane_jacobian - sensitivities.property_partials(phase_record, dof, 'GM', names)


def _driving_forces_by_dataset(zpf_data: Sequence[Dict[str, Any]], parameters: np.ndarray, short_circuit: bool, jacobian: bool
                               ) -> List[Tuple[List[float], List[float], List[Optional[np.ndarray]]]]:
    """Driving forces, weights and, with ``jacobian``, gradients of the vertices of each dataset."""
    num_params = np.size(parameters)
    by_dataset = []
    for data in zpf_data:
        data_driving_forces = []
        data_weights = []
        data_gradients = []
        weight = data['weight']
        dataset_ref = data['dataset_reference']
        # for the set of phases and corresponding tie-line verticies in equilibrium
        for phase_region in data['phase_regions']:
            # 1. Calculate the average multiphase hyperplane
            eq_str = phase_region.eq_str()
            try:
                target_hyperplane, hyperplane_jacobian = estimate_hyperplane(phase_region, data['dbf'], parameters, jacobian=jacobian)
            except VertexWithoutEquilibrium as error:
                # The driving force of that vertex does not exist, as for a vertex without an equilibrium below
                _log.debug('%s, driving force: nan, reference: %s.', error, dataset_ref)
                if short_circuit:
                    return [([np.inf], [np.inf], [np.full(num_params, np.nan)])]
                data_driving_forces.extend([np.nan]*len(phase_region.vertices))
                data_weights.extend([weight]*len(phase_region.vertices))
                data_gradients.extend([np.full(num_params, np.nan)]*len(phase_region.vertices))
                continue
            if np.any(np.isnan(target_hyperplane)):
                _log.debug('NaN target hyperplane. Equilibria: (%s), driving force: 0.0, reference: %s.', eq_str, dataset_ref)
                data_driving_forces.extend([0]*len(phase_region.vertices))
                data_weights.extend([weight]*len(phase_region.vertices))
                data_gradients.extend([np.zeros(num_params)]*len(phase_region.vertices))
                continue
            # 2. Calculate the driving force to that hyperplane for each vertex
            for vertex in phase_region.vertices:
                driving_force, gradient = driving_force_to_hyperplane(target_hyperplane, phase_region, data['dbf'], data['parameter_dict'], vertex, parameters,
                                                                      target_hyperplane_jacobian=hyperplane_jacobian)
                if np.isinf(driving_force) and short_circuit:
                    _log.debug('Equilibria: (%s), current phase: %s, hyperplane: %s, driving force: %s, reference: %s. Short circuiting.', eq_str, vertex.phase_name, target_hyperplane, driving_force, dataset_ref)
                    return [([np.inf], [np.inf], [np.full(num_params, np.nan)])]
                data_driving_forces.append(driving_force)
                data_weights.append(weight)
                data_gradients.append(gradient)
                _log.debug('Equilibria: (%s), current phase: %s, hyperplane: %s, driving force: %s, reference: %s', eq_str, vertex.phase_name, target_hyperplane, driving_force, dataset_ref)
        by_dataset.append((data_driving_forces, data_weights, data_gradients))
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