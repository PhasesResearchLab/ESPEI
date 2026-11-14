"""
Calculate driving_force due to ZPF tielines.

The general approach is similar to the PanOptimizer rough search method.

1. With all phases active, calculate the chemical potentials of the tieline
   endpoints via ``equilibrium`` calls. Done in ``estimate_hyperplane``.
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
from pycalphad.core.utils import filter_phases, unpack_species
from pycalphad.codegen.phase_record_factory import PhaseRecordFactory
import tinydb

from espei import _parameter_sensitivities as sensitivities
from espei.phase_models import PhaseModelSpecification
from espei.shadow_functions import calculate_, update_phase_record_parameters
from espei.typing import SymbolName
from espei.utils import PickleableTinyDB, database_symbols_to_fit
from .residual_base import ResidualFunction, Residuals, concatenate_residuals, gaussian_log_likelihood, residual_function_registry

_log = logging.getLogger(__name__)


@dataclass
class RegionVertex:
    phase_name: str
    composition: ArrayLike  # 1D of size (number nonvacant pure elements)
    comp_conds: Dict[v.X, float]
    phase_record_factory: PhaseRecordFactory
    is_disordered: bool
    has_missing_comp_cond: bool

@dataclass
class PhaseRegion:
    hyperplane_vertices: Sequence[RegionVertex]  # Vertices used to estimate the target hyperplane
    vertices: Sequence[RegionVertex]  # Vertices to compute driving forces
    potential_conds: Dict[v.StateVariable, float]
    species: Sequence[v.Species]
    phases: Sequence[str]
    models: Dict[str, Model]

    def eq_str(self):
        phase_compositions = ', '.join(f'{vtx.phase_name}: {vtx.comp_conds}' for vtx in self.vertices)
        return f"conds: ({self.potential_conds}), comps: ({phase_compositions})"


def _extract_pot_conds(all_conditions: Dict[v.StateVariable, np.ndarray], idx: int) -> Dict[v.StateVariable, float]:
    """Conditions are either scalar or 1d arrays for the conditions in the entire dataset.
    This function extracts the condition corresponding to the current region,
    based on the index in the 1d condition array.
    """
    pot_conds = {}  # e.g. v.P, v.T
    for cond_key, cond_val in all_conditions.items():
        cond_val = np.atleast_1d(np.asarray(cond_val))
        # If the conditions is an array, we want the corresponding value
        # Otherwise treat it as a scalar
        if len(cond_val) > 1:
            cond_val = cond_val[idx]
        else:
            cond_val = cond_val[0]  # need to explictly extract scalar for NumPy type conversion
        pot_conds[getattr(v, cond_key)] = float(cond_val)
    return pot_conds


def _extract_phases_comps(vertex):
    """Extract the phase name, phase compositions and disordered flag from a vertex
    """
    if len(vertex) == 4:  # phase_flag within
        phase_name, components, compositions, flag = vertex
        if flag == "disordered":
            disordered_flag = True
        else:
            disordered_flag = False
    elif len(vertex) == 3:  # no phase_flag within
        phase_name, components, compositions = vertex
        disordered_flag = False
    else:
        raise ValueError("Wrong number of data in tie-line point")
    comp_conds = dict(zip(map(v.X, map(str.upper, components)), compositions))
    return phase_name, comp_conds, disordered_flag


def _phase_is_stoichiometric(mod):
    return all(len(subl) == 1 for subl in mod.constituents)


def _compute_vertex_composition(comps: Sequence[str], comp_conds: Dict[str, float]):
    """Compute the overall composition in a vertex assuming an N=1 normalization condition"""
    pure_elements = sorted(c for c in comps if c != 'VA')
    vertex_composition = np.empty(len(pure_elements), dtype=np.float64)
    unknown_indices = []
    for idx, el in enumerate(pure_elements):
        amt = comp_conds.get(v.X(el), None)
        if amt is None:
            unknown_indices.append(idx)
            vertex_composition[idx] = np.nan
        else:
            vertex_composition[idx] = amt
    if len(unknown_indices) == 1:
        # Determine the dependent component by mass balance
        vertex_composition[unknown_indices[0]] = 1 - np.nansum(vertex_composition)
    return vertex_composition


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
    """
    desired_data = datasets.search((tinydb.where('output') == 'ZPF') &
                                   (tinydb.where('components').test(lambda x: set(x).issubset(comps))) &
                                   (tinydb.where('phases').test(lambda x: len(set(phases).intersection(x)) > 0)))
    wks = Workspace(dbf, comps, phases, parameters=parameters)
    if model is None:
        model = {}

    zpf_data = []  # 1:1 correspondence with each dataset
    for data in desired_data:
        current_wks = wks.copy()
        data_comps = list(set(data['components']).union({'VA'}))
        all_regions = data['values']
        conditions = data['conditions']
        current_wks.components = data_comps
        current_wks.conditions = conditions
        current_wks.phases = phases
        # only init models that are defined for the phases; fallback to default pycalphad behavior if no custom model defined
        current_wks.models = {phase_name: model.get(phase_name, current_wks.models[phase_name])
                              for phase_name in current_wks.phases}
        phase_regions = []
        # Each phase_region is one set of phases in equilibrium (on a tie-line),
        # e.g. [["ALPHA", ["B"], [0.25]], ["BETA", ["B"], [0.5]]]
        for idx, phase_region in enumerate(all_regions):
            # Extract the conditions for entire phase region
            pot_conds = _extract_pot_conds(conditions, idx)
            pot_conds.setdefault(v.N, 1.0) # Add v.N condition, if missing
            # Extract all the phases and compositions from the tie-line points
            vertices = []
            hyperplane_vertices = []
            for vertex in phase_region:
                phase_name, comp_conds, disordered_flag = _extract_phases_comps(vertex)
                composition = _compute_vertex_composition(data_comps, comp_conds)
                # TODO: should maybe have different types of RegionVertex that are semantic for __HYPERPLANE__, known phase composition, unknown phase composition
                if phase_name.upper() == '__HYPERPLANE__':
                    if np.any(np.isnan(composition)):  # TODO: make this a part of the dataset checker
                        raise ValueError(f"__HYPERPLANE__ vertex ({vertex}) must have all independent compositions defined to make a well-defined hyperplane (from dataset: {data})")
                    vtx = RegionVertex(phase_name, composition, comp_conds, current_wks.phase_record_factory, disordered_flag, False)
                    hyperplane_vertices.append(vtx)
                    continue
                mod = current_wks.models[phase_name]
                if np.any(np.isnan(composition)):
                    has_missing_comp_cond = True
                elif _phase_is_stoichiometric(mod):
                    has_missing_comp_cond = False
                else:
                    has_missing_comp_cond = False
                vtx = RegionVertex(phase_name, composition, comp_conds, current_wks.phase_record_factory, disordered_flag, has_missing_comp_cond)
                vertices.append(vtx)
            if len(hyperplane_vertices) == 0:
                # Define the hyperplane at the vertices of the ZPF points
                hyperplane_vertices = vertices
            region = PhaseRegion(hyperplane_vertices, vertices, pot_conds, current_wks.components, current_wks.phases, current_wks.models.unwrap())
            phase_regions.append(region)

        data_dict = {
            'weight': data.get('weight', 1.0),
            'phase_regions': phase_regions,
            'dataset_reference': data['reference'],
            'dbf': dbf,  # TODO: not ideal to ship databases across the wire, but we can accept it for now.
            'parameter_dict': parameters
        }
        zpf_data.append(data_dict)
    return zpf_data


def _fixed_compset(phase_record, str_statevar_dict: Dict[str, float], site_fractions: ArrayLike) -> CompositionSet:
    """CompositionSet at the given state variables and site fractions."""
    compset = CompositionSet(phase_record)
    statevars = np.array([float(np.squeeze(str_statevar_dict[str(sv)])) for sv in phase_record.state_variables])
    site_fractions = np.array(site_fractions[:phase_record.phase_dof], dtype=np.float64)
    compset.update(site_fractions, 1.0, statevars)
    return compset


def _nanmean_gradient(chempots: Sequence, chempot_gradients: Sequence, num_params: int) -> np.ndarray:
    """Gradient of the nanmean of the vertices' chemical potentials, shape (elements, parameters)."""
    if len(chempot_gradients) == 0:
        return np.full((0, num_params), np.nan)
    counted = ~np.isnan(np.asarray(chempots, dtype=np.float64))
    total = np.where(counted[..., np.newaxis], np.asarray(chempot_gradients, dtype=np.float64), 0.0).sum(axis=0)
    with np.errstate(invalid='ignore', divide='ignore'):
        return total / counted.sum(axis=0)[:, np.newaxis]


def _chempot_gradient(wks: Workspace, phase_record_factory: PhaseRecordFactory, elements: Sequence[str], names: Sequence[str]) -> np.ndarray:
    """Derivatives of the chemical potentials of the elements at a single-point equilibrium, shape (elements, parameters)."""
    tangent = sensitivities.get_tangent(wks, names)[0]
    if tangent is None:
        return np.full((len(elements), len(names)), np.nan)
    nonvacant_elements = list(phase_record_factory.nonvacant_elements)
    return tangent['chemical_potentials'][:, [nonvacant_elements.index(el) for el in elements]].T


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
    and calculates the chemical potentials given all the phases possible at the
    given compositions. Then the average chemical potentials of each end point
    are taken as the target hyperplane for the given equilibria.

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
            # Extract chemical potential hyperplane from multi-phase calculation
            # Note that we consider all phases in the system, not just ones in this tie region
            wks = Workspace(database=dbf, components=species, phases=phases, models=models, phase_record_factory=vertex.phase_record_factory, conditions=cond_dict, parameters=parameters_dict)
            # TODO: active_pure_elements should be replaced with wks.components when wks.components no longer includes phase constituent Species
            active_pure_elements = [list(x.constituents.keys()) for x in species]
            active_pure_elements = sorted(set(el.upper() for constituents in active_pure_elements for el in constituents) - {"VA"})
            MU_values = [wks.get(v.MU(comp)) for comp in active_pure_elements]
            num_phases = np.sum(wks.eq.Phase.squeeze() != '')
            Y_values = wks.eq.Y.squeeze()
            # TODO: we need better detection for equilibria low-rank composition
            # subspaces of the composition space of interest.
            # This one covers stoichiometric phases, but would fail to capture
            # two stoichiometric phases in a ternary or a single phase
            # pseudo-binary in a ternary (and higher order generalizations).
            no_internal_dof = np.all((np.isclose(Y_values, 1.)) | np.isnan(Y_values))
            if (num_phases == 1) and no_internal_dof:
                _log.trace("The equilibrium computed at the vertex for %s with composition conditions %s in the phase region %s has underdetermined chemical potentials and will not be considered in the target hyperplane", vertex.phase_name, vertex.comp_conds, phase_region.eq_str())
                target_hyperplane_chempots.append(np.full_like(MU_values, np.nan))
                target_hyperplane_gradients.append(np.full((len(active_pure_elements), len(names)), np.nan))
            else:
                if np.any(np.isnan(MU_values)):
                    _log.info("The equilibrium computed at the vertex for %s with composition conditions %s in the phase region %s has NaN chemical potentials %s", vertex.phase_name, vertex.comp_conds, phase_region.eq_str(), np.asarray(MU_values))
                target_hyperplane_chempots.append(MU_values)
                if jacobian:
                    target_hyperplane_gradients.append(_chempot_gradient(wks, vertex.phase_record_factory, active_pure_elements, names))
    target_hyperplane_mean_chempots = np.nanmean(target_hyperplane_chempots, axis=0, dtype=np.float64)
    if jacobian:
        return target_hyperplane_mean_chempots, _nanmean_gradient(target_hyperplane_chempots, target_hyperplane_gradients, len(names))
    return target_hyperplane_mean_chempots, None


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
    str_statevar_dict = OrderedDict([(str(key),cond_dict[key]) for key in sorted(phase_region.potential_conds.keys(), key=str)])
    phase_record_factory = vertex.phase_record_factory
    update_phase_record_parameters(phase_record_factory, parameters)
    # The driving force is x.MU - GM(phase), with the phase at a sampled point, a disordered
    # configuration or its constrained minimum. Its gradient takes GM's partial derivatives at that point.
    if vertex.has_missing_comp_cond:
        # We don't have the phase composition here, so we estimate the driving force.
        # Can happen if one of the composition conditions is unknown or if the phase is
        # stoichiometric and the user did not specify a valid phase composition.
        single_eqdata = calculate_(species, [current_phase], str_statevar_dict, models, phase_record_factory, pdens=50)
        df = np.multiply(target_hyperplane_chempots, single_eqdata.X).sum(axis=-1) - single_eqdata.GM
        driving_force = float(df.max())
        # Danskin's theorem: the maximum moves with the sampled point it is at
        idx = np.unravel_index(np.argmax(df), df.shape)
        composition, site_fractions, compset = single_eqdata.X[idx], single_eqdata.Y[idx], None
    elif vertex.is_disordered:
        # Construct disordered sublattice configuration from composition dict
        # Compute energy
        # Compute residual driving force
        # TODO: Check that it actually makes sense to declare this phase 'disordered'
        num_dof = sum([len(subl) for subl in models[current_phase].constituents])
        desired_sitefracs = np.ones(num_dof, dtype=np.float64)
        dof_idx = 0
        for subl in models[current_phase].constituents:
            dof = sorted(subl, key=str)
            num_subl_dof = len(subl)
            if v.Species("VA") in dof:
                if num_subl_dof == 1:
                    _log.debug('Cannot predict the site fraction of vacancies in the disordered configuration %s of %s. Returning driving force of zero.', subl, current_phase)
                    return 0, (None if target_hyperplane_jacobian is None else np.zeros(len(names)))
                else:
                    sitefracs_to_add = [1.0]
            else:
                sitefracs_to_add = np.array([cond_dict.get(v.X(d)) for d in dof], dtype=np.float64)
                # Fix composition of dependent component
                sitefracs_to_add[np.isnan(sitefracs_to_add)] = 1 - np.nansum(sitefracs_to_add)
            desired_sitefracs[dof_idx:dof_idx + num_subl_dof] = sitefracs_to_add
            dof_idx += num_subl_dof
        single_eqdata = calculate_(species, [current_phase], str_statevar_dict, models, phase_record_factory, points=np.asarray([desired_sitefracs]))
        driving_force = np.multiply(target_hyperplane_chempots, single_eqdata.X).sum(axis=-1) - single_eqdata.GM
        driving_force = float(np.squeeze(driving_force))
        composition, site_fractions, compset = np.reshape(single_eqdata.X, (-1, np.shape(single_eqdata.X)[-1]))[0], desired_sitefracs, None
    else:
        wks = Workspace(database=dbf, components=species, phases=current_phase, models=models, phase_record_factory=phase_record_factory, conditions=cond_dict, parameters=parameters_dict)
        isolated_phase = IsolatedPhase(current_phase, wks=wks)
        constrained_energy = wks.get(isolated_phase('GM'))
        driving_force = float(np.squeeze(np.dot(np.squeeze(target_hyperplane_chempots), vertex.composition) - constrained_energy))
        # IsolatedPhase minimizes its CompositionSet in place
        composition, compset = vertex.composition, isolated_phase._compset
    if target_hyperplane_jacobian is None:
        return driving_force, None
    if not np.isfinite(driving_force):
        return driving_force, np.full(len(names), np.nan)
    if compset is None:
        compset = _fixed_compset(phase_record_factory[current_phase], str_statevar_dict, site_fractions)
    return driving_force, np.asarray(composition) @ target_hyperplane_jacobian - sensitivities.property_partials(compset, 'GM', names)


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
            target_hyperplane, hyperplane_jacobian = estimate_hyperplane(phase_region, data['dbf'], parameters, jacobian=jacobian)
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