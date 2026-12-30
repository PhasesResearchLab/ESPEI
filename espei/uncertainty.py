"""
Uncertainty quantification and propagation
"""
import copy
from collections import defaultdict
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import numpy.typing as npt
from pycalphad import Database, variables as v
from pycalphad.core.composition_set import CompositionSet
from pycalphad.mapping import TielineStrategy
from pycalphad.mapping.primitives import Point, ZPFLine
from pycalphad.mapping.strategy.strategy_base import MapStrategy
from pycalphad.mapping.utils import _sort_axis_by_state_vars

from espei._parameter_sensitivities import ParameterGradient
from espei.error_functions.context import setup_context
from espei.error_functions.residual_base import Residuals, concatenate_residuals
from espei.utils import MemoryStorage, PickleableTinyDB

__all__ = [
    'residual_jacobian', 'laplace_covariance', 'propagate', 'standard_deviation', 'dataset_residuals',
    'scaled_sensitivity', 'expected_information_gain', 'PhaseBoundary', 'phase_boundaries', 'PhaseNode', 'phase_nodes',
    'ParameterGradient',
]


def residual_jacobian(dbf: Database, datasets: PickleableTinyDB, parameters: Dict[str, float],
                      data_weights: Optional[Dict[str, float]] = None, phase_models: Optional[Dict[str, Any]] = None) -> Residuals:
    """
    Residuals of all the data, their standard deviations, and their Jacobian with respect to the parameters, at the
    given parameter values.
    """
    ctx = setup_context(dbf, datasets, list(parameters), data_weights=data_weights, phase_models=phase_models)
    # The residual functions take the parameters in the order of the context, which sorts them
    values = np.array([parameters[name] for name in ctx['symbols_to_fit']], dtype=np.float64)
    residuals = concatenate_residuals([obj.get_residuals(values, jacobian=True) for obj in ctx['residual_objs']], len(values), jacobian=True)
    return residuals._replace(jacobian=residuals.jacobian[:, [ctx['symbols_to_fit'].index(name) for name in parameters]])


def laplace_covariance(residuals: Residuals, prior_deviations: Optional[npt.ArrayLike] = None) -> npt.NDArray:
    """
    Covariance of the parameters in the Laplace approximation of their posterior.
    """
    jacobian = residuals.jacobian / residuals.scales[:, None]
    information = jacobian.T @ jacobian
    if prior_deviations is not None:
        information += np.diag(1 / np.asarray(prior_deviations, dtype=np.float64)**2)
    scale = 1 / np.sqrt(np.diag(information))
    return scale[:, None] * np.linalg.inv(scale[:, None] * information * scale) * scale


def propagate(jacobian: npt.ArrayLike, covariance: npt.ArrayLike) -> npt.NDArray:
    """Covariance of quantities whose Jacobian with respect to the parameters is ``jacobian``, shape (quantities,
    parameters), for parameters with the given covariance, to first order."""
    jacobian = np.atleast_2d(jacobian)
    return jacobian @ covariance @ jacobian.T


def standard_deviation(jacobian: npt.ArrayLike, covariance: npt.ArrayLike) -> npt.NDArray:
    """Standard deviation of each quantity whose Jacobian with respect to the parameters is ``jacobian``, shape (...,
    parameters), for parameters with the given covariance, to first order."""
    return np.sqrt(np.einsum('...i,ij,...j->...', jacobian, covariance, jacobian))


def dataset_residuals(dbf: Database, datasets: PickleableTinyDB, parameters: Dict[str, float],
                      data_weights: Optional[Dict[str, float]] = None, phase_models: Optional[Dict[str, Any]] = None) -> List[Tuple[Dict, Residuals]]:
    """
    Return each dataset and its residuals with respect to the parameters.
    """
    result = []
    for dataset in datasets.all():
        single = PickleableTinyDB(storage=MemoryStorage)
        single.insert(dict(dataset))
        residuals = residual_jacobian(dbf, single, parameters, data_weights=data_weights, phase_models=phase_models)
        if len(residuals.residuals) > 0:
            result.append((dict(dataset), residuals))
    return result


def scaled_sensitivity(jacobian: npt.ArrayLike, covariance: npt.ArrayLike) -> npt.NDArray:
    """
    Scaled sensitivity (Otis, 2016) of each residual to each parameter, shape (residuals, parameters).

    Parameters
    ----------
    jacobian : npt.ArrayLike
        Jacobian of the residuals divided by their standard deviations, shape (residuals, parameters).
    covariance : npt.ArrayLike
        Covariance of the parameters.
    """
    return np.asarray(jacobian)**2 * np.diag(covariance)


def expected_information_gain(jacobian: npt.ArrayLike, covariance: npt.ArrayLike) -> float:
    """
    Information (in nats) that measurements are expected to give about parameters with the given covariance.

    Parameters
    ----------
    jacobian : npt.ArrayLike
        Jacobian of the measured quantities with respect to the parameters, each row divided by the standard deviation
        of its measurement, shape (measurements, parameters).
    covariance : npt.ArrayLike
        Covariance of the parameters.
    """
    jacobian = np.atleast_2d(jacobian)
    return 0.5 * np.linalg.slogdet(np.eye(len(jacobian)) + propagate(jacobian, covariance))[1]


# Phase boundaries of mapped phase diagrams. A point of a phase diagram has the coordinates (x, y) that PyCalphad plots:
# (X, T) in a binary phase diagram or an isopleth, and two mole fractions in an isothermal section or a liquidus
# projection. Every mapped point is an equilibrium with some phases fixed at zero amount, and its Jacobians come from
# the equilibrium with as many axis variables released from the conditions as there are fixed phases.

class PhaseBoundary(NamedTuple):
    """
    Phase boundary of a mapped phase diagram, where the ``fixed_phases`` have zero amount in equilibrium with the
    ``free_phases``: the plotted points (x, y), and the Jacobians with respect to the parameters of x at fixed y and of
    y at fixed x, shape (points, parameters).
    """
    fixed_phases: List[str]
    free_phases: List[str]
    x: npt.NDArray
    y: npt.NDArray
    dx: npt.NDArray
    dy: npt.NDArray


class PhaseNode(NamedTuple):
    """
    Node of a mapped phase diagram, where phase boundaries meet and the conditions determine every axis variable: the
    plotted points (x, y) of the node and their Jacobians with respect to the parameters, shape (points, 2,
    parameters). In a tie-line map, every phase of the node has a point, e.g. the phases of an invariant reaction in a
    binary phase diagram or the vertices of a tie-triangle. In the other maps, the node is one point, e.g. an invariant
    point of a liquidus projection.
    """
    phases: List[str]
    x: npt.NDArray
    y: npt.NDArray
    jacobian: npt.NDArray


# Composition sets, conditions, and chemical potentials of an equilibrium
_Equilibrium = Tuple[List[CompositionSet], Dict[v.StateVariable, float], npt.NDArray]


def _plot_axes(strategy: MapStrategy) -> Tuple[v.StateVariable, v.StateVariable, List[v.StateVariable]]:
    """The axis variables that PyCalphad plots on x and y, and the other axis variables, e.g. the temperature of a
    liquidus projection."""
    *other_axes, y_var, x_var = _sort_axis_by_state_vars(strategy.axis_vars)
    return x_var, y_var, other_axes


def _mole_fraction(compset: CompositionSet, var: v.MoleFraction) -> float:
    return float(compset.X[list(compset.phase_record.nonvacant_elements).index(str(var.species))])


def _equilibria(strategy: MapStrategy, point: Point) -> List[_Equilibrium]:
    """
    Equilibria of a mapped point whose conditions include the plotted coordinates, as (composition sets, conditions,
    chemical potentials). A tie-line map plots every phase of a point at its own composition, so each phase gives one
    equilibrium, with that phase free at an amount of one and the other phases fixed at zero amount, at the composition
    of that phase. The other maps plot the overall composition of the point, so the point gives one equilibrium.
    """
    conditions = {key: float(np.squeeze(val)) for key, val in point.global_conditions.items()}
    chemical_potentials = np.asarray(point.chemical_potentials)
    if not isinstance(strategy, TielineStrategy):
        return [(copy.deepcopy(point.stable_composition_sets), conditions, chemical_potentials)]
    result = []
    for i in range(len(point.stable_composition_sets)):
        compsets = copy.deepcopy(point.stable_composition_sets)
        for j, compset in enumerate(compsets):
            compset.NP, compset.fixed = float(i == j), i != j
        compositions = {axis: _mole_fraction(compsets[i], axis) for axis in strategy.axis_vars if isinstance(axis, v.MoleFraction)}
        result.append((compsets, {**conditions, **compositions}, chemical_potentials))
    return result


def _jacobian(equilibrium: _Equilibrium, outputs: Sequence[v.StateVariable], released: Sequence[v.StateVariable],
              symbols: Sequence[str]) -> npt.NDArray:
    """Jacobian of the outputs of an equilibrium with respect to the parameters, with the released conditions free."""
    compsets, conditions, chemical_potentials = equilibrium
    free_conditions = {key: val for key, val in conditions.items() if key not in released}
    return ParameterGradient(outputs, symbols).compute_property(compsets, free_conditions, chemical_potentials)


def _phase_names(compsets: Sequence[CompositionSet], fixed: bool) -> List[str]:
    return [compset.phase_record.phase_name for compset in compsets if compset.fixed == fixed]


def _num_fixed(equilibrium: _Equilibrium) -> int:
    """The number of phases fixed at zero amount in an equilibrium."""
    return sum(compset.fixed for compset in equilibrium[0])


def _boundary_equilibria(strategy: MapStrategy, line: ZPFLine) -> List[List[_Equilibrium]]:
    """
    The equilibria of each phase boundary of a mapped line, by the position of the free phase in a tie-line map. A
    point of a line has one fewer phase fixed at zero amount than there are axis variables, and a point with more fixed
    phases is a node at the end of the line.
    """
    boundaries = defaultdict(list)
    for point in line.points:
        for side, equilibrium in enumerate(_equilibria(strategy, point)):
            if _num_fixed(equilibrium) == len(strategy.axis_vars) - 1:
                boundaries[side].append(equilibrium)
    return [equilibria for equilibria in boundaries.values() if len(equilibria) > 1]


def _boundary_point(equilibrium: _Equilibrium, x_var: v.StateVariable, y_var: v.StateVariable,
                    other_axes: Sequence[v.StateVariable], symbols: Sequence[str]) -> Tuple[float, float, npt.NDArray, npt.NDArray]:
    """The point (x, y) of an equilibrium on a phase boundary, and the Jacobians of x at fixed y and of y at fixed x."""
    conditions = equilibrium[1]
    dx = _jacobian(equilibrium, [x_var], [x_var, *other_axes], symbols)[0]
    dy = _jacobian(equilibrium, [y_var], [y_var, *other_axes], symbols)[0]
    return conditions[x_var], conditions[y_var], dx, dy


def phase_boundaries(strategy: MapStrategy, symbols: Sequence[str]) -> List[PhaseBoundary]:
    """
    Every phase boundary of a mapped phase diagram, with its Jacobians with respect to the parameters.

    Parameters
    ----------
    strategy : pycalphad.mapping.TielineStrategy, IsoplethStrategy or LiquidusStrategy
        Phase diagram, mapped with the parameters as symbols, i.e. with ``parameters`` that include ``symbols``. If the
        phase diagram is not mapped yet, the strategy maps the phase diagram first.
    symbols : Sequence[str]
        Names of the parameters, in the order of the columns of the Jacobians.
    """
    strategy._ensure_mapped()
    x_var, y_var, other_axes = _plot_axes(strategy)
    result = []
    for line in strategy.zpf_lines:
        for equilibria in _boundary_equilibria(strategy, line):
            rows = [_boundary_point(equilibrium, x_var, y_var, other_axes, symbols) for equilibrium in equilibria]
            compsets = equilibria[0][0]
            result.append(PhaseBoundary(_phase_names(compsets, True), _phase_names(compsets, False), *map(np.array, zip(*rows))))
    return result


def phase_nodes(strategy: MapStrategy, symbols: Sequence[str]) -> List[PhaseNode]:
    """
    Every node of a mapped phase diagram, with the Jacobians of its points with respect to the parameters.

    Parameters
    ----------
    strategy : pycalphad.mapping.TielineStrategy, IsoplethStrategy or LiquidusStrategy
        Phase diagram, mapped with the parameters as symbols, i.e. with ``parameters`` that include ``symbols``. If the
        phase diagram is not mapped yet, the strategy maps the phase diagram first.
    symbols : Sequence[str]
        Names of the parameters, in the order of the columns of the Jacobians.
    """
    strategy._ensure_mapped()
    x_var, y_var, _ = _plot_axes(strategy)
    result = []
    for node in strategy.node_queue.nodes:
        # With as many phases fixed at zero amount as there are axis variables, an equilibrium determines every axis
        # variable. The other points in the node queue are the starting points of lines.
        equilibria = [eq for eq in _equilibria(strategy, node) if _num_fixed(eq) == len(strategy.axis_vars)]
        if len(equilibria) == 0:
            continue
        points = np.array([[conditions[x_var], conditions[y_var]] for _, conditions, _ in equilibria])
        jacobian = np.array([_jacobian(equilibrium, [x_var, y_var], strategy.axis_vars, symbols) for equilibrium in equilibria])
        result.append(PhaseNode(node.stable_phases_with_multiplicity, points[:, 0], points[:, 1], jacobian))
    return result
