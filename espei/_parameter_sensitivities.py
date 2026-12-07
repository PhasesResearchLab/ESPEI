"""
Derivatives of properties with respect to model parameters, for likelihood gradients, computed in NumPy.

``ParameterGradient(props, names)`` is a computable property, like pycalphad's ``JanssonDerivative`` of
each of ``props`` with respect to parameters, so ``Workspace.get`` computes it at equilibrium and ``IsolatedPhase``
at a phase's constrained minimum. The response of an equilibrium to the parameters is solved once per point and
returned as pycalphad's ``JanssonDerivativeDeltas``, which properties contract with their own ``jansson_derivative``.
Each solver state is rebuilt from the composition sets, and its per-phase arrays are read from the
``__getstate__`` tuples of PyCalphad's solver classes.
"""
import logging
import weakref
from itertools import repeat
from typing import List, Sequence, Tuple

import numpy as np
from symengine import lambdify, oo, zoo
from pycalphad import variables as v
from pycalphad.codegen.sympydiff_utils import _get_lambidfy_options
from pycalphad.core.cache import cacheit
import pycalphad.core.constants as pycalphad_constants
from pycalphad.core.minimizer import construct_equilibrium_system
from pycalphad.core.solver import Solver
from pycalphad.property_framework import as_property
from pycalphad.property_framework.computed_property import ModelComputedProperty
from pycalphad.property_framework.types import JanssonDerivativeDeltas

_log = logging.getLogger(__name__)

# Positions in the __getstate__ tuples of pycalphad/core/minimizer.pyx
_COMPSET_STATE_LENGTH = 15
_E_MATRIX, _MASS_JAC, _C_STATEVARS, _C_COMPONENT, _MOLES_NORMALIZATION, _MOLES_NORMALIZATION_GRAD = 4, 6, 8, 9, 10, 12
_SYSTEM_STATE_LENGTH = 15
_PHASE_AMT, _FREE_STABLE_COMPSETS, _SYSTEM_AMOUNT, _MOLE_FRACTIONS = 5, 11, 13, 14
_SYSTEM_SPEC_LENGTH = 15
_AMOUNT_COEFFICIENTS, _MOLE_FRACTION_COEFFICIENTS, _FREE_CHEMICAL_POTENTIALS, _FREE_STATEVARS = 2, 5, 7, 8
_FIXED_CHEMICAL_POTENTIALS, _FIXED_COMPSETS, _FIXED_CHEMICAL_POTENTIAL_COMBINATIONS = 9, 11, 12


@cacheit
def _parameter_kernels(expr, variables, parameters, include_mixed):
    """Compiled dZ/dtheta for every parameter, then, with include_mixed, their derivatives by each site fraction."""
    grad = [expr.diff(p).xreplace({zoo: oo}) for p in parameters]
    site_fractions = [x for x in variables if isinstance(x, v.SiteFraction)] if include_mixed else []
    return lambdify(tuple(variables) + tuple(parameters), grad + [g.diff(y).xreplace({zoo: oo}) for g in grad for y in site_fractions],
                    **_get_lambidfy_options(None))


_FACTORY_KERNELS = weakref.WeakKeyDictionary()


def _phase_kernels(phase_record_factory, phase_name, property_name, include_mixed):
    kernels = _FACTORY_KERNELS.setdefault(phase_record_factory, {})
    key = (phase_name, property_name, include_mixed)
    if key not in kernels:
        mod = phase_record_factory.models[phase_name]
        expr = getattr(mod, property_name)
        # undefined symbols are zero, as in PhaseRecordFactory.get_phase_property
        undefs = {x for x in expr.free_symbols if not isinstance(x, v.StateVariable)} - set(phase_record_factory.param_symbols)
        expr = expr.xreplace(dict(zip(undefs, repeat(0.))))
        variables = tuple(phase_record_factory.state_variables + mod.site_fractions)
        kernels[key] = _parameter_kernels(expr, variables, tuple(phase_record_factory.param_symbols), include_mixed)
    return kernels[key]


_PARAMETER_INDICES = weakref.WeakKeyDictionary()


def _parameter_indices(phase_record, inputs: Sequence[str]) -> np.ndarray:
    indices = _PARAMETER_INDICES.setdefault(phase_record.phase_record_factory, {})
    key = tuple(inputs)
    if key not in indices:
        names = [str(s) for s in phase_record.phase_record_factory.param_symbols]
        missing = [str(name) for name in key if str(name) not in names]
        if missing:
            raise ValueError(f"{missing} are not parameters of the phase records ({names})")
        indices[key] = np.array([names.index(str(name)) for name in key], dtype=int)
    return indices[key]


def property_partials(phase_record, dof: Sequence[float], prop: str, inputs: Sequence[str], mixed=False):
    """
    Partial derivatives of a phase's model property with respect to the named parameters, at the state variables and site
    fractions ``dof``, and, with ``mixed``, those of its site fraction derivatives, shape (parameters, site fractions).

    These are the derivatives of properties at a fixed configuration. Properties of a phase that
    relaxes in response to the parameters need ``ParameterGradient``.
    """
    indices = _parameter_indices(phase_record, inputs)
    num_params = len(phase_record.phase_record_factory.param_symbols)
    if num_params == 0:
        return (np.zeros(0), np.zeros((0, phase_record.phase_dof))) if mixed else np.zeros(0)
    if len(dof) != len(phase_record.state_variables) + phase_record.phase_dof:
        raise ValueError(f'{phase_record.phase_name} has {len(phase_record.state_variables) + phase_record.phase_dof} degrees of freedom, not {len(dof)}')
    out = np.empty(num_params * (1 + phase_record.phase_dof if mixed else 1))
    # without the argument handling of the kernel's __call__, which costs more than evaluating it
    _phase_kernels(phase_record.phase_record_factory, phase_record.phase_name, prop, mixed).unsafe_real(
        np.concatenate([np.asarray(dof, dtype=np.float64), np.asarray(phase_record.parameters, dtype=np.float64)]), out)
    if mixed:
        return out[:num_params][indices], out[num_params:].reshape(num_params, phase_record.phase_dof)[indices]
    return out[indices]


def _solver_state(compsets, cur_conds, chemical_potentials):
    """SystemSpecification and recomputed SystemState of a converged point, and their checked __getstate__ tuples."""
    spec = Solver().get_system_spec(compsets, cur_conds)
    state = spec.get_new_state(compsets)
    state.chemical_potentials[:] = chemical_potentials
    state.recompute(spec)
    spec_tuple, state_tuple = spec.__getstate__(), state.__getstate__()
    if len(spec_tuple) != _SYSTEM_SPEC_LENGTH or len(state_tuple) != _SYSTEM_STATE_LENGTH:
        raise RuntimeError('Unexpected SystemSpecification or SystemState layout')
    # The chemical potential of an absent component is fixed too, but it is not a condition (pycalphad gh-279)
    absent = np.asarray(chemical_potentials)[np.asarray(spec_tuple[_FIXED_CHEMICAL_POTENTIALS], dtype=int)] == _ABSENT_POTENTIAL
    if not np.all(absent) or len(spec_tuple[_FIXED_CHEMICAL_POTENTIAL_COMBINATIONS]) > 0:
        raise NotImplementedError('Parameter sensitivities need no chemical potential conditions')
    return spec, state, spec_tuple, state_tuple


# The chemical potential of a component with no amount, which pycalphad fixes (None for a pycalphad without them)
_ABSENT_POTENTIAL = getattr(pycalphad_constants, 'ABSENT_POTENTIAL', None)


# Singular values of the equilibrium matrix below this, relative to the largest, are zero, as in its least-squares solves
_RCOND = 1e-16


def _null_space(J):
    """Directions in which the equations leave the state free, e.g. T on the vertical boundary of a line compound."""
    _, s, vt = np.linalg.svd(J)
    return vt[np.sum(s > _RCOND * s[0]):]


def chemical_potentials_are_determined(compsets, cur_conds, chemical_potentials) -> bool:
    """
    Whether an equilibrium determines its chemical potentials, e.g. not two compounds with the same Mg content at that
    content in a ternary, or a single compound.
    """
    # as many phases as components at independent compositions determine them through the phases' hyperplane rows alone
    compositions = np.array([cs.X for cs in compsets])
    if compositions.shape[0] == compositions.shape[1] and abs(np.linalg.det(compositions)) > 1e-10:
        return True
    spec, state, spec_tuple, _ = _solver_state(compsets, cur_conds, chemical_potentials)
    J, _ = construct_equilibrium_system(spec, state, 0)
    if not np.all(np.isfinite(J)):
        return False
    return not np.any(np.abs(_null_space(J)[:, :len(spec_tuple[_FREE_CHEMICAL_POTENTIALS])]) > 1e-8)


class DeterminedChemicalPotentials:
    """Whether an equilibrium determines its chemical potentials (1) or not (0), as a computable property."""
    implementation_units = ''
    display_units = ''
    shape = ()
    display_name = 'DeterminedChemicalPotentials'

    def compute_property(self, compsets, cur_conds, chemical_potentials):
        if len(compsets) == 0 or np.any(np.isnan(chemical_potentials)):
            return np.nan
        return float(chemical_potentials_are_determined(compsets, cur_conds, np.asarray(chemical_potentials, dtype=np.float64)))


def _tangent(compsets, cur_conds, chemical_potentials, inputs) -> Tuple[List[JanssonDerivativeDeltas], np.ndarray]:
    """
    Response of an equilibrium to the named parameters at fixed conditions, including fixed phase amounts, so that free
    state variables move (e.g. the temperature of a phase boundary or an invariant).

    Only the parameters of the phases' energies at this point move it. Returns their JanssonDerivativeDeltas,
    then the zero response of the others, and the position of each parameter's response in that list.
    """
    phase_record = compsets[0].phase_record
    num_statevars, num_components = len(phase_record.state_variables), len(phase_record.nonvacant_elements)
    partials = [property_partials(compset.phase_record, compset.dof, 'G', inputs, mixed=True) for compset in compsets]
    moving = np.flatnonzero(np.any([(dG != 0) | np.any(d2G != 0, axis=1) for dG, d2G in partials], axis=0))
    num_inputs = len(moving)
    spec, state, spec_tuple, state_tuple = _solver_state(compsets, cur_conds, chemical_potentials)
    coefficients = np.asarray(spec_tuple[_MOLE_FRACTION_COEFFICIENTS]).reshape(-1, num_components)
    amount_coefficients = np.asarray(spec_tuple[_AMOUNT_COEFFICIENTS]).reshape(-1, num_components)
    free_mu = np.asarray(spec_tuple[_FREE_CHEMICAL_POTENTIALS], dtype=int)
    free_statevars = np.asarray(spec_tuple[_FREE_STATEVARS], dtype=int)
    phase_amt = np.asarray(state_tuple[_PHASE_AMT])
    free_stable = [int(i) for i in state_tuple[_FREE_STABLE_COMPSETS]]
    # J has a hyperplane row for each free, then each fixed, stable phase, then the rows of the prescribed mole fractions
    # and of the prescribed amounts (linear combinations of the moles of the elements, N among them)
    stable = free_stable + [int(i) for i in spec_tuple[_FIXED_COMPSETS]]
    system_amount, mole_fractions = state_tuple[_SYSTEM_AMOUNT], np.asarray(state_tuple[_MOLE_FRACTIONS])
    num_phases, num_molefracs = len(stable), coefficients.shape[0]
    J, _ = construct_equilibrium_system(spec, state, 0)
    # The parameters' columns of the equilibrium matrix, as if they were free state variables
    columns = np.zeros((J.shape[0], num_inputs))
    compset_arrays = []
    for idx, (compset, (dG, d2G)) in enumerate(zip(compsets, partials)):
        cs_tuple = state.cs_states[idx].__getstate__()
        num_dof = compset.phase_record.phase_dof
        E, mass_jac, c_component = np.asarray(cs_tuple[_E_MATRIX]), np.asarray(cs_tuple[_MASS_JAC]), np.asarray(cs_tuple[_C_COMPONENT])
        c_statevars, moles_normalization_grad = np.asarray(cs_tuple[_C_STATEVARS]), np.asarray(cs_tuple[_MOLES_NORMALIZATION_GRAD])
        if (len(cs_tuple) != _COMPSET_STATE_LENGTH or E.shape[0] < num_dof or mass_jac.shape != (num_components, num_statevars + num_dof)
                or c_component.shape != (num_components, num_dof) or c_statevars.shape != (num_dof, num_statevars)):
            raise RuntimeError('Unexpected CompsetState layout')
        c_theta = -E[:num_dof, :num_dof] @ d2G[moving].T
        compset_arrays.append((c_component, c_statevars, c_theta, cs_tuple[_MOLES_NORMALIZATION], moles_normalization_grad[num_statevars:]))
        if idx not in stable:
            continue
        columns[stable.index(idx)] = -dG[moving]
        dM = mass_jac[:, num_statevars:]
        columns[num_phases:num_phases + num_molefracs] += (phase_amt[idx] / system_amount) * \
            (coefficients @ (dM - np.outer(mole_fractions, moles_normalization_grad[num_statevars:]))) @ c_theta
        columns[num_phases + num_molefracs:num_phases + num_molefracs + len(amount_coefficients)] += \
            phase_amt[idx] * (amount_coefficients @ dM) @ c_theta
    rhs = -columns
    null_space = np.zeros((0, J.shape[1]))
    if not (np.all(np.isfinite(J)) and np.all(np.isfinite(rhs))):
        solution = np.full((J.shape[1], num_inputs), np.nan)
        _log.warning('The equilibrium system at %s with phases %s is not finite. Gradients with respect to %s are NaN.',
                     dict(cur_conds), [cs.phase_record.phase_name for cs in compsets], list(inputs))
    else:
        solution, _, rank, _ = np.linalg.lstsq(J, rhs, rcond=_RCOND)
        if rank < J.shape[1]:
            null_space = _null_space(J)
        residuals = np.linalg.norm(J @ solution - rhs, axis=0)
        # infeasible unless the residual is small relative to the right-hand side or at rounding level
        rounding = 1e3 * np.finfo(np.float64).eps * np.linalg.norm(J) * np.linalg.norm(solution, axis=0)
        infeasible = (residuals > 1e-3 * np.linalg.norm(rhs, axis=0)) & (residuals > rounding)
        if np.any(infeasible):
            _log.warning('The equilibrium at %s with phases %s has no tangent for %s, whose gradients are NaN. Relative residuals of the tangent system: %s',
                         dict(cur_conds), [cs.phase_record.phase_name for cs in compsets], [str(inputs[moving[i]]) for i in np.flatnonzero(infeasible)],
                         residuals[infeasible] / np.linalg.norm(rhs, axis=0)[infeasible])
        solution[:, infeasible] = np.nan
    # Responses to each moving parameter, the zero response, then, if J is singular, to a unit change of each of J's
    # unknowns, from which ParameterGradient finds the properties that move along its null space
    unit_changes = np.eye(J.shape[1]) if len(null_space) > 0 else np.zeros((J.shape[1], 0))
    W = np.hstack([solution, np.zeros((J.shape[1], 1)), unit_changes])
    delta_mu = np.zeros((W.shape[1], num_components))
    delta_mu[:, free_mu] = W[:len(free_mu)].T
    delta_formula_units = np.zeros((W.shape[1], len(compsets)))
    delta_formula_units[:, free_stable] = W[len(free_mu):len(free_mu) + len(free_stable)].T
    delta_statevars = np.zeros((W.shape[1], num_statevars))
    delta_statevars[:, free_statevars] = W[len(free_mu) + len(free_stable):].T
    delta_phase_amounts = np.zeros((W.shape[1], len(compsets)))
    delta_sitefracs = []
    for idx, (c_component, c_statevars, c_theta, moles_normalization, dM_dy) in enumerate(compset_arrays):
        delta_y = delta_mu @ c_component + delta_statevars @ c_statevars.T
        delta_y[:num_inputs] += c_theta.T
        delta_sitefracs.append(delta_y)
        # NP = phase_amt * M, in moles of atoms
        delta_phase_amounts[:, idx] = delta_formula_units[:, idx] * moles_normalization + phase_amt[idx] * (delta_y @ dM_dy)
    position = np.full(len(inputs), num_inputs)
    position[moving] = np.arange(num_inputs)
    return [JanssonDerivativeDeltas(delta_chemical_potentials=delta_mu[k], delta_statevars=delta_statevars[k], delta_parameters=None,
                                    delta_phase_amounts=delta_phase_amounts[k], delta_sitefracs=[delta_y[k] for delta_y in delta_sitefracs])
            for k in range(W.shape[1])], position, null_space


# Properties that depend on the parameters only through the equilibrium they are computed at
_STATE_PROPERTIES = (v.ChemicalPotential, v.MoleFraction, v.PhaseFraction, v.IndependentPotential)


class ParameterGradient:
    """
    Derivatives of properties with respect to the named parameters, at fixed conditions, shape (properties, parameters).

    The properties respond to the parameters through the equilibrium, solved once per point and contracted by
    their pycalphad ``jansson_derivative``, and, for model properties, directly.
    """
    implementation_units = ''
    display_units = ''

    def __init__(self, props: Sequence, inputs: Sequence[str]):
        self.props = tuple(map(as_property, props))
        if not all(isinstance(prop, (ModelComputedProperty,) + _STATE_PROPERTIES) for prop in self.props):
            raise NotImplementedError(f'Gradients of {list(map(str, self.props))} with respect to parameters are not implemented')
        self.inputs = tuple(str(name) for name in inputs)
        self.shape = (len(self.props), len(self.inputs))
        self.display_name = str(self)

    def __str__(self):
        return f'[{",".join(map(str, self.props))}].[{",".join(self.inputs)}]'

    def compute_property(self, compsets, cur_conds, chemical_potentials) -> np.ndarray:
        if len(compsets) == 0 or np.any(np.isnan(chemical_potentials)):
            return np.full(self.shape, np.nan)
        deltas, position, null_space = _tangent(compsets, cur_conds, np.asarray(chemical_potentials, dtype=np.float64), self.inputs)
        response = np.array([np.ravel([prop.jansson_derivative(compsets, cur_conds, chemical_potentials, delta) for delta in deltas])
                             for prop in self.props])
        gradients = response[:, position] + [_explicit_derivatives(prop, compsets, self.inputs) for prop in self.props]
        # The chemical potential of an absent component is fixed, but it has the derivatives of its dilute limit
        absent = {el for el, mu in zip(compsets[0].phase_record.nonvacant_elements, chemical_potentials) if mu == _ABSENT_POTENTIAL}
        for i, prop in enumerate(self.props):
            if isinstance(prop, v.ChemicalPotential) and absent & set(prop.species.constituents):
                gradients[i] = np.nan
        if len(null_space) > 0:
            # a property that moves where the equations leave the state free has no derivative
            g = response[:, -null_space.shape[1]:]
            gradients[np.any(np.abs(g @ null_space.T) > 1e-8 * np.linalg.norm(g, axis=1, keepdims=True), axis=1)] = np.nan
        return gradients


def _explicit_derivatives(prop, compsets, inputs: Sequence[str]) -> np.ndarray:
    """Derivatives of a property at fixed degrees of freedom, over the phases its Jansson derivative takes."""
    total = np.zeros(len(inputs))
    if isinstance(prop, _STATE_PROPERTIES):
        return total
    seen = 0
    for compset in compsets:
        if prop.phase_name is not None:
            if compset.phase_record.phase_name != prop.phase_name.split('#')[0]:
                continue
            seen += 1
            if seen != prop.multiplicity:
                continue
        if compset.NP == 0 and not compset.fixed:
            continue
        partials = property_partials(compset.phase_record, compset.dof, prop.model_attr_name, inputs)
        total += partials if prop.phase_name is not None else compset.NP * partials
    return total

