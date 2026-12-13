"""
Derivatives of properties with respect to model parameters, for likelihood gradients, computed in NumPy.

``ParameterGradient(props, names)`` is a computable property, like pycalphad's ``JanssonDerivative`` of
each of ``props`` with respect to parameters, so ``Workspace.get`` computes it at equilibrium and ``IsolatedPhase``
at a phase's constrained minimum. The response of an equilibrium to the parameters is solved once per point and
returned as pycalphad's ``JanssonDerivativeDeltas``, which properties contract with their own ``jansson_derivative``.
The response comes from pycalphad's ``EquilibriumSensitivities`` of the equilibrium of the composition sets.
"""
import logging
import weakref
from itertools import repeat
from typing import Sequence

import numpy as np
from symengine import lambdify, oo, zoo
from pycalphad import variables as v
from pycalphad.codegen.sympydiff_utils import _get_lambidfy_options
from pycalphad.core.cache import cacheit
from pycalphad.core.condition_rows import equilibrium_problem
from pycalphad.core.equilibrium_system import Equilibrium
from pycalphad.property_framework import as_property
from pycalphad.property_framework.computed_property import ModelComputedProperty, determined, jansson_deltas

_log = logging.getLogger(__name__)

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


def _sensitivities(compsets, cur_conds, chemical_potentials):
    "The EquilibriumSensitivities of a converged point."
    problem = equilibrium_problem(cur_conds, compsets[0].phase_record)
    return Equilibrium(list(compsets), problem, chemical_potentials, True).sensitivities()


def chemical_potentials_are_determined(compsets, cur_conds, chemical_potentials) -> bool:
    """
    Whether an equilibrium determines its chemical potentials, e.g. not two compounds with the same Mg content at that
    content in a ternary, or a single compound.
    """
    sensitivities = _sensitivities(compsets, cur_conds, chemical_potentials)
    num_present = len(sensitivities.problem.present_element_indices)
    return bool(np.all(np.isfinite(sensitivities.matrix)) and not np.any(sensitivities.undetermined[:num_present]))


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
        chemical_potentials = np.asarray(chemical_potentials, dtype=np.float64)
        sensitivities = _sensitivities(compsets, cur_conds, chemical_potentials)
        partials = [property_partials(compset.phase_record, compset.dof, 'G', self.inputs, mixed=True) for compset in compsets]
        # Including fixed phase amounts, so that free state variables move (e.g. the temperature of a phase boundary)
        deltas = jansson_deltas(sensitivities.of_parameters([dG for dG, _ in partials], [d2G.T for _, d2G in partials]))
        gradients = np.array([np.ravel([prop.jansson_derivative(compsets, cur_conds, chemical_potentials, delta) for delta in deltas])
                              for prop in self.props]).reshape(self.shape)
        gradients += [_explicit_derivatives(prop, compsets, self.inputs) for prop in self.props]
        # The chemical potential of an absent component is -inf, which no parameter changes
        absent = {compsets[0].phase_record.nonvacant_elements[i] for i in sensitivities.problem.absent_element_indices}
        for i, prop in enumerate(self.props):
            if (isinstance(prop, v.ChemicalPotential) and absent & set(prop.species.constituents)) or \
                    not determined(prop, sensitivities, compsets, cur_conds, chemical_potentials):
                gradients[i] = np.nan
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

