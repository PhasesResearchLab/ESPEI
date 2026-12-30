# pylint: disable=redefined-outer-name
"""
Test the Jacobians of residuals with respect to the fitted parameters, and the likelihood gradients from them.
"""
import numpy as np
import pytest
from pycalphad import Database, Workspace, variables as v
from pycalphad.core.composition_set import CompositionSet
from pycalphad.core.condition_rows import equilibrium_problem
from pycalphad.core.minimizer import local_equilibrium
from pycalphad.property_framework import IsolatedPhase

from espei import _parameter_sensitivities as sensitivities
from espei.error_functions.activity_error import ActivityResidual
from espei.error_functions.equilibrium_thermochemical_error import EquilibriumPropertyResidual
from espei.error_functions.non_equilibrium_thermochemical_error import FixedConfigurationPropertyResidual
from espei.error_functions.residual_base import ResidualFunction, Residuals
from espei.error_functions.zpf_error import ZPFResidual
from espei.utils import MemoryStorage, PickleableTinyDB, unpack_piecewise

from .fixtures import datasets_db
from .testing_data import *

RESIDUALS = [ZPFResidual, ActivityResidual, EquilibriumPropertyResidual, FixedConfigurationPropertyResidual]


def _parameters(dbf, symbols):
    return np.array([unpack_piecewise(dbf.symbols[s]) for s in symbols])


def test_likelihood_gradient_from_residuals():
    """The default likelihood gradient comes from the residuals' Jacobian, is NaN where the likelihood is -inf, and needs a Jacobian"""
    class FixedResiduals(ResidualFunction):
        def __init__(self, residuals):
            self.residuals = residuals

        def get_residuals(self, parameters, jacobian=False):
            return self.residuals if jacobian else self.residuals._replace(jacobian=None)

    residuals = Residuals(np.array([1.0, -2.0]), np.array([2.0, 4.0]), np.array([[1.0, 0.0], [3.0, -1.0]]))
    likelihood, gradient = FixedResiduals(residuals).get_likelihood_and_gradient(np.zeros(2))
    assert likelihood == pytest.approx(-0.5*(1/2)**2 - 0.5*(2/4)**2 - np.log(2*4) - np.log(2*np.pi))
    np.testing.assert_allclose(gradient, [-1/4 + 2/16*3, -2/16])
    likelihood, gradient = FixedResiduals(residuals._replace(residuals=np.array([np.nan, 0.0]))).get_likelihood_and_gradient(np.zeros(2))
    assert likelihood == -np.inf and np.all(np.isnan(gradient))
    with pytest.raises(NotImplementedError, match="FixedResiduals"):
        FixedResiduals(residuals._replace(jacobian=None)).get_likelihood_and_gradient(np.zeros(2))


def test_gradients_match_the_analytic_binary():
    """Gradients at a two-phase equilibrium match the exact derivatives of MU and HM and central differences of X and NP, and fixed T and P do not move"""
    dbf = Database(A_B_ANALYTIC_TDB)
    symbols = ['VV0000', 'VV0001', 'VV0002', 'VV0003', 'VV0004']
    wks = Workspace(dbf, ['A', 'B', 'VA'], ['ALPHA', 'BETA'], {v.N: 1, v.P: 101325, v.T: 900, v.X('B'): 0.3},
                    parameters=dict(zip(symbols, _parameters(dbf, symbols))))
    # exact derivatives, solved symbolically
    dmu = [[0.2914650335580264, -0.5392055237449641], [262.3185302022238, -485.28497137046776],
           [0.18877352812872164, -0.34922792576958506], [-0.0026294876738948226, 0.012296843572457023],
           [-0.3401063929145322, 1.5905132977740268]]
    dhm = [0.16344869864498984, 109.06634905007459, 0.11029376378672937, -0.011806413300450692, 0.15365484369263027]
    dmu_a, dmu_b, dhm_, dx, dnp, dt, dp = wks.get(sensitivities.ParameterGradient([v.MU('A'), v.MU('B'), 'HM', 'X(ALPHA,B)', 'NP(ALPHA)', 'T', 'P'], symbols))
    np.testing.assert_allclose(np.stack([dmu_a, dmu_b], axis=1), dmu, rtol=1e-9)
    np.testing.assert_allclose(dhm_, dhm, rtol=1e-9)
    # central differences
    np.testing.assert_allclose(dx, [-2.120039625e-05, -1.908035662e-02, -9.568353993e-06, 2.140534287e-07, 2.768635895e-05], rtol=1e-7, atol=1e-10)
    np.testing.assert_allclose(dnp, [-8.477191409e-05, -7.629472227e-02, -4.796626632e-05, 1.476664830e-06, 1.040866930e-04], rtol=1e-7, atol=1e-10)
    np.testing.assert_array_equal([dt, dp], 0)


def test_gradients_at_a_pure_element():
    """At pure A, rounding-level right-hand sides are not mistaken for infeasible ones"""
    dbf = Database(A_B_C_TWO_PHASE_TDB)
    symbols = ['VV0000', 'VV0001', 'VV0002']
    parameters = dict(zip(symbols, _parameters(dbf, symbols)))
    wks = Workspace(dbf, ['A', 'B', 'C'], ['ALPHA'], {v.N: 1, v.P: 101325, v.T: [1000, 1150], v.X('B'): 1e-10, v.X('C'): 1e-10},
                    parameters=parameters)
    dmu = wks.get(sensitivities.ParameterGradient([v.MU(el) for el in 'ABC'], symbols))
    # dMU_B/dL_AB = dMU_C/dL_AC = 1 at infinite dilution
    np.testing.assert_allclose(dmu, [[[0, 0, 0], [1, 0, 0], [0, 1, 0]]] * 2, atol=1e-5)
    # With no B and C, they are absent: the chemical potential of A has its derivatives, those of B and C are NaN
    wks.conditions.update({v.X('B'): 0, v.X('C'): 0})
    dmu = np.asarray(wks.get(sensitivities.ParameterGradient([v.MU(el) for el in 'ABC'], symbols)))
    assert np.all(np.isnan(dmu[:, 1:]))
    np.testing.assert_allclose(dmu[:, 0], [[0, 0, 0]] * 2, atol=1e-5)


def _zero_phase_boundary(dbf, phases, conds, phase_name, site_fractions, parameters):
    """Composition sets, conditions and chemical potentials with phase_name fixed at zero amount and T free, solved from the equilibrium at conds"""
    wks = Workspace(dbf, ['CU', 'MG', 'VA'], phases, conds, parameters=parameters)
    compsets = [cs for cs in wks.get_composition_sets() if cs.phase_record.phase_name != phase_name]
    boundary_phase = CompositionSet(wks.phase_record_factory[phase_name])
    boundary_phase.update(np.array(site_fractions), 0.0, compsets[0].dof[:3].copy())
    boundary_phase.fixed = True
    conds = {key: value for key, value in conds.items() if key != v.T}
    result = local_equilibrium(compsets + [boundary_phase], equilibrium_problem(conds, wks.phase_record_factory))
    assert result.converged
    return compsets + [boundary_phase], conds, result.chemical_potentials


def test_gradients_with_a_phase_fixed_at_zero_amount():
    """A liquidus temperature and a eutectic temperature, with a phase fixed at zero amount and T free, match central differences"""
    dbf = Database(CU_MG_TDB)
    # LIQUID, FCC_A1, LAVES_C15, and CUMG2, which is not in either equilibrium
    symbols = ['VV0017', 'VV0003', 'VV0008', 'VV0000']
    parameters = dict(zip(symbols, _parameters(dbf, symbols)))
    # FCC_A1 liquidus at X(MG) = 0.05, 1308.4 K
    liquidus = _zero_phase_boundary(dbf, ['LIQUID', 'FCC_A1'], {v.N: 1, v.P: 101325, v.X('MG'): 0.05, v.T: 1300},
                                    'FCC_A1', [0.997, 0.003, 1.0], parameters)
    gradients = sensitivities.ParameterGradient(['T', 'X(FCC_A1,MG)'], symbols).compute_property(*liquidus)
    np.testing.assert_allclose(gradients, [[4.964618373e-04, -2.744572406e-04, 0, 0], [2.314276603e-07, -2.539330468e-07, 0, 0]], rtol=1e-6)
    # LIQUID -> FCC_A1 + LAVES_C15 eutectic at X(MG) = 0.2, 1116.2 K
    eutectic = _zero_phase_boundary(dbf, ['LIQUID', 'FCC_A1', 'LAVES_C15'], {v.N: 1, v.P: 101325, v.X('MG'): 0.2, v.T: 1000},
                                    'LIQUID', [0.78, 0.22], parameters)
    dT, dX, dNP = sensitivities.ParameterGradient(['T', 'X(LIQUID,MG)', 'NP(LAVES_C15)'], symbols).compute_property(*eutectic)
    # central differences, with phase amounts only as accurate as the solver's tolerance
    np.testing.assert_allclose([dT, dX], [[1.146098877e-02, -3.60587356e-04, -1.36658844e-02, 0],
                                          [-3.819662945e-06, -2.988641091e-07, 6.729015536e-06, 0]], rtol=1e-6)
    np.testing.assert_allclose(dNP, [1.292281974e-07, 1.530682933e-06, -1.758148194e-06, 0], rtol=1e-4)


def test_gradients_of_outputs_the_equilibrium_does_not_determine_are_nan():
    """On the vertical boundary of the line compound CUMG2, T at fixed X(MG) is not determined and its gradient is NaN, but X(CUMG2,MG)'s is zero"""
    dbf = Database(CU_MG_TDB)
    symbols = ['VV0000', 'VV0007']  # CUMG2 and HCP_A3
    wks = Workspace(dbf, ['CU', 'MG', 'VA'], ['CUMG2', 'HCP_A3'], {v.N: 1, v.P: 101325, v.T: 600, v.X('MG'): 0.8},
                    parameters=dict(zip(symbols, _parameters(dbf, symbols))))
    compsets = wks.get_composition_sets()
    for compset in compsets:
        compset.fixed = compset.phase_record.phase_name == 'HCP_A3'
        compset.NP = 0.0 if compset.fixed else 1.0
    chemical_potentials = np.squeeze(wks.get('MU(CU)', 'MU(MG)'))
    gradients = sensitivities.ParameterGradient(['T', 'X(CUMG2,MG)'], symbols).compute_property(
        compsets, {v.N: 1, v.P: 101325, v.X('MG'): 2/3}, chemical_potentials)
    assert np.all(np.isnan(gradients[0]))
    np.testing.assert_array_equal(gradients[1], 0)


def test_isolated_phase_gradients_follow_the_relaxing_phase():
    """Gradients of an isolated phase include the response of its ordering, which GM's partial derivatives already account for but HM's do not"""
    dbf = Database(AL_FE_B2_TDB)
    wks = Workspace(dbf, ['AL', 'FE', 'VA'], ['B2_BCC'], {v.N: 1, v.P: 101325, v.T: 900, v.X('AL'): 0.35}, parameters={'VV0001': -14300.9572})
    isolated_phase = IsolatedPhase('B2_BCC', wks=wks)
    gradients = wks.get(isolated_phase(sensitivities.ParameterGradient(['GM', 'HM'], ['VV0001'])))
    # central differences
    np.testing.assert_allclose(gradients, [[0.2278527484], [0.3265811383]], rtol=1e-8)
    # GM is the phase's constrained minimum, so the response of the site fractions does not change it to first order
    np.testing.assert_allclose(sensitivities.property_partials(isolated_phase._compset.phase_record, isolated_phase._compset.dof, 'GM', ['VV0001']), [0.2278527484], rtol=1e-8)


def test_residual_jacobians_match_closed_forms():
    """On a regular solution, d(MU_A - MU_A^ref)/dL = x_B^2, dHMR/dL = dHM_FORM/dL = x_A x_B, and the endmembers' derivatives vanish"""
    T, L, x_B = 600.0, 2000.0, np.array([0.1, 0.3, 0.6])
    dbf = Database(A_B_REGULAR_SOLUTION_TDB)
    symbols = ['L_ALPHA', 'G_ALPHA_A', 'G_ALPHA_B']
    params = np.array([L, 0.0, 0.0])
    # the closed forms hold at the equilibria's converged compositions
    wks = Workspace(dbf, ['A', 'B'], ['ALPHA'], {v.N: 1, v.P: 101325, v.T: T, v.X('B'): x_B}, parameters={'L_ALPHA': L})
    x_eq = np.ravel(wks.get(v.X('B')))
    activity = {
        "components": ["A", "B"], "phases": ["ALPHA"], "output": "ACR_A",
        "reference_state": {"phases": ["ALPHA"], "conditions": {"P": 101325, "T": T, "X_B": 0.0}},
        "conditions": {"P": 101325, "T": T, "X_B": x_B.tolist()}, "values": [[[0.8, 0.6, 0.3]]], "reference": "closed form",
    }
    equilibrium = {
        "components": ["A", "B"], "phases": ["ALPHA"], "output": "HMR",
        "reference_states": {"A": {"phase": "ALPHA"}, "B": {"phase": "ALPHA"}},
        "conditions": {"P": 101325, "T": [T], "X_B": x_B.tolist()}, "values": [[[0.0, 0.0, 0.0]]], "reference": "closed form",
    }
    fixed = {
        "components": ["A", "B"], "phases": ["ALPHA"], "output": "HM_FORM",
        "solver": {"mode": "manual", "sublattice_site_ratios": [1], "sublattice_configurations": [[["A", "B"]]] * 3,
                   "sublattice_occupancies": [[[1 - x, x]] for x in x_B]},
        "conditions": {"P": 101325, "T": T}, "values": [[[0.0, 0.0, 0.0]]], "reference": "closed form",
    }
    for residual_class, dataset, closed_form in ((ActivityResidual, activity, x_eq**2),
                                                 (EquilibriumPropertyResidual, equilibrium, (1 - x_eq) * x_eq),
                                                 (FixedConfigurationPropertyResidual, fixed, (1 - x_B) * x_B)):
        datasets = PickleableTinyDB(storage=MemoryStorage)
        datasets.insert(dataset)
        jacobian = residual_class(dbf, datasets, None, symbols).get_residuals(params, jacobian=True).jacobian
        expected = np.stack([closed_form, np.zeros(3), np.zeros(3)], axis=1)
        np.testing.assert_allclose(jacobian, expected, rtol=1e-10, atol=1e-12, err_msg=residual_class.__name__)


def test_zpf_jacobian_of_each_vertex_type(datasets_db):
    """ZPF Jacobian with tie-line, unknown composition and stoichiometric vertices"""
    datasets_db.insert(CU_MG_DATASET_ZPF_EVERY_VERTEX_TYPE)
    dbf = Database(CU_MG_TDB)
    # LIQUID, CUMG2, LAVES_C15, FCC_A1 and HCP_A3, not sorted
    symbols = ['VV0017', 'VV0000', 'VV0008', 'VV0003', 'VV0007']
    jacobian = ZPFResidual(dbf, datasets_db, None, symbols).get_residuals(_parameters(dbf, symbols), jacobian=True).jacobian
    # central differences; the stoichiometric CUMG2 vertex does not determine the target hyperplane, so the HCP_A3
    # vertex alone sets it, and the HCP_A3 vertex has no driving force to its own tangent plane
    expected = [
        [0, 0, 0, 0, 0],
        [2.0710768e-03, 0, 0, -1.5345842e-03, 0],
        [0, -1/3, 0, 0, 0.330025094],
        [0, 0, 0, 0, 0],
    ]
    np.testing.assert_allclose(jacobian, expected, rtol=1e-4, atol=1e-9)


def test_zpf_vertex_of_a_phase_without_an_equilibrium(datasets_db):
    """CUMG2 has no equilibrium off its stoichiometry, so its vertex has a NaN driving force and gradient and the likelihood is -inf"""
    datasets_db.insert({**CU_MG_DATASET_ZPF_STOICH_COMPOUND, "values": [[["CUMG2", ["CU"], [0.3]], ["LIQUID", ["CU"], [None]]]]})
    dbf = Database(CU_MG_TDB)
    residual_func = ZPFResidual(dbf, datasets_db, None, ['VV0000'])
    params = _parameters(dbf, ['VV0000'])
    assert residual_func.get_likelihood(params) == -np.inf
    likelihood, gradient = residual_func.get_likelihood_and_gradient(params)
    assert likelihood == -np.inf and np.all(np.isnan(gradient))


def test_zpf_vertex_with_undetermined_chemical_potentials(datasets_db):
    """At the MG2NI vertex, CUMG2 and MG2NI both have two thirds Mg, so the equilibrium leaves the chemical potentials free and the vertex is not in the target hyperplane"""
    datasets_db.insert({
        "components": ["CU", "MG", "NI"], "phases": ["CUMG2", "MG2NI"], "output": "ZPF", "reference": "Gorsse2002",
        "conditions": {"P": 101325, "T": 813},
        "values": [[["MG2NI", ["MG", "NI"], [0.6666666667, 0.08081]], ["CUMG2", ["MG", "NI"], [None, None]]]],
    })
    residual_func = ZPFResidual(Database(CU_MG_NI_MG2_COMPOUNDS_TDB), datasets_db, None, ['VV0000'])
    residuals = residual_func.get_residuals(np.array([15000.0]), jacobian=True)
    # a target hyperplane without vertices gives zero driving forces
    np.testing.assert_array_equal(residuals.residuals, 0)
    np.testing.assert_array_equal(residuals.jacobian, 0)
    np.testing.assert_array_equal(residual_func.get_residuals(np.array([15000.0])).residuals, 0)


def test_magnetic_parameter_jacobian(datasets_db):
    """The Jacobian is evaluated at the parameters' values where the derivatives depend on them, here a magnetic BMAGN"""
    datasets_db.insert(CR_NI_DATASET_HM_TWO_PHASE)
    dbf = Database(CR_NI_TDB_FITTED_MAGNETISM)
    jacobian = EquilibriumPropertyResidual(dbf, datasets_db, None, ['VV0000', 'VV0001']).get_residuals(np.array([-1.91, 8030.0]), jacobian=True).jacobian
    # central differences; BMAGN's are only accurate to about 1e-3 because of the equilibrium solver's tolerance
    np.testing.assert_allclose(jacobian, [[-0.011966, 0.031976393]], rtol=1e-3)


@pytest.mark.parametrize('residual_class, dataset', [
    (ZPFResidual, A_B_DATASET_ZPF_ALPHA_BETA),
    (EquilibriumPropertyResidual, A_B_DATASET_HM_ALPHA),
], ids=['ZPF', 'EquilibriumProperty'])
def test_jacobian_columns_follow_the_order_of_symbols_to_fit(datasets_db, residual_class, dataset):
    """Jacobian columns follow symbols_to_fit, and VV0001, outside the A-B subsystem, has a zero column"""
    datasets_db.insert(dataset)
    dbf = Database(A_B_C_TWO_PHASE_TDB)
    jacobian = residual_class(dbf, datasets_db, None, ['VV0001', 'VV0000']).get_residuals(np.array([-2000.0, -12000.0]), jacobian=True).jacobian
    assert np.all(jacobian[:, 0] == 0.0) and np.all(jacobian[:, 1] != 0.0)


def test_empty_data_gives_zero_gradient(datasets_db):
    """Without data, every residual's likelihood is zero and its gradient a zero vector"""
    dbf = Database(A_B_REGULAR_SOLUTION_TDB)
    for residual_class in RESIDUALS:
        likelihood, gradient = residual_class(dbf, datasets_db, None, ['L_ALPHA']).get_likelihood_and_gradient(np.array([0.0]))
        assert likelihood == 0.0
        np.testing.assert_array_equal(gradient, [0.0])
