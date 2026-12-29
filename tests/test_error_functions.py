# pylint: disable=redefined-outer-name
"""
Test different error functions as isolated units.
"""

from unittest import mock
from espei.optimizers.opt_mcmc import EmceeOptimizer
from espei.utils import database_symbols_to_fit
import numpy as np
import pytest
import pickle
import scipy.stats
from tinydb import where

import pycalphad
from packaging.version import Version
from pycalphad import Database, Workspace, variables as v

from espei.paramselect import generate_parameters
from espei.error_functions import *
from espei.error_functions.activity_error import ActivityResidual
from espei.error_functions.equilibrium_thermochemical_error import calc_prop_differences, EquilibriumPropertyResidual
from espei.error_functions.non_equilibrium_thermochemical_error import FixedConfigurationPropertyResidual
from espei.error_functions.zpf_error import calculate_zpf_driving_forces, ZPFResidual
from espei.error_functions.context import setup_context
from espei.utils import unpack_piecewise, ModelTestException

from .fixtures import datasets_db
from .testing_data import *


def test_activity_error(datasets_db):
    """Test that activity error returns a correct result"""

    datasets_db.insert(CU_MG_EXP_ACTIVITY)

    dbf = Database(CU_MG_TDB)
    error = calculate_activity_error(dbf, ['CU','MG','VA'], list(dbf.phases.keys()), datasets_db, {}, {}, {})
    assert np.isclose(error, -157.01093355288276, rtol=1e-6)


def test_activity_residual_function(datasets_db):
    dbf = Database(CU_MG_TDB)
    datasets_db.insert(CU_MG_EXP_ACTIVITY)

    residual_func = ActivityResidual(dbf, datasets_db, phase_models=None, symbols_to_fit=[])

    # Regression test "truth" values - got values by running
    residuals, scales, _ = residual_func.get_residuals(np.asarray([]))
    assert len(residuals) == len(scales)
    assert np.allclose(residuals, [2219.5543928283005, -1890.1414218917926, -3223.9433413376973, -3018.311676273661, -1062.6724595022388, -2224.814501222412, -2256.982003670535, -1735.8692684468988, -805.2198920057926, 0.0])
    likelihood = residual_func.get_likelihood(np.asarray([]))
    assert np.isclose(likelihood, -157.01093355288276, rtol=1e-6)


def test_activity_samples_in_dataset_phases(datasets_db):
    """The equilibrium of an activity sample is among the phases of its dataset."""
    dataset = {**CU_MG_EXP_ACTIVITY, 'conditions': {'P': 101325, 'T': 1000, 'X_CU': [0.67]}, 'values': [[[0.1]]],
               'reference_state': {'phases': ['LIQUID'], 'conditions': {'P': 101325, 'T': 1000, 'X_CU': 0.0}}}
    datasets_db.insert(dataset)
    dbf = Database(CU_MG_TDB)
    residuals = ActivityResidual(dbf, datasets_db, phase_models=None, symbols_to_fit=[]).get_residuals(np.asarray([])).residuals
    # The liquid alone, which C15 replaces in the equilibrium of all the phases
    liquid = lambda x_cu: float(np.squeeze(Workspace(dbf, ['CU', 'MG', 'VA'], ['LIQUID'], {v.N: 1, v.P: 101325, v.T: 1000, v.X('CU'): x_cu}).get(v.MU('MG'))))
    assert np.isclose(residuals[0], liquid(0.67) - liquid(0.0) - float(v.R) * 1000 * np.log(0.1))


def test_zpf_line_compound_alone(datasets_db):
    """A ZPF vertex of a line compound alone gives a finite likelihood where the equilibrium of the compound from the starting grid does not converge."""
    datasets_db.insert({'components': ['CU', 'MG', 'NI', 'VA'], 'phases': ['MG2NI'], 'output': 'ZPF',
                        'conditions': {'P': 101325, 'T': 753.15}, 'values': [[['MG2NI', ['MG', 'NI'], [2 / 3, 0.080808]]]]})
    residual = ZPFResidual(Database(MG2NI_TDB), datasets_db, phase_models=None, symbols_to_fit=['VV0035', 'VV0036', 'VV0037'])
    assert np.isfinite(residual.get_likelihood(np.array([-27628.876640189057, 16.23813039420695, -47761.540015051854])))


def test_activity_data_without_reference(datasets_db):
    """Activity data without a reference give a likelihood (gh-269)."""
    datasets_db.insert({k: x for k, x in CR_NI_ACTIVITY.items() if k != "reference"})
    dbf = Database(CR_NI_TDB)
    assert np.isfinite(calculate_activity_error(dbf, ['CR', 'NI', 'VA'], list(dbf.phases.keys()), datasets_db, {}, {}, {}))


def test_subsystem_activity_probability(datasets_db):
    """Test binary Cr-Ni data produces the same probability regardless of whether the main system is a binary or ternary."""

    datasets_db.insert(CR_NI_ACTIVITY)

    dbf_bin = Database(CR_NI_TDB)
    dbf_tern = Database(CR_FE_NI_TDB)
    phases = list(dbf_tern.phases.keys())

    # Truth
    bin_prob = calculate_activity_error(dbf_bin, ['CR','NI','VA'], phases, datasets_db, {}, {}, {})

    # Getting binary subsystem data explictly (from binary input)
    prob = calculate_activity_error(dbf_tern, ['CR','NI','VA'], phases, datasets_db, {}, {}, {})
    assert np.isclose(prob, bin_prob)

    # Getting binary subsystem from ternary input
    prob = calculate_activity_error(dbf_tern, ['CR', 'FE', 'NI', 'VA'], phases, datasets_db, {}, {}, {})
    assert np.isclose(prob, bin_prob)


def test_get_thermochemical_data_filters_invalid_sublattice_configurations(datasets_db):
    datasets_db.insert(CU_MG_HM_MIX_CUMG2_ANTISITE)

    dbf = Database(CU_MG_TDB)
    comps = ["CU", "MG", "VA"]
    phases = ["CUMG2"]
    thermochemical_data = get_thermochemical_data(dbf, comps, phases, datasets_db, symbols_to_fit=[])
    print('thermochemical data:', thermochemical_data)
    assert thermochemical_data[0]["calculate_dict"]["values"].shape == (2,)

    error = calculate_non_equilibrium_thermochemical_probability(thermochemical_data, dbf)
    assert np.isclose(error, -14.28729)


def test_fixed_configuration_residual_function(datasets_db):
    dbf = Database(CU_MG_TDB)
    datasets_db.insert(CU_MG_HM_MIX_CUMG2_ANTISITE)

    residual_func = FixedConfigurationPropertyResidual(dbf, datasets_db, phase_models=None, symbols_to_fit=[])

    # Regression test "truth" values - got values by running
    residuals, scales, _ = residual_func.get_residuals(np.asarray([]))
    assert len(residuals) == len(scales)
    assert np.allclose(residuals, [-10.0, -100.0])
    likelihood = residual_func.get_likelihood(np.asarray([]))
    assert np.isclose(likelihood, -14.28729, rtol=1e-6)


def test_fixed_configuration_residual_function_duplicate_excluded_model_contributions(datasets_db):
    """Datasets where a excluded model contribution is duplicated is in the excluded model contributions contributes to the residual"""
    dbf = Database(CU_MG_TDB)
    datasets_db.insert(CU_MG_HM_MIX_CUMG2_ANTISITE_DUPLICATE_EXCLUDED_MODEL_CONTRIBUTIONS)

    residual_func = FixedConfigurationPropertyResidual(dbf, datasets_db, phase_models=None, symbols_to_fit=[])

    # Regression test "truth" values - got values by running
    residuals, scales, _ = residual_func.get_residuals(np.asarray([]))
    assert len(residuals) == len(scales)
    assert np.allclose(residuals, [-10.0, -100.0])
    likelihood = residual_func.get_likelihood(np.asarray([]))
    assert np.isclose(likelihood, -14.28729, rtol=1e-6)


def test_fixed_configuration_residual_of_data_below_298_K(datasets_db):
    """Data below 298.15 K have residuals (gh-64)"""
    # Formation enthalpy of CuMg2 per mole of atoms (King1964 in ESPEI-datasets), given at two temperatures
    datasets_db.insert({"components": ["CU", "MG"], "phases": ["CUMG2"], "output": "HM_FORM", "conditions": {"P": 101325, "T": [100, 298.15]},
                        "solver": {"sublattice_site_ratios": [1, 2], "sublattice_configurations": [[["CU"], ["MG"]]]}, "values": [[[-9539.5], [-9539.5]]]})
    residual_func = FixedConfigurationPropertyResidual(Database(CU_MG_TDB), datasets_db, phase_models=None, symbols_to_fit=[])
    residuals, _, _ = residual_func.get_residuals(np.asarray([]))
    # the formation enthalpy of CUMG2 in the database, VV0000 per formula unit, does not depend on temperature
    assert residuals == pytest.approx([-32429.6/3 + 9539.5] * 2)


def test_fixed_configuration_residual_with_internal_degrees_of_freedom(datasets_db):
    """Unstable endmembers in phases that have internal degrees of freedom should retain fixed internal DOF"""
    dbf = Database(CU_MG_TDB)
    datasets_db.insert(CU_MG_HM_FORM_LAVES_C15_ANTISITE)

    residual_func = FixedConfigurationPropertyResidual(dbf, datasets_db, phase_models=None, symbols_to_fit=[])

    # Expect that the database has the same energy as the dataset (the former was fit to the latter)
    residuals, scales, _ = residual_func.get_residuals(np.asarray([]))
    assert len(residuals) == len(scales)
    assert np.allclose(residuals, [0.0])


CU_O_CHARGED_TDB = """ELEMENT VA VACUUM 0 0 0 !
ELEMENT CU FCC_A1 63.546 5004.1 33.15 !
ELEMENT O 1/2_MOLE_O2(G) 15.999 4341.0 102.52 !
SPECIES CU+1 CU1/+1 !
SPECIES CU2O CU2O1 !
TYPE_DEFINITION % SEQ * !
PHASE ALPHA % 1 1 !
CONSTITUENT ALPHA :CU+1,CU2O: !
PARAMETER L(ALPHA,CU+1,CU2O;0) 1 -20000; 10000 N !
"""


def test_fixed_configuration_residual_with_charged_species(datasets_db):
    """Site fractions of species whose escaped names sort differently than their names are not swapped"""
    dbf = Database(CU_O_CHARGED_TDB)
    datasets_db.insert({
        "components": ["CU", "O"], "phases": ["ALPHA"], "output": "HM_MIX",
        "solver": {"mode": "manual", "sublattice_site_ratios": [1.0],
                   "sublattice_configurations": [[["CU+1", "CU2O"]]], "sublattice_occupancies": [[[0.2, 0.8]]]},
        "conditions": {"P": 101325, "T": 1000}, "values": [[[0.0]]], "reference": "charged species",
    })

    residual_func = FixedConfigurationPropertyResidual(dbf, datasets_db, phase_models=None, symbols_to_fit=[])

    # HM_MIX = L0 y(CU+1) y(CU2O) / (y(CU+1) + 3 y(CU2O)) per mole of atoms
    residuals, scales, _ = residual_func.get_residuals(np.asarray([]))
    assert np.allclose(residuals, [-20000 * 0.2 * 0.8 / (0.2 + 3 * 0.8)])


ELEVEN_SUBLATTICE_TDB = """ELEMENT A BLANK 0 0 0 !
ELEMENT B BLANK 0 0 0 !
PHASE BIG % 11 1 1 1 1 1 1 1 1 1 1 1 !
CONSTITUENT BIG :A,B:A:A:A:A:A:A:A:A:A:A,B: !
PARAMETER G(BIG,B:A:A:A:A:A:A:A:A:A:A;0) 1 -1000; 6000 N !
PARAMETER G(BIG,A:A:A:A:A:A:A:A:A:A:B;0) 1 -5000; 6000 N !
"""


def test_fixed_configuration_residual_with_more_than_ten_sublattices(datasets_db):
    """Site fractions of sublattice 10, whose names sort before those of sublattice 2, are not swapped"""
    dbf = Database(ELEVEN_SUBLATTICE_TDB)
    datasets_db.insert({
        "components": ["A", "B"], "phases": ["BIG"], "output": "HM",
        "solver": {"mode": "manual", "sublattice_site_ratios": [1] * 11,
                   "sublattice_configurations": [[["A", "B"]] + ["A"] * 9 + [["A", "B"]]],
                   "sublattice_occupancies": [[[0.2, 0.8]] + [1] * 9 + [[0.9, 0.1]]]},
        "conditions": {"P": 101325, "T": 298.15}, "values": [[[0.0]]], "reference": "eleven sublattices",
    })

    residual_func = FixedConfigurationPropertyResidual(dbf, datasets_db, phase_models=None, symbols_to_fit=[])

    # HM = y(B, 0) y(A, 10) G(B:A:...:A) + y(A, 0) y(B, 10) G(A:...:A:B) per mole of atoms
    residuals = residual_func.get_residuals(np.asarray([]))[0]
    assert np.allclose(residuals, [(0.8 * 0.9 * -1000 + 0.2 * 0.1 * -5000) / 11])


def test_fixed_configuration_residual_with_electron_element(datasets_db):
    """Fixed configuration residuals work for databases that declare the electron (/-)"""
    dbf = Database("ELEMENT /- ELECTRON_GAS 0.0 0.0 0.0 !\n" + A_B_REGULAR_SOLUTION_TDB)
    datasets_db.insert({
        "components": ["A", "B"], "phases": ["ALPHA"], "output": "HM_MIX",
        "solver": {"mode": "manual", "sublattice_site_ratios": [1],
                   "sublattice_configurations": [[["A", "B"]], [["A", "B"]]],
                   "sublattice_occupancies": [[[0.5, 0.5]], [[0.2, 0.8]]]},
        "conditions": {"P": 101325, "T": 600}, "values": [[[0.0, 0.0]]], "reference": "regular solution",
    })

    residual_func = FixedConfigurationPropertyResidual(dbf, datasets_db, phase_models=None, symbols_to_fit=['L_ALPHA'])

    # HM_MIX = L x_A x_B for a regular solution
    residuals, scales, _ = residual_func.get_residuals(np.asarray([2000.0]))
    assert len(residuals) == len(scales)
    assert np.allclose(residuals, [500.0, 320.0])


def test_get_thermochemical_data_filters_configurations_when_all_configurations_are_invalid(datasets_db):
    datasets_db.insert(CU_MG_HM_MIX_CUMG2_ALL_INVALID)  # No valid configurations

    dbf = Database(CU_MG_TDB)
    comps = ["CU", "MG", "VA"]
    phases = ["CUMG2"]
    thermochemical_data = get_thermochemical_data(dbf, comps, phases, datasets_db, symbols_to_fit=[])
    print('thermochemical data:', thermochemical_data)
    assert thermochemical_data[0]["calculate_dict"]["values"].shape == (0,)

    error = calculate_non_equilibrium_thermochemical_probability(thermochemical_data, dbf)
    assert np.isclose(error, 0)


def test_non_equilibrium_thermochemical_error_with_multiple_X_points(datasets_db):
    """Multiple composition datapoints in a dataset for a mixing phase should be successful."""
    datasets_db.insert(CU_MG_CPM_MIX_X_HCP_A3)

    dbf = Database(CU_MG_TDB)
    phases = list(dbf.phases.keys())
    comps = ['CU', 'MG', 'VA']
    thermochemical_data = get_thermochemical_data(dbf, comps, phases, datasets_db, symbols_to_fit=[])
    error = calculate_non_equilibrium_thermochemical_probability(thermochemical_data, dbf)

    assert np.isclose(error, -4061.119001241541, rtol=1e-6)


def test_non_equilibrium_thermochemical_error_with_multiple_T_points(datasets_db):
    """Multiple temperature datapoints in a dataset for a stoichiometric comnpound should be successful."""
    datasets_db.insert(CU_MG_HM_MIX_T_CUMG2)

    dbf = Database(CU_MG_TDB)
    phases = list(dbf.phases.keys())
    comps = ['CU', 'MG', 'VA']
    thermochemical_data = get_thermochemical_data(dbf, comps, phases, datasets_db, symbols_to_fit=[])
    error = calculate_non_equilibrium_thermochemical_probability(thermochemical_data, dbf)
    assert np.isclose(error,-14.287293263253728, rtol=1e-6)


def test_non_equilibrium_thermochemical_error_with_multiple_T_X_points(datasets_db):
    """Multiple temperature and composition datapoints in a dataset for a mixing phase should be successful."""
    datasets_db.insert(CU_MG_SM_MIX_T_X_FCC_A1)

    dbf = Database(CU_MG_TDB)
    phases = list(dbf.phases.keys())
    comps = ['CU', 'MG', 'VA']
    thermochemical_data = get_thermochemical_data(dbf, comps, phases, datasets_db)
    symbols_to_fit = database_symbols_to_fit(dbf)
    initial_guess = np.array([unpack_piecewise(dbf.symbols[s]) for s in symbols_to_fit])
    error = calculate_non_equilibrium_thermochemical_probability(thermochemical_data, dbf, parameters=dict(zip(symbols_to_fit, initial_guess)))

    assert np.isclose(float(error), -3282497.2380024833, rtol=1e-6)

def test_non_equilibrium_thermochemical_error_for_mixing_entropy_error_is_excess_only(datasets_db):
    """Tests that error in mixing entropy data is excess only (the ideal part is removed)."""
    # If this fails, make sure the ideal mixing contribution is removed.
    phase_models = {
        "components": ["AL", "B"],
        "phases": {
            "LIQUID" : {
                "sublattice_model": [["AL", "B"]],
                "sublattice_site_ratios": [1]
            },
            "FCC_A1" : {
                "sublattice_model": [["AL", "B"]],
                "sublattice_site_ratios": [1]
            }
        }
    }

    dataset_excess_mixing = {
        "components": ["AL", "B"],
        "phases": ["FCC_A1"],
        "solver": {
            "sublattice_site_ratios": [1],
            "sublattice_occupancies": [[[0.5, 0.5]]],
            "sublattice_configurations": [[["AL", "B"]]],
            "mode": "manual"
        },
        "conditions": {
            "P": 101325,
            "T": 298.15
        },
        "output": "SM_MIX",
        "values": [[[10]]],
        "excluded_model_contributions": ["idmix"]
    }
    datasets_db.insert(dataset_excess_mixing)

    dbf = generate_parameters(phase_models, datasets_db, 'SGTE91', 'linear')
    assert dbf.elements == {'AL', 'B'}
    assert set(dbf.phases.keys()) == {'LIQUID', 'FCC_A1'}
    assert len(dbf._parameters.search(where('parameter_type') == 'L')) == 1
    phases = list(dbf.phases.keys())
    comps = list(dbf.elements)

    # the error should be exactly 0 because we are only fitting to one point
    # the dataset is excess only
    zero_error_prob = scipy.stats.norm(loc=0, scale=0.2).logpdf(0.0)  # SM weight = 0.2
    # Explicitly pass parameters={} to not try fitting anything
    thermochemical_data = get_thermochemical_data(dbf, comps, phases, datasets_db, symbols_to_fit=[])
    error = calculate_non_equilibrium_thermochemical_probability(thermochemical_data, dbf)
    assert np.isclose(error, zero_error_prob, atol=1e-6)


def test_non_equilibrium_thermochemical_error_for_of_enthalpy_mixing(datasets_db):
    """Tests that error in mixing enthalpy data is calculated correctly"""
    phase_models = {
        "components": ["AL", "B"],
        "phases": {
            "LIQUID" : {
                "sublattice_model": [["AL", "B"]],
                "sublattice_site_ratios": [1]
            },
            "FCC_A1" : {
                "sublattice_model": [["AL", "B"]],
                "sublattice_site_ratios": [1]
            }
        }
    }

    dataset_excess_mixing = {
        "components": ["AL", "B"],
        "phases": ["FCC_A1"],
        "solver": {
            "sublattice_site_ratios": [1],
            "sublattice_occupancies": [[[0.5, 0.5]]],
            "sublattice_configurations": [[["AL", "B"]]],
            "mode": "manual"
        },
        "conditions": {
            "P": 101325,
            "T": 298.15
        },
        "output": "HM_MIX",
        "values": [[[10000]]],
        "excluded_model_contributions": ["idmix"]
    }
    datasets_db.insert(dataset_excess_mixing)

    dbf = generate_parameters(phase_models, datasets_db, 'SGTE91', 'linear')
    assert dbf.elements == {'AL', 'B'}
    assert set(dbf.phases.keys()) == {'LIQUID', 'FCC_A1'}
    assert len(dbf._parameters.search(where('parameter_type') == 'L')) == 1
    phases = list(dbf.phases.keys())
    comps = list(dbf.elements)

    # the error should be exactly 0 because we are only fitting to one point
    # the dataset is excess only
    zero_error_prob = scipy.stats.norm(loc=0, scale=500.0).logpdf(0.0)  # HM weight = 500
    # Explicitly pass parameters={} to not try fitting anything
    thermochemical_data = get_thermochemical_data(dbf, comps, phases, datasets_db, symbols_to_fit=[])
    error = calculate_non_equilibrium_thermochemical_probability(thermochemical_data, dbf)
    assert np.isclose(error, zero_error_prob, atol=1e-6)


def test_subsystem_non_equilibrium_thermochemcial_probability(datasets_db):
    """Test binary Cr-Ni data produces the same probability regardless of whether the main system is a binary or ternary."""

    datasets_db.insert(CR_NI_LIQUID_DATA)

    dbf_bin = Database(CR_NI_TDB)
    dbf_tern = Database(CR_FE_NI_TDB)
    phases = list(dbf_tern.phases.keys())

    # Truth
    thermochemical_data = get_thermochemical_data(dbf_bin, ['CR', 'NI', 'VA'], phases, datasets_db)
    bin_prob = calculate_non_equilibrium_thermochemical_probability(thermochemical_data, dbf_bin)

    # Getting binary subsystem data explictly (from binary input)
    thermochemical_data = get_thermochemical_data(dbf_tern, ['CR', 'NI', 'VA'], phases, datasets_db)
    prob = calculate_non_equilibrium_thermochemical_probability(thermochemical_data, dbf_tern)
    assert np.isclose(prob, bin_prob)

    # Getting binary subsystem from ternary input
    thermochemical_data = get_thermochemical_data(dbf_tern, ['CR', 'FE', 'NI', 'VA'], phases, datasets_db)
    prob = calculate_non_equilibrium_thermochemical_probability(thermochemical_data, dbf_tern)
    assert np.isclose(prob, bin_prob)


def test_zpf_data_without_reference(datasets_db):
    """ZPF data without a reference give a likelihood (gh-269)."""
    datasets_db.insert({k: x for k, x in CU_MG_DATASET_ZPF_ZERO_ERROR.items() if k != "reference"})
    dbf = Database(CU_MG_TDB)
    zpf_data = get_zpf_data(dbf, ['CU', 'MG', 'VA'], list(dbf.phases.keys()), datasets_db, {})
    assert np.isclose(calculate_zpf_error(zpf_data, np.array([])), 2 * scipy.stats.norm(loc=0, scale=1000.0).logpdf(0.0), rtol=1e-6)


def test_zpf_error_zero(datasets_db):
    """Test that sum of square ZPF errors returns 0 for an exactly correct result"""
    datasets_db.insert(CU_MG_DATASET_ZPF_ZERO_ERROR)

    dbf = Database(CU_MG_TDB)
    comps = ['CU','MG','VA']
    phases = list(dbf.phases.keys())

    # ZPF weight = 1 kJ and there are two points in the tieline
    zero_error_prob = 2 * scipy.stats.norm(loc=0, scale=1000.0).logpdf(0.0)

    zpf_data = get_zpf_data(dbf, comps, phases, datasets_db, {})
    error = calculate_zpf_error(zpf_data, np.array([]))
    assert np.isclose(error, zero_error_prob, rtol=1e-6)


def test_zpf_residual_function(datasets_db):
    dbf = Database(CU_MG_TDB)
    datasets_db.insert(CU_MG_DATASET_ZPF_ZERO_ERROR)

    residual_func = ZPFResidual(dbf, datasets_db, phase_models=None, symbols_to_fit=[])

    # Regression test "truth" values - got values by running
    residuals, scales, _ = residual_func.get_residuals(np.asarray([]))
    assert len(residuals) == len(scales)
    assert np.allclose(residuals, [0.0, 0.0], atol=1e-3)  # looser tolerance due to numerical instabilities
    likelihood = residual_func.get_likelihood(np.asarray([]))
    # ZPF weight = 1 kJ and there are two points in the tieline
    zero_error_prob = np.sum(scipy.stats.norm(loc=0, scale=1000.0).logpdf([0.0, 0.0]))
    assert np.isclose(likelihood, zero_error_prob, rtol=1e-6)


def test_zpf_residual_function_without_data(datasets_db):
    """ZPF residuals are empty without ZPF data"""
    dbf = Database(CU_MG_TDB)

    residual_func = ZPFResidual(dbf, datasets_db, phase_models=None, symbols_to_fit=[])

    residuals, scales, _ = residual_func.get_residuals(np.asarray([]))
    assert len(residuals) == 0
    assert len(scales) == 0
    assert residual_func.get_likelihood(np.asarray([])) == 0.0


def test_subsystem_zpf_probability(datasets_db):
    """Test binary Cr-Ni data produces the same probability regardless of whether the main system is a binary or ternary."""

    datasets_db.insert(CR_NI_ZPF_DATA)

    dbf_bin = Database(CR_NI_TDB)
    dbf_tern = Database(CR_FE_NI_TDB)
    phases = list(dbf_tern.phases.keys())

    # Truth
    zpf_data = get_zpf_data(dbf_bin, ['CR', 'NI', 'VA'], phases, datasets_db, {})
    bin_prob = calculate_zpf_error(zpf_data, np.array([]))

    # Getting binary subsystem data explictly (from binary input)
    zpf_data = get_zpf_data(dbf_tern, ['CR', 'NI', 'VA'], phases, datasets_db, {})
    prob = calculate_zpf_error(zpf_data, np.array([]))
    assert np.isclose(prob, bin_prob)

    # Getting binary subsystem from ternary input
    zpf_data = get_zpf_data(dbf_tern, ['CR', 'FE', 'NI', 'VA'], phases, datasets_db, {})
    prob = calculate_zpf_error(zpf_data, np.array([]))
    assert np.isclose(prob, bin_prob)


def test_zpf_error_species(datasets_db):
    """Tests that ZPF error works if a species is used."""

    # Note that the liquid is stabilized by the species for the equilibrium
    # used in the data. If the SPECIES is removed from the database (and LIQUID
    # constituents), then the resulting likelihood will NOT match this (and be
    # closer to 93, according to a test.)

    datasets_db.insert(LI_SN_ZPF_DATA)

    dbf = Database(LI_SN_TDB)
    comps = ['LI', 'SN']
    phases = list(dbf.phases.keys())

    # ZPF weight = 1 kJ and there are two points in the tieline
    zero_error_probability = 2 * scipy.stats.norm(loc=0, scale=1000.0).logpdf(0.0)

    zpf_data = get_zpf_data(dbf, comps, phases, datasets_db, {})
    likelihood = calculate_zpf_error(zpf_data)
    assert np.isclose(likelihood, zero_error_probability)


def test_zpf_error_equilibrium_failure(datasets_db):
    """Test that a target hyperplane producing NaN chemical potentials gives a driving force of zero."""
    datasets_db.insert(CU_MG_DATASET_ZPF_NAN_EQUILIBRIUM)

    dbf = Database(CU_MG_TDB)
    comps = ['CU','MG','VA']
    phases = list(dbf.phases.keys())

    # ZPF weight = 1 kJ and there are two points in the tieline
    zero_error_probability = 2 * scipy.stats.norm(loc=0, scale=1000.0).logpdf(0.0)
    zpf_data = get_zpf_data(dbf, comps, phases, datasets_db, {})

    with mock.patch('espei.error_functions.zpf_error.estimate_hyperplane', return_value=(np.array([np.nan, np.nan]), None)):
        likelihood = calculate_zpf_error(zpf_data)
        assert np.isclose(likelihood, zero_error_probability, rtol=1e-6)


def test_zpf_error_works_for_stoichiometric_cmpd_tielines(datasets_db):
    """A stochimetric compound with approximate composition can be in the datasets and work"""
    datasets_db.insert(CU_MG_DATASET_ZPF_STOICH_COMPOUND)

    dbf = Database(CU_MG_TDB)
    comps = ['CU','MG']
    phases = list(dbf.phases.keys())

    # ZPF weight = 1 kJ and there are two points in the tieline
    zero_error_probability = 2 * scipy.stats.norm(loc=0, scale=1000.0).logpdf(0.0)

    zpf_data = get_zpf_data(dbf, comps, phases, datasets_db, {})
    likelihood = calculate_zpf_error(zpf_data)
    assert np.isclose(likelihood, zero_error_probability, rtol=1e-6)


def test_zpf_residual_of_a_unary_melting_point(datasets_db):
    """Below the melting point of Cu, the target hyperplane is the mean of the Gibbs energies of FCC and the liquid, each
    phase alone, so their driving forces are plus and minus half the Gibbs energy of melting"""
    datasets_db.insert({"components": ["CU"], "phases": ["FCC_A1", "LIQUID"], "output": "ZPF", "conditions": {"P": 101325, "T": 1300},
                        "values": [[["FCC_A1", [], []], ["LIQUID", [], []]]], "reference": "Cu melts at 1357.77 K in the Database"})
    residual_func = ZPFResidual(Database(CU_MG_TDB), datasets_db, phase_models=None, symbols_to_fit=[])
    residuals = np.ravel(residual_func.get_residuals(np.asarray([]))[0])
    T = 1300
    # GLIQCU - GHSERCU
    melting = 12964.735 - 9.511904*T - 5.8489E-21*T**7
    assert np.allclose(residuals, [melting / 2, -melting / 2])


def test_zpf_driving_force_of_disordered_phase_compositions(datasets_db):
    """Disordered phase compositions of order-disorder models are calculated with the disordered phase, also when the parameters being fit order the phase."""
    # gamma'/gamma boundary (Jia 1990), with gamma as disordered FCC_L12, as FCC_A1 and as FCC_L12, which orders there with the fit parameter
    gamma_prime, gamma = ["FCC_L12", ["NI"], [0.755]], [["NI"], [0.874]]
    datasets_db.insert({"components": ["AL", "NI"], "phases": ["FCC_A1", "FCC_L12"], "conditions": {"P": 101325, "T": 973}, "output": "ZPF", "reference": "90JIA",
                        "values": [[gamma_prime, ["FCC_L12", *gamma, "disordered"]], [gamma_prime, ["FCC_A1", *gamma]], [gamma_prime, ["FCC_L12", *gamma]]]})
    # Fit the L12 ordering energy, UALNI = -22212.8931 + 4.39570389*T in the assessment
    dbf = Database(AL_NI_FCC_TDB.replace("-22212.8931+4.39570389*T", "VV0000+4.39570389*T") + "FUNCTION VV0000 298.15 -22212.8931; 6000 N !")
    zpf_data = get_zpf_data(dbf, ['AL', 'NI', 'VA'], ['FCC_L12'], datasets_db, {'VV0000': -22212.8931})
    driving_forces, weights = calculate_zpf_driving_forces(zpf_data, np.array([-30000.0]))
    assert np.allclose(driving_forces[0], [-1.2, -948.2, -1.2, -948.2, -1.2, -505.9], atol=0.1)


def test_zpf_data_with_disordered_phase_without_disordered_phase_raises(datasets_db):
    """Disordered phase compositions of phases without a disordered phase raise."""
    datasets_db.insert({"components": ["CU", "MG"], "phases": ["CUMG2", "LIQUID"], "conditions": {"P": 101325, "T": 758}, "output": "ZPF",
                        "values": [[["CUMG2", ["MG"], [0.667], "disordered"], ["LIQUID", ["MG"], [0.855]]]]})
    dbf = Database(CU_MG_TDB)
    with pytest.raises(ValueError, match="CUMG2 is \"disordered\""):
        get_zpf_data(dbf, ['CU', 'MG', 'VA'], sorted(dbf.phases), datasets_db, {})


def test_zpf_data_with_phases_that_are_not_in_the_system_are_not_used(datasets_db):
    """ZPF datasets are only used if all their phases are in the system."""
    datasets_db.insert(CU_MG_DATASET_ZPF_WORKING)
    datasets_db.insert({"components": ["CU", "MG"], "phases": ["LAVES_C15", "LIQUID"], "conditions": {"P": 101325, "T": 1003}, "output": "ZPF", "reference": "bagnoud1978",
                        "values": [[["LAVES_C15", ["MG"], [0.31]], ["LIQUID", ["MG"], [0.44]]]]})
    zpf_data = get_zpf_data(Database(CU_MG_TDB), ['CU', 'MG', 'VA'], ['FCC_A1', 'LIQUID'], datasets_db, {})
    assert [data['dataset_reference'] for data in zpf_data] == ['Sahmen1908']


def test_non_equilibrium_thermochemcial_species(datasets_db):
    """Test species work for non-equilibrium thermochemical data."""

    datasets_db.insert(LI_SN_LIQUID_DATA)

    dbf = Database(LI_SN_TDB)
    phases = ['LIQUID']

    thermochemical_data = get_thermochemical_data(dbf, ['LI', 'SN'], phases, datasets_db)
    prob = calculate_non_equilibrium_thermochemical_probability(thermochemical_data, dbf)
    # Near zero error and non-zero error
    assert np.isclose(prob, (-7.13354663 + -22.43585011))


def test_equilibrium_thermochemcial_error_species(datasets_db):
    """Test species work for equilibrium thermochemical data."""

    datasets_db.insert(LI_SN_LIQUID_EQ_DATA)

    dbf = Database(LI_SN_TDB)
    phases = list(dbf.phases.keys())

    eqdata = get_equilibrium_thermochemical_data(dbf, ['LI', 'SN'], phases, datasets_db)
    # Thermo-Calc
    truth_values = np.array([0.0, -28133.588, -40049.995, 0.0])
    residuals, scales, _ = calc_prop_differences(eqdata[0], np.array([]))
    assert np.all(np.isclose(residuals, truth_values, atol=3e-5))


def test_equilibrium_thermochemical_error_unsupported_property(datasets_db):
    """Test that an equilibrium property that is not explictly supported will work."""
    # This test specifically tests Curie temperature
    datasets_db.insert(CR_NI_LIQUID_EQ_TC_DATA)
    EXPECTED_VALUES = np.array([374.6625, 0.0, 0.0])  # the TC should be 374.6625 in both cases, but "values" are [0 and 382.0214], so the differences should be flipped.

    dbf = Database(CR_NI_TDB)
    phases = list(dbf.phases.keys())

    eqdata = get_equilibrium_thermochemical_data(dbf, ['CR', 'NI'], phases, datasets_db)
    residuals, scales, _ = calc_prop_differences(eqdata[0], np.array([]))
    assert np.all(np.isclose(residuals, EXPECTED_VALUES, atol=1e-3))


def test_equilibrium_property_data_of_one_component(datasets_db):
    """Equilibrium property data of one component, which have no X conditions, are calculated."""
    # Enthalpy of liquid Cu from the SGTE unary data
    datasets_db.insert({"components": ["CU"], "phases": ["LIQUID"], "output": "HM", "conditions": {"P": 101325, "T": [1400.0, 1500.0]}, "values": [[[43885.0], [47023.0]]]})
    residual_func = EquilibriumPropertyResidual(Database(CU_MG_TDB), datasets_db, phase_models=None, symbols_to_fit=[])
    residuals, scales, _ = residual_func.get_residuals(np.asarray([]))
    assert np.allclose(residuals, 0.455, atol=1e-3)
    assert len(scales) == 2


def test_equilibrium_property_residuals_follow_the_shape_of_the_values(datasets_db):
    """Equilibrium property residuals follow the (len(P), len(T), len(X)) shape of the values."""
    # Liquid enthalpies of the Cu-Mg database at T = 1400 K and 1600 K, X(MG) = 0.2, 0.5 and 0.8
    datasets_db.insert({"components": ["CU", "MG"], "phases": ["LIQUID"], "output": "HM",
                        "conditions": {"P": 101325, "T": [1400, 1600], "X_MG": [0.2, 0.5, 0.8]},
                        "values": [[[38589.5, 35332.3, 37200.7], [44982.7, 41901.2, 43945.3]]]})
    residual_func = EquilibriumPropertyResidual(Database(CU_MG_TDB), datasets_db, phase_models=None, symbols_to_fit=[])
    residuals, _, _ = residual_func.get_residuals(np.asarray([]))
    assert np.allclose(residuals, 0, atol=0.1)


def test_equilibrium_property_residual_function(datasets_db):
    dbf = Database(CR_NI_TDB)
    datasets_db.insert(CR_NI_LIQUID_EQ_TC_DATA)

    residual_func = EquilibriumPropertyResidual(dbf, datasets_db, phase_models=None, symbols_to_fit=[])

    residuals, scales, _ = residual_func.get_residuals(np.asarray([]))
    assert len(residuals) == len(scales)
    assert np.allclose(residuals, [374.6625, 0.0, 0.0])
    # Regression test "truth" values - got values by running
    likelihood = residual_func.get_likelihood(np.asarray([]))
    assert np.isclose(likelihood, -70188.75126872442, rtol=1e-6)


def test_equilibrium_thermochemical_error_computes_correct_probability(datasets_db):
    """Integration test for equilibrium thermochemical error."""
    datasets_db.insert(CU_MG_EQ_HMR_LIQUID)
    dbf = Database(CU_MG_TDB)
    phases = list(dbf.phases.keys())

    # Test that errors update in response to changing parameters
    # no parameters
    eqdata = get_equilibrium_thermochemical_data(dbf, ['CU', 'MG'], phases, datasets_db)
    errors, scales, _ = calc_prop_differences(eqdata[0], np.array([]))
    expected_vals = [-31626.6*0.5*0.5]
    assert np.all(np.isclose(errors, expected_vals))

    # VV0017 (LIQUID, L0)
    eqdata = get_equilibrium_thermochemical_data(dbf, ['CU', 'MG'], phases, datasets_db, parameters={'VV0017': -31626.6})
    # unchanged, should be the same as before
    errors, scales, _ = calc_prop_differences(eqdata[0], np.array([-31626.6]))
    assert np.all(np.isclose(errors, [-31626.6*0.5*0.5]))
    # change to -40000
    errors, scales, _ = calc_prop_differences(eqdata[0], np.array([-40000], np.float64))
    assert np.all(np.isclose(errors, [-40000*0.5*0.5]))


def test_driving_force_miscibility_gap(datasets_db):
    datasets_db.insert(A_B_DATASET_ALPHA)
    dbf = Database(A_B_REGULAR_SOLUTION_TDB)
    parameters = {"L_ALPHA": 0}
    zpf_data = get_zpf_data(dbf, ["A", "B"], ["ALPHA"], datasets_db, parameters)

    # probability for zero error error with ZPF weight = 1000.0
    zero_error_prob = scipy.stats.norm(loc=0, scale=1000.0).logpdf(0.0)

    # Ideal solution case
    params = np.array([0.0])
    prob = calculate_zpf_error(zpf_data, parameters=params)
    assert np.isclose(prob, zero_error_prob)

    # Negative interaction case
    params = np.array([-10000.0])
    prob = calculate_zpf_error(zpf_data, parameters=params)
    assert np.isclose(prob, zero_error_prob)

    # Miscibility gap case
    params = np.array([10000.0])
    prob = calculate_zpf_error(zpf_data, parameters=params)
    # Remember these are log probabilities, so more negative means smaller probability and larger error
    assert prob < zero_error_prob


def test_setting_up_context_with_custom_models(datasets_db):
    phase_models = {
      "components": ["CU", "MG", "VA"],
      "phases": {
             "LIQUID" : {
                "sublattice_model": [["CU", "MG"]],
                "sublattice_site_ratios": [1],
                "model": "espei.utils.ErrorModel"
             },
             "FCC_A1": {
                "sublattice_model": [["CU", "MG"], ["VA"]],
                "sublattice_site_ratios": [1, 1]
             }
        }
    }

    dbf = Database(CU_MG_TDB)

    # Should work without error
    ctx = setup_context(dbf, datasets_db, phase_models=phase_models)

    # Once we have data, the ErrorModel should be built and raise
    for dataset in (CU_MG_DATASET_ZPF_ZERO_ERROR, CU_MG_EXP_ACTIVITY):
        datasets_db.truncate()
        datasets_db.insert(dataset)
        with pytest.raises(ModelTestException):
            ctx = setup_context(dbf, datasets_db, phase_models=phase_models)


def test_zpf_context_is_pickleable(datasets_db):
    """Test that the context for ZPF data is pickleable"""
    datasets_db.insert(CU_MG_DATASET_ZPF_ZERO_ERROR)
    dbf = Database(CU_MG_TDB)

    symbols_to_fit = database_symbols_to_fit(dbf)
    initial_guess = np.array([unpack_piecewise(dbf.symbols[s]) for s in symbols_to_fit])
    prior_dict = EmceeOptimizer.get_priors(None, symbols_to_fit, initial_guess)
    ctx = setup_context(dbf, datasets_db)
    ctx.update(prior_dict)

    ctx_pickle = pickle.dumps(ctx)
    ctx_unpickled = pickle.loads(ctx_pickle)

    regular_predict  = EmceeOptimizer.predict(initial_guess, **ctx)
    unpickle_predict = EmceeOptimizer.predict(initial_guess, **ctx_unpickled)
    assert np.isclose(regular_predict, unpickle_predict)


def test_activity_context_is_pickleable(datasets_db):
    """Test that the context for activity data is pickleable"""
    datasets_db.insert(CU_MG_EXP_ACTIVITY)
    dbf = Database(CU_MG_TDB)

    symbols_to_fit = database_symbols_to_fit(dbf)
    initial_guess = np.array([unpack_piecewise(dbf.symbols[s]) for s in symbols_to_fit])
    prior_dict = EmceeOptimizer.get_priors(None, symbols_to_fit, initial_guess)
    ctx = setup_context(dbf, datasets_db)
    ctx.update(prior_dict)

    ctx_pickle = pickle.dumps(ctx)
    ctx_unpickled = pickle.loads(ctx_pickle)

    regular_predict  = EmceeOptimizer.predict(initial_guess, **ctx)
    unpickle_predict = EmceeOptimizer.predict(initial_guess, **ctx_unpickled)
    assert np.isclose(regular_predict, unpickle_predict)


def test_non_equilibrium_thermochemical_context_is_pickleable(datasets_db):
    """Test that the context for non-equilibrium thermochemical data is pickleable"""
    datasets_db.insert(CU_MG_CPM_MIX_X_HCP_A3)
    datasets_db.insert(CU_MG_SM_MIX_T_X_FCC_A1)
    dbf = Database(CU_MG_TDB)

    symbols_to_fit = database_symbols_to_fit(dbf)
    initial_guess = np.array([unpack_piecewise(dbf.symbols[s]) for s in symbols_to_fit])
    prior_dict = EmceeOptimizer.get_priors(None, symbols_to_fit, initial_guess)
    ctx = setup_context(dbf, datasets_db)
    ctx.update(prior_dict)

    ctx_pickle = pickle.dumps(ctx)
    ctx_unpickled = pickle.loads(ctx_pickle)

    regular_predict  = EmceeOptimizer.predict(initial_guess, **ctx)
    unpickle_predict = EmceeOptimizer.predict(initial_guess, **ctx_unpickled)
    assert np.isclose(regular_predict, unpickle_predict)


def test_equilibrium_thermochemical_context_is_pickleable(datasets_db):
    """Test that the context for equilibrium thermochemical data is pickleable"""
    datasets_db.insert(CU_MG_EQ_HMR_LIQUID)
    dbf = Database(CU_MG_TDB)

    symbols_to_fit = database_symbols_to_fit(dbf)
    initial_guess = np.array([unpack_piecewise(dbf.symbols[s]) for s in symbols_to_fit])
    prior_dict = EmceeOptimizer.get_priors(None, symbols_to_fit, initial_guess)
    ctx = setup_context(dbf, datasets_db)
    ctx.update(prior_dict)

    ctx_pickle = pickle.dumps(ctx)
    ctx_unpickled = pickle.loads(ctx_pickle)

    regular_predict  = EmceeOptimizer.predict(initial_guess, **ctx)
    unpickle_predict = EmceeOptimizer.predict(initial_guess, **ctx_unpickled)
    assert np.isclose(regular_predict, unpickle_predict)


def test_zpf_error_for_prescribed_hyperplane_composition(datasets_db):
    """Test a dataset with __HYPERPLANE__ defined works"""
    datasets_db.insert(A_B_DATASET_ALPHA)
    dbf = Database(A_B_REGULAR_SOLUTION_TDB)  # Ideal solution case by default
    zpf_data = get_zpf_data(dbf, ["A", "B"], ["ALPHA"], datasets_db, {})
    driving_forces, weights = calculate_zpf_driving_forces(zpf_data)
    flat_driving_forces = np.asarray(driving_forces).flatten()
    assert len(flat_driving_forces) == 1
    assert np.isclose(flat_driving_forces[0], 0.0)


def test_zpf_error_hyperplane_with_null_phases(datasets_db):
    """Test typical use case of __HYPERPLANE__, where no phase compositions are defined."""
    datasets_db.insert(CU_MG_DATASET_ZPF_HYPERPLANE_TWOPHASE)
    dbf = Database(CU_MG_TDB)  # Ideal solution case by default
    zpf_data = get_zpf_data(dbf, ["CU", "MG"], list(dbf.phases.keys()), datasets_db, {})
    driving_forces, weights = calculate_zpf_driving_forces(zpf_data)
    flat_driving_forces = np.asarray(driving_forces).flatten()
    assert len(flat_driving_forces) == 2  # One for each vertex, HCP_A3 and CUMG2
    # HCP_A3 is stable at the hyperplane composition, so its largest driving force is zero
    assert np.allclose(flat_driving_forces, [0.0, -780.50836135], atol=1e-6)



def test_zpf_target_hyperplane_ignores_an_element_absent_from_a_vertex(datasets_db):
    """
    A vertex without an element tells nothing of the chemical potential of that element, so the target hyperplane takes
    it from the vertices that have it, and the driving forces are finite
    """
    datasets_db.insert({
        "components": ["A", "B", "C"], "phases": ["ALPHA", "BETA"], "output": "ZPF",
        "conditions": {"P": 101325, "T": [600]},
        "values": [[["ALPHA", ["B", "C"], [0.3, 0.0]], ["BETA", ["B", "C"], [0.6, 0.1]]]],
        "reference": "testing",
    })
    dbf = Database(A_B_C_TWO_PHASE_TDB)
    zpf_data = get_zpf_data(dbf, ["A", "B", "C"], ["ALPHA", "BETA"], datasets_db, {})
    driving_forces, weights = calculate_zpf_driving_forces(zpf_data)
    assert np.all(np.isfinite(np.asarray(driving_forces).flatten()))


def test_zpf_residual_of_a_tie_line_of_a_pure_element(datasets_db):
    """
    Mg is absent from a tie-line of pure Cu in Cu-Mg, so the liquid sets the target hyperplane, and the driving force of
    FCC is the Gibbs energy of melting of Cu, which the Cu-Mg mixing parameters do not change
    """
    datasets_db.insert({"components": ["CU", "MG"], "phases": ["FCC_A1", "LIQUID"], "output": "ZPF", "conditions": {"P": 101325, "T": 1300},
                        "values": [[["LIQUID", ["MG"], [0.0]], ["FCC_A1", ["MG"], [None]]]], "reference": "Cu melts at 1357.77 K in the Database"})
    dbf = Database(CU_MG_TDB)
    # L0 of LIQUID and FCC_A1
    symbols = ['VV0017', 'VV0003']
    residual_func = ZPFResidual(dbf, datasets_db, phase_models=None, symbols_to_fit=symbols)
    residuals = residual_func.get_residuals(np.array([unpack_piecewise(dbf.symbols[s]) for s in symbols]), jacobian=True)
    T = 1300
    # GLIQCU - GHSERCU
    melting = 12964.735 - 9.511904*T - 5.8489E-21*T**7
    np.testing.assert_allclose(residuals.residuals, [0, melting], atol=1e-6)
    np.testing.assert_allclose(residuals.jacobian, 0, atol=1e-9)


@pytest.mark.parametrize('output', ['SM_MIX', 'SM_FORM'])
def test_fixed_configuration_residual_excludes_contributions_from_formation_properties(datasets_db, output):
    """Excluded model contributions are removed from _FORM properties, not only from their reference states"""
    datasets_db.insert({**A_B_DATASET_SM_FORM_ALPHA_EXCLUDED_IDMIX, 'output': output})
    dbf = Database(A_B_REGULAR_SOLUTION_TDB)
    residual_func = FixedConfigurationPropertyResidual(dbf, datasets_db, phase_models=None, symbols_to_fit=[])
    residuals, _, _ = residual_func.get_residuals(np.asarray([]))
    # an ideal solution without ideal mixing has no entropy of mixing or of formation
    assert np.allclose(residuals, [0.0], atol=1e-8)


@pytest.mark.parametrize('residual_class, dataset', [
    (ZPFResidual, A_B_DATASET_ZPF_ALPHA_BETA),
    (EquilibriumPropertyResidual, A_B_DATASET_HM_ALPHA),
], ids=['ZPF', 'EquilibriumProperty'])
def test_residual_parameters_follow_the_order_of_symbols_to_fit(datasets_db, residual_class, dataset):
    """The same parameter values give the same likelihood whatever the order of symbols_to_fit"""
    datasets_db.insert(dataset)
    dbf = Database(A_B_C_TWO_PHASE_TDB)
    values = {'VV0000': -12000.0, 'VV0001': -2000.0}
    likelihoods = []
    for symbols in (['VV0000', 'VV0001'], ['VV0001', 'VV0000']):
        residual_func = residual_class(dbf, datasets_db, phase_models=None, symbols_to_fit=symbols)
        likelihoods.append(residual_func.get_likelihood(np.array([values[s] for s in symbols])))
    assert np.isfinite(likelihoods[0])
    assert np.isclose(likelihoods[1], likelihoods[0], rtol=1e-12)


@pytest.mark.xfail(Version(pycalphad.__version__) <= Version('0.12.0'), strict=True,
                   reason='pycalphad 0.12.0 and earlier take parameters of a disordered phase from the Database')
def test_ordered_phase_residuals_follow_parameters_of_its_disordered_phase(datasets_db):
    """Fitted parameters of BCC_A2 enter the residuals of B2_BCC, which includes BCC_A2 as its disordered part"""
    datasets_db.insert(AL_FE_DATASET_HM_MIX_B2_BCC)
    dbf = Database(AL_FE_B2_TDB)
    residual_func = FixedConfigurationPropertyResidual(dbf, datasets_db, phase_models=None, symbols_to_fit=['VV0000', 'VV0001'])
    # neither is the Database value
    residuals, _, jacobian = residual_func.get_residuals(np.array([-100000.0, -12000.0]), jacobian=True)
    # HM_MIX = L0 (x_AL x_FE - sum of endmember x_AL x_FE weighted by their site fraction products) + VV0001 (antisite terms)
    # = L0 (0.25 - 0.82*0.25) + VV0001 (-0.09), plus magnetic terms independent of L0 and VV0001
    np.testing.assert_allclose(jacobian, [[0.045, -0.09]], rtol=1e-10)
    np.testing.assert_allclose(residuals, [-3094.76589603], rtol=1e-8)
