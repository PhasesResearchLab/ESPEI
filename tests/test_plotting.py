"""
Tests for plotting functions.

Mostly integration tests that don't validate the plots themselves, but rather that the
internal usage and matplotlib usage is correct.
"""
import re
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pytest
from pycalphad import Database, variables as v

from espei.plot import dataplot, plot_endmember, plot_interaction

from .fixtures import datasets_db
from .testing_data import *

def test_dataplot_runs(datasets_db):
    """Test that dataplot runs without an error."""

    datasets_db.insert(CU_MG_DATASET_ZPF_ZERO_ERROR)  # Full tie-line
    datasets_db.insert(CU_MG_DATASET_ZPF_WORKING)  # Half tie-line

    comps = ['CU', 'MG', 'VA']
    phases = ['CUMG2', 'FCC_A1', 'HCP_A3', 'LAVES_C15', 'LIQUID']
    conds = {v.P: 101325, v.T: (300, 2000, 10), v.X('MG'): (0, 1, 0.01)}
    fig = plt.figure()
    dataplot(comps, phases, conds, datasets_db)
    # fig.savefig('test_dataplot_runs-figure.png')
    plt.close(fig)


def test_dataplot_runs_without_reference(datasets_db):
    """dataplot plots ZPF data without a reference (gh-269)."""
    datasets_db.insert({k: x for k, x in CU_MG_DATASET_ZPF_WORKING.items() if k != "reference"})
    fig = plt.figure()
    dataplot(['CU', 'MG', 'VA'], ['FCC_A1', 'LIQUID'], {v.P: 101325, v.T: (300, 2000, 10), v.X('MG'): (0, 1, 0.01)}, datasets_db)
    plt.close(fig)


def test_dataplot_runs_ternary_isothermal(datasets_db):
    """Test that dataplot runs without an error for a ternary isothermal case."""

    datasets_db.insert(A_B_C_DATASET_TERNARY_PHASE_EQUILIBRIA)

    comps = ['A', 'B', 'C', 'VA']
    phases = ['PHASE_1', 'PHASE_2']
    conds = {v.P: 101325, v.T: 300.0, v.X('B'): (0, 1, 0.01), v.X('C'): (0, 1, 0.01)}
    fig = plt.figure()
    dataplot(comps, phases, conds, datasets_db)
    # fig.savefig('test_dataplot_runs-figure.png')
    plt.close(fig)


def test_comprehensive_binary_dataplot_test(datasets_db):
    """Test that dataplot runs for a large variety of cases."""
    datasets_db.insert_multiple([
        {"reference": "One-phase", "comment": "", "components": ["A", "B"], "phases": ["ALPHA"], "conditions": {"P": 101325,"T": 300}, "output": "ZPF", "values": [[["ALPHA", ["B"], [0.5]]]]},
        {"reference": "One-phase w/ HYPERPLANE", "comment": "", "components": ["A", "B"], "phases": ["ALPHA"], "conditions": {"P": 101325,"T": 400}, "output": "ZPF", "values": [[["__HYPERPLANE__", ["B"], [0.5]], ["ALPHA", ["B"], [0.5]]]]},
        {"reference": "One-phase (null) w/ HYPERPLANE", "comment": "", "components": ["A", "B"], "phases": ["ALPHA"], "conditions": {"P": 101325,"T": 500}, "output": "ZPF", "values": [[["__HYPERPLANE__", ["B"], [0.5]], ["ALPHA", ["B"], [None]]]]},
        {"reference": "Two-phase", "comment": "", "components": ["A", "B"], "phases": ["ALPHA", "BETA"], "conditions": {"P": 101325,"T": 600}, "output": "ZPF", "values": [[["ALPHA", ["B"], [0.25]], ["BETA", ["B"], [0.75]]]]},
        {"reference": "Two-phase (1 null)", "comment": "", "components": ["A", "B"], "phases": ["ALPHA", "BETA"], "conditions": {"P": 101325,"T": 700}, "output": "ZPF", "values": [[["ALPHA", ["B"], [None]], ["BETA", ["B"], [0.75]]]]},
        {"reference": "Two-phase w/ HYPERPLANE", "comment": "", "components": ["A", "B"], "phases": ["ALPHA", "BETA"], "conditions": {"P": 101325,"T": 800}, "output": "ZPF", "values": [[["__HYPERPLANE__", ["B"], [0.5]], ["ALPHA", ["B"], [0.25]], ["BETA", ["B"], [0.75]]]]},
        {"reference": "Two-phase (1 null) w/ HYPERPLANE", "comment": "", "components": ["A", "B"], "phases": ["ALPHA", "BETA"], "conditions": {"P": 101325,"T": 900}, "output": "ZPF", "values": [[["__HYPERPLANE__", ["B"], [0.5]], ["ALPHA", ["B"], [None]], ["BETA", ["B"], [0.75]]]]},
        {"reference": "Two-phase (2 null) w/ HYPERPLANE", "comment": "", "components": ["A", "B"], "phases": ["ALPHA", "BETA"], "conditions": {"P": 101325,"T": 1000}, "output": "ZPF", "values": [[["__HYPERPLANE__", ["B"], [0.5]], ["ALPHA", ["B"], [None]], ["BETA", ["B"], [None]]]]},
        {"reference": "Three-phase", "comment": "", "components": ["A", "B"], "phases": ["ALPHA", "BETA", "GAMMA"], "conditions": {"P": 101325,"T": 1100}, "output": "ZPF", "values": [[["ALPHA", ["B"], [0.25]], ["BETA", ["B"], [0.625]], ["GAMMA", ["B"], [0.75]]]]},
        {"reference": "Three-phase (1 null)", "comment": "", "components": ["A", "B"], "phases": ["ALPHA", "BETA", "GAMMA"], "conditions": {"P": 101325,"T": 1100}, "output": "ZPF", "values": [[["ALPHA", ["B"], [None]], ["BETA", ["B"], [0.625]], ["GAMMA", ["B"], [0.75]]]]},
        {"reference": "Three-phase (2 null)", "comment": "", "components": ["A", "B"], "phases": ["ALPHA", "BETA", "GAMMA"], "conditions": {"P": 101325,"T": 1200}, "output": "ZPF", "values": [[["ALPHA", ["B"], [None]], ["BETA", ["B"], [None]], ["GAMMA", ["B"], [0.75]]]]},
        {"reference": "Three-phase w/ HYPERPLANE", "comment": "", "components": ["A", "B"], "phases": ["ALPHA", "BETA", "GAMMA"], "conditions": {"P": 101325,"T": 1300}, "output": "ZPF", "values": [[["__HYPERPLANE__", ["B"], [0.5]], ["ALPHA", ["B"], [0.25]], ["BETA", ["B"], [0.625]], ["GAMMA", ["B"], [0.75]]]]},
        {"reference": "Three-phase (1 null) w/ HYPERPLANE", "comment": "", "components": ["A", "B"], "phases": ["ALPHA", "BETA", "GAMMA"], "conditions": {"P": 101325,"T": 1400}, "output": "ZPF", "values": [[["__HYPERPLANE__", ["B"], [0.5]], ["ALPHA", ["B"], [None]], ["BETA", ["B"], [0.625]], ["GAMMA", ["B"], [0.75]]]]},
        {"reference": "Three-phase (2 null) w/ HYPERPLANE", "comment": "", "components": ["A", "B"], "phases": ["ALPHA", "BETA", "GAMMA"], "conditions": {"P": 101325,"T": 1500}, "output": "ZPF", "values": [[["__HYPERPLANE__", ["B"], [0.5]], ["ALPHA", ["B"], [None]], ["BETA", ["B"], [None]], ["GAMMA", ["B"], [0.75]]]]},
        {"reference": "Three-phase (3 null) w/ HYPERPLANE", "comment": "", "components": ["A", "B"], "phases": ["ALPHA", "BETA", "GAMMA"], "conditions": {"P": 101325,"T": 1600}, "output": "ZPF", "values": [[["__HYPERPLANE__", ["B"], [0.5]], ["ALPHA", ["B"], [None]], ["BETA", ["B"], [None]], ["GAMMA", ["B"], [None]]]]},
    ])

    comps = ["A", "B"]
    phases = ["ALPHA", "BETA", "GAMMA"]
    conds = {v.P: 101325, v.T: (200, 1700, 10), v.X('B'): (0, 1, 0.01)}
    fig, ax = plt.subplots()
    dataplot(comps, phases, conds, datasets_db, ax=ax)
    # fig.savefig('test_comprehensive_binary_dataplot_test.png', bbox_inches="tight")
    plt.close(fig)


def test_comprehensive_ternary_dataplot_test(datasets_db):
    """Test that dataplot runs for a large variety of cases."""
    datasets_db.insert_multiple([
        {"reference": "One-phase", "comment": "", "components": ["A", "B", "C"], "phases": ["ALPHA"], "conditions": {"P": 101325,"T": 1000}, "output": "ZPF", "values": [[["ALPHA", ["B", "C"], [0.05, 0.05]]]]},
        {"reference": "One-phase w/ HYPERPLANE", "comment": "", "components": ["A", "B", "C"], "phases": ["ALPHA"], "conditions": {"P": 101325,"T": 1000}, "output": "ZPF", "values": [[["__HYPERPLANE__", ["B", "C"], [0.10, 0.05]], ["ALPHA", ["B", "C"], [0.10, 0.05]]]]},
        {"reference": "One-phase (null) w/ HYPERPLANE", "comment": "", "components": ["A", "B", "C"], "phases": ["ALPHA"], "conditions": {"P": 101325,"T": 1000}, "output": "ZPF", "values": [[["__HYPERPLANE__", ["B", "C"], [0.05, 0.10]], ["ALPHA", ["B", "C"], [None, None]]]]},

        {"reference": "Two-phase", "comment": "", "components": ["A", "B", "C"], "phases": ["ALPHA", "BETA"], "conditions": {"P": 101325,"T": 1000}, "output": "ZPF", "values": [[["ALPHA", ["B", "C"], [0.30, 0.05]], ["BETA", ["B", "C"], [0.60, 0.05]]]]},
        {"reference": "Two-phase (1 null)", "comment": "", "components": ["A", "B", "C"], "phases": ["ALPHA", "BETA"], "conditions": {"P": 101325,"T": 1000}, "output": "ZPF", "values": [[["ALPHA", ["B", "C"], [None, None]], ["BETA", ["B", "C"], [0.40, 0.10]]]]},
        {"reference": "Two-phase w/ HYPERPLANE", "comment": "", "components": ["A", "B", "C"], "phases": ["ALPHA", "BETA"], "conditions": {"P": 101325,"T": 1000}, "output": "ZPF", "values": [[["__HYPERPLANE__", ["B", "C"], [0.4, 0.15]], ["ALPHA", ["B", "C"], [0.10, 0.15]], ["BETA", ["B", "C"], [0.70, 0.15]]]]},
        {"reference": "Two-phase (1 null) w/ HYPERPLANE", "comment": "", "components": ["A", "B", "C"], "phases": ["ALPHA", "BETA"], "conditions": {"P": 101325,"T": 1000}, "output": "ZPF", "values": [[["__HYPERPLANE__", ["B", "C"], [0.35, 0.20]], ["ALPHA", ["B", "C"], [None, None]], ["BETA", ["B", "C"], [0.5, 0.20]]]]},
        {"reference": "Two-phase (2 null) w/ HYPERPLANE", "comment": "", "components": ["A", "B", "C"], "phases": ["ALPHA", "BETA"], "conditions": {"P": 101325,"T": 1000}, "output": "ZPF", "values": [[["__HYPERPLANE__", ["B", "C"], [0.3, 0.25]], ["ALPHA", ["B", "C"], [None, None]], ["BETA", ["B", "C"], [None, None]]]]},

        {"reference": "Three-phase", "comment": "", "components": ["A", "B", "C"], "phases": ["ALPHA", "BETA", "GAMMA"], "conditions": {"P": 101325,"T": 1000}, "output": "ZPF", "values": [[["ALPHA", ["B", "C"], [0.2, 0.40]], ["BETA", ["B", "C"], [0.5, 0.40]], ["GAMMA", ["B", "C"], [0.275, 0.45]]]]},
        {"reference": "Three-phase (1 null)", "comment": "Doesn't plot", "components": ["A", "B", "C"], "phases": ["ALPHA", "BETA", "GAMMA"], "conditions": {"P": 101325,"T": 1000}, "output": "ZPF", "values": [[["ALPHA", ["B", "C"], [None, None]], ["BETA", ["B", "C"], [0.1, 0.45]], ["GAMMA", ["B", "C"], [0.3, 0.45]]]]},
        {"reference": "Three-phase (2 null)", "comment": "Doesn't plot", "components": ["A", "B", "C"], "phases": ["ALPHA", "BETA", "GAMMA"], "conditions": {"P": 101325,"T": 1000}, "output": "ZPF", "values": [[["ALPHA", ["B", "C"], [None, None]], ["BETA", ["B", "C"], [None, None]], ["GAMMA", ["B", "C"], [0.40, 0.50]]]]},
        {"reference": "Three-phase w/ HYPERPLANE", "comment": "", "components": ["A", "B", "C"], "phases": ["ALPHA", "BETA", "GAMMA"], "conditions": {"P": 101325,"T": 1000}, "output": "ZPF", "values": [[["__HYPERPLANE__", ["B", "C"], [0.10, 0.775]], ["ALPHA", ["B", "C"], [0.05, 0.75]], ["BETA", ["B", "C"], [0.15, 0.75]], ["GAMMA", ["B", "C"], [0.10, 0.80]]]]},
        {"reference": "Three-phase (1 null) w/ HYPERPLANE", "comment": "Doesn't plot", "components": ["A", "B", "C"], "phases": ["ALPHA", "BETA", "GAMMA"], "conditions": {"P": 101325,"T": 1000}, "output": "ZPF", "values": [[["__HYPERPLANE__", ["B", "C"], [0.5, 0.80]], ["ALPHA", ["B", "C"], [None, None]], ["BETA", ["B", "C"], [0.10, 0.80]], ["GAMMA", ["B", "C"], [0.15, 0.80]]]]},
        {"reference": "Three-phase (2 null) w/ HYPERPLANE", "comment": "Doesn't plot", "components": ["A", "B", "C"], "phases": ["ALPHA", "BETA", "GAMMA"], "conditions": {"P": 101325,"T": 1000}, "output": "ZPF", "values": [[["__HYPERPLANE__", ["B", "C"], [0.05, 0.85]], ["ALPHA", ["B", "C"], [None, None]], ["BETA", ["B", "C"], [None, None]], ["GAMMA", ["B", "C"], [0.10, 0.85]]]]},
        {"reference": "Three-phase (3 null) w/ HYPERPLANE", "comment": "Doesn't plot", "components": ["A", "B", "C"], "phases": ["ALPHA", "BETA", "GAMMA"], "conditions": {"P": 101325,"T": 1000}, "output": "ZPF", "values": [[["__HYPERPLANE__", ["B", "C"], [0.05, 0.90]], ["ALPHA", ["B", "C"], [None, None]], ["BETA", ["B", "C"], [None, None]], ["GAMMA", ["B", "C"], [None, None]]]]},
    ])

    comps = ["A", "B", "C"]
    phases = ["ALPHA", "BETA", "GAMMA"]
    conds = {v.P: 101325, v.T: 1000, v.X('B'): (0, 1, 0.01), v.X('C'): (0, 1, 0.01)}
    fig, ax = plt.subplots(subplot_kw=dict(projection="triangular"))
    dataplot(comps, phases, conds, datasets_db, ax=ax)
    # fig.savefig('test_comprehensive_ternary_dataplot_test.png', bbox_inches="tight")
    plt.close(fig)


def test_plot_interaction_runs(datasets_db):
    """Test that plot_interaction runs without an error."""
    dbf = Database(CU_MG_TDB)
    comps = ['CU', 'MG', 'VA']
    config = (('CU', 'MG'), ('VA',))

    # Plot HM_MIX without datasets
    fig = plt.figure()  # explictly do NOT pass axes to make sure they are created
    ax = plot_interaction(dbf, comps, 'FCC_A1', config, 'HM_MIX')
    # fig.savefig('test_plot_interaction_runs-figure-HM_MIX-no_datasets.png')
    plt.close(fig)

    # HM_MIX with a dataset
    datasets_db.insert(CU_MG_HM_MIX_SINGLE_FCC_A1)
    fig = plt.figure()
    ax = fig.add_subplot()
    plot_interaction(dbf, comps, 'FCC_A1', config, 'HM_MIX', datasets_db, ax=ax)
    # fig.savefig('test_plot_interaction_runs-figure-HM_MIX.png')
    plt.close(fig)

    # Plot SM_MIX where the datasets have no data
    fig = plt.figure()
    ax = fig.add_subplot()
    plot_interaction(dbf, comps, 'FCC_A1', config, 'SM_MIX', datasets_db, ax=ax)
    # fig.savefig('test_plot_interaction_runs-figure-SM_MIX.png')
    plt.close(fig)


def test_plot_endmember_runs(datasets_db):
    """Test that plot_endmember runs without an error."""
    dbf = Database(CU_MG_TDB)
    comps = ['CU', 'MG', 'VA']
    config = (('CU',), ('MG',))

    endmember_dataset = {
        "components": ["CU", "MG", "VA"],
        "phases": ["CUMG2"],
        "solver": {
            "sublattice_site_ratios": [1, 2],
            "sublattice_configurations": [["CU", "MG"]],
            "mode": "manual"
        },
        "conditions": {"P": 101325, "T": [300, 400]},
        "output": "HM_FORM",
        "values":   [[[-10000], [-11000]]], "reference": "FAKE DATA",
    }
    datasets_db.insert(endmember_dataset)

    fig = plt.figure()  # explictly do NOT pass axes to make sure they are created
    ax = plot_endmember(dbf, comps, 'CUMG2', config, 'HM_FORM', datasets_db)
    # fig.savefig('test_plot_endmember_runs-figure-HM_FORM.png')
    plt.close(fig)



def test_plot_endmember_with_sublattices_of_one_species_given_as_the_species():
    """Configurations with sublattices of one species given as the species are deprecated, and plot the same."""
    dbf = Database(CU_MG_TDB)
    fig, ax = plt.subplots()
    with pytest.warns(DeprecationWarning, match=re.escape("(('CU',), ('MG',))")):
        plot_endmember(dbf, ['CU', 'MG', 'VA'], 'CUMG2', ('CU', 'MG'), 'HM_FORM', ax=ax)
    plot_endmember(dbf, ['CU', 'MG', 'VA'], 'CUMG2', (('CU',), ('MG',)), 'HM_FORM', ax=ax)
    deprecated, current = ax.lines
    plt.close(fig)
    assert np.array_equal(deprecated.get_xydata(), current.get_xydata())



def test_plot_interaction_on_several_sublattices_plots_the_disordered_configurations():
    """plot_interaction of an interaction on several sublattices plots the configurations with the same site fractions on each."""
    fig, ax = plt.subplots()
    plot_interaction(Database(CU_MG_TDB), ['CU', 'MG', 'VA'], 'LAVES_C15', (('CU', 'MG'), ('CU', 'MG')), 'SM_MIX', ax=ax)
    curve, = ax.lines
    plt.close(fig)
    # Ideal mixing on every site, as LAVES_C15 has no excess entropy
    assert np.isclose(np.interp(0.5, curve.get_xdata(), curve.get_ydata()), 8.314462618 * np.log(2), atol=1e-3)



def test_plot_interaction_plots_data_at_several_temperatures(datasets_db):
    """plot_interaction plots the data of every temperature, also below 298.15 K (gh-64)."""
    # Enthalpy of L0(FCC_A1, CU,MG:VA) = -22279.28 + 5.868*T (pycalphad's cumg.tdb)
    datasets_db.insert({"components": ["CU", "MG", "VA"], "phases": ["FCC_A1"], "output": "HM_MIX", "conditions": {"P": 101325, "T": [200, 600]},
                        "solver": {"sublattice_site_ratios": [1, 1], "sublattice_configurations": [[["CU", "MG"], ["VA"]]] * 2, "sublattice_occupancies": [[[0.9, 0.1], [1.0]], [[0.75, 0.25], [1.0]]]},
                        "values": [[[-2005.14, -4177.37]] * 2]})
    fig, ax = plt.subplots()
    plot_interaction(Database(CU_MG_TDB), ['CU', 'MG', 'VA'], 'FCC_A1', (('CU', 'MG'), ('VA',)), 'HM_MIX', datasets_db, ax=ax)
    curve, data = ax.lines
    plt.close(fig)
    assert np.allclose(data.get_xydata(), [[0.1, -2005.14], [0.25, -4177.37]] * 2)

@pytest.mark.parametrize("tdb, comps, phase_name, configuration", [
    pytest.param(CU_MG_TDB, ['CU', 'MG', 'VA'], 'CUMG2', (('CU',), ('MG',)), id="endmember"),
    pytest.param(CR_FE_NI_TDB, ['CR', 'FE', 'NI', 'VA'], 'BCC_A2', (('CR', 'FE', 'NI'), ('VA',)), id="ternary interaction"),
])
def test_plot_interaction_of_configurations_that_are_not_binary_interactions_raises(tdb, comps, phase_name, configuration):
    """plot_interaction raises for configurations that are not binary interactions."""
    with pytest.raises(ValueError, match="plots binary interactions"):
        plot_interaction(Database(tdb), comps, phase_name, configuration, 'HM_MIX')

def _residual(dbf, datasets_db):
    from espei.error_functions.non_equilibrium_thermochemical_error import FixedConfigurationPropertyResidual
    residuals, _, _ = FixedConfigurationPropertyResidual(dbf, datasets_db, phase_models=None, symbols_to_fit=[]).get_residuals(np.asarray([]))
    return np.asarray(residuals)


def test_plot_interaction_shifts_data_to_all_the_physics_of_the_model(datasets_db):
    """plot_interaction plots SM_MIX data without ideal mixing with the ideal entropy of mixing added back"""
    dbf = Database(CU_MG_TDB)
    datasets_db.insert({
        "components": ["CU", "MG", "VA"], "phases": ["FCC_A1"], "output": "SM_MIX", "reference": "testing",
        "solver": {"mode": "manual", "sublattice_site_ratios": [1, 1], "sublattice_configurations": [[["CU", "MG"], "VA"]], "sublattice_occupancies": [[[2/3, 1/3], 1.0]]},
        "conditions": {"P": 101325, "T": 298.15}, "values": [[[-2000.0]]], "excluded_model_contributions": ["idmix"],
    })
    fig, ax = plt.subplots()
    plot_interaction(dbf, ["CU", "MG", "VA"], "FCC_A1", (("CU", "MG"), ("VA",)), "SM_MIX", datasets_db, ax=ax)
    curve, data = ax.lines
    plt.close(fig)
    assert np.isclose(data.get_xdata()[0], 1/3)
    assert np.isclose(data.get_ydata()[0], -2000.0 - 8.314462618 * (1/3*np.log(1/3) + 2/3*np.log(2/3)))
    # at the temperature of the curve, the curve minus the plotted data is the MCMC residual
    assert np.allclose(np.interp(1/3, curve.get_xdata(), curve.get_ydata()) - data.get_ydata()[0], _residual(dbf, datasets_db))
