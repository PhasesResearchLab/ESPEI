"""
Test the residual Jacobian at a least-squares fit, the propagation of the covariance to phase boundaries, and the
information of data.
"""
import numpy as np
import pytest
from pycalphad import Database, variables as v
from pycalphad.mapping import IsoplethStrategy, LiquidusStrategy, TielineStrategy

from espei.optimizers.opt_least_squares import LeastSquaresOptimizer
from espei.uncertainty import (dataset_residuals, expected_information_gain, laplace_covariance, phase_boundaries,
                               phase_nodes, residual_jacobian)
from espei.utils import unpack_piecewise

from .fixtures import datasets_db
from .testing_data import *

# LIQUID, FCC_A1, LAVES_C15, and CUMG2, which is not in the mapped phase diagram
CU_MG_SYMBOLS = ['VV0017', 'VV0003', 'VV0008', 'VV0000']


def _cu_mg_strategy():
    """The Cu-rich side of Cu-Mg, from the FCC_A1 liquidus to the eutectic of LIQUID, FCC_A1, and LAVES_C15, not mapped yet."""
    dbf = Database(CU_MG_TDB)
    parameters = {s: unpack_piecewise(dbf.symbols[s]) for s in CU_MG_SYMBOLS}
    return TielineStrategy(dbf, ['CU', 'MG', 'VA'], ['LIQUID', 'FCC_A1', 'LAVES_C15'],
                           {v.N: 1, v.P: 101325, v.T: (1050, 1350, 10), v.X('MG'): (0, 0.3, 0.01)}, parameters=parameters)


def test_least_squares_fit_stops_at_the_maximum_likelihood(datasets_db):
    """LeastSquaresOptimizer stops where the Newton step of the residual Jacobian is zero, with the Jacobian
    columns in the order of the parameters, and the residuals of the datasets one at a time are the residuals of all
    the data"""
    for dataset in (CU_MG_DATASET_ZPF_WORKING, CU_MG_EXP_ACTIVITY):
        datasets_db.insert(dataset)
    # L0 and L1 of LIQUID, not in the sorted order of the residual functions
    symbols = ['VV0017', 'VV0016']
    fit_dbf = LeastSquaresOptimizer(Database(CU_MG_TDB)).fit(symbols, datasets_db)
    parameters = {s: fit_dbf.symbols[s] for s in symbols}
    residuals = residual_jacobian(fit_dbf, datasets_db, parameters)
    r, jacobian = residuals.residuals / residuals.scales, residuals.jacobian / residuals.scales[:, None]
    covariance = laplace_covariance(residuals)
    np.testing.assert_allclose(covariance @ jacobian.T @ jacobian, np.eye(len(symbols)), atol=1e-9)
    # in standard deviations of the parameters, to the default convergence tolerance of SciPy's least_squares
    np.testing.assert_allclose(covariance @ jacobian.T @ r / np.sqrt(np.diag(covariance)), 0, atol=1e-4)
    parts = dataset_residuals(fit_dbf, datasets_db, parameters)
    assert sum(np.sum((p.residuals / p.scales)**2) for _, p in parts) == pytest.approx(np.sum(r**2), rel=1e-12)


def test_laplace_covariance_adds_the_information_of_normal_priors(datasets_db):
    """For L = 4 HM_MIX(x_B = 0.5), the variance of L is the inverse of the sum of the Fisher information of the datum
    and of a normal prior, and a flat prior adds no information"""
    datasets_db.insert({**A_B_DATASET_HM_MIX_ALPHA, 'values': [[[500.0]]]})
    residuals = residual_jacobian(Database(A_B_REGULAR_SOLUTION_TDB), datasets_db, {'L_ALPHA': 1600.0})
    np.testing.assert_allclose(laplace_covariance(residuals, [4000.0]), [[1 / (1 / 2000**2 + 1 / 4000**2)]])
    np.testing.assert_allclose(laplace_covariance(residuals, [np.inf]), [[2000.0**2]])


def test_expected_information_gain_of_repeated_measurements():
    """Two measurements of a quantity give the information of one measurement with half the variance"""
    covariance = np.array([[4.0, -1.5], [-1.5, 1.0]])
    row = np.array([0.3, 2.0])
    assert expected_information_gain(row, covariance) == pytest.approx(0.5 * np.log(1 + row @ covariance @ row))
    assert expected_information_gain([row, row], covariance) == pytest.approx(expected_information_gain(np.sqrt(2) * row, covariance))


def test_binary_phase_boundaries_and_invariant_match_central_differences():
    """The temperature and the liquid composition of the eutectic, the FCC_A1 liquidus temperature at fixed liquid
    composition, and the liquid composition at fixed temperature match central differences of the Cu-Mg phase diagram"""
    strategy = _cu_mg_strategy()
    (eutectic,) = phase_nodes(strategy, CU_MG_SYMBOLS)
    assert sorted(eutectic.phases) == ['FCC_A1', 'LAVES_C15', 'LIQUID']
    # every phase of an invariant reaction is at the temperature of the reaction and moves with it
    np.testing.assert_allclose(eutectic.y, 1116.2307, rtol=1e-6)
    np.testing.assert_allclose(eutectic.jacobian[:, 1], [[1.146098877e-02, -3.60587356e-04, -1.36658844e-02, 0]] * 3, rtol=1e-6)
    np.testing.assert_allclose(eutectic.jacobian[eutectic.phases.index('LIQUID'), 0], [-3.819662945e-06, -2.988641091e-07, 6.729015536e-06, 0], rtol=1e-6)
    (liquidus,) = [bd for bd in phase_boundaries(strategy, CU_MG_SYMBOLS) if (bd.free_phases, bd.fixed_phases) == (['LIQUID'], ['FCC_A1'])]
    order = np.argsort(liquidus.x)
    # 1308.4 K at X(LIQUID,MG) = 0.05, interpolated between the mapped points
    dy = [np.interp(0.05, liquidus.x[order], liquidus.dy[order, k]) for k in range(len(CU_MG_SYMBOLS))]
    np.testing.assert_allclose(dy, [4.964618373e-04, -2.744572406e-04, 0, 0], rtol=1e-2)
    # moving the boundary at fixed temperature or at fixed composition is the same motion of the boundary
    slope = np.gradient(liquidus.x, liquidus.y)
    np.testing.assert_allclose(liquidus.dx[5:-5, :2], -slope[5:-5, None] * liquidus.dy[5:-5, :2], rtol=2e-2)


# LIQUID Cu-Mg L0, LAVES_C15 CU:MG G, and LIQUID Cu-Mg-Ni L0
CU_MG_NI_SYMBOLS = ['VV0023', 'VV0010', 'VV0033']


def _cu_mg_ni_strategy(strategy_class, phases, conditions):
    dbf = Database(CU_MG_NI_TDB)
    parameters = {s: unpack_piecewise(dbf.symbols[s]) for s in CU_MG_NI_SYMBOLS}
    return strategy_class(dbf, ['CU', 'MG', 'NI', 'VA'], phases, {v.N: 1, v.P: 101325, **conditions}, parameters=parameters)


def _boundary(boundaries, fixed_phases, free_phases, coordinate, value):
    """The boundary with these phases whose coordinate 'x' or 'y' spans value."""
    (boundary,) = [bd for bd in boundaries if (sorted(bd.fixed_phases), bd.free_phases) == (sorted(fixed_phases), free_phases)
                   and getattr(bd, coordinate).min() < value < getattr(bd, coordinate).max()]
    return boundary


def test_isopleth_boundary_and_node_match_central_differences():
    """On the Cu-Mg-Ni isopleth at X(NI) = 0.05, the C15 liquidus temperature at fixed X(MG) and the point where the
    C15 and FCC_A1 liquidus lines cross match central differences of the mapped isopleth"""
    strategy = _cu_mg_ni_strategy(IsoplethStrategy, ['LIQUID', 'FCC_A1', 'LAVES_C15'], {v.X('NI'): 0.05, v.X('MG'): (0.15, 0.25, 0.01), v.T: (900, 1100, 10)})
    liquidus = _boundary(phase_boundaries(strategy, CU_MG_NI_SYMBOLS), ['LAVES_C15'], ['LIQUID'], 'x', 0.23)
    order = np.argsort(liquidus.x)
    # 1005.7 K at X(MG) = 0.23, interpolated between the mapped points
    dy = [np.interp(0.23, liquidus.x[order], liquidus.dy[order, k]) for k in range(len(CU_MG_NI_SYMBOLS))]
    np.testing.assert_allclose(dy, [0.016584164, -0.02424348, 0.000140797], rtol=1e-2)
    (node,) = phase_nodes(strategy, CU_MG_NI_SYMBOLS)
    assert sorted(node.phases) == ['FCC_A1', 'LAVES_C15', 'LIQUID']
    np.testing.assert_allclose([node.x, node.y], [[0.2019605871], [955.6637737]], rtol=1e-6)
    np.testing.assert_allclose(node.jacobian, [[[-2.486069410e-06, 4.733347354e-06, -6.421468920e-08],
                                                [1.172615252e-02, -1.433979429e-02, 5.311610397e-05]]], rtol=1e-6)


def test_liquidus_projection_line_and_invariant_point_match_central_differences():
    """On the Cu-rich corner of the Cu-Mg-Ni liquidus projection, X(MG) of the monovariant line LIQUID + FCC_A1 +
    LAVES_C15 at fixed X(NI), with the temperature free, and the composition of the invariant point LIQUID + FCC_A1 +
    LAVES_C15 + LAVES_C36 match central differences of the mapped projection"""
    strategy = _cu_mg_ni_strategy(LiquidusStrategy, ['LIQUID', 'FCC_A1', 'LAVES_C15', 'LAVES_C36'], {v.T: (700, 1400, 10), v.X('MG'): (0, 0.3, 0.01), v.X('NI'): (0, 0.25, 0.01)})
    # pycalphad plots X(NI) on x and X(MG) on y
    line = _boundary(phase_boundaries(strategy, CU_MG_NI_SYMBOLS), ['FCC_A1', 'LAVES_C15'], ['LIQUID'], 'x', 0.1)
    order = np.argsort(line.x)
    # X(MG) = 0.2098 at X(NI) = 0.1, interpolated between the mapped points
    dy = [np.interp(0.1, line.x[order], line.dy[order, k]) for k in range(len(CU_MG_NI_SYMBOLS))]
    np.testing.assert_allclose(dy, [-1.989114292e-06, 4.218039710e-06, -7.883511984e-08], rtol=1e-2)
    (node,) = [node for node in phase_nodes(strategy, CU_MG_NI_SYMBOLS) if sorted(node.phases) == ['FCC_A1', 'LAVES_C15', 'LAVES_C36', 'LIQUID']]
    np.testing.assert_allclose([node.x, node.y], [[0.195224859], [0.21136385]], rtol=1e-6)
    np.testing.assert_allclose(node.jacobian, [[[2.654787562e-06, -5.260551491e-06, -5.317608668e-08],
                                                [-1.595911760e-06, 3.755275309e-06, -7.409847512e-08]]], rtol=1e-6)


def test_isothermal_section_boundaries_are_on_the_lines_that_pycalphad_plots():
    """Every phase boundary point of a Cu-Mg-Ni isothermal section is on a line that plot_ternary draws, so that the
    bands of plot_boundary_uncertainty follow the phase diagram on the same axes"""
    import matplotlib.pyplot as plt
    from pycalphad.mapping import plot_ternary
    strategy = _cu_mg_ni_strategy(TielineStrategy, ['LIQUID', 'FCC_A1', 'LAVES_C15'], {v.T: 1100, v.X('MG'): (0, 0.3, 0.02), v.X('NI'): (0, 0.2, 0.02)})
    points = np.concatenate([np.stack([bd.x, bd.y], axis=1) for bd in phase_boundaries(strategy, CU_MG_NI_SYMBOLS)])
    fig, ax = plt.subplots(subplot_kw={'projection': 'triangular'})
    plot_ternary(strategy, ax=ax, tielines=False)
    drawn = np.concatenate([line.get_xydata() for line in ax.lines])
    plt.close(fig)
    np.testing.assert_allclose(np.min(np.linalg.norm(points[:, None] - drawn, axis=2), axis=1), 0, atol=1e-12)


def test_boundary_bands_are_centered_and_scale_with_the_standard_deviations():
    """The bands of plot_boundary_uncertainty are centered on the boundaries and on the line of the eutectic, the
    ellipses on the phases of the eutectic, and both are twice as wide at two sigmas as at one"""
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from espei.plot import plot_boundary_uncertainty
    strategy = _cu_mg_strategy()
    boundaries = phase_boundaries(strategy, CU_MG_SYMBOLS)
    (eutectic,) = phase_nodes(strategy, CU_MG_SYMBOLS)
    covariance = np.diag([1000.0, 100.0, 1000.0, 1000.0])**2
    points = np.concatenate([np.stack([bd.x, bd.y], axis=1) for bd in boundaries] + [np.stack([eutectic.x, eutectic.y], axis=1)])
    fig, axes = plt.subplots(1, 2)
    widths, heights = [], []
    for sigmas, ax in zip((1, 2), axes):
        plot_boundary_uncertainty(boundaries, [eutectic], covariance, sigmas=sigmas, ax=ax)
        (bands,) = [c for c in ax.collections if isinstance(c, PolyCollection)]
        quads = np.array([path.vertices[:4] for path in bands.get_paths()])
        # each quadrilateral joins two neighboring upper points to the lower points in reverse order, and the upper and
        # lower points are the same distance from a point of a boundary or of the eutectic
        upper, lower = quads[:, 0], quads[:, 3]
        widths.append(np.linalg.norm(upper - lower, axis=1))
        assert np.all(np.min(np.linalg.norm((upper + lower)[:, None] / 2 - points, axis=2), axis=1) < 1e-9)
        np.testing.assert_array_equal([patch.center for patch in ax.patches], np.stack([eutectic.x, eutectic.y], axis=1))
        heights.append([patch.height for patch in ax.patches])
    plt.close(fig)
    np.testing.assert_allclose(widths[1], 2 * widths[0])
    np.testing.assert_allclose(heights[1], 2 * np.array(heights[0]))
