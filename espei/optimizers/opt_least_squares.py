import logging
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np
import numpy.typing as npt
from scipy.optimize import least_squares
from espei.utils import PickleableTinyDB, unpack_piecewise
from espei.error_functions.context import setup_context
from espei.error_functions.residual_base import ResidualFunction
from espei.priors import PriorSpec, normal_priors
from .opt_base import OptimizerBase

_log = logging.getLogger(__name__)


class LeastSquaresOptimizer(OptimizerBase):
    """ESPEI optimizer that fits parameters by nonlinear least squares with SciPy"""
    def _fit(self, symbols: Sequence[str], ds: PickleableTinyDB, prior: Optional[Union[Dict[str, Any], PriorSpec, Sequence]] = None,
             data_weights: Optional[Dict[str, float]] = None, **kwargs: Any) -> Dict[str, float]:
        """
        Fit the parameters to the data

        Parameters
        ----------
        symbols : list of str
            Names of the parameters to fit.
        ds : PickleableTinyDB
            Data to fit.
        prior : Optional[Union[Dict, PriorSpec, List]]
            Prior of the parameters, relative to their values in the Database, as for MCMC. Only normal and zero
            (flat) priors have a least-squares form. Defaults to a flat prior.
        data_weights : Optional[Dict[str, float]]
            Weight of each type of data, which divides its standard deviation.
        kwargs
            Keyword arguments to ``scipy.optimize.least_squares``, which uses ``method='trf'`` and ``x_scale='jac'``
            by default.

        Returns
        -------
        Dict[str, float]
        """
        ctx = setup_context(self.dbf, ds, symbols, data_weights=data_weights, phase_models=self.phase_models)
        symbols_to_fit = ctx['symbols_to_fit']
        initial_guess = np.array([unpack_piecewise(self.dbf.symbols[s]) for s in symbols_to_fit])
        residuals = _ScaledResiduals(ctx['residual_objs'], len(symbols_to_fit), *normal_priors(prior, initial_guess))
        out = least_squares(lambda params: residuals(params)[0], initial_guess, jac=lambda params: residuals(params)[1], **{'method': 'trf', 'x_scale': 'jac', **kwargs})
        _log.info('scipy.optimize.least_squares: %s (%d evaluations)', out.message, out.nfev)
        return dict(zip(symbols_to_fit, np.atleast_1d(out.x).tolist()))

    @staticmethod
    def predict(params: npt.ArrayLike, ctx: Dict[str, Any]) -> np.ndarray:
        """Log-likelihood of the parameters."""
        return np.array(sum(residual_obj.get_likelihood(params) for residual_obj in ctx.get('residual_objs', [])), dtype=np.float64)


class _ScaledResiduals:
    """Residuals of the data, priors and their Jacobians"""
    def __init__(self, residual_objs: Sequence[ResidualFunction], num_parameters: int, prior_means: npt.NDArray,
                 prior_deviations: npt.NDArray) -> None:
        self.residual_objs = residual_objs
        self.num_parameters = num_parameters
        self.prior_means, self.prior_deviations = prior_means, prior_deviations
        self.size = None
        self._last = (None, None)

    def __call__(self, params: npt.NDArray) -> Tuple[npt.NDArray, npt.NDArray]:
        if self._last[0] is None or not np.array_equal(self._last[0], params):
            parts = [obj.get_residuals(params, jacobian=True) for obj in self.residual_objs]
            residuals = np.concatenate([np.zeros(0)] + [p.residuals / p.scales for p in parts])
            jacobian = np.concatenate([np.zeros((0, self.num_parameters))] + [p.jacobian / p.scales[:, None] for p in parts])
            self.size = len(residuals) if self.size is None else self.size
            # Least squares requires residuals of a fixed size and reduces its step where they are not finite.
            # Some residuals can early exit or mayve undefined derivatives.
            if len(residuals) != self.size or not np.all(np.isfinite(jacobian)):
                residuals, jacobian = np.full(self.size, np.nan), np.full((self.size, self.num_parameters), np.nan)
            residuals = np.concatenate([residuals, (params - self.prior_means) / self.prior_deviations])
            jacobian = np.concatenate([jacobian, np.diag(1 / self.prior_deviations)])
            self._last = (np.array(params), (residuals, jacobian))
        return self._last[1]
