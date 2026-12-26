import time
import logging
import numpy as np
from scipy.optimize import minimize
from espei.utils import unpack_piecewise
from espei.error_functions.context import setup_context
from .opt_base import OptimizerBase

_log = logging.getLogger(__name__)


class SciPyOptimizer(OptimizerBase):
    """ESPEI optimizer using SciPy's optimize.minimize function"""
    def _fit(self, symbols, ds, method='Powell', maxiter=50, verbose=False, data_weights=None, jac=False, **kwargs):
        # Use Scipy's minimize with the Powell method to maximize the likelihood
        ctx = setup_context(self.dbf, ds, symbols, data_weights=data_weights, phase_models=self.phase_models)

        symbols_to_fit = ctx['symbols_to_fit']
        initial_guess = np.array([unpack_piecewise(self.dbf.symbols[s]) for s in symbols_to_fit])
        if verbose:
            print('Fitting', symbols_to_fit)
            print('Initial guess', initial_guess)
        s = time.time()
        # predict is the log-likelihood, as for the other optimizers, so minimize its negative
        if jac:
            objective = lambda params, ctx: tuple(-value for value in self.predict_with_gradient(params, ctx))
        else:
            objective = lambda params, ctx: -self.predict(params, ctx)
        out = minimize(objective, initial_guess, args=(ctx,), method=method, jac=bool(jac),
                       options={'maxiter': maxiter}, **kwargs)
        _log.info('scipy.optimize.minimize (%s): %s', method, out.message)
        xs = np.atleast_1d(out.x).tolist()
        if verbose:
            print('Found', xs, 'in', int(time.time() - s), 's')
        parameters = dict(zip(symbols_to_fit, xs))
        return parameters

    @staticmethod
    def predict(params, ctx):
        """Log-likelihood of the parameters."""
        starttime = time.time()
        lnlike = 0.0
        likelihoods = {}
        for residual_obj in ctx.get("residual_objs", []):
            likelihood = residual_obj.get_likelihood(params)
            likelihoods[type(residual_obj).__name__] = likelihood
            lnlike += likelihood
        like_str = ". ".join([f"{ky}: {vl:0.3f}" for ky, vl in likelihoods.items()])
        _log.trace('Likelihood - %0.2fs. %s. Total: %0.3f.', time.time() - starttime, like_str, lnlike)
        error = np.array(lnlike, dtype=np.float64)
        return error

    @staticmethod
    def predict_with_gradient(params, ctx):
        """Log-likelihood and its gradient with respect to the parameters."""
        starttime = time.time()
        lnlike, grad = 0.0, np.zeros(len(params))
        likelihoods = {}
        for residual_obj in ctx.get("residual_objs", []):
            likelihood, gradient = residual_obj.get_likelihood_and_gradient(params)
            likelihoods[type(residual_obj).__name__] = likelihood
            lnlike += likelihood
            grad += gradient
        like_str = ". ".join([f"{ky}: {vl:0.3f}" for ky, vl in likelihoods.items()])
        _log.trace('Likelihood and gradient - %0.2fs. %s. Total: %0.3f.', time.time() - starttime, like_str, lnlike)
        return np.array(lnlike, dtype=np.float64), grad
