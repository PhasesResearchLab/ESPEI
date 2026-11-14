from typing import Dict, List, NamedTuple, Optional, Protocol, Sequence, Tuple, Type

import numpy as np
import numpy.typing as npt
from numpy.typing import ArrayLike
from scipy.stats import norm

from pycalphad import Database

from espei.phase_models import PhaseModelSpecification
from espei.typing import SymbolName
from espei.utils import PickleableTinyDB


class ResidualFunction(Protocol):
    """
    Protocol class for computing the error (residual) between data and a model
    prediction given a set of parameters.

    Classes that implement this protocol typically will concerned with
    implementing a residual/likelihood function for a certain type of data. The
    protocol is intentitionally left to be simple to implement while enabling
    flexibility to implement additional methods and attributes for performance
    and debugging purposes.

    Parameters
    ----------
    database : Database
    datasets : PickleableTinyDB
        The candidate datasets for the a contribution. Usually the datasets
        are a superset (in components, phases, data types, etc.) of the actual
        data used to compute the residual for any particular contribution.
    phase_models : PhaseModels
        Defines the active set of components that should be fit and any
        user-provided overrides to the PyCalphad Model class for each phase.
    symbols_to_fit : Optional[List[SymbolName]]
        User-provided symbols to fit. By default, the symbols to fit should be
        set by ``espei.utils.database_symbols_to_fit``.
    weight : Optional[float]
        When computing the likelihood, this should be used to modify the
        probability distribution. Higher weights should correspond to narrower
        probability distributions, but it's exact use will depend on the
        particular probability distribution.

    Attributes
    ----------
    weight : Optional[Union[float, Dict[str, float]]]

    """

    def __init__(
        self,
        database: Database,
        datasets: PickleableTinyDB,
        phase_models: PhaseModelSpecification,
        symbols_to_fit: Optional[List[SymbolName]] = None,
        weight: Optional[Dict[str, float]] = None,
        ):
        ...

    def get_residuals(self, parameters: ArrayLike, jacobian: bool = False) -> "Residuals":
        """
        Return the residuals comparing the selected data to the set of parameters.

        The residual is zero if the database predictions under the given
        parameters agrees with the data exactly.

        Parameters
        ----------
        parameters : ArrayLike
            1D parameter vector, in the order of ``symbols_to_fit``. The size of
            the parameters array should match the number of fitting symbols used
            to build the models. This is _not_ checked.
        jacobian : bool
            If True, also compute the derivatives of the residuals with respect
            to the parameters.

        Returns
        -------
        Residuals
            Residuals, the standard deviations of their normal distributions and,
            with ``jacobian``, their Jacobian.

        """
        ...

    def get_likelihood(self, parameters: ArrayLike) -> float:
        """
        Return log-likelihood for the set of parameters.

        By default, the sum of the normal log-probabilities of ``get_residuals``.

        Parameters
        ----------
        parameters : ArrayLike
            1D parameter vector, in the order of ``symbols_to_fit``. The size of
            the parameters array should match the number of fitting symbols used
            to build the models. This is _not_ checked.

        Returns
        -------
        float
            Value of log-likelihood for the given set of parameters
        """
        return gaussian_log_likelihood(self.get_residuals(parameters))

    def get_likelihood_and_gradient(self, parameters: ArrayLike) -> Tuple[float, npt.NDArray]:
        """
        Return the log-likelihood and its gradient with respect to the parameters.

        By default, from ``get_residuals`` with its Jacobian. The gradient is NaN
        where the log-likelihood is -inf.
        """
        residuals = self.get_residuals(parameters, jacobian=True)
        if residuals.jacobian is None:
            raise NotImplementedError(f"{type(self).__name__} does not provide residual Jacobians")
        return gaussian_log_likelihood(residuals), gaussian_log_likelihood_gradient(residuals)


class Residuals(NamedTuple):
    """
    Residuals of data, the standard deviations of their normal distributions and their Jacobian.

    Attributes
    ----------
    residuals : npt.NDArray
        1D array of differences between the model and the data.
    scales : npt.NDArray
        Standard deviation of the normal distribution of each residual.
    jacobian : Optional[npt.NDArray]
        Derivatives of the residuals with respect to the parameters, shape
        (residuals, parameters). None unless requested.
    """
    residuals: npt.NDArray
    scales: npt.NDArray
    jacobian: Optional[npt.NDArray] = None


def concatenate_residuals(parts: Sequence[Residuals], num_parameters: int, jacobian: bool) -> Residuals:
    """Residuals of all the parts, in order. With ``jacobian``, every part must have its Jacobian."""
    return Residuals(
        np.concatenate([np.zeros(0)] + [np.ravel(part.residuals) for part in parts]).astype(np.float64),
        np.concatenate([np.zeros(0)] + [np.ravel(part.scales) for part in parts]).astype(np.float64),
        np.concatenate([np.zeros((0, num_parameters))] + [part.jacobian for part in parts]) if jacobian else None,
    )


def gaussian_log_likelihood(residuals: Residuals) -> float:
    """Sum of the normal log-probabilities of the residuals, or -inf if any residual is not finite."""
    if not np.all(np.isfinite(residuals.residuals)):
        return -np.inf
    return float(np.sum(norm.logpdf(residuals.residuals, loc=0, scale=residuals.scales)))


def gaussian_log_likelihood_gradient(residuals: Residuals) -> npt.NDArray:
    """Gradient of ``gaussian_log_likelihood`` from the Jacobian, NaN if any residual is not finite."""
    if not np.all(np.isfinite(residuals.residuals)):
        return np.full(residuals.jacobian.shape[1], np.nan)
    return -(residuals.residuals / residuals.scales**2) @ residuals.jacobian


class ResidualRegistry():
    def __init__(self) -> None:
        self._registered_residual_functions: Type[ResidualFunction] = []

    def get_registered_residual_functions(self) -> List[Type[ResidualFunction]]:
        return self._registered_residual_functions

    def register(self, residual_function: Type[ResidualFunction]):
        # Don't allow duplicates
        if residual_function not in self._registered_residual_functions:
            self._registered_residual_functions.append(residual_function)

residual_function_registry = ResidualRegistry()
