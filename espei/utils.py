"""
Utilities for ESPEI

Classes and functions defined here should have some reuse potential.
"""

from typing import Any, Dict, Type, Union
import importlib
import itertools
import re
import sys
import warnings
from collections import namedtuple

import numpy as np
import symengine
from pycalphad import Database, Model, variables as v
from symengine import Symbol
from tinydb import TinyDB, where
from tinydb.storages import MemoryStorage


def unpack_piecewise(x):
    if isinstance(x, symengine.Piecewise):
        return float(x.args[0])
    else:
        return float(x)


def docs_url(page: str) -> str:
    """Return the URL of a page of the documentation of this ESPEI release, or of dev for other versions."""
    from espei import __version__
    version = __version__ if re.fullmatch(r"\d+(\.\d+)*", __version__) else "dev"
    return f"https://espei.org/{version}/{page}"


class PickleableTinyDB(TinyDB):
    """A pickleable version of TinyDB that uses MemoryStorage as a default."""
    def __getstate__(self):
        # first remove the query cache. The cache speed is not important to us.
        for table_name in self.tables():
            self.table(table_name)._query_cache = {}
        pickle_dict = {}
        for key, value in self.__dict__.items():
            if key == '_table':
                pickle_dict[key] = value.all()
            else:
                pickle_dict[key] = value
        return pickle_dict

    def __setstate__(self, state):
        self.__init__(storage=MemoryStorage)
        self.insert_multiple(state['_tables']['_default'])


def sigfigs(x, n):
    """Round x to n significant digits"""
    if x != 0:
        return np.around(x, -(np.floor(np.log10(np.abs(x)))).astype(np.int_) + (n - 1))
    else:
        return x


def optimal_parameters(trace_array, lnprob_array, kth=0):
    """
    Return the optimal parameters in the trace based on the highest likelihood.
    If kth is specified, return the kth set of *unique* optimal parameters.

    Parameters
    ----------
    trace_array : ndarray
        Array of shape (number of chains, iterations, number of parameters)
    lnprob_array : ndarray
        Array of shape (number of chains, iterations)
    kth : int
        Zero-indexed optimum. 0 (the default) is the most optimal solution. 1 is
        the second most optimal, etc.. Only *unique* solutions will be returned.

    Returns
    -------
    Array of optimal parameters

    Notes
    -----
    It is ok if the calculation did not finish and the arrays are padded with
    zeros. The number of chains and iterations in the trace and lnprob arrays
    must match.

    Examples
    --------
    >>> from espei.utils import optimal_parameters
    >>> trace = np.array([[[1, 0], [2, 0], [3, 0], [0, 0]], [[0, 2], [0, 4], [0, 6], [0, 0]]])  # 3 iterations of 4 allocated
    >>> lnprob = np.array([[-6, -4, -2, 0], [-3, -1, -2, 0]])
    >>> bool(np.all(np.isclose(optimal_parameters(trace, lnprob), np.array([0, 4]))))
    True

    """
    # indicies of chains + iterations that have non-zero parameters (that step has run)
    nz = np.nonzero(np.any(trace_array != 0, axis=-1))
    # chain + iteration index with the highest likelihood
    unique_params = np.zeros(trace_array.shape[-1])
    unique_params_found = -1
    # loop through all possible nonzero iterations
    if nz[-1].size > 0:
        for i in range(nz[-1][-1]):
            # find the next set of parameters parameters
            candidate_index = np.argpartition(-lnprob_array[nz], i)[i]
            candidate_params = trace_array[nz][candidate_index]
            # if the parameters are unique, make them the new unique parameters
            if np.any(candidate_params != unique_params):
                unique_params = candidate_params
                unique_params_found += 1
            # if we have found the kth set of unique parameters, stop
            if unique_params_found == kth:
                return unique_params
    else:
        warnings.warn("optimal_parameters() did not find any non-zero parameters in the trace.")
    return np.zeros(trace_array.shape[-1])


def database_symbols_to_fit(dbf, symbol_regex="^V[V]?([0-9]+)$"):
    """
    Return names of the symbols to fit that match the regular expression

    Parameters
    ----------
    dbf : Database
        pycalphad Database
    symbol_regex : str
        Regular expression of the fitting symbols. Defaults to V or VV followed by one or more numbers.

    Returns
    -------
    dict
        Context dictionary for different methods of calculation the error.
    """
    pattern = re.compile(symbol_regex)
    return sorted([x for x in sorted(dbf.symbols.keys()) if pattern.match(x)])


def bib_marker_map(bib_keys, markers=None):
    """
    Return a dict with reference keys and marker dicts

    Parameters
    ----------
    bib_keys :
    markers : list
        List of 2-tuples of ('fillstyle', 'marker') e.g. [('top', 'o'), ('full', 's')].
        Defaults to cycling through the filled markers, the different fill styles.

    Returns
    -------
    dict
        Dictionary with bib_keys as keys, dict values of formatted strings and marker dicts

    Examples
    --------
    >>> mm = bib_marker_map(['otis2016', 'bocklund2018'])
    >>> mm == {'bocklund2018': {'formatted': 'bocklund2018', 'markers': {'fillstyle': 'none', 'marker': 'o'}}, 'otis2016': {'formatted': 'otis2016', 'markers': {'fillstyle': 'none', 'marker': 'v'}}}
    True

    """
    # TODO: support custom formatting from looking up keys in a bib_db
    if not markers:
        filled_markers = ['o', 'v', 's', 'd', 'P', 'X', '^', '<', '>']
        fill_styles = ['none', 'full', 'top', 'right', 'bottom', 'left']
        markers = itertools.product(fill_styles, filled_markers)
    b_m_map = dict()
    for ref, marker_tuple in zip(sorted(bib_keys), markers):
        fill, mark = marker_tuple
        b_m_map[ref] = {
            'formatted': ref, # just use the key for formatting
            'markers': {
                'fillstyle': fill,
                'marker': mark
            }
        }
    return b_m_map


def parameter_term(expression, symbol):
    """Return the term, e.g. T*log(T), that multiplies a symbol in a parameter linear in that symbol."""
    if isinstance(expression, symengine.Piecewise):
        expression = expression.args[0]
    term = expression.diff(symbol)
    if term == 0 or symbol in term.free_symbols:
        raise ValueError('No multiplicative terms found for Symbol {} in parameter {}'.format(symbol, expression))
    return term


def formatted_constituent_array(constituent_array):
    """
    Given a constituent array of Species, return the classic CALPHAD-style interaction.

    Parameters
    ----------
    constituent_array : list
        List of sublattices, which are lists of Species in that sublattice

    Returns
    -------
    str
        String of the constituent array formatted in the classic CALPHAD style

    Examples
    --------
    >>> from pycalphad import variables as v
    >>> const_array = [[v.Species('CU'), v.Species('MG')], [v.Species('MG')]]
    >>> formatted_constituent_array(const_array)
    'CU,MG:MG'

    """
    return ':'.join([','.join([sp.name for sp in subl]) for subl in constituent_array])


def formatted_parameter(dbf, symbol, unique=True):
    """
    Get the deconstructed pretty parts of the parameter/term a symbol belongs to in a Database.

    Parameters
    ----------
    dbf : pycalphad.Database
    symbol : string or symengine.Symbol
        Symbol in the Database to get the parameter for.
    unique : bool
        If True, will raise if more than one parameter containing the symbol is found.


    Returns
    -------
    FormattedParameter
        A named tuple with the following attributes:
        ``phase_name``, ``interaction``, ``symbol``, ``term``, ``parameter_type``
        or ``term_symbol`` (which is just the Symbol * temperature term)
    """
    FormattedParameter = namedtuple('FormattedParameter', ['phase_name', 'interaction', 'symbol', 'term', 'parameter_type', 'term_symbol'])

    if not isinstance(symbol, Symbol):
        symbol = Symbol(symbol)
    search_res = dbf._parameters.search(
        where('parameter').test(lambda x: symbol in x.free_symbols))

    if len(search_res) == 0:
        raise ValueError('Symbol {} not found in any parameters.'.format(symbol))
    elif (len(search_res) > 1) and unique:
        raise ValueError('Parameters found containing Symbol {} are not unique. Found {}.'.format(symbol, search_res))

    formatted_parameters = []
    for result in search_res:
        const_array = formatted_constituent_array(result['constituent_array'])
        # format the paramter type to G or L0, L1, ...
        parameter_type = '{}{}'.format(result['parameter_type'], result['parameter_order'])
        # override non-interacting to G if there's no interaction
        has_interaction = ',' in const_array
        if not has_interaction:
            if (result['parameter_type'] == 'G') or (result['parameter_type'] == 'L'):
                parameter_type = 'G'

        term = parameter_term(result['parameter'], symbol)
        formatted_param = FormattedParameter(result['phase_name'],
                                             const_array,
                                             symbol,
                                             term,
                                             parameter_type,
                                             term*symbol
                                             )
        formatted_parameters.append(formatted_param)

    if unique:
        return formatted_parameters[0]
    else:
        return formatted_parameters


# Coefficients of the terms of a Calphad parameter, a + b*T + c*T*ln(T) + d*T**2 + e/T + f*T**3
_COEFFICIENT_NAMES = {'1': 'a', 'T': 'b', 'T*log(T)': 'c', 'T**2': 'd', 'T**(-1)': 'e', 'T**3': 'f'}


def latex_parameter(dbf: Database, symbol: Union[str, Symbol]) -> str:
    r"""
    The parameter that contains a symbol, in Calphad notation as matplotlib mathtext, e.g. a plot label.

    If the parameter has more than one symbol to fit, e.g. a + b*T, the name of the coefficient of the symbol follows.

    Parameters
    ----------
    dbf : pycalphad.Database
    symbol : string or symengine.Symbol
        Symbol in the Database to get the parameter for.

    Returns
    -------
    str
        For example ``'${}^{1}L^{\mathrm{LIQUID}}_{\mathrm{Mg,Ni}}$'``, or ``'$G^{\mathrm{MG2NI}}_{\mathrm{Mg:Ni}}$ $b$'``
        for the coefficient of T.
    """
    param = formatted_parameter(dbf, symbol)
    record = dbf._parameters.search(where('parameter').test(lambda x: param.symbol in x.free_symbols))[0]
    constituents = ':'.join(','.join(sp.capitalize() for sp in subl.split(','))
                            for subl in param.interaction.split(':') if subl != 'VA')
    if param.parameter_type == 'G':
        kind = 'G'
    else:
        name = 'L' if record['parameter_type'] == 'L' else rf"\mathrm{{{record['parameter_type']}}}"
        kind = f"{{}}^{{{record['parameter_order']}}}{name}"
    phase = param.phase_name.replace('_', r'\_')
    label = rf'${kind}^{{\mathrm{{{phase}}}}}_{{\mathrm{{{constituents}}}}}$'
    if len({str(s) for s in record['parameter'].free_symbols} & set(database_symbols_to_fit(dbf))) > 1:
        label += f' ${_COEFFICIENT_NAMES.get(str(param.term), str(param.term))}$'
    return label


def build_sitefractions(phase_name, sublattice_configurations, sublattice_occupancies):
    """Convert sublattice configurations and their occupancies to dictionaries
    mapping SiteFraction symbols to site fractions. Site fractions of species
    that are not in a configuration (zero) are not included, since the species
    of the phase aren't known in this function.

    Parameters
    ----------
    phase_name : str
        Name of the phase
    sublattice_configurations : [[[str]]]
        Species of each sublattice of each configuration
    sublattice_occupancies : [[[float]]]
        Site fractions of the species of each sublattice of each configuration

    Returns
    -------
    [Dict[v.SiteFraction, float]]
        Site fractions of each configuration

    """
    return [{v.SiteFraction(phase_name, subl_idx, species): site_fraction
             for subl_idx, (subl, subl_occupancies) in enumerate(zip(config, occupancies))
             for species, site_fraction in zip(subl, subl_occupancies)}
            for config, occupancies in zip(sublattice_configurations, sublattice_occupancies)]


def extract_aliases(phase_models):
    """Map possible phase name aliases to the desired phase model phase name.

    This function enforces that each alias is only claimed by one phase.
    Each phase name in the phase models is added as an alias for itself to
    support an "identity" operation.

    Parameters
    ----------
    phase_models
        Phase models ESPEI uses to initialize databases. Must contain a mapping
        of phase names to phase data (sublattices, site ratios, aliases)

    Returns
    -------
    Dict[str, str]

    """
    # Intialize aliases with identity for each phase first
    aliases = {phase_name: phase_name for phase_name in phase_models["phases"].keys()}
    for phase_name, phase_dict in phase_models["phases"].items():
        for alias in phase_dict.get("aliases", []):
            if alias not in aliases:
                aliases[alias] = phase_name
            else:
                raise ValueError(f"Cannot add {alias} as an alias for {phase_name} because it is already used by {aliases[alias]}")
    return aliases


def import_qualified_object(obj_path: str) -> Any:
    """
    Import an object from a fully qualified import path.

    Examples
    --------
    >>> from espei.utils import import_qualified_object
    >>> Mod = import_qualified_object('pycalphad.model.Model')
    >>> from pycalphad.model import Model
    >>> assert Mod is Model
    """
    # We want users to be able to use local modules when they extend ESPEI,
    # so we ensure that working directory is on the path.
    # We append because we want any installed packages to take precedent in the
    # case that a user _doesn't_ have local packages on their path already,
    # otherwise a user naming a module something like "espei" (wouldn't be
    # surprising) could cause things to break.
    if "." not in sys.path:
        sys.path.append(".")
    split_path = obj_path.split('.')
    module_import_path = '.'.join(split_path[:-1])
    obj_name = split_path[-1]
    mod = importlib.import_module(module_import_path)
    obj = getattr(mod, obj_name)
    return obj


def update_phase_record_parameters(phase_record_factory, parameters) -> None:
    """Set the parameter values of the phase records of a PhaseRecordFactory, in the order of the names of the parameters."""
    if np.size(parameters) != len(phase_record_factory.param_values):
        raise ValueError(f'The phase records take {len(phase_record_factory.param_values)} parameters, got {np.size(parameters)}')
    phase_record_factory.param_values[:] = parameters


# TODO: Type[Model] should be updated to Type[ModelProtocol] when that exists
def get_model_dict(phase_models: dict) -> Dict[str, Type[Model]]:
    """
    Return a pycalphad-style model dictionary mapping phase names to model classes.

    If a phase's "model" key is not specified, no entry is created. In practice, the
    behavior of the defaults would be handled by pycalphad.

    Parameters
    ----------
    phase_models : dict
        ESPEI-style phase models dictionary

    Returns
    -------
    Any

    """
    model_dict = {}
    for phase_name, phase_dict in phase_models["phases"].items():
        qualified_model_class = phase_dict.get("model")
        if qualified_model_class is not None:
            model_dict[phase_name] = import_qualified_object(qualified_model_class)
    return model_dict


class ModelTestException(Exception):
    ...


class ErrorModel(Model):
    """
    The only purpose of this class is to raise an exception when getting the molar Gibbs energy

    It is used by the tests.
    """
    def __init__(self, dbe, comps, phase_name, parameters=None):
        super().__init__(dbe, comps, phase_name, parameters)

        raise ModelTestException()