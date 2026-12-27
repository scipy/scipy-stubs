from collections.abc import Callable, Iterable
from typing import Any, assert_type

import numpy as np
import optype.numpy as onp

import scipy.optimize as so
from scipy.optimize import Bounds, LinearConstraint, NonlinearConstraint, differential_evolution
from scipy.optimize._differentialevolution import OptimizeResult

###

type _ResultUnconstrained = OptimizeResult[onp.Array1D[np.float64] | None]
type _ResultConstrained = OptimizeResult[list[onp.Array2D[np.float64]] | None]

def _obj(x: onp.Array1D[np.float64]) -> float: ...
def _obj_vec(x: onp.ArrayND[np.float64]) -> onp.ArrayND[np.float64]: ...
def _polish(func: Callable[..., float], x0: onp.Array1D[np.float64], **kwds: object) -> so.OptimizeResult: ...
def _cb(intermediate_result: so.OptimizeResult) -> bool: ...
def _cb_kw(*, intermediate_result: so.OptimizeResult) -> bool: ...
def _cb_xc(x: onp.Array1D[np.float64], convergence: float) -> bool: ...
def _mapper(func: Callable[[onp.Array1D[np.float64]], float], iterable: Iterable[onp.Array1D[np.float64]]) -> list[float]: ...
def _strategy(candidate: int, population: onp.Array2D[np.float64], *, rng: np.random.Generator) -> onp.Array1D[np.float64]: ...
def _strategy_rs(candidate: int, population: onp.Array2D[np.float64], rng: np.random.RandomState) -> onp.Array1D[np.float64]: ...

_b: list[tuple[float, float]]
_nlc: NonlinearConstraint
_lc: LinearConstraint
_i64_1d: onp.Array1D[np.int64]

###

assert_type(differential_evolution(_obj, bounds=([-5.0], [5.0])), _ResultUnconstrained)
assert_type(differential_evolution(lambda x: x[0], _b), _ResultUnconstrained)
assert_type(differential_evolution(_obj, bounds=[(-5.0, 5.0), (-2.0, 2.0)]), _ResultUnconstrained)
assert_type(differential_evolution(_obj, bounds=[[-5.0, 5.0], [-2.0, 2.0]]), _ResultUnconstrained)
assert_type(differential_evolution(_obj, _b, constraints=_nlc), _ResultConstrained)
assert_type(differential_evolution(_obj, _b, constraints=Bounds(0, 1)), _ResultConstrained)
assert_type(differential_evolution(_obj, _b, constraints=[_nlc, _lc]), OptimizeResult)
assert_type(differential_evolution(_obj_vec, _b, updating="deferred", vectorized=True), _ResultUnconstrained)
assert_type(differential_evolution(_obj_vec, _b, updating="deferred", constraints=_nlc, vectorized=True), _ResultConstrained)
assert_type(differential_evolution(_obj, _b, polish=_polish), _ResultUnconstrained)
assert_type(differential_evolution(_obj, _b, polish=_polish, constraints=_nlc), _ResultConstrained)
assert_type(differential_evolution(_obj, _b, callback=_cb), _ResultUnconstrained)
assert_type(differential_evolution(_obj, _b, callback=_cb_xc), _ResultUnconstrained)
assert_type(differential_evolution(_obj, _b, callback=_cb, constraints=_nlc), _ResultConstrained)
assert_type(differential_evolution(_obj, _b, x0=[0.2, 0.4]), _ResultUnconstrained)
assert_type(differential_evolution(_obj, _b, integrality=True), _ResultUnconstrained)
assert_type(differential_evolution(_obj, _b, integrality=_i64_1d), _ResultUnconstrained)
assert_type(differential_evolution(_obj, _b, seed=0), OptimizeResult[Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(differential_evolution(_obj, _b, strategy=_strategy, rng=0), _ResultUnconstrained)
assert_type(differential_evolution(_obj, _b, strategy=_strategy_rs), _ResultUnconstrained)
assert_type(differential_evolution(_obj, _b, callback=_cb_kw), _ResultUnconstrained)
assert_type(differential_evolution(_obj, _b, updating="deferred", workers=_mapper), _ResultUnconstrained)

_res: OptimizeResult

assert_type(_res.x, onp.Array1D[np.float64])
assert_type(_res.fun, float | np.float64)
assert_type(_res.population, onp.Array2D[np.float64])
assert_type(_res.jac, onp.Array1D[np.float64] | list[onp.Array2D[np.float64]] | None)
assert_type(differential_evolution(_obj, _b).jac, onp.Array1D[np.float64] | None)
assert_type(differential_evolution(_obj, _b, constraints=_nlc).jac, list[onp.Array2D[np.float64]] | None)
assert_type(differential_evolution(_obj, _b, constraints=_nlc).constr, list[onp.Array1D[np.float64]])
assert_type(differential_evolution(_obj, _b, constraints=_nlc).constr_violation, np.float64)
assert_type(differential_evolution(_obj, _b, constraints=_nlc).maxcv, np.float64)
