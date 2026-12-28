# type-tests for `stats/_resampling.pyi`

from functools import partial
from typing import Any, assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
from array_api_strict._array_object import Array

from scipy.stats import (
    BootstrapMethod,
    MonteCarloMethod,
    PermutationMethod,
    bootstrap,
    jarque_bera,
    monte_carlo_test,
    norm,
    permutation_test,
    power,
)
from scipy.stats._resampling import BootstrapResult, MonteCarloTestResult, PermutationTestResult, PowerResult

###

_py_i_3d: list[list[list[int]]]
_py_f_1d: list[float]
_py_f_3d: list[list[list[float]]]

_i64_0d: np.int64
_i64_1d: onp.Array1D[np.int64]
_i64_2d: onp.Array2D[np.int64]
_i64_3d: onp.Array3D[np.int64]
_i64_nd: onp.ArrayND[np.int64]
_f16_1d: onp.Array1D[np.float16]
_f32_1d: onp.Array1D[np.float32]
_f32_2d: onp.Array2D[np.float32]
_f64_1d: onp.Array1D[np.float64]
_f64_2d: onp.Array2D[np.float64]
_f64_3d: onp.Array3D[np.float64]
_f64_nd: onp.ArrayND[np.float64]

def _statistic_1d(x: onp.Array1D[np.float64], y: onp.Array1D[np.float64]) -> np.float64: ...
def _statistic_2d(x: onp.Array2D[np.float64], y: onp.Array2D[np.float64]) -> onp.Array1D[np.float64]: ...
def _statistic_3d(x: onp.Array3D[np.float64], y: onp.Array3D[np.float64]) -> onp.Array2D[np.float64]: ...
def _statistic_nd(x: onp.ArrayND[np.float64], y: onp.ArrayND[np.float64]) -> onp.ArrayND[np.float64]: ...
def _statistic_union(x: onp.ArrayND[np.float64], y: onp.ArrayND[np.float64]) -> np.float64 | onp.ArrayND[np.float64]: ...
def _rvs_union(size: tuple[int, ...]) -> np.float64 | onp.ArrayND[np.float64]: ...
def _rvs_i64(size: tuple[int, ...]) -> onp.ArrayND[np.int64]: ...
def _rvs_bool(size: tuple[int, ...]) -> onp.ArrayND[np.bool]: ...
def _rvs_xp(size: tuple[int, ...]) -> Array: ...
def _rvs_loc(size: tuple[int, ...], loc: float) -> onp.ArrayND[np.float64]: ...

###

# bootstrap
assert_type(bootstrap((_py_f_1d, _py_f_1d), np.mean), BootstrapResult[np.float64, onp.Array1D[np.float64]])
assert_type(bootstrap((_f64_1d, _f64_1d), np.mean), BootstrapResult[np.float64, onp.Array1D[np.float64]])
assert_type(bootstrap((_f64_2d, _f64_2d), np.mean), BootstrapResult[onp.Array1D[np.float64], onp.Array2D[np.float64]])
assert_type(bootstrap((_f64_3d, _f64_3d), np.mean), BootstrapResult[onp.Array2D[np.float64], onp.Array3D[np.float64]])
# pyrefly:ignore[assert-type]
assert_type(bootstrap((_f64_nd, _f64_nd), np.mean), BootstrapResult[np.float64 | Any, onp.ArrayND[np.float64]])
assert_type(bootstrap((_i64_1d,), np.mean), BootstrapResult[np.float64, onp.Array1D[np.float64]])
assert_type(bootstrap((_f16_1d,), np.mean), BootstrapResult[np.float16, onp.Array1D[np.float16]])
assert_type(bootstrap((_f32_1d,), np.mean), BootstrapResult[np.float32, onp.Array1D[np.float32]])
assert_type(
    bootstrap((_f32_1d,), np.mean, bootstrap_result=bootstrap((_f32_1d,), np.mean)),
    BootstrapResult[np.float32, onp.Array1D[np.float32]],
)
assert_type(bootstrap((_f64_1d,), np.mean), BootstrapResult[np.float64, onp.Array1D[np.float64]])
assert_type(bootstrap((_f64_1d, _f32_1d), np.mean), BootstrapResult[onp.ArrayND[np.float64] | Any, onp.ArrayND[np.float64 | Any]])
assert_type(bootstrap((_py_f_1d,), np.mean), BootstrapResult[np.float64, onp.Array1D[np.float64]])
assert_type(bootstrap((_f64_1d, _f64_1d), _statistic_union, paired=True), BootstrapResult[np.float64, onp.Array1D[np.float64]])
assert_type(
    bootstrap((_f64_1d,), np.mean, n_resamples=_i64_0d, batch=_i64_0d), BootstrapResult[np.float64, onp.Array1D[np.float64]]
)
assert_type(bootstrap(_f64_2d, np.mean), BootstrapResult[onp.ArrayND[np.float64] | Any, onp.ArrayND[np.float64 | Any]])
assert_type(
    bootstrap((_f64_1d,), np.mean, random_state=0),  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
    BootstrapResult[onp.ArrayND[np.float64] | Any, onp.ArrayND[np.float64 | Any]],
)
assert_type(bootstrap((xp.arange(8.0),), xp.mean), BootstrapResult[Array, Array])
assert_type(bootstrap(_py_i_3d, np.mean), BootstrapResult[onp.Array1D[np.float64], onp.Array2D[np.float64]])
assert_type(bootstrap((_i64_3d,), np.mean), BootstrapResult[onp.Array2D[np.float64], onp.Array3D[np.float64]])
assert_type(
    bootstrap([_i64_1d, _i64_2d], _statistic_union, axis=-1),
    BootstrapResult[onp.ArrayND[np.float64] | Any, onp.ArrayND[np.float64]],
)
assert_type(bootstrap((_i64_nd,), np.mean), BootstrapResult[np.float64 | Any, onp.ArrayND[np.float64]])  # pyrefly:ignore[assert-type]

# permutation_test
assert_type(permutation_test((_py_f_1d, _py_f_1d), _statistic_1d), PermutationTestResult[np.float64, onp.Array1D[np.float64]])
assert_type(
    permutation_test((_f64_1d, _f64_1d), _statistic_1d, n_resamples=np.inf),
    PermutationTestResult[np.float64, onp.Array1D[np.float64]],
)
assert_type(
    permutation_test((_f64_1d, _f64_1d), _statistic_1d, n_resamples=_i64_0d, batch=_i64_0d),
    PermutationTestResult[np.float64, onp.Array1D[np.float64]],
)
assert_type(
    permutation_test((_f64_2d, _f64_2d), _statistic_2d), PermutationTestResult[onp.Array1D[np.float64], onp.Array2D[np.float64]]
)
assert_type(
    permutation_test((_f64_3d, _f64_3d), _statistic_3d), PermutationTestResult[onp.Array2D[np.float64], onp.Array3D[np.float64]]
)
# pyrefly:ignore[assert-type]
assert_type(permutation_test((_f64_nd, _f64_nd), _statistic_nd), PermutationTestResult[np.float64 | Any, onp.ArrayND[np.float64]])
assert_type(permutation_test((_f16_1d, _f16_1d), _statistic_1d), PermutationTestResult[np.float16, onp.Array1D[np.float16]])
assert_type(permutation_test((_f32_1d, _f32_1d), _statistic_1d), PermutationTestResult[np.float32, onp.Array1D[np.float32]])
assert_type(
    permutation_test(_f64_2d, _statistic_1d), PermutationTestResult[onp.ArrayND[np.float64] | Any, onp.ArrayND[np.float64 | Any]]
)
assert_type(
    permutation_test((_f64_1d, _f64_1d), _statistic_1d, random_state=0),  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
    PermutationTestResult[onp.ArrayND[np.float64] | Any, onp.ArrayND[np.float64 | Any]],
)
assert_type(permutation_test((xp.arange(8.0), xp.arange(8.0)), xp.vecdot), PermutationTestResult[Array, Array])
assert_type(permutation_test(_py_f_3d, _statistic_1d), PermutationTestResult[onp.Array1D[np.float64], onp.Array2D[np.float64]])
assert_type(
    permutation_test((_i64_3d, _i64_3d), _statistic_3d), PermutationTestResult[onp.Array2D[np.float64], onp.Array3D[np.float64]]
)
assert_type(
    permutation_test([_i64_1d, _i64_2d], _statistic_nd, axis=-1),
    PermutationTestResult[onp.ArrayND[np.float64] | Any, onp.ArrayND[np.float64]],
)
assert_type(permutation_test((_i64_nd, _i64_nd), _statistic_nd), PermutationTestResult[np.float64 | Any, onp.ArrayND[np.float64]])  # pyrefly:ignore[assert-type]

# monte_carlo_test
assert_type(
    monte_carlo_test(_py_f_1d, np.random.standard_normal, np.mean), MonteCarloTestResult[np.float64, onp.Array1D[np.float64]]
)
assert_type(
    monte_carlo_test(_f64_1d, np.random.standard_normal, np.mean), MonteCarloTestResult[np.float64, onp.Array1D[np.float64]]
)
assert_type(
    monte_carlo_test(_f64_1d, np.random.standard_normal, np.mean, n_resamples=_i64_0d, batch=_i64_0d),
    MonteCarloTestResult[np.float64, onp.Array1D[np.float64]],
)
assert_type(
    monte_carlo_test(_f64_2d, np.random.standard_normal, np.mean),
    MonteCarloTestResult[onp.Array1D[np.float64], onp.Array2D[np.float64]],
)
assert_type(
    monte_carlo_test(_f64_3d, np.random.standard_normal, np.mean),
    MonteCarloTestResult[onp.Array2D[np.float64], onp.Array3D[np.float64]],
)
# pyrefly:ignore[assert-type]
assert_type(
    monte_carlo_test(_f64_nd, np.random.standard_normal, np.mean), MonteCarloTestResult[np.float64 | Any, onp.ArrayND[np.float64]]
)
assert_type(
    monte_carlo_test(_f32_1d, np.random.standard_normal, np.mean), MonteCarloTestResult[np.float32, onp.Array1D[np.float64]]
)
assert_type(
    monte_carlo_test(_f16_1d, np.random.standard_normal, np.mean), MonteCarloTestResult[np.float16, onp.Array1D[np.float64]]
)
assert_type(
    monte_carlo_test(_f32_2d, np.random.standard_normal, np.mean),
    MonteCarloTestResult[onp.Array1D[np.float32], onp.Array2D[np.float64]],
)
assert_type(monte_carlo_test(_i64_1d, _rvs_i64, np.mean), MonteCarloTestResult[np.float64, onp.Array1D[np.float64]])
assert_type(monte_carlo_test(_f64_1d, _rvs_union, np.mean), MonteCarloTestResult[np.float64, onp.Array1D[np.float64]])
assert_type(
    monte_carlo_test(_f64_1d, lambda size: norm.rvs(size=size), np.mean),
    MonteCarloTestResult[np.float64, onp.Array1D[np.float64]],
)
assert_type(
    monte_carlo_test((_f64_1d, _f64_1d), (np.random.standard_normal, np.random.standard_normal), _statistic_1d),
    MonteCarloTestResult[onp.ArrayND[np.float64] | Any, onp.ArrayND[np.float64]],
)
assert_type(monte_carlo_test(xp.arange(8.0), _rvs_xp, xp.mean), MonteCarloTestResult[Array, Array])
assert_type(monte_carlo_test(_i64_2d, _rvs_i64, np.mean), MonteCarloTestResult[onp.Array1D[np.float64], onp.Array2D[np.float64]])
assert_type(monte_carlo_test(_i64_3d, _rvs_i64, np.mean), MonteCarloTestResult[onp.Array2D[np.float64], onp.Array3D[np.float64]])
assert_type(  # pyrefly:ignore[assert-type]
    monte_carlo_test(_i64_nd, _rvs_i64, np.mean), MonteCarloTestResult[np.float64 | Any, onp.ArrayND[np.float64]]
)

# BootstrapMethod
assert_type(BootstrapMethod(), BootstrapMethod)
assert_type(BootstrapMethod(n_resamples=999, method="percentile"), BootstrapMethod)
assert_type(BootstrapMethod(999, None, 0, "percentile"), BootstrapMethod)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(BootstrapMethod().random_state, onp.random.ToRNG | None)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

# MonteCarloMethod
assert_type(MonteCarloMethod(), MonteCarloMethod)
assert_type(MonteCarloMethod(n_resamples=999), MonteCarloMethod)
assert_type(MonteCarloMethod(rvs=_rvs_union), MonteCarloMethod)

# PermutationMethod
assert_type(PermutationMethod(), PermutationMethod)
assert_type(PermutationMethod(n_resamples=np.inf), PermutationMethod)
assert_type(PermutationMethod(random_state=None), PermutationMethod)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(PermutationMethod().random_state, onp.random.ToRNG | None)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

# power
assert_type(
    power(_statistic_1d, (np.random.standard_normal, np.random.standard_normal), [10, 20]),
    PowerResult[onp.ArrayND[np.float64] | Any],
)
assert_type(power(_statistic_1d, np.random.standard_normal, 10), PowerResult[onp.ArrayND[np.float64] | Any])
assert_type(power(jarque_bera, np.random.standard_normal, 10), PowerResult[onp.ArrayND[np.float64] | Any])
assert_type(power(jarque_bera, _rvs_union, 10), PowerResult[onp.ArrayND[np.float64] | Any])
assert_type(power(jarque_bera, _rvs_loc, 10, kwargs={"loc": 0.5}), PowerResult[onp.ArrayND[np.float64] | Any])
assert_type(power(jarque_bera, _rvs_xp, 10), PowerResult[onp.ArrayND[np.float64] | Any])
assert_type(power(jarque_bera, _rvs_xp, xp.asarray([10, 20])), PowerResult[Array])
assert_type(power(jarque_bera, partial(np.random.normal, 0.0, 1.0), 10), PowerResult[onp.ArrayND[np.float64] | Any])
assert_type(power(jarque_bera, _rvs_bool, 10), PowerResult[onp.ArrayND[np.float64] | Any])
