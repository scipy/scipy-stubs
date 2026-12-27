# type-tests for `stats/_distribution_infrastructure.pyi`

from collections.abc import Callable
from typing import Any, assert_type, type_check_only

import numpy as np
import optype.numpy as onp
from matplotlib.axes import Axes
from optype.test import assert_subtype

from scipy.stats import (
    Binomial,
    Mixture,
    Normal,
    Uniform,
    abs,
    distributions,
    exp,
    log,
    make_distribution,
    order_statistic,
    truncate,
)
from scipy.stats._univariate_distribution._core import (
    ContinuousDistribution,
    DiscreteDistribution,
    FoldedDistribution,
    MonotonicTransformedDistribution,
    ShiftedScaledDistribution,
)
from scipy.stats._univariate_distribution._extensions import OrderStatisticDistribution, TruncatedDistribution

###

type _0d = tuple[()]  # ruff: ignore[snake-case-type-alias]
type _1d = tuple[int]  # ruff: ignore[snake-case-type-alias]
type _2d = tuple[int, int]  # ruff: ignore[snake-case-type-alias]
type _3d = tuple[int, int, int]  # ruff: ignore[snake-case-type-alias]
type _1nd = tuple[int, *tuple[Any, ...]]  # ruff: ignore[snake-case-type-alias]

###

_py_f_1d: list[float]

_i64: np.int64
_i64_1d: onp.Array1D[np.int64]
_i64_2d: onp.Array2D[np.int64]

_f32: np.float32
_f32_1d: onp.Array1D[np.float32]

_f64_1d: onp.Array1D[np.float64]
_f64_2d: onp.Array2D[np.float64]
_f64_3d: onp.Array3D[np.float64]
_f64_4d: onp.Array4D[np.float64]
_f64_nd: onp.ArrayND[np.float64]
_f64_1nd: onp.ArrayND[np.float64, _1nd]
_f64_0d_or_2d: float | onp.Array2D[np.float64]

_any_nd: onp.ArrayND[Any]

_uniform_0d_f32: Uniform[_0d, np.float32]
_uniform_1d_f32: Uniform[_1d, np.float32]
_uniform_0d_f64: Uniform[_0d, np.float64]
_uniform_1d_f64: Uniform[_1d, np.float64]
_uniform_2d_f64: Uniform[_2d, np.float64]
_uniform_3d_f64: Uniform[_3d, np.float64]
_uniform_1nd_f64: Uniform[_1nd, np.float64]
_uniform_nd_f64: Uniform[tuple[Any, ...], np.float64]

_binomial_0d: Binomial[_0d]

_shape_nd: tuple[Any, ...]
_ax: Axes

###

@type_check_only
class _DuckRV:
    @property
    def __make_distribution_version__(self) -> str: ...
    @property
    def parameters(self) -> dict[str, tuple[float, float]]: ...
    @property
    def support(self) -> tuple[float, float]: ...
    def pdf(self, x: float, /, *, quack: float) -> float: ...

@type_check_only
class _MultiDuckRV:
    @property
    def __make_distribution_version__(self) -> str: ...
    @property
    def parameters(self) -> tuple[dict[str, tuple[float, float]], dict[str, tuple[float, float]]]: ...
    def process_parameters(self, quack: float | None = None, swim: float | None = None) -> dict[str, float]: ...
    @property
    def support(self) -> dict[str, tuple[float, float]]: ...
    def pdf(self, x: float, /, *, quack: float, swim: float) -> np.float64: ...

@type_check_only
class _DiscreteDuckRV:
    @property
    def __make_distribution_version__(self) -> str: ...
    @property
    def parameters(self) -> dict[str, dict[str, str | tuple[float, float]]]: ...
    @property
    def support(self) -> tuple[int, str]: ...
    def pmf(self, x: onp.ArrayND[np.float64], n: float, p: float) -> onp.ArrayND[np.float64]: ...
    def cdf(self, x: onp.ArrayND[np.float64], n: float, p: float) -> onp.ArrayND[np.float64]: ...

@type_check_only
class _CDFDuckRV:
    @property
    def __make_distribution_version__(self) -> str: ...
    @property
    def parameters(self) -> dict[str, tuple[float, float]]: ...
    @property
    def support(self) -> tuple[float, float]: ...
    def cdf(self, x: onp.ArrayND[np.float64], quack: float) -> onp.ArrayND[np.float64]: ...

@type_check_only
class _ICDFDuckRV:
    @property
    def __make_distribution_version__(self) -> str: ...
    @property
    def parameters(self) -> dict[str, tuple[float, float]]: ...
    @property
    def support(self) -> tuple[float, float]: ...
    def icdf(self, x: onp.ArrayND[np.float64], quack: float) -> onp.ArrayND[np.float64]: ...

@type_check_only
class _ArraySupportDuckRV:
    @property
    def __make_distribution_version__(self) -> str: ...
    @property
    def parameters(self) -> dict[str, tuple[float, float]]: ...
    @property
    def support(self) -> tuple[float, Callable[..., onp.ArrayND[np.float64]]]: ...
    def cdf(self, x: onp.ArrayND[np.float64], quack: float) -> onp.ArrayND[np.float64]: ...

###

# plot
assert_type(_uniform_0d_f64.plot(t=("x", -1, 5), ax=_ax), Axes)
assert_type(_binomial_0d.plot("x", "pmf", ax=_ax), Axes)
assert_type(_binomial_0d.plot("x", "logpmf", ax=_ax), Axes)

# support
assert_type(_uniform_0d_f64.support(), tuple[np.float64, np.float64])
assert_type(_uniform_nd_f64.support(), tuple[Any, Any])

# sample
assert_type(_uniform_0d_f64.sample([3, 2]), onp.ArrayND[np.float64] | Any)
assert_type(_uniform_1d_f64.sample(3), onp.ArrayND[np.float64])
assert_type(_uniform_1d_f64.sample([3, 2]), onp.ArrayND[np.float64])
assert_subtype[onp.ArrayND[np.float64]](_uniform_0d_f64.sample(_shape_nd))
assert_type(_uniform_1d_f64.sample(_shape_nd), onp.ArrayND[np.float64])
assert_type(_uniform_nd_f64.sample(), Any)

# mean
assert_type(_uniform_0d_f64.mean(), np.float64)
assert_type(_uniform_1d_f64.mean(), onp.Array1D[np.float64])
assert_type(_uniform_nd_f64.mean(), Any)

# kurtosis
assert_type(_uniform_0d_f64.kurtosis(convention=None), np.float64)
assert_type(_uniform_1d_f64.kurtosis(convention=None), onp.Array1D[np.float64])

# moment
assert_type(_uniform_0d_f64.moment(0, method="general"), np.float64)
assert_type(_uniform_1d_f64.moment(0, method="general"), onp.Array1D[np.float64])
assert_type(_uniform_0d_f64.moment(1, "central", method="general"), np.float64)
assert_type(_uniform_1d_f64.moment(1, "central", method="general"), onp.Array1D[np.float64])
assert_type(_uniform_nd_f64.moment(2, "central"), Any)

# lmoment
assert_type(_uniform_0d_f64.lmoment(2), np.float64)
assert_type(_uniform_1d_f64.lmoment(2), onp.Array1D[np.float64])
assert_type(_uniform_0d_f64.lmoment(_i64), np.float64)
assert_type(_uniform_1d_f64.lmoment(_i64), onp.Array1D[np.float64])
assert_type(_uniform_nd_f64.lmoment(2), Any)

# entropy
assert_type(_uniform_0d_f64.entropy(), np.float64 | Any)
assert_type(_uniform_1d_f64.entropy(), onp.Array1D[np.float64 | Any])

# logentropy
assert_type(_uniform_0d_f64.logentropy(), np.complex128 | Any)
assert_type(_uniform_1d_f64.logentropy(), onp.Array1D[np.complex128 | Any])

# pdf
assert_type(_uniform_1d_f64.pdf(_f64_1d), onp.Array1D[np.float64])
assert_type(_uniform_1d_f64.pdf(_f64_2d), onp.Array2D[np.float64])
assert_type(_uniform_2d_f64.pdf(_f64_1d), onp.Array2D[np.float64])
assert_type(_uniform_1nd_f64.pdf(_f64_1d), onp.ArrayND[np.float64, _1nd])
assert_type(_uniform_1d_f64.pdf(_f64_nd), onp.ArrayND[np.float64, _1nd])
assert_type(_uniform_0d_f64.pdf(_f64_0d_or_2d), np.float64 | onp.Array2D[np.float64])
assert_type(_uniform_1d_f64.pdf(_f64_0d_or_2d), onp.ArrayND[np.float64, _1nd])
assert_type(_uniform_3d_f64.pdf(_f64_0d_or_2d), onp.ArrayND[np.float64, tuple[int, int, int, *tuple[Any, ...]]])
assert_type(_uniform_0d_f64.pdf(_f64_1nd), onp.ArrayND[np.float64, _1nd])
assert_type(_uniform_0d_f64.pdf(_any_nd), onp.ArrayND[np.float64, _1nd])

# cdf
assert_type(_uniform_1d_f64.cdf(_f64_1d, 0.5), onp.Array1D[np.float64])
assert_type(_uniform_1d_f64.cdf(_f64_1d, _f64_2d), onp.Array2D[np.float64])
assert_type(_uniform_2d_f64.cdf(_f64_1d, _f64_1d), onp.Array2D[np.float64])
assert_type(_uniform_1nd_f64.cdf(_f64_1d, _f64_1d), onp.ArrayND[np.float64, _1nd])
assert_type(_uniform_1d_f64.cdf(_f64_nd), onp.ArrayND[np.float64, _1nd])
assert_type(_uniform_1d_f64.cdf(0.2, _f64_nd), onp.ArrayND[np.float64, _1nd])
assert_type(_uniform_0d_f64.cdf(_f64_0d_or_2d, 0.5), np.float64 | onp.Array2D[np.float64])
assert_type(_uniform_0d_f64.cdf(0.2, _f64_0d_or_2d), np.float64 | onp.Array2D[np.float64])
assert_type(_uniform_1d_f64.cdf(0.2, _f64_0d_or_2d), onp.ArrayND[np.float64, _1nd])

# logcdf
assert_type(_uniform_0d_f64.logcdf(0.5), np.float64)
assert_type(_uniform_1d_f64.logcdf(_f64_2d), onp.Array2D[np.float64])
assert_type(_uniform_1d_f64.logcdf(_f64_nd), onp.ArrayND[np.float64, _1nd])
assert_type(_uniform_0d_f64.logcdf(0.2, 0.5), np.complex128 | Any)
assert_type(_uniform_1d_f64.logcdf(0.2, 0.5), onp.Array1D[np.complex128 | Any])
assert_type(_uniform_0d_f64.logcdf(_f64_1d, 0.5), onp.Array1D[np.complex128 | Any])
assert_type(_uniform_0d_f64.logcdf(0.2, _f64_1d), onp.Array1D[np.complex128 | Any])
assert_type(_uniform_0d_f64.logcdf(_f64_2d, 0.5), onp.Array2D[np.complex128 | Any])
assert_type(_uniform_0d_f64.logcdf(0.2, _f64_2d), onp.Array2D[np.complex128 | Any])
assert_type(_uniform_2d_f64.logcdf(_f64_1d, 0.5), onp.Array2D[np.complex128 | Any])
assert_type(_uniform_3d_f64.logcdf(_f64_2d, 0.5), onp.ArrayND[np.complex128 | Any] | Any)
assert_type(_uniform_1nd_f64.logcdf(_f64_1d, 0.5), onp.ArrayND[np.complex128 | Any, _1nd])
assert_type(_uniform_1d_f64.logcdf(_f64_nd, 0.5), onp.ArrayND[np.complex128 | Any] | Any)
assert_type(_uniform_1d_f64.logcdf(0.2, _f64_nd), onp.ArrayND[np.complex128 | Any] | Any)

# __neg__
assert_type(-_uniform_0d_f64, ShiftedScaledDistribution[Uniform[_0d, np.float64], np.float64, _0d])
assert_type(-_uniform_1d_f64, ShiftedScaledDistribution[Uniform[_1d, np.float64], np.float64, _1d])
assert_type(-_uniform_2d_f64, ShiftedScaledDistribution[Uniform[_2d, np.float64], np.float64, _2d])
assert_type(-_uniform_1d_f32, ShiftedScaledDistribution[Uniform[_1d, np.float32], np.float32, _1d])

# __add__
assert_type(_uniform_1d_f64 + 1.0, ShiftedScaledDistribution[Uniform[_1d, np.float64], np.float64, _1d])
assert_type(_uniform_0d_f64 + _f64_1d, ShiftedScaledDistribution[Uniform[_0d, np.float64], np.float64, _1d])
assert_type(_uniform_0d_f64 + _f32, ShiftedScaledDistribution[Uniform[_0d, np.float64], np.float64 | Any, _0d])
assert_type(_uniform_0d_f64 + _f32_1d, ShiftedScaledDistribution[Uniform[_0d, np.float64], np.float64 | Any, _1d])
assert_type(_uniform_1d_f64 + _py_f_1d, ShiftedScaledDistribution[Uniform[_1d, np.float64], np.float64, _1d])
assert_type(_uniform_1d_f64 + _f64_2d, ShiftedScaledDistribution[Uniform[_1d, np.float64], np.float64, _2d])
assert_type(_uniform_2d_f64 + _f64_3d, ShiftedScaledDistribution[Uniform[_2d, np.float64], np.float64, _3d])
assert_type(_uniform_2d_f64 + _f64_4d, ShiftedScaledDistribution[Uniform[_2d, np.float64], np.float64, tuple[Any, ...]])
assert_type(_uniform_1d_f32 + 1.0, ShiftedScaledDistribution[Uniform[_1d, np.float32], np.float32, _1d])
assert_type((_uniform_0d_f32 + 1.0).mean(), np.float32)

# loc
assert_type((_uniform_0d_f64 + _f64_1d).loc, onp.Array1D[np.float64])
assert_type((_uniform_0d_f64 + _f64_nd).loc, Any)

# __sub__ (same as __add__)
assert_type(_uniform_2d_f64 - 1.0, ShiftedScaledDistribution[Uniform[_2d, np.float64], np.float64, _2d])
assert_type(_uniform_1d_f32 - 1.0, ShiftedScaledDistribution[Uniform[_1d, np.float32], np.float32, _1d])

# __mul__ (same as __add__)
assert_type(_uniform_1d_f64 * 2.0, ShiftedScaledDistribution[Uniform[_1d, np.float64], np.float64, _1d])
assert_type(_uniform_1d_f32 * 2.0, ShiftedScaledDistribution[Uniform[_1d, np.float32], np.float32, _1d])

# __truediv__ (same as __add__)
assert_type(_uniform_3d_f64 / 2.0, ShiftedScaledDistribution[Uniform[_3d, np.float64], np.float64, _3d])
assert_type(_uniform_1d_f32 / 2.0, ShiftedScaledDistribution[Uniform[_1d, np.float32], np.float32, _1d])

# __rtruediv__
assert_type(1 / _uniform_1d_f64, MonotonicTransformedDistribution[Uniform[_1d, np.float64], _1d])
assert_type(2 / _uniform_1d_f64, ContinuousDistribution[np.float64, _1d])
assert_type(2 / _uniform_1d_f32, ContinuousDistribution[np.float32, _1d])
assert_type(_f32 / _uniform_1d_f64, ContinuousDistribution[np.float64 | Any, _1d])
assert_type(_f64_1d / _uniform_0d_f64, ContinuousDistribution[np.float64 | Any, tuple[Any, ...]])

# __pow__
assert_type(_uniform_1d_f64**2, MonotonicTransformedDistribution[Uniform[_1d, np.float64], _1d])

# __rpow__
assert_type(2.5**_uniform_1d_f64, MonotonicTransformedDistribution[Uniform[_1d, np.float64], _1d])

# truncate
assert_type(truncate(_uniform_0d_f64), TruncatedDistribution[Uniform[_0d, np.float64], _0d])
assert_type(truncate(_uniform_0d_f64, 0, 1), TruncatedDistribution[Uniform[_0d, np.float64], _0d])
assert_type(truncate(_uniform_1d_f64), TruncatedDistribution[Uniform[_1d, np.float64], _1d])
assert_type(truncate(_uniform_1d_f64, 0, 1), TruncatedDistribution[Uniform[_1d, np.float64], _1d])
assert_type(truncate(_uniform_1d_f64, _f64_1d, _f64_1d), TruncatedDistribution[Uniform[_1d, np.float64], _1d])
assert_type(truncate(_uniform_2d_f64), TruncatedDistribution[Uniform[_2d, np.float64], _2d])
assert_type(truncate(_uniform_2d_f64, 0, 1), TruncatedDistribution[Uniform[_2d, np.float64], _2d])
assert_type(truncate(_uniform_2d_f64, _f64_1d, _f64_1d), TruncatedDistribution[Uniform[_2d, np.float64], _2d])
assert_type(truncate(_uniform_2d_f64, _f64_2d, _f64_2d), TruncatedDistribution[Uniform[_2d, np.float64], _2d])
assert_type(truncate(_uniform_0d_f64, 0, _f64_1d), TruncatedDistribution[Uniform[_0d, np.float64], _1nd] | Any)
assert_type(truncate(_uniform_0d_f64, 0, _f64_1d).mean(), onp.ArrayND[np.float64, _1nd] | Any)
assert_type(truncate(_uniform_nd_f64, 0, 1).mean(), Any)
assert_type(truncate(Uniform(a=_f64_nd, b=1), 0, 1).mean(), Any)
assert_type(truncate(_uniform_3d_f64), TruncatedDistribution[Uniform[_3d, np.float64], _3d])

# order_statistic
assert_type(order_statistic(_uniform_0d_f64, r=0, n=1), OrderStatisticDistribution[Uniform[_0d, np.float64], _0d])
assert_type(order_statistic(_uniform_1d_f64, r=0, n=1), OrderStatisticDistribution[Uniform[_1d, np.float64], _1d])
assert_type(order_statistic(_uniform_1d_f64, r=_i64_1d, n=_i64_1d), OrderStatisticDistribution[Uniform[_1d, np.float64], _1d])
assert_type(order_statistic(_uniform_2d_f64, r=0, n=1), OrderStatisticDistribution[Uniform[_2d, np.float64], _2d])
assert_type(order_statistic(_uniform_2d_f64, r=_i64_1d, n=_i64_1d), OrderStatisticDistribution[Uniform[_2d, np.float64], _2d])
assert_type(order_statistic(_uniform_2d_f64, r=_i64_2d, n=_i64_2d), OrderStatisticDistribution[Uniform[_2d, np.float64], _2d])
assert_type(order_statistic(_uniform_0d_f64, r=_i64_1d, n=1), OrderStatisticDistribution[Uniform[_0d, np.float64], _1nd] | Any)
assert_type(order_statistic(_uniform_0d_f64, r=_i64_1d, n=1).mean(), onp.ArrayND[np.float64, _1nd] | Any)
assert_type(order_statistic(_uniform_nd_f64, r=0, n=1).mean(), Any)
assert_type(order_statistic(Uniform(a=_f64_nd, b=1), r=0, n=1).mean(), Any)
assert_type(order_statistic(_uniform_3d_f64, r=0, n=1), OrderStatisticDistribution[Uniform[_3d, np.float64], _3d])

# exp
assert_type(exp(_uniform_0d_f64), MonotonicTransformedDistribution[Uniform[_0d, np.float64], _0d])
assert_type(exp(_uniform_1d_f64), MonotonicTransformedDistribution[Uniform[_1d, np.float64], _1d])
assert_type(exp(_uniform_2d_f64), MonotonicTransformedDistribution[Uniform[_2d, np.float64], _2d])
assert_type(exp(_uniform_3d_f64), MonotonicTransformedDistribution[Uniform[_3d, np.float64], _3d])
assert_type(exp(_uniform_nd_f64).mean(), Any)
assert_type(exp(Normal(mu=_f64_nd, sigma=1)).mean(), Any)
assert_type(exp(Uniform(a=_f64_nd, b=1)).mean(), Any)

# log
assert_type(log(_uniform_0d_f64), MonotonicTransformedDistribution[Uniform[_0d, np.float64], _0d])
assert_type(log(_uniform_1d_f64), MonotonicTransformedDistribution[Uniform[_1d, np.float64], _1d])
assert_type(log(_uniform_2d_f64), MonotonicTransformedDistribution[Uniform[_2d, np.float64], _2d])
assert_type(log(_uniform_3d_f64), MonotonicTransformedDistribution[Uniform[_3d, np.float64], _3d])
assert_type(log(_uniform_nd_f64).mean(), Any)
assert_type(log(Uniform(a=_f64_nd, b=1)).mean(), Any)

# abs
assert_type(abs(_uniform_0d_f64), FoldedDistribution[Uniform[_0d, np.float64], np.float64, _0d])
assert_type(abs(_uniform_1d_f64), FoldedDistribution[Uniform[_1d, np.float64], np.float64, _1d])
assert_type(abs(_uniform_2d_f64), FoldedDistribution[Uniform[_2d, np.float64], np.float64, _2d])
assert_type(abs(_uniform_3d_f64), FoldedDistribution[Uniform[_3d, np.float64], np.float64, _3d])
assert_type(abs(_uniform_1nd_f64), FoldedDistribution[Uniform[_1nd, np.float64], np.float64, _1nd])
assert_type(abs(_uniform_nd_f64), FoldedDistribution[Uniform[tuple[Any, ...], np.float64], np.float64, tuple[Any, ...]])
assert_type(abs(_uniform_1d_f32), FoldedDistribution[Uniform[_1d, np.float32], np.float32, _1d])

# Mixture
assert_type(Mixture([_uniform_0d_f64, _uniform_0d_f64]), Mixture[np.float64])
assert_type(Mixture([_uniform_0d_f64, _binomial_0d]), Mixture[np.float64])

###
# make_distribution

assert_subtype[ContinuousDistribution[np.float64, _0d]](make_distribution(_DuckRV())(quack=1.0))
assert_type(make_distribution(_DuckRV())(quack=_f64_1d).cdf(1.0), onp.Array1D[np.float64])
assert_subtype[ContinuousDistribution[np.float64, _0d]](make_distribution(_MultiDuckRV())(quack=1.0))
assert_type(make_distribution(_CDFDuckRV())(quack=_f64_1d).cdf(1.0), onp.Array1D[np.float64])
assert_subtype[ContinuousDistribution[np.float64, _0d]](make_distribution(_ICDFDuckRV())(quack=1.0))
assert_subtype[ContinuousDistribution[np.float64, _0d]](make_distribution(_ArraySupportDuckRV())(quack=1.0))
assert_subtype[DiscreteDistribution[np.float64, _0d]](make_distribution(_DiscreteDuckRV())(n=9, p=0.5))
assert_type(make_distribution(_DiscreteDuckRV())(n=_i64_1d, p=_f64_1d).cdf(1.0), onp.Array1D[np.float64])

_LogUniform = make_distribution(distributions.loguniform)
assert_type(_LogUniform(a=1.0, b=2.0).cdf(1.0), np.float64)
assert_type(_LogUniform(a=_f64_1d, b=_f64_1d, cache_policy="no_cache").cdf(1.0), onp.Array1D[np.float64])
assert_type(_LogUniform(a=_f64_1d, b=_f64_1d, dtype=np.float64, xp=np).cdf(1.0), onp.Array1D[np.float64])
assert_type(_LogUniform(a=_f64_2d, b=_f64_2d).cdf(1.0), onp.Array2D[np.float64])
assert_type(_LogUniform(a=_f64_nd, b=_f64_nd).cdf(1.0), onp.ArrayND[np.float64, _1nd])  # pyrefly:ignore[assert-type]
assert_type(_LogUniform(a=_f64_nd, b=_f64_nd).mean(), onp.ArrayND[np.float64, _1nd])  # pyrefly:ignore[assert-type]
assert_type(_LogUniform(a=1.0, b=_f64_1d).mean(), onp.ArrayND[np.float64, tuple[int, *tuple[Any, ...]]] | Any)
assert_type(_LogUniform(a=1.0, b=2.0).a, Any)

_Geometric = make_distribution(distributions.geom)
assert_type(_Geometric(p=0.5).cdf(1.0), np.float64)
assert_type(_Geometric(p=_f64_1d, validation_policy="skip_all").cdf(1.0), onp.Array1D[np.float64])
assert_type(_Geometric(p=_f64_1d, dtype=np.float64, device="cpu").cdf(1.0), onp.Array1D[np.float64])
assert_type(_Geometric(p=_f64_2d).cdf(1.0), onp.Array2D[np.float64])
assert_type(_Geometric(p=_f64_nd).cdf(1.0), onp.ArrayND[np.float64, _1nd])  # pyrefly:ignore[assert-type]
assert_type(_Geometric(p=_f64_nd).mean(), onp.ArrayND[np.float64, _1nd])  # pyrefly:ignore[assert-type]
assert_type(_Geometric(p=0.5).p, Any)
