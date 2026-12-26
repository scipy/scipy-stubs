from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Concatenate, Final, Generic, Literal, NamedTuple, Never, overload, type_check_only
from typing_extensions import TypeVar

import numpy as np
import optype as op
import optype.numpy as onp
import optype.numpy.compat as npc

from ._common import ConfidenceInterval
from ._stats_py import SignificanceResult
from ._typing import Alternative, NanPolicy
from scipy._typing import XPArray

__all__ = [
    "barnard_exact",
    "boschloo_exact",
    "cramervonmises",
    "cramervonmises_2samp",
    "epps_singleton_2samp",
    "poisson_means_test",
    "somersd",
    "tukey_hsd",
]

###

type _JustAnyShape = tuple[Never, Never, Never, Never]  # workaround for https://github.com/microsoft/pyright/issues/10232

type _AsF64ND = onp.ToArrayND[float, npc.floating64 | npc.integer | np.bool]
type _AsF64Strict1D = onp.ToArrayStrict1D[float, npc.floating64 | npc.integer | np.bool]
type _AsF64StrictND = onp.ArrayND[npc.floating64 | npc.integer | np.bool, _JustAnyShape]
type _AsF32StrictND = onp.ArrayND[np.float32, _JustAnyShape]

# workaround for https://github.com/python/mypy/issues/22723
type _ToCDF = (
    str
    | Callable[Concatenate[onp.ArrayND[np.float64], ...], onp.ToFloat | onp.ToFloatND]
    | Callable[[onp.ArrayND[np.float64]], onp.ToFloat | onp.ToFloatND]
)
type _ToXPCDF = Callable[Concatenate[Any, ...], XPArray] | Callable[[Any], XPArray]
type _ToCDFArgs = tuple[onp.ToFloat, ...]

type _CV2Method = Literal["auto", "asymptotic", "exact"]

_FloatOrNDT = TypeVar("_FloatOrNDT", bound=np.float32 | np.float64 | onp.ArrayND[np.float64] | XPArray, default=Any)

###

class Epps_Singleton_2sampResult(NamedTuple, Generic[_FloatOrNDT]):
    statistic: _FloatOrNDT  # readonly
    pvalue: _FloatOrNDT  # readonly

class CramerVonMisesResult(Generic[_FloatOrNDT]):
    statistic: _FloatOrNDT  # readonly
    pvalue: _FloatOrNDT  # readonly
    def __init__(self, /, statistic: _FloatOrNDT, pvalue: _FloatOrNDT) -> None: ...

class TukeyHSDResult:
    statistic: Final[onp.Array2D[np.float64 | Any]]
    pvalue: Final[onp.Array2D[np.float64]]
    _ntreatments: Final[int]
    _df: Final[int]
    _stand_err: Final[float]

    def __init__(
        self,
        /,
        statistic: onp.Array2D[np.float64 | Any],
        pvalue: onp.Array2D[np.float64],
        _ntreatments: int,
        _df: int,
        _stand_err: float,
    ) -> None: ...

    _ci: ConfidenceInterval | None
    _ci_cl: float | None

    def confidence_interval(
        self, /, confidence_level: float | np.float64 = 0.95
    ) -> ConfidenceInterval[onp.Array2D[np.float64]]: ...

@dataclass
class BoschlooExactResult:
    statistic: Final[float]
    pvalue: Final[float]

@dataclass
class SomersDResult:
    statistic: Final[float]
    pvalue: Final[float]
    table: Final[onp.Array2D[np.int_]]

@type_check_only
class _SomersDResult(SomersDResult):
    correlation: float

@dataclass
class BarnardExactResult:
    statistic: Final[float]
    pvalue: Final[float]

@overload  # array API
def epps_singleton_2samp[ArrayT: XPArray](
    x: ArrayT,
    y: XPArray,
    t: onp.ToFloatND | XPArray = (0.4, 0.8),
    *,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool = False,
) -> Epps_Singleton_2sampResult[ArrayT]: ...
@overload  # ?d +f64, ?d|1d +f64  (workaround)
def epps_singleton_2samp(
    x: _AsF64StrictND,
    y: _AsF64StrictND | _AsF64Strict1D,
    t: onp.ToFloatND = (0.4, 0.8),
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: onp.ToFalse = False,
) -> Epps_Singleton_2sampResult[np.float64 | Any]: ...
@overload  # ?d|1d +f64, ?d +f64  (workaround)
def epps_singleton_2samp(
    x: _AsF64StrictND | _AsF64Strict1D,
    y: _AsF64StrictND,
    t: onp.ToFloatND = (0.4, 0.8),
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: onp.ToFalse = False,
) -> Epps_Singleton_2sampResult[np.float64 | Any]: ...
@overload  # ?d ~f32, ?d|1d ~f32  (workaround)
def epps_singleton_2samp(
    x: _AsF32StrictND,
    y: _AsF32StrictND | onp.ToJustFloat32Strict1D,
    t: onp.ToFloatND = (0.4, 0.8),
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: onp.ToFalse = False,
) -> Epps_Singleton_2sampResult[np.float32 | Any]: ...
@overload  # ?d|1d ~f32, ?d ~f32  (workaround)
def epps_singleton_2samp(
    x: _AsF32StrictND | onp.ToJustFloat32Strict1D,
    y: _AsF32StrictND,
    t: onp.ToFloatND = (0.4, 0.8),
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: onp.ToFalse = False,
) -> Epps_Singleton_2sampResult[np.float32 | Any]: ...
@overload  # +f64, 1d
def epps_singleton_2samp(
    x: _AsF64Strict1D,
    y: _AsF64Strict1D,
    t: onp.ToFloatStrict1D = (0.4, 0.8),
    *,
    axis: Literal[0, -1] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: onp.ToFalse = False,
) -> Epps_Singleton_2sampResult[np.float64]: ...
@overload  # +f64, axis: None
def epps_singleton_2samp(
    x: _AsF64ND,
    y: _AsF64ND,
    t: onp.ToFloatND = (0.4, 0.8),
    *,
    axis: None,
    nan_policy: NanPolicy = "propagate",
    keepdims: onp.ToFalse = False,
) -> Epps_Singleton_2sampResult[np.float64]: ...
@overload  # ~f32, 1d
def epps_singleton_2samp(
    x: onp.ToJustFloat32Strict1D,
    y: onp.ToJustFloat32Strict1D,
    t: onp.ToFloatStrict1D = (0.4, 0.8),
    *,
    axis: Literal[0, -1] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: onp.ToFalse = False,
) -> Epps_Singleton_2sampResult[np.float32]: ...
@overload  # ~f32, axis: None
def epps_singleton_2samp(
    x: onp.ToJustFloat32_ND,
    y: onp.ToJustFloat32_ND,
    t: onp.ToFloatND = (0.4, 0.8),
    *,
    axis: None,
    nan_policy: NanPolicy = "propagate",
    keepdims: onp.ToFalse = False,
) -> Epps_Singleton_2sampResult[np.float32]: ...
@overload  # +f64, keepdims: True
def epps_singleton_2samp(
    x: _AsF64ND,
    y: _AsF64ND,
    t: onp.ToFloatND = (0.4, 0.8),
    *,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: onp.ToTrue,
) -> Epps_Singleton_2sampResult[onp.ArrayND[np.float64]]: ...
@overload  # fallback
def epps_singleton_2samp(
    x: onp.ToFloatND,
    y: onp.ToFloatND,
    t: onp.ToFloatND = (0.4, 0.8),
    *,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: onp.ToBool | onp.ToTrue = False,
) -> Epps_Singleton_2sampResult: ...
@overload  # array API
def cramervonmises[ArrayT: XPArray](
    rvs: ArrayT,
    cdf: _ToXPCDF,
    args: _ToCDFArgs = (),
    *,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool = False,
) -> CramerVonMisesResult[ArrayT]: ...
@overload  # ?d  (workaround)
def cramervonmises(
    rvs: onp.ArrayND[npc.floating | npc.integer | np.bool, _JustAnyShape],
    cdf: _ToCDF,
    args: _ToCDFArgs = (),
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: onp.ToFalse = False,
) -> CramerVonMisesResult[np.float64 | Any]: ...
@overload
def cramervonmises(
    rvs: onp.ToFloatStrict1D,
    cdf: _ToCDF,
    args: _ToCDFArgs = (),
    *,
    axis: Literal[0, -1] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: onp.ToFalse = False,
) -> CramerVonMisesResult[np.float64]: ...
@overload
def cramervonmises(
    rvs: onp.ToFloatND,
    cdf: _ToCDF,
    args: _ToCDFArgs = (),
    *,
    axis: None,
    nan_policy: NanPolicy = "propagate",
    keepdims: onp.ToFalse = False,
) -> CramerVonMisesResult[np.float64]: ...
@overload
def cramervonmises(
    rvs: onp.ToFloatND,
    cdf: _ToCDF,
    args: _ToCDFArgs = (),
    *,
    axis: int | tuple[int, ...] = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: onp.ToTrue,
) -> CramerVonMisesResult[onp.ArrayND[np.float64]]: ...
@overload
def cramervonmises(
    rvs: onp.ToFloatND,
    cdf: _ToCDF,
    args: _ToCDFArgs = (),
    *,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool = False,
) -> CramerVonMisesResult: ...

#
@overload  # array API
def cramervonmises_2samp[ArrayT: XPArray](
    x: ArrayT,
    y: XPArray,
    method: _CV2Method = "auto",
    *,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool = False,
) -> CramerVonMisesResult[ArrayT]: ...
@overload  # ?d +f64, ?d|1d +f64  (workaround)
def cramervonmises_2samp(
    x: _AsF64StrictND,
    y: _AsF64StrictND | _AsF64Strict1D,
    method: _CV2Method = "auto",
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: onp.ToFalse = False,
) -> CramerVonMisesResult[np.float64 | Any]: ...
@overload  # ?d|1d +f64, ?d +f64  (workaround)
def cramervonmises_2samp(
    x: _AsF64StrictND | _AsF64Strict1D,
    y: _AsF64StrictND,
    method: _CV2Method = "auto",
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: onp.ToFalse = False,
) -> CramerVonMisesResult[np.float64 | Any]: ...
@overload  # ?d ~f32, ?d|1d ~f32  (workaround)
def cramervonmises_2samp(
    x: _AsF32StrictND,
    y: _AsF32StrictND | onp.ToJustFloat32Strict1D,
    method: _CV2Method = "auto",
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: onp.ToFalse = False,
) -> CramerVonMisesResult[np.float32 | Any]: ...
@overload  # ?d|1d ~f32, ?d ~f32  (workaround)
def cramervonmises_2samp(
    x: _AsF32StrictND | onp.ToJustFloat32Strict1D,
    y: _AsF32StrictND,
    method: _CV2Method = "auto",
    *,
    axis: int = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: onp.ToFalse = False,
) -> CramerVonMisesResult[np.float32 | Any]: ...
@overload  # 1d, +f64
def cramervonmises_2samp(
    x: _AsF64Strict1D,
    y: _AsF64Strict1D,
    method: _CV2Method = "auto",
    *,
    axis: Literal[0, -1] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: onp.ToFalse = False,
) -> CramerVonMisesResult[np.float64]: ...
@overload  # +f64, axis: None
def cramervonmises_2samp(
    x: _AsF64ND,
    y: _AsF64ND,
    method: _CV2Method = "auto",
    *,
    axis: None,
    nan_policy: NanPolicy = "propagate",
    keepdims: onp.ToFalse = False,
) -> CramerVonMisesResult[np.float64]: ...
@overload  # 1d, ~f32
def cramervonmises_2samp(
    x: onp.ToJustFloat32Strict1D,
    y: onp.ToJustFloat32Strict1D,
    method: _CV2Method = "auto",
    *,
    axis: Literal[0, -1] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: onp.ToFalse = False,
) -> CramerVonMisesResult[np.float32]: ...
@overload  # x~f32, axis: None
def cramervonmises_2samp(
    x: onp.ToJustFloat32_ND,
    y: onp.ToJustFloat32_ND,
    method: _CV2Method = "auto",
    *,
    axis: None,
    nan_policy: NanPolicy = "propagate",
    keepdims: onp.ToFalse = False,
) -> CramerVonMisesResult[np.float32]: ...
@overload  # +f64, keepdims: True
def cramervonmises_2samp(
    x: _AsF64ND,
    y: _AsF64ND,
    method: _CV2Method = "auto",
    *,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: onp.ToTrue,
) -> CramerVonMisesResult[onp.ArrayND[np.float64]]: ...
@overload  # fallback
def cramervonmises_2samp(
    x: onp.ToFloatND,
    y: onp.ToFloatND,
    method: _CV2Method = "auto",
    *,
    axis: int | tuple[int, ...] | None = 0,
    nan_policy: NanPolicy = "propagate",
    keepdims: onp.ToBool | onp.ToTrue = False,
) -> CramerVonMisesResult: ...

#
def poisson_means_test(
    k1: int | npc.integer,
    n1: onp.ToFloat,
    k2: int | npc.integer,
    n2: onp.ToFloat,
    *,
    diff: float = 0,
    alternative: Alternative = "two-sided",
) -> SignificanceResult[np.float64]: ...

#
def somersd(
    x: onp.ToFloat1D | onp.ToFloat2D, y: onp.ToFloat1D | None = None, alternative: Alternative = "two-sided"
) -> _SomersDResult: ...

#
def barnard_exact(
    table: onp.ToInt2D, alternative: Alternative = "two-sided", pooled: bool = True, n: op.JustInt = 32
) -> BarnardExactResult: ...

#
def boschloo_exact(table: onp.ToInt2D, alternative: Alternative = "two-sided", n: op.JustInt = 32) -> BoschlooExactResult: ...

#
def tukey_hsd(arg0: onp.ToFloatND, arg1: onp.ToFloatND, /, *args: onp.ToFloatND, equal_var: bool = True) -> TukeyHSDResult: ...
