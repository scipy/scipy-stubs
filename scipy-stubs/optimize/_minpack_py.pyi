from collections.abc import Callable, Mapping, Sequence
from typing import Any, Concatenate, Literal, NotRequired, Unpack, final, overload, type_check_only
from typing_extensions import TypedDict

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc

from ._constraints import Bounds
from ._differentiable_functions import _Workers
from ._lsq.least_squares import _ToCallback
from scipy._typing import XPArray
from scipy.sparse._typing import _Sparse2D

__all__ = ["curve_fit", "fixed_point", "fsolve", "leastsq"]

###

# workaround for https://github.com/python/mypy/issues/22723
type _Fun[XT, FT] = Callable[Concatenate[XT, ...], FT] | Callable[[XT], FT]

type _ToFloat0D = onp.ToFloat | onp.Array0D[npc.floating | npc.integer | np.bool]
type _ToComplex0D = onp.ToComplex | onp.Array0D[npc.number | np.bool]

type _Float1D = onp.Array1D[np.float64]
type _Float2D = onp.Array2D[np.float64]

type _Fun1D = _Fun[_Float1D, onp.ToFloat | onp.ToFloat1D]
type _Fun2D = _Fun[_Float2D, onp.ToFloat1D]
type _Jac1D = _Fun[_Float1D, onp.ToFloat2D]
type _Jac2D = _Fun[_Float2D, onp.ToFloat2D]

type _FloatBounds = Sequence[float | onp.ToFloat1D] | onp.ToFloat1D | onp.ToFloat2D

type _JacMethod = Literal["2-point", "3-point", "cs"]
type _CurveFitMethod = Literal["lm", "trf", "dogbox"]
type _NanPolicy = Literal["raise", "omit"]  # no "propagate"
type _IERFlag = Literal[1, 2, 3, 4, 5, 6, 7, 8]
type _IERFlagSolve = Literal[0, 1, 2, 3, 4, 5]

@final
@type_check_only
class _KwargsCurveFit(TypedDict, total=False):
    ftol: onp.ToFloat | None  # = 1.49012e-8
    xtol: onp.ToFloat | None  # = 1.49012e-8
    gtol: onp.ToFloat | None  # = 0.0

    # leastsq
    col_deriv: bool  # = False
    maxfev: onp.ToJustInt  # = 0
    epsfcn: onp.ToFloat | None  # = finfo(dtype).eps
    factor: onp.ToFloat | None  # = 100.0
    diag: onp.ToFloat1D | None  # = None

    # least_squares
    x_scale: onp.ToFloat | onp.ToFloatND | Literal["jac"] | None
    f_scale: onp.ToFloat
    loss: _Fun[_Float1D, onp.ToFloat2D] | Literal["linear", "soft_l1", "huber", "cauchy", "arctan"]
    diff_step: onp.ToFloat | onp.ToFloat1D | None
    tr_solver: Literal["exact", "lsmr"] | None
    tr_options: Mapping[str, object] | None
    jac_sparsity: onp.ToFloat2D | _Sparse2D[npc.floating | npc.integer] | None
    max_nfev: onp.ToJustInt | None  # = None
    verbose: Literal[0, 1, 2]
    kwargs: Mapping[str, object] | None
    callback: _ToCallback | None
    workers: _Workers | None

@type_check_only
class _InfoDictBase(TypedDict):
    nfev: int
    fvec: _Float1D | Any

@type_check_only
class _InfoDictSolve(_InfoDictBase, TypedDict, closed=True):
    njev: NotRequired[int]  # only if `fprime` is given
    fjac: _Float2D
    r: _Float1D
    qtf: _Float1D

@type_check_only
class _InfoDictLSQ(_InfoDictBase, TypedDict, closed=True):
    njev: NotRequired[int]  # only if `Dfun` is given
    fjac: _Float2D
    ipvt: onp.Array1D[np.int32]
    qtf: _Float1D

type _InfoDictCurveFit = _InfoDictLSQ | Any  # only `nfev` and `fvec` if `method != "lm"`

###

#
@overload  # full_output=False (default)
def fsolve(
    func: _Fun1D,
    x0: onp.ToFloat | onp.ToFloat1D,
    args: object = (),
    fprime: _Jac1D | None = None,
    full_output: onp.ToFalse = False,
    col_deriv: bool = False,
    xtol: onp.ToFloat | None = 1.49012e-8,
    maxfev: onp.ToJustInt = 0,
    band: tuple[int, int] | None = None,
    epsfcn: onp.ToFloat | None = None,
    factor: onp.ToFloat | None = 100,
    diag: onp.ToFloat1D | None = None,
) -> _Float1D: ...
@overload  # full_output=True (positional)
def fsolve(
    func: _Fun1D,
    x0: onp.ToFloat | onp.ToFloat1D,
    args: object,
    fprime: _Jac1D | None,
    full_output: onp.ToTrue,
    col_deriv: bool = False,
    xtol: onp.ToFloat | None = 1.49012e-8,
    maxfev: onp.ToJustInt = 0,
    band: tuple[int, int] | None = None,
    epsfcn: onp.ToFloat | None = None,
    factor: onp.ToFloat | None = 100,
    diag: onp.ToFloat1D | None = None,
) -> tuple[_Float1D, _InfoDictSolve, _IERFlagSolve, str]: ...
@overload  # full_output=True (keyword)
def fsolve(
    func: _Fun1D,
    x0: onp.ToFloat | onp.ToFloat1D,
    args: object = (),
    fprime: _Jac1D | None = None,
    *,
    full_output: onp.ToTrue,
    col_deriv: bool = False,
    xtol: onp.ToFloat | None = 1.49012e-8,
    maxfev: onp.ToJustInt = 0,
    band: tuple[int, int] | None = None,
    epsfcn: onp.ToFloat | None = None,
    factor: onp.ToFloat | None = 100,
    diag: onp.ToFloat1D | None = None,
) -> tuple[_Float1D, _InfoDictSolve, _IERFlagSolve, str]: ...

#
@overload  # full_output=False (default)
def leastsq(
    func: _Fun1D,
    x0: onp.ToFloat | onp.ToFloat1D,
    args: object = (),
    Dfun: _Jac1D | None = None,
    full_output: onp.ToFalse = False,
    col_deriv: bool = False,
    ftol: onp.ToFloat | None = 1.49012e-8,
    xtol: onp.ToFloat | None = 1.49012e-8,
    gtol: onp.ToFloat | None = 0.0,
    maxfev: onp.ToJustInt = 0,
    epsfcn: onp.ToFloat | None = None,
    factor: onp.ToFloat | None = 100,
    diag: onp.ToFloat1D | None = None,
) -> tuple[_Float1D, _IERFlag]: ...
@overload  # full_output=True (positional)
def leastsq(
    func: _Fun1D,
    x0: onp.ToFloat | onp.ToFloat1D,
    args: object,
    Dfun: _Jac1D | None,
    full_output: onp.ToTrue,
    col_deriv: bool = False,
    ftol: onp.ToFloat | None = 1.49012e-8,
    xtol: onp.ToFloat | None = 1.49012e-8,
    gtol: onp.ToFloat | None = 0.0,
    maxfev: onp.ToJustInt = 0,
    epsfcn: onp.ToFloat | None = None,
    factor: onp.ToFloat | None = 100,
    diag: onp.ToFloat1D | None = None,
) -> tuple[_Float1D, _Float2D | None, _InfoDictLSQ, str, Literal[0, _IERFlag]]: ...
@overload  # full_output=True (keyword)
def leastsq(
    func: _Fun1D,
    x0: onp.ToFloat | onp.ToFloat1D,
    args: object = (),
    Dfun: _Jac1D | None = None,
    *,
    full_output: onp.ToTrue,
    col_deriv: bool = False,
    ftol: onp.ToFloat | None = 1.49012e-8,
    xtol: onp.ToFloat | None = 1.49012e-8,
    gtol: onp.ToFloat | None = 0.0,
    maxfev: onp.ToJustInt = 0,
    epsfcn: onp.ToFloat | None = None,
    factor: onp.ToFloat | None = 100,
    diag: onp.ToFloat1D | None = None,
) -> tuple[_Float1D, _Float2D | None, _InfoDictLSQ, str, Literal[0, _IERFlag]]: ...

#
@overload  # 1-d `x`, full-output=False
def curve_fit(
    f: _Fun1D,
    xdata: onp.ToFloatStrict1D,
    ydata: onp.ToFloat | onp.ToFloat1D,
    p0: onp.ToFloat | onp.ToFloat1D | None = None,
    sigma: onp.ToFloat | onp.ToFloat1D | onp.ToFloat2D | None = None,
    absolute_sigma: bool = False,
    check_finite: bool | None = None,
    bounds: _FloatBounds | Bounds = ...,  # = (-np.inf, np.inf)
    method: _CurveFitMethod | None = None,
    jac: _Jac1D | _JacMethod | None = None,
    *,
    full_output: onp.ToFalse = False,
    nan_policy: _NanPolicy | None = None,
    **kwargs: Unpack[_KwargsCurveFit],
) -> tuple[_Float1D, _Float2D]: ...
@overload  # 1-d `x`, full-output=True
def curve_fit(
    f: _Fun1D,
    xdata: onp.ToFloatStrict1D,
    ydata: onp.ToFloat | onp.ToFloat1D,
    p0: onp.ToFloat | onp.ToFloat1D | None = None,
    sigma: onp.ToFloat | onp.ToFloat1D | onp.ToFloat2D | None = None,
    absolute_sigma: bool = False,
    check_finite: bool | None = None,
    bounds: _FloatBounds | Bounds = ...,  # = (-np.inf, np.inf)
    method: _CurveFitMethod | None = None,
    jac: _Jac1D | _JacMethod | None = None,
    *,
    full_output: onp.ToTrue,
    nan_policy: _NanPolicy | None = None,
    **kwargs: Unpack[_KwargsCurveFit],
) -> tuple[_Float1D, _Float2D, _InfoDictCurveFit, str, _IERFlag]: ...
@overload  # 2-d `x`, full-output=False
def curve_fit(
    f: _Fun2D,
    xdata: onp.ToFloatStrict2D,
    ydata: onp.ToFloat | onp.ToFloat1D,
    p0: onp.ToFloat | onp.ToFloat1D | None = None,
    sigma: onp.ToFloat | onp.ToFloat1D | onp.ToFloat2D | None = None,
    absolute_sigma: bool = False,
    check_finite: bool | None = None,
    bounds: _FloatBounds | Bounds = ...,  # = (-np.inf, np.inf)
    method: _CurveFitMethod | None = None,
    jac: _Jac2D | _JacMethod | None = None,
    *,
    full_output: onp.ToFalse = False,
    nan_policy: _NanPolicy | None = None,
    **kwargs: Unpack[_KwargsCurveFit],
) -> tuple[_Float1D, _Float2D]: ...
@overload  # 2-d `x`, full-output=True
def curve_fit(
    f: _Fun2D,
    xdata: onp.ToFloatStrict2D,
    ydata: onp.ToFloat | onp.ToFloat1D,
    p0: onp.ToFloat | onp.ToFloat1D | None = None,
    sigma: onp.ToFloat | onp.ToFloat1D | onp.ToFloat2D | None = None,
    absolute_sigma: bool = False,
    check_finite: bool | None = None,
    bounds: _FloatBounds | Bounds = ...,  # = (-np.inf, np.inf)
    method: _CurveFitMethod | None = None,
    jac: _Jac2D | _JacMethod | None = None,
    *,
    full_output: onp.ToTrue,
    nan_policy: _NanPolicy | None = None,
    **kwargs: Unpack[_KwargsCurveFit],
) -> tuple[_Float1D, _Float2D, _InfoDictCurveFit, str, _IERFlag]: ...
@overload  # any other `x`, full-output=False
def curve_fit[XT](
    f: _Fun1D | _Fun2D | _Fun[XT, onp.ToFloat | onp.ToFloat1D],
    xdata: onp.ToFloat1D | onp.ToFloat2D | XT,
    ydata: onp.ToFloat | onp.ToFloat1D,
    p0: onp.ToFloat | onp.ToFloat1D | None = None,
    sigma: onp.ToFloat | onp.ToFloat1D | onp.ToFloat2D | None = None,
    absolute_sigma: bool = False,
    check_finite: bool | None = None,
    bounds: _FloatBounds | Bounds = ...,  # = (-np.inf, np.inf)
    method: _CurveFitMethod | None = None,
    jac: _Jac1D | _Jac2D | _Fun[XT, onp.ToFloat2D] | _JacMethod | None = None,
    *,
    full_output: onp.ToFalse = False,
    nan_policy: _NanPolicy | None = None,
    **kwargs: Unpack[_KwargsCurveFit],
) -> tuple[_Float1D, _Float2D]: ...
@overload  # any other `x`, full-output=True
def curve_fit[XT](
    f: _Fun1D | _Fun2D | _Fun[XT, onp.ToFloat | onp.ToFloat1D],
    xdata: onp.ToFloat1D | onp.ToFloat2D | XT,
    ydata: onp.ToFloat | onp.ToFloat1D,
    p0: onp.ToFloat | onp.ToFloat1D | None = None,
    sigma: onp.ToFloat | onp.ToFloat1D | onp.ToFloat2D | None = None,
    absolute_sigma: bool = False,
    check_finite: bool | None = None,
    bounds: _FloatBounds | Bounds = ...,  # = (-np.inf, np.inf)
    method: _CurveFitMethod | None = None,
    jac: _Jac1D | _Jac2D | _Fun[XT, onp.ToFloat2D] | _JacMethod | None = None,
    *,
    full_output: onp.ToTrue,
    nan_policy: _NanPolicy | None = None,
    **kwargs: Unpack[_KwargsCurveFit],
) -> tuple[_Float1D, _Float2D, _InfoDictCurveFit, str, _IERFlag]: ...

#
@overload  # array API
def fixed_point[ArrayT: XPArray](
    func: _Fun[Any, XPArray],
    x0: ArrayT,
    args: tuple[object, ...] = (),
    xtol: onp.ToFloat = 1e-8,
    maxiter: onp.ToJustInt = 500,
    method: Literal["del2", "iteration"] = "del2",
) -> ArrayT: ...
@overload  # 0-d real, method="del2"  (default)
def fixed_point(
    func: _Fun[np.float64, _ToFloat0D] | _Fun[float, _ToFloat0D],
    x0: onp.ToFloat,
    args: tuple[object, ...] = (),
    xtol: onp.ToFloat = 1e-8,
    maxiter: onp.ToJustInt = 500,
    method: Literal["del2"] = "del2",
) -> onp.Array0D[np.float64]: ...
@overload  # 0-d real, method="iteration"
def fixed_point[OutT: _ToFloat0D](
    func: _Fun[np.float64, OutT] | _Fun[float, OutT],
    x0: onp.ToFloat,
    args: tuple[object, ...] = (),
    xtol: onp.ToFloat = 1e-8,
    maxiter: onp.ToJustInt = 500,
    *,
    method: Literal["iteration"],
) -> OutT: ...
@overload  # 0-d complex, method="del2"  (default)
def fixed_point(
    func: _Fun[np.complex128, _ToComplex0D] | _Fun[complex, _ToComplex0D],
    x0: onp.ToJustComplex,
    args: tuple[object, ...] = (),
    xtol: onp.ToFloat = 1e-8,
    maxiter: onp.ToJustInt = 500,
    method: Literal["del2"] = "del2",
) -> onp.Array0D[np.complex128]: ...
@overload  # 0-d complex, method="iteration"
def fixed_point[OutT: _ToComplex0D](
    func: _Fun[np.complex128, OutT] | _Fun[complex, OutT],
    x0: onp.ToJustComplex,
    args: tuple[object, ...] = (),
    xtol: onp.ToFloat = 1e-8,
    maxiter: onp.ToJustInt = 500,
    *,
    method: Literal["iteration"],
) -> OutT: ...
@overload  # 1-d real
def fixed_point(
    func: _Fun[_Float1D, onp.Array1D[npc.floating | npc.integer]],
    x0: onp.ToFloatStrict1D,
    args: tuple[object, ...] = (),
    xtol: onp.ToFloat = 1e-8,
    maxiter: onp.ToJustInt = 500,
    method: Literal["del2", "iteration"] = "del2",
) -> _Float1D: ...
@overload  # 1-d complex
def fixed_point(
    func: _Fun[onp.Array1D[np.complex128], onp.Array1D[npc.number]],
    x0: onp.ToJustComplexStrict1D,
    args: tuple[object, ...] = (),
    xtol: onp.ToFloat = 1e-8,
    maxiter: onp.ToJustInt = 500,
    method: Literal["del2", "iteration"] = "del2",
) -> onp.Array1D[np.complex128]: ...
@overload  # 2-d real
def fixed_point(
    func: _Fun[_Float2D, onp.Array2D[npc.floating | npc.integer]],
    x0: onp.ToFloatStrict2D,
    args: tuple[object, ...] = (),
    xtol: onp.ToFloat = 1e-8,
    maxiter: onp.ToJustInt = 500,
    method: Literal["del2", "iteration"] = "del2",
) -> _Float2D: ...
@overload  # 2-d complex
def fixed_point(
    func: _Fun[onp.Array2D[np.complex128], onp.Array2D[npc.number]],
    x0: onp.ToJustComplexStrict2D,
    args: tuple[object, ...] = (),
    xtol: onp.ToFloat = 1e-8,
    maxiter: onp.ToJustInt = 500,
    method: Literal["del2", "iteration"] = "del2",
) -> onp.Array2D[np.complex128]: ...
@overload  # 3-d real
def fixed_point(
    func: _Fun[onp.Array3D[np.float64], onp.Array3D[npc.floating | npc.integer]],
    x0: onp.ToFloatStrict3D,
    args: tuple[object, ...] = (),
    xtol: onp.ToFloat = 1e-8,
    maxiter: onp.ToJustInt = 500,
    method: Literal["del2", "iteration"] = "del2",
) -> onp.Array3D[np.float64]: ...
@overload  # 3-d complex
def fixed_point(
    func: _Fun[onp.Array3D[np.complex128], onp.Array3D[npc.number]],
    x0: onp.ToJustComplexStrict3D,
    args: tuple[object, ...] = (),
    xtol: onp.ToFloat = 1e-8,
    maxiter: onp.ToJustInt = 500,
    method: Literal["del2", "iteration"] = "del2",
) -> onp.Array3D[np.complex128]: ...
@overload  # N-d real
def fixed_point(
    func: _Fun[onp.ArrayND[np.float64], onp.ArrayND[npc.floating | npc.integer]],
    x0: onp.ToFloatND,
    args: tuple[object, ...] = (),
    xtol: onp.ToFloat = 1e-8,
    maxiter: onp.ToJustInt = 500,
    method: Literal["del2", "iteration"] = "del2",
) -> onp.ArrayND[np.float64]: ...
@overload  # N-d complex
def fixed_point(
    func: _Fun[onp.ArrayND[np.complex128], onp.ArrayND[npc.number]],
    x0: onp.ToJustComplexND,
    args: tuple[object, ...] = (),
    xtol: onp.ToFloat = 1e-8,
    maxiter: onp.ToJustInt = 500,
    method: Literal["del2", "iteration"] = "del2",
) -> onp.ArrayND[np.complex128]: ...
