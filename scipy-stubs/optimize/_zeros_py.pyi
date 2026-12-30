from collections.abc import Callable, Sequence
from typing import Any, Concatenate, Final, Generic, Literal, NamedTuple, TypeVar, overload, type_check_only

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc

from ._optimize import OptimizeResult
from ._typing import MethodRootScalar
from scipy._typing import Float0D, Fn1, ToComplex0D, ToFloat0D, to_float64

__all__ = ["RootResults", "bisect", "brenth", "brentq", "newton", "ridder", "toms748"]

###

type _Flag = Literal["converged", "sign error", "convergence error", "value error", "No error"]
type _FlagKey = Literal[0, -1, -2, -3, -4, 1]

type _Fun0D = Callable[Concatenate[float, ...], ToFloat0D] | Callable[Concatenate[np.float64, ...], ToFloat0D]
type _FunComplex0D = Callable[Concatenate[complex, ...], ToComplex0D] | Callable[Concatenate[np.complex128, ...], ToComplex0D]
type _FunND[ShapeT: tuple[int, ...]] = Fn1[onp.Array[ShapeT, np.float64], onp.ToFloatND]
type _FunComplexND[ShapeT: tuple[int, ...]] = Fn1[onp.Array[ShapeT, np.complex128], onp.ToComplexND]

type _State = tuple[_FlagKey, Float0D]
type _Bracket = tuple[Float0D, Float0D]

_RT_co = TypeVar("_RT_co", bound=float | npc.inexact, default=Float0D, covariant=True)

@type_check_only
class _ArrayNewtonResult[ShapeT: tuple[int, ...], ScalarT: np.float64 | np.complex128](NamedTuple):
    root: onp.ArrayND[ScalarT, ShapeT]
    converged: onp.ArrayND[np.bool, ShapeT]
    zero_der: onp.ArrayND[np.bool, ShapeT]

###

CONVERGED: Final = "converged"  # 0  # undocumented
SIGNERR: Final = "sign error"  # -1  # undocumented
CONVERR: Final = "convergence error"  # -2  # undocumented
VALUEERR: Final = "value error"  # -3  # undocumented
INPROGRESS: Final = "No error"  # 1  # undocumented

flag_map: Final[dict[_FlagKey, _Flag]] = ...  # undocumented

class RootResults(OptimizeResult, Generic[_RT_co]):
    root: _RT_co  # readonly
    iterations: Final[int]
    function_calls: Final[int]
    converged: Final[bool]
    flag: Final[_Flag]
    method: Final[MethodRootScalar]

    def __init__(
        self, /, root: _RT_co, iterations: int, function_calls: int, flag: _FlagKey, method: MethodRootScalar
    ) -> None: ...

# undocumented
class TOMS748Solver:
    f: _Fun0D | None
    args: tuple[object, ...] | None
    function_calls: int
    iterations: int
    k: int
    ab: list[Float0D]  # size  2
    fab: list[Float0D]  # size 2
    d: Float0D | None
    fd: Float0D | None
    e: Float0D | None
    fe: Float0D | None
    disp: bool
    xtol: Float0D
    rtol: Float0D
    maxiter: int

    def __init__(self, /) -> None: ...
    def configure(self, /, xtol: Float0D, rtol: Float0D, maxiter: int, disp: bool, k: int) -> None: ...
    def _callf(self, /, x: Float0D, error: bool = True) -> onp.ToFloat: ...
    @overload
    def get_result[T](self, /, x: T, flag: Literal[0] = 0) -> tuple[T, int, int, Literal[0]]: ...
    @overload
    def get_result[T, KT: _FlagKey](self, /, x: T, flag: KT) -> tuple[T, int, int, KT]: ...
    def _update_bracket(self, /, c: Float0D, fc: Float0D) -> _Bracket: ...
    def start(self, /, f: _Fun0D, a: Float0D, b: Float0D, args: tuple[object, ...] = ()) -> _State: ...
    def get_status(self, /) -> _State: ...
    def iterate(self, /) -> _State: ...
    def solve(
        self,
        /,
        f: _Fun0D,
        a: Float0D,
        b: Float0D,
        args: tuple[object, ...] = (),
        xtol: Float0D = 2e-12,
        rtol: Float0D = ...,
        k: int = 2,
        maxiter: int = 100,
        disp: bool = True,
    ) -> _State: ...

# undocumented
def _update_bracket(ab: list[Float0D] | _Bracket, fab: list[Float0D] | _Bracket, c: Float0D, fc: Float0D) -> _Bracket: ...

# undocumented
@overload
def results_c[T](full_output: onp.ToFalse, r: T, method: MethodRootScalar) -> T: ...
@overload
def results_c[RT: float | npc.floating](
    full_output: onp.ToTrue, r: tuple[RT, int, int, _FlagKey], method: MethodRootScalar
) -> tuple[RT, RootResults[RT]]: ...

#
@overload
def newton(
    func: _Fun0D,
    x0: onp.ToFloat,
    fprime: _Fun0D | None = None,
    args: Sequence[object] = (),
    tol: onp.ToFloat = 1.48e-08,
    maxiter: onp.ToJustInt = 50,
    fprime2: _Fun0D | None = None,
    x1: onp.ToFloat | None = None,
    rtol: onp.ToFloat = 0.0,
    full_output: onp.ToFalse = False,
    disp: bool = True,
) -> np.float64 | Any: ...
@overload
def newton(
    func: _Fun0D,
    x0: onp.ToFloat,
    fprime: _Fun0D | None = None,
    args: Sequence[object] = (),
    tol: onp.ToFloat = 1.48e-08,
    maxiter: onp.ToJustInt = 50,
    fprime2: _Fun0D | None = None,
    x1: onp.ToFloat | None = None,
    rtol: onp.ToFloat = 0.0,
    *,
    full_output: onp.ToTrue,
    disp: bool = True,
) -> tuple[np.float64 | Any, RootResults[np.float64 | Any]]: ...
@overload
def newton(
    func: _FunComplex0D,
    x0: onp.ToJustComplex,
    fprime: _FunComplex0D | None = None,
    args: Sequence[object] = (),
    tol: onp.ToFloat = 1.48e-08,
    maxiter: onp.ToJustInt = 50,
    fprime2: _FunComplex0D | None = None,
    x1: onp.ToComplex | None = None,
    rtol: onp.ToFloat = 0.0,
    full_output: onp.ToFalse = False,
    disp: bool = True,
) -> np.complex128 | Any: ...
@overload
def newton(
    func: _FunComplex0D,
    x0: onp.ToJustComplex,
    fprime: _FunComplex0D | None = None,
    args: Sequence[object] = (),
    tol: onp.ToFloat = 1.48e-08,
    maxiter: onp.ToJustInt = 50,
    fprime2: _FunComplex0D | None = None,
    x1: onp.ToComplex | None = None,
    rtol: onp.ToFloat = 0.0,
    *,
    full_output: onp.ToTrue,
    disp: bool = True,
) -> tuple[np.complex128 | Any, RootResults[np.complex128 | Any]]: ...
@overload
def newton[ShapeT: tuple[int, ...]](
    func: _FunND[ShapeT],
    x0: onp.Array[ShapeT, to_float64],
    fprime: _FunND[ShapeT] | None = None,
    args: Sequence[object] = (),
    tol: onp.ToFloat = 1.48e-08,
    maxiter: onp.ToJustInt = 50,
    fprime2: _FunND[ShapeT] | None = None,
    x1: onp.Array[ShapeT, to_float64] | None = None,
    rtol: onp.ToFloat = 0.0,
    full_output: onp.ToFalse = False,
    disp: bool = True,
) -> onp.Array[ShapeT, np.float64]: ...
@overload
def newton[ShapeT: tuple[int, ...]](
    func: _FunND[ShapeT],
    x0: onp.Array[ShapeT, to_float64],
    fprime: _FunND[ShapeT] | None = None,
    args: Sequence[object] = (),
    tol: onp.ToFloat = 1.48e-08,
    maxiter: onp.ToJustInt = 50,
    fprime2: _FunND[ShapeT] | None = None,
    x1: onp.Array[ShapeT, to_float64] | None = None,
    rtol: onp.ToFloat = 0.0,
    *,
    full_output: onp.ToTrue,
    disp: bool = True,
) -> _ArrayNewtonResult[ShapeT, np.float64]: ...
@overload
def newton[ShapeT: tuple[int, ...]](
    func: _FunComplexND[ShapeT],
    x0: onp.Array[ShapeT, npc.complexfloating128 | npc.complexfloating64],
    fprime: _FunComplexND[ShapeT] | None = None,
    args: Sequence[object] = (),
    tol: onp.ToFloat = 1.48e-08,
    maxiter: onp.ToJustInt = 50,
    fprime2: _FunComplexND[ShapeT] | None = None,
    x1: onp.Array[ShapeT, npc.number] | None = None,
    rtol: onp.ToFloat = 0.0,
    full_output: onp.ToFalse = False,
    disp: bool = True,
) -> onp.Array[ShapeT, np.complex128]: ...
@overload
def newton[ShapeT: tuple[int, ...]](
    func: _FunComplexND[ShapeT],
    x0: onp.Array[ShapeT, npc.complexfloating128 | npc.complexfloating64],
    fprime: _FunComplexND[ShapeT] | None = None,
    args: Sequence[object] = (),
    tol: onp.ToFloat = 1.48e-08,
    maxiter: onp.ToJustInt = 50,
    fprime2: _FunComplexND[ShapeT] | None = None,
    x1: onp.Array[ShapeT, npc.number] | None = None,
    rtol: onp.ToFloat = 0.0,
    *,
    full_output: onp.ToTrue,
    disp: bool = True,
) -> _ArrayNewtonResult[ShapeT, np.complex128]: ...
@overload
def newton(
    func: _FunND[tuple[int]],
    x0: Sequence[onp.ToFloat],
    fprime: _FunND[tuple[int]] | None = None,
    args: Sequence[object] = (),
    tol: onp.ToFloat = 1.48e-08,
    maxiter: onp.ToJustInt = 50,
    fprime2: _FunND[tuple[int]] | None = None,
    x1: onp.ToFloat1D | None = None,
    rtol: onp.ToFloat = 0.0,
    full_output: onp.ToFalse = False,
    disp: bool = True,
) -> onp.Array1D[np.float64]: ...
@overload
def newton(
    func: _FunND[tuple[int]],
    x0: Sequence[onp.ToFloat],
    fprime: _FunND[tuple[int]] | None = None,
    args: Sequence[object] = (),
    tol: onp.ToFloat = 1.48e-08,
    maxiter: onp.ToJustInt = 50,
    fprime2: _FunND[tuple[int]] | None = None,
    x1: onp.ToFloat1D | None = None,
    rtol: onp.ToFloat = 0.0,
    *,
    full_output: onp.ToTrue,
    disp: bool = True,
) -> _ArrayNewtonResult[tuple[int], np.float64]: ...

#
@overload
def bisect(
    f: _Fun0D,
    a: ToFloat0D,
    b: ToFloat0D,
    args: object = (),
    xtol: onp.ToFloat = 2e-12,
    rtol: onp.ToFloat = ...,
    maxiter: onp.ToJustInt = 100,
    full_output: onp.ToFalse = False,
    disp: bool = True,
) -> float: ...
@overload
def bisect(
    f: _Fun0D,
    a: ToFloat0D,
    b: ToFloat0D,
    args: object = (),
    xtol: onp.ToFloat = 2e-12,
    rtol: onp.ToFloat = ...,
    maxiter: onp.ToJustInt = 100,
    *,
    full_output: onp.ToTrue,
    disp: bool = True,
) -> tuple[float, RootResults[Float0D]]: ...

#
@overload
def ridder(
    f: _Fun0D,
    a: ToFloat0D,
    b: ToFloat0D,
    args: object = (),
    xtol: onp.ToFloat = 2e-12,
    rtol: onp.ToFloat = ...,
    maxiter: onp.ToJustInt = 100,
    full_output: onp.ToFalse = False,
    disp: bool = True,
) -> float: ...
@overload
def ridder(
    f: _Fun0D,
    a: ToFloat0D,
    b: ToFloat0D,
    args: object = (),
    xtol: onp.ToFloat = 2e-12,
    rtol: onp.ToFloat = ...,
    maxiter: onp.ToJustInt = 100,
    *,
    full_output: onp.ToTrue,
    disp: bool = True,
) -> tuple[float, RootResults[Float0D]]: ...

#
@overload
def brentq(
    f: _Fun0D,
    a: ToFloat0D,
    b: ToFloat0D,
    args: object = (),
    xtol: onp.ToFloat = 2e-12,
    rtol: onp.ToFloat = ...,
    maxiter: onp.ToJustInt = 100,
    full_output: onp.ToFalse = False,
    disp: bool = True,
) -> float: ...
@overload
def brentq(
    f: _Fun0D,
    a: ToFloat0D,
    b: ToFloat0D,
    args: object = (),
    xtol: onp.ToFloat = 2e-12,
    rtol: onp.ToFloat = ...,
    maxiter: onp.ToJustInt = 100,
    *,
    full_output: onp.ToTrue,
    disp: bool = True,
) -> tuple[float, RootResults[Float0D]]: ...

#
@overload
def brenth(
    f: _Fun0D,
    a: ToFloat0D,
    b: ToFloat0D,
    args: object = (),
    xtol: onp.ToFloat = 2e-12,
    rtol: onp.ToFloat = ...,
    maxiter: onp.ToJustInt = 100,
    full_output: onp.ToFalse = False,
    disp: bool = True,
) -> float: ...
@overload
def brenth(
    f: _Fun0D,
    a: ToFloat0D,
    b: ToFloat0D,
    args: object = (),
    xtol: onp.ToFloat = 2e-12,
    rtol: onp.ToFloat = ...,
    maxiter: onp.ToJustInt = 100,
    *,
    full_output: onp.ToTrue,
    disp: bool = True,
) -> tuple[float, RootResults[Float0D]]: ...

#
@overload
def toms748(
    f: _Fun0D,
    a: onp.ToFloat,
    b: onp.ToFloat,
    args: object = (),
    k: onp.ToJustInt = 1,
    xtol: onp.ToFloat = 2e-12,
    rtol: onp.ToFloat = ...,
    maxiter: onp.ToJustInt = 100,
    full_output: onp.ToFalse = False,
    disp: bool = True,
) -> float: ...
@overload
def toms748(
    f: _Fun0D,
    a: onp.ToFloat,
    b: onp.ToFloat,
    args: object = (),
    k: onp.ToJustInt = 1,
    xtol: onp.ToFloat = 2e-12,
    rtol: onp.ToFloat = ...,
    maxiter: onp.ToJustInt = 100,
    *,
    full_output: onp.ToTrue,
    disp: bool = True,
) -> tuple[float, RootResults[Float0D]]: ...
