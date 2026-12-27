from collections.abc import Callable, Mapping, Sequence
from typing import Any, Concatenate, Final, Generic, Literal, overload
from typing_extensions import TypeVar

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc

from ._typing import MethodRootScalar
from ._zeros_py import RootResults

__all__ = ["root_scalar"]

type _ToFloat0D = onp.ToFloat | onp.Array0D[npc.floating | npc.integer | np.bool]
type _ToFloat2 = tuple[onp.ToFloat, onp.ToFloat]
type _ToFloat3 = tuple[onp.ToFloat, onp.ToFloat, onp.ToFloat]

_RT2_co = TypeVar("_RT2_co", bound=_ToFloat2 | _ToFloat3, default=_ToFloat2 | _ToFloat3, covariant=True)

type _Fun[_RT: _ToFloat0D | _ToFloat2 | _ToFloat3] = (
    Callable[Concatenate[float, ...], _RT] |
    Callable[Concatenate[np.float64, ...], _RT]
)  # fmt: skip
type _Fun1 = _Fun[_ToFloat0D]
type _Fun2 = _Fun[_ToFloat2]
type _Fun3 = _Fun[_ToFloat3]

type _ToComplex0D = onp.ToComplex | onp.Array0D[npc.number | np.bool]
type _FunComplex[_RT] = Callable[Concatenate[complex, ...], _RT] | Callable[Concatenate[np.complex128, ...], _RT]

###

ROOT_SCALAR_METHODS: Final[list[MethodRootScalar]] = ...

class MemoizeDer(Generic[_RT2_co]):  # undocumented
    fun: _Fun[_RT2_co]  # readonly
    vals: _RT2_co | None
    x: onp.ToFloat
    n_calls: int

    def __init__(self, /, fun: _Fun[_RT2_co]) -> None: ...
    def __call__(self, /, x: onp.ToFloat, *args: object) -> onp.ToFloat: ...
    def fprime(self, /, x: onp.ToFloat, *args: object) -> onp.ToFloat: ...
    def fprime2(self: MemoizeDer[_ToFloat3], /, x: onp.ToFloat, *args: object) -> onp.ToFloat: ...
    def ncalls(self, /) -> int: ...

@overload  # bisect | brentq | brenth | ridder | toms748  (positional)
def root_scalar(
    f: _Fun1,
    args: object,
    method: Literal["bisect", "brentq", "brenth", "ridder", "toms748"] | None,
    bracket: onp.ToFloat1D | Sequence[_ToFloat0D],
    fprime: _Fun1 | onp.ToFalse | None = None,
    fprime2: _Fun1 | onp.ToFalse | None = None,
    x0: _ToFloat0D | None = None,
    x1: _ToFloat0D | None = None,
    xtol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    maxiter: onp.ToJustInt | None = None,
    options: Mapping[str, object] | None = None,
) -> RootResults[float]: ...
@overload  # bisect | brentq | brenth | ridder | toms748  (keyword)
def root_scalar(
    f: _Fun1,
    args: object = (),
    method: Literal["bisect", "brentq", "brenth", "ridder", "toms748"] | None = None,
    *,
    bracket: onp.ToFloat1D | Sequence[_ToFloat0D],
    fprime: _Fun1 | onp.ToFalse | None = None,
    fprime2: _Fun1 | onp.ToFalse | None = None,
    x0: _ToFloat0D | None = None,
    x1: _ToFloat0D | None = None,
    xtol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    maxiter: onp.ToJustInt | None = None,
    options: Mapping[str, object] | None = None,
) -> RootResults[float]: ...
@overload  # secant
def root_scalar(
    f: _Fun1,
    args: object = (),
    method: Literal["secant"] | None = None,
    bracket: None = None,
    fprime: onp.ToFalse | None = None,
    fprime2: onp.ToFalse | None = None,
    *,
    x0: _ToFloat0D,
    x1: _ToFloat0D | None = None,
    xtol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    maxiter: onp.ToJustInt | None = None,
    options: Mapping[str, object] | None = None,
) -> RootResults[np.float64 | Any]: ...
@overload  # newton
def root_scalar(
    f: _Fun1,
    args: object = (),
    method: Literal["newton"] | None = None,
    bracket: None = None,
    fprime: _Fun1 | onp.ToFalse | None = None,
    fprime2: onp.ToFalse | None = None,
    *,
    x0: _ToFloat0D,
    x1: None = None,
    xtol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    maxiter: onp.ToJustInt | None = None,
    options: Mapping[str, object] | None = None,
) -> RootResults[np.float64 | Any]: ...
@overload  # newton  (fprime=True)
def root_scalar(
    f: _Fun2 | _Fun3,
    args: object = (),
    method: Literal["newton"] | None = None,
    bracket: None = None,
    *,
    fprime: onp.ToTrue,
    fprime2: onp.ToFalse | None = None,
    x0: _ToFloat0D,
    x1: None = None,
    xtol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    maxiter: onp.ToJustInt | None = None,
    options: Mapping[str, object] | None = None,
) -> RootResults[np.float64 | Any]: ...
@overload  # halley
def root_scalar(
    f: _Fun1,
    args: object = (),
    method: Literal["halley"] | None = None,
    bracket: None = None,
    *,
    fprime: _Fun1,
    fprime2: _Fun1,
    x0: _ToFloat0D,
    x1: None = None,
    xtol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    maxiter: onp.ToJustInt | None = None,
    options: Mapping[str, object] | None = None,
) -> RootResults[np.float64 | Any]: ...
@overload  # halley (fprime=True)
def root_scalar(
    f: _Fun2 | _Fun3,
    args: object = (),
    method: Literal["halley"] | None = None,
    bracket: None = None,
    *,
    fprime: onp.ToTrue,
    fprime2: _Fun1,
    x0: _ToFloat0D,
    x1: None = None,
    xtol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    maxiter: onp.ToJustInt | None = None,
    options: Mapping[str, object] | None = None,
) -> RootResults[np.float64 | Any]: ...
@overload  # halley (fprime2=True)
def root_scalar(
    f: _Fun3,
    args: object = (),
    method: Literal["halley"] | None = None,
    bracket: None = None,
    *,
    fprime: onp.ToTrue | None = None,
    fprime2: onp.ToTrue,
    x0: _ToFloat0D,
    x1: None = None,
    xtol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    maxiter: onp.ToJustInt | None = None,
    options: Mapping[str, object] | None = None,
) -> RootResults[np.float64 | Any]: ...
@overload  # secant | newton | halley  (complex)
def root_scalar(
    f: _FunComplex[_ToComplex0D | tuple[_ToComplex0D, _ToComplex0D] | tuple[_ToComplex0D, _ToComplex0D, _ToComplex0D]],
    args: object = (),
    method: Literal["secant", "newton", "halley"] | None = None,
    bracket: None = None,
    fprime: _FunComplex[_ToComplex0D] | onp.ToBool | None = None,
    fprime2: _FunComplex[_ToComplex0D] | onp.ToBool | None = None,
    *,
    x0: onp.ToJustComplex,
    x1: onp.ToComplex | None = None,
    xtol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    maxiter: onp.ToJustInt | None = None,
    options: Mapping[str, object] | None = None,
) -> RootResults[np.complex128 | Any]: ...

#
def _root_scalar_brentq_doc() -> None: ...  # undocumented
def _root_scalar_brenth_doc() -> None: ...  # undocumented
def _root_scalar_toms748_doc() -> None: ...  # undocumented
def _root_scalar_secant_doc() -> None: ...  # undocumented
def _root_scalar_newton_doc() -> None: ...  # undocumented
def _root_scalar_halley_doc() -> None: ...  # undocumented
def _root_scalar_ridder_doc() -> None: ...  # undocumented
def _root_scalar_bisect_doc() -> None: ...  # undocumented
