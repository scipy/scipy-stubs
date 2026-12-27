from _typeshed import Unused
from collections.abc import Callable, Mapping
from typing import Any, Concatenate, Final, Literal, final, overload, type_check_only
from typing_extensions import TypedDict

import numpy as np
import optype.numpy as onp

from scipy._lib._util import _RichResult
from scipy._typing import XPArray

###

type _Tuple2[T] = tuple[T, T]
type _Tuple3[T] = tuple[T, T, T]

type _ToFloatOrND = onp.ToFloat | onp.ToFloatND
# workaround for https://github.com/python/mypy/issues/22723
type _Fun[ShapeT: tuple[int, ...]] = (
    Callable[[onp.ArrayND[np.float64, ShapeT]], onp.ToFloatND] | Callable[[onp.ArrayND[np.float64, ShapeT]], _ToFloatOrND]
)
# workaround for https://github.com/python/mypy/issues/22723
type _FunArgs[ShapeT: tuple[int, ...]] = (
    Callable[Concatenate[onp.ArrayND[np.float64, ShapeT], ...], _ToFloatOrND]
    | Callable[[onp.ArrayND[np.float64, ShapeT]], _ToFloatOrND]
)

type _XPFunc = Callable[Concatenate[Any, ...], XPArray] | Callable[[Any], XPArray]

type _F64OrND[ShapeT: tuple[int, ...]] = np.float64 | onp.ArrayND[np.float64, ShapeT] | Any

@type_check_only
class _TolerancesDict(TypedDict, total=False, closed=True):
    xatol: onp.ToFloat
    xrtol: onp.ToFloat
    fatol: onp.ToFloat
    frtol: onp.ToFloat

type _Tolerances = _TolerancesDict | Mapping[str, onp.ToFloat]

@type_check_only
class _ResultBase[ShapeT: tuple[int, ...], BrackT](_RichResult):
    success: onp.ArrayND[np.bool, ShapeT] | np.bool
    status: onp.ArrayND[np.int32, ShapeT] | np.int32
    nfev: onp.ArrayND[np.int32, ShapeT] | np.int32
    nit: onp.ArrayND[np.int32, ShapeT] | np.int32
    bracket: BrackT
    f_bracket: BrackT

@type_check_only
class _FindResultBase[ShapeT: tuple[int, ...], BrackT](_ResultBase[ShapeT, BrackT]):
    x: _F64OrND[ShapeT]
    f_x: _F64OrND[ShapeT]
    _order_keys: Final = ["success", "status", "x", "f_x", "nfev", "nit", "bracket", "f_bracket"]

@type_check_only
@final
class _FindRootResult[ShapeT: tuple[int, ...]](_FindResultBase[ShapeT, _Tuple2[_F64OrND[ShapeT]]]): ...

@type_check_only
@final
class _FindMinResult[ShapeT: tuple[int, ...]](_FindResultBase[ShapeT, _Tuple3[_F64OrND[ShapeT]]]): ...

@type_check_only
@final
class _BracketRootResult[ShapeT: tuple[int, ...]](_ResultBase[ShapeT, _Tuple2[_F64OrND[ShapeT]]]): ...

@type_check_only
@final
class _BracketMinResult[ShapeT: tuple[int, ...]](_ResultBase[ShapeT, _Tuple3[_F64OrND[ShapeT]]]): ...

@type_check_only
class _BracketResultXP[ArrayT: XPArray, BrackT](_RichResult):
    success: ArrayT
    status: ArrayT
    nfev: ArrayT
    nit: ArrayT
    bracket: BrackT
    f_bracket: BrackT

@type_check_only
class _FindResultXP[ArrayT: XPArray, BrackT](_BracketResultXP[ArrayT, BrackT]):
    x: ArrayT
    f_x: ArrayT

###

@overload  # array API
def find_root[ArrayT: XPArray](
    f: _XPFunc,
    init: tuple[ArrayT, XPArray],
    /,
    *,
    args: object = (),
    kwargs: Mapping[str, object] | None = None,
    tolerances: _Tolerances | None = None,
    maxiter: onp.ToJustInt | None = None,
    callback: Callable[[_FindResultXP[ArrayT, _Tuple2[ArrayT]]], Unused] | None = None,
    preserve_shape: bool = False,
) -> _FindResultXP[ArrayT, _Tuple2[ArrayT]]: ...
@overload
def find_root[ShapeT: tuple[int, ...]](
    f: _Fun[ShapeT],
    init: _Tuple2[onp.ToFloat | onp.ToFloatND],
    /,
    *,
    args: tuple[()] = (),
    kwargs: None = None,
    tolerances: _Tolerances | None = None,
    maxiter: onp.ToJustInt | None = None,
    callback: Callable[[_FindRootResult[ShapeT]], Unused] | None = None,
    preserve_shape: Literal[False] = False,
) -> _FindRootResult[ShapeT]: ...
@overload
def find_root[ShapeT: tuple[int, ...]](
    f: _FunArgs[ShapeT],
    init: _Tuple2[onp.ToFloat | onp.ToFloatND],
    /,
    *,
    args: object,
    kwargs: Mapping[str, object] | None = None,
    tolerances: _Tolerances | None = None,
    maxiter: onp.ToJustInt | None = None,
    callback: Callable[[_FindRootResult[ShapeT]], Unused] | None = None,
    preserve_shape: Literal[False] = False,
) -> _FindRootResult[ShapeT]: ...
@overload
def find_root[ShapeT: tuple[int, ...]](
    f: _FunArgs[ShapeT],
    init: _Tuple2[onp.ToFloat | onp.ToFloatND],
    /,
    *,
    args: object = (),
    kwargs: Mapping[str, object],
    tolerances: _Tolerances | None = None,
    maxiter: onp.ToJustInt | None = None,
    callback: Callable[[_FindRootResult[ShapeT]], Unused] | None = None,
    preserve_shape: Literal[False] = False,
) -> _FindRootResult[ShapeT]: ...
@overload
def find_root(
    f: _FunArgs[tuple[Any, ...]],
    init: _Tuple2[onp.ToFloat | onp.ToFloatND],
    /,
    *,
    args: object = (),
    kwargs: Mapping[str, object] | None = None,
    tolerances: _Tolerances | None = None,
    maxiter: onp.ToJustInt | None = None,
    callback: Callable[[_FindRootResult[tuple[Any, ...]]], Unused] | None = None,
    preserve_shape: bool,
) -> _FindRootResult[tuple[Any, ...]]: ...

#
@overload  # array API
def find_minimum[ArrayT: XPArray](
    f: _XPFunc,
    init: tuple[ArrayT, XPArray, XPArray],
    /,
    *,
    args: object = (),
    kwargs: Mapping[str, object] | None = None,
    tolerances: _Tolerances | None = None,
    maxiter: onp.ToJustInt = 100,
    callback: Callable[[_FindResultXP[ArrayT, _Tuple3[ArrayT]]], Unused] | None = None,
    preserve_shape: bool = False,
) -> _FindResultXP[ArrayT, _Tuple3[ArrayT]]: ...
@overload
def find_minimum[ShapeT: tuple[int, ...]](
    f: _Fun[ShapeT],
    init: _Tuple3[onp.ToFloat | onp.ToFloatND],
    /,
    *,
    args: tuple[()] = (),
    kwargs: None = None,
    tolerances: _Tolerances | None = None,
    maxiter: onp.ToJustInt = 100,
    callback: Callable[[_FindMinResult[ShapeT]], Unused] | None = None,
    preserve_shape: Literal[False] = False,
) -> _FindMinResult[ShapeT]: ...
@overload
def find_minimum[ShapeT: tuple[int, ...]](
    f: _FunArgs[ShapeT],
    init: _Tuple3[onp.ToFloat | onp.ToFloatND],
    /,
    *,
    args: object,
    kwargs: Mapping[str, object] | None = None,
    tolerances: _Tolerances | None = None,
    maxiter: onp.ToJustInt = 100,
    callback: Callable[[_FindMinResult[ShapeT]], Unused] | None = None,
    preserve_shape: Literal[False] = False,
) -> _FindMinResult[ShapeT]: ...
@overload
def find_minimum[ShapeT: tuple[int, ...]](
    f: _FunArgs[ShapeT],
    init: _Tuple3[onp.ToFloat | onp.ToFloatND],
    /,
    *,
    args: object = (),
    kwargs: Mapping[str, object],
    tolerances: _Tolerances | None = None,
    maxiter: onp.ToJustInt = 100,
    callback: Callable[[_FindMinResult[ShapeT]], Unused] | None = None,
    preserve_shape: Literal[False] = False,
) -> _FindMinResult[ShapeT]: ...
@overload
def find_minimum(
    f: _FunArgs[tuple[Any, ...]],
    init: _Tuple3[onp.ToFloat | onp.ToFloatND],
    /,
    *,
    args: object = (),
    kwargs: Mapping[str, object] | None = None,
    tolerances: _Tolerances | None = None,
    maxiter: onp.ToJustInt = 100,
    callback: Callable[[_FindMinResult[tuple[Any, ...]]], Unused] | None = None,
    preserve_shape: bool,
) -> _FindMinResult[tuple[Any, ...]]: ...

#
@overload  # array API
def bracket_root[ArrayT: XPArray](
    f: _XPFunc,
    xl0: ArrayT,
    xr0: onp.ToFloat | XPArray | None = None,
    *,
    xmin: onp.ToFloat | XPArray | None = None,
    xmax: onp.ToFloat | XPArray | None = None,
    factor: onp.ToFloat | XPArray | None = None,
    args: object = (),
    kwargs: Mapping[str, object] | None = None,
    maxiter: onp.ToJustInt = 1_000,
    preserve_shape: bool = False,
) -> _BracketResultXP[ArrayT, _Tuple2[ArrayT]]: ...
@overload
def bracket_root[ShapeT: tuple[int, ...]](
    f: _Fun[ShapeT],
    xl0: onp.ToFloat | onp.ToFloatND,
    xr0: onp.ToFloat | onp.ToFloatND | None = None,
    *,
    xmin: onp.ToFloat | onp.ToFloatND | None = None,
    xmax: onp.ToFloat | onp.ToFloatND | None = None,
    factor: onp.ToFloat | onp.ToFloatND | None = None,
    args: tuple[()] = (),
    kwargs: None = None,
    maxiter: onp.ToJustInt = 1_000,
    preserve_shape: Literal[False] = False,
) -> _BracketRootResult[ShapeT]: ...
@overload
def bracket_root[ShapeT: tuple[int, ...]](
    f: _FunArgs[ShapeT],
    xl0: onp.ToFloat | onp.ToFloatND,
    xr0: onp.ToFloat | onp.ToFloatND | None = None,
    *,
    xmin: onp.ToFloat | onp.ToFloatND | None = None,
    xmax: onp.ToFloat | onp.ToFloatND | None = None,
    factor: onp.ToFloat | onp.ToFloatND | None = None,
    args: object,
    kwargs: Mapping[str, object] | None = None,
    maxiter: onp.ToJustInt = 1_000,
    preserve_shape: Literal[False] = False,
) -> _BracketRootResult[ShapeT]: ...
@overload
def bracket_root[ShapeT: tuple[int, ...]](
    f: _FunArgs[ShapeT],
    xl0: onp.ToFloat | onp.ToFloatND,
    xr0: onp.ToFloat | onp.ToFloatND | None = None,
    *,
    xmin: onp.ToFloat | onp.ToFloatND | None = None,
    xmax: onp.ToFloat | onp.ToFloatND | None = None,
    factor: onp.ToFloat | onp.ToFloatND | None = None,
    args: object = (),
    kwargs: Mapping[str, object],
    maxiter: onp.ToJustInt = 1_000,
    preserve_shape: Literal[False] = False,
) -> _BracketRootResult[ShapeT]: ...
@overload
def bracket_root(
    f: _FunArgs[tuple[Any, ...]],
    xl0: onp.ToFloat | onp.ToFloatND,
    xr0: onp.ToFloat | onp.ToFloatND | None = None,
    *,
    xmin: onp.ToFloat | onp.ToFloatND | None = None,
    xmax: onp.ToFloat | onp.ToFloatND | None = None,
    factor: onp.ToFloat | onp.ToFloatND | None = None,
    args: object = (),
    kwargs: Mapping[str, object] | None = None,
    maxiter: onp.ToJustInt = 1_000,
    preserve_shape: bool,
) -> _BracketRootResult[tuple[Any, ...]]: ...

#
@overload  # array API
def bracket_minimum[ArrayT: XPArray](
    f: _XPFunc,
    xm0: ArrayT,
    *,
    xl0: onp.ToFloat | XPArray | None = None,
    xr0: onp.ToFloat | XPArray | None = None,
    xmin: onp.ToFloat | XPArray | None = None,
    xmax: onp.ToFloat | XPArray | None = None,
    factor: onp.ToFloat | XPArray | None = None,
    args: object = (),
    kwargs: Mapping[str, object] | None = None,
    maxiter: onp.ToJustInt = 1_000,
    preserve_shape: bool = False,
) -> _BracketResultXP[ArrayT, _Tuple3[ArrayT]]: ...
@overload
def bracket_minimum[ShapeT: tuple[int, ...]](
    f: _Fun[ShapeT],
    xm0: onp.ToFloat | onp.ToFloatND,
    *,
    xl0: onp.ToFloat | onp.ToFloatND | None = None,
    xr0: onp.ToFloat | onp.ToFloatND | None = None,
    xmin: onp.ToFloat | onp.ToFloatND | None = None,
    xmax: onp.ToFloat | onp.ToFloatND | None = None,
    factor: onp.ToFloat | onp.ToFloatND | None = None,
    args: tuple[()] = (),
    kwargs: None = None,
    maxiter: onp.ToJustInt = 1_000,
    preserve_shape: Literal[False] = False,
) -> _BracketMinResult[ShapeT]: ...
@overload
def bracket_minimum[ShapeT: tuple[int, ...]](
    f: _FunArgs[ShapeT],
    xm0: onp.ToFloat | onp.ToFloatND,
    *,
    xl0: onp.ToFloat | onp.ToFloatND | None = None,
    xr0: onp.ToFloat | onp.ToFloatND | None = None,
    xmin: onp.ToFloat | onp.ToFloatND | None = None,
    xmax: onp.ToFloat | onp.ToFloatND | None = None,
    factor: onp.ToFloat | onp.ToFloatND | None = None,
    args: object,
    kwargs: Mapping[str, object] | None = None,
    maxiter: onp.ToJustInt = 1_000,
    preserve_shape: Literal[False] = False,
) -> _BracketMinResult[ShapeT]: ...
@overload
def bracket_minimum[ShapeT: tuple[int, ...]](
    f: _FunArgs[ShapeT],
    xm0: onp.ToFloat | onp.ToFloatND,
    *,
    xl0: onp.ToFloat | onp.ToFloatND | None = None,
    xr0: onp.ToFloat | onp.ToFloatND | None = None,
    xmin: onp.ToFloat | onp.ToFloatND | None = None,
    xmax: onp.ToFloat | onp.ToFloatND | None = None,
    factor: onp.ToFloat | onp.ToFloatND | None = None,
    args: object = (),
    kwargs: Mapping[str, object],
    maxiter: onp.ToJustInt = 1_000,
    preserve_shape: Literal[False] = False,
) -> _BracketMinResult[ShapeT]: ...
@overload
def bracket_minimum(
    f: _FunArgs[tuple[Any, ...]],
    xm0: onp.ToFloat | onp.ToFloatND,
    *,
    xl0: onp.ToFloat | onp.ToFloatND | None = None,
    xr0: onp.ToFloat | onp.ToFloatND | None = None,
    xmin: onp.ToFloat | onp.ToFloatND | None = None,
    xmax: onp.ToFloat | onp.ToFloatND | None = None,
    factor: onp.ToFloat | onp.ToFloatND | None = None,
    args: object = (),
    kwargs: Mapping[str, object] | None = None,
    maxiter: onp.ToJustInt = 1_000,
    preserve_shape: bool,
) -> _BracketMinResult[tuple[Any, ...]]: ...
