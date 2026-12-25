from collections.abc import Callable
from typing import Concatenate, Literal, overload, type_check_only
from typing_extensions import TypedDict

import numpy as np
import optype.numpy as onp

__all__ = ["ODEintWarning", "odeint"]

###

type _FuncYT[*Ts, R] = Callable[[onp.Array1D[np.float64], float, *Ts], R]
type _FuncTY[*Ts, R] = Callable[[float, onp.Array1D[np.float64], *Ts], R]

# for `args` of unknown length
type _FuncYTArgs[R] = (
    Callable[Concatenate[onp.Array1D[np.float64], float, ...], R]
    | Callable[Concatenate[onp.Array1D[np.float64], np.float64, ...], R]
)  # fmt: skip
type _FuncTYArgs[R] = (
    Callable[Concatenate[float, onp.Array1D[np.float64], ...], R]
    | Callable[Concatenate[np.float64, onp.Array1D[np.float64], ...], R]
)  # fmt: skip

type _ToFloatMax1D = onp.ToFloat1D | onp.ToFloat
type _ToJac = onp.ToFloat2D | onp.ToFloat1D | float

@type_check_only
class _InfoDict(TypedDict, closed=True):
    hu: onp.Array1D[np.float64]
    tcur: onp.Array1D[np.float64]
    tolsf: onp.Array1D[np.float64]
    tsw: onp.Array1D[np.float64]
    nst: onp.Array1D[np.int32]
    nfe: onp.Array1D[np.int32]
    nje: onp.Array1D[np.int32]
    nqu: onp.Array1D[np.int32]
    imxer: int
    lenrw: int
    leniw: int
    mused: onp.Array1D[np.int32]
    message: str

###

class ODEintWarning(Warning): ...

@overload  # args=() (default), full_output=False (default), tfirst=False (default)
def odeint(
    func: _FuncYT[*tuple[()], onp.ToFloat1D | float],
    y0: _ToFloatMax1D,
    t: onp.ToFloat1D,
    args: tuple[()] = (),
    Dfun: _FuncYT[*tuple[()], _ToJac] | None = None,
    col_deriv: bool | Literal[0, 1] = 0,
    full_output: Literal[False, 0] = 0,
    ml: int | None = None,
    mu: int | None = None,
    rtol: float | onp.ToFloat1D | None = None,
    atol: float | onp.ToFloat1D | None = None,
    tcrit: onp.ToFloat1D | None = None,
    h0: float = 0.0,
    hmax: float = 0.0,
    hmin: float = 0.0,
    ixpr: bool | Literal[0, 1] = 0,
    mxstep: int = 0,
    mxhnil: int = 0,
    mxordn: int = 12,
    mxords: int = 5,
    printmessg: bool | Literal[0, 1] = 0,
    tfirst: Literal[False, 0] = False,
) -> onp.Array2D[np.float64]: ...
@overload  # args=() (default), full_output=False (default), *, tfirst=True
def odeint(
    func: _FuncTY[*tuple[()], onp.ToFloat1D | float],
    y0: _ToFloatMax1D,
    t: onp.ToFloat1D,
    args: tuple[()] = (),
    Dfun: _FuncTY[*tuple[()], _ToJac] | None = None,
    col_deriv: bool | Literal[0, 1] = 0,
    full_output: Literal[False, 0] = 0,
    ml: int | None = None,
    mu: int | None = None,
    rtol: float | onp.ToFloat1D | None = None,
    atol: float | onp.ToFloat1D | None = None,
    tcrit: onp.ToFloat1D | None = None,
    h0: float = 0.0,
    hmax: float = 0.0,
    hmin: float = 0.0,
    ixpr: bool | Literal[0, 1] = 0,
    mxstep: int = 0,
    mxhnil: int = 0,
    mxordn: int = 12,
    mxords: int = 5,
    printmessg: bool | Literal[0, 1] = 0,
    *,
    tfirst: Literal[True, 1],
) -> onp.Array2D[np.float64]: ...
@overload  # args=() (default), *, full_output=True, tfirst=False (default)
def odeint(
    func: _FuncYT[*tuple[()], onp.ToFloat1D | float],
    y0: _ToFloatMax1D,
    t: onp.ToFloat1D,
    args: tuple[()] = (),
    Dfun: _FuncYT[*tuple[()], _ToJac] | None = None,
    col_deriv: bool | Literal[0, 1] = 0,
    *,
    full_output: Literal[True, 1],
    ml: int | None = None,
    mu: int | None = None,
    rtol: float | onp.ToFloat1D | None = None,
    atol: float | onp.ToFloat1D | None = None,
    tcrit: onp.ToFloat1D | None = None,
    h0: float = 0.0,
    hmax: float = 0.0,
    hmin: float = 0.0,
    ixpr: bool | Literal[0, 1] = 0,
    mxstep: int = 0,
    mxhnil: int = 0,
    mxordn: int = 12,
    mxords: int = 5,
    printmessg: bool | Literal[0, 1] = 0,
    tfirst: Literal[False, 0] = False,
) -> tuple[onp.Array2D[np.float64], _InfoDict]: ...
@overload  # args=() (default), full_output=True, *, tfirst=True
def odeint(
    func: _FuncTY[*tuple[()], onp.ToFloat1D | float],
    y0: _ToFloatMax1D,
    t: onp.ToFloat1D,
    args: tuple[()] = (),
    Dfun: _FuncTY[*tuple[()], _ToJac] | None = None,
    col_deriv: bool | Literal[0, 1] = 0,
    *,
    full_output: Literal[True, 1],
    ml: int | None = None,
    mu: int | None = None,
    rtol: float | onp.ToFloat1D | None = None,
    atol: float | onp.ToFloat1D | None = None,
    tcrit: onp.ToFloat1D | None = None,
    h0: float = 0.0,
    hmax: float = 0.0,
    hmin: float = 0.0,
    ixpr: bool | Literal[0, 1] = 0,
    mxstep: int = 0,
    mxhnil: int = 0,
    mxordn: int = 12,
    mxords: int = 5,
    printmessg: bool | Literal[0, 1] = 0,
    tfirst: Literal[True, 1],
) -> tuple[onp.Array2D[np.float64], _InfoDict]: ...
@overload  # args=<given>, full_output=False (default), tfirst=False (default)
def odeint[*Ts](
    func: _FuncYT[*Ts, onp.ToFloat1D | float],
    y0: _ToFloatMax1D,
    t: onp.ToFloat1D,
    args: tuple[*Ts],
    Dfun: _FuncYT[*Ts, _ToJac] | None = None,
    col_deriv: bool | Literal[0, 1] = 0,
    full_output: Literal[False, 0] = 0,
    ml: int | None = None,
    mu: int | None = None,
    rtol: float | onp.ToFloat1D | None = None,
    atol: float | onp.ToFloat1D | None = None,
    tcrit: onp.ToFloat1D | None = None,
    h0: float = 0.0,
    hmax: float = 0.0,
    hmin: float = 0.0,
    ixpr: bool | Literal[0, 1] = 0,
    mxstep: int = 0,
    mxhnil: int = 0,
    mxordn: int = 12,
    mxords: int = 5,
    printmessg: bool | Literal[0, 1] = 0,
    tfirst: Literal[False, 0] = False,
) -> onp.Array2D[np.float64]: ...
@overload  # args=<given>, full_output=False (default), *, tfirst=True
def odeint[*Ts](
    func: _FuncTY[*Ts, onp.ToFloat1D | float],
    y0: _ToFloatMax1D,
    t: onp.ToFloat1D,
    args: tuple[*Ts],
    Dfun: _FuncTY[*Ts, _ToJac] | None = None,
    col_deriv: bool | Literal[0, 1] = 0,
    full_output: Literal[False, 0] = 0,
    ml: int | None = None,
    mu: int | None = None,
    rtol: float | onp.ToFloat1D | None = None,
    atol: float | onp.ToFloat1D | None = None,
    tcrit: onp.ToFloat1D | None = None,
    h0: float = 0.0,
    hmax: float = 0.0,
    hmin: float = 0.0,
    ixpr: bool | Literal[0, 1] = 0,
    mxstep: int = 0,
    mxhnil: int = 0,
    mxordn: int = 12,
    mxords: int = 5,
    printmessg: bool | Literal[0, 1] = 0,
    *,
    tfirst: Literal[True, 1],
) -> onp.Array2D[np.float64]: ...
@overload  # args=<given>, *, full_output=True, tfirst=False (default)
def odeint[*Ts](
    func: _FuncYT[*Ts, onp.ToFloat1D | float],
    y0: _ToFloatMax1D,
    t: onp.ToFloat1D,
    args: tuple[*Ts],
    Dfun: _FuncYT[*Ts, _ToJac] | None = None,
    col_deriv: bool | Literal[0, 1] = 0,
    *,
    full_output: Literal[True, 1],
    ml: int | None = None,
    mu: int | None = None,
    rtol: float | onp.ToFloat1D | None = None,
    atol: float | onp.ToFloat1D | None = None,
    tcrit: onp.ToFloat1D | None = None,
    h0: float = 0.0,
    hmax: float = 0.0,
    hmin: float = 0.0,
    ixpr: bool | Literal[0, 1] = 0,
    mxstep: int = 0,
    mxhnil: int = 0,
    mxordn: int = 12,
    mxords: int = 5,
    printmessg: bool | Literal[0, 1] = 0,
    tfirst: Literal[False, 0] = False,
) -> tuple[onp.Array2D[np.float64], _InfoDict]: ...
@overload  # args=<given>, *, full_output=True, tfirst=True
def odeint[*Ts](
    func: _FuncTY[*Ts, onp.ToFloat1D | float],
    y0: _ToFloatMax1D,
    t: onp.ToFloat1D,
    args: tuple[*Ts],
    Dfun: _FuncTY[*Ts, _ToJac] | None = None,
    col_deriv: bool | Literal[0, 1] = 0,
    *,
    full_output: Literal[True, 1],
    ml: int | None = None,
    mu: int | None = None,
    rtol: float | onp.ToFloat1D | None = None,
    atol: float | onp.ToFloat1D | None = None,
    tcrit: onp.ToFloat1D | None = None,
    h0: float = 0.0,
    hmax: float = 0.0,
    hmin: float = 0.0,
    ixpr: bool | Literal[0, 1] = 0,
    mxstep: int = 0,
    mxhnil: int = 0,
    mxordn: int = 12,
    mxords: int = 5,
    printmessg: bool | Literal[0, 1] = 0,
    tfirst: Literal[True, 1],
) -> tuple[onp.Array2D[np.float64], _InfoDict]: ...
@overload  # args=<unknown length>, full_output=False (default), tfirst=False (default)
def odeint(
    func: _FuncYTArgs[onp.ToFloat1D | float],
    y0: _ToFloatMax1D,
    t: onp.ToFloat1D,
    args: tuple[object, ...],
    Dfun: _FuncYTArgs[_ToJac] | None = None,
    col_deriv: bool | Literal[0, 1] = 0,
    full_output: Literal[False, 0] = 0,
    ml: int | None = None,
    mu: int | None = None,
    rtol: float | onp.ToFloat1D | None = None,
    atol: float | onp.ToFloat1D | None = None,
    tcrit: onp.ToFloat1D | None = None,
    h0: float = 0.0,
    hmax: float = 0.0,
    hmin: float = 0.0,
    ixpr: bool | Literal[0, 1] = 0,
    mxstep: int = 0,
    mxhnil: int = 0,
    mxordn: int = 12,
    mxords: int = 5,
    printmessg: bool | Literal[0, 1] = 0,
    tfirst: Literal[False, 0] = False,
) -> onp.Array2D[np.float64]: ...
@overload  # args=<unknown length>, full_output=False (default), *, tfirst=True
def odeint(
    func: _FuncTYArgs[onp.ToFloat1D | float],
    y0: _ToFloatMax1D,
    t: onp.ToFloat1D,
    args: tuple[object, ...],
    Dfun: _FuncTYArgs[_ToJac] | None = None,
    col_deriv: bool | Literal[0, 1] = 0,
    full_output: Literal[False, 0] = 0,
    ml: int | None = None,
    mu: int | None = None,
    rtol: float | onp.ToFloat1D | None = None,
    atol: float | onp.ToFloat1D | None = None,
    tcrit: onp.ToFloat1D | None = None,
    h0: float = 0.0,
    hmax: float = 0.0,
    hmin: float = 0.0,
    ixpr: bool | Literal[0, 1] = 0,
    mxstep: int = 0,
    mxhnil: int = 0,
    mxordn: int = 12,
    mxords: int = 5,
    printmessg: bool | Literal[0, 1] = 0,
    *,
    tfirst: Literal[True, 1],
) -> onp.Array2D[np.float64]: ...
