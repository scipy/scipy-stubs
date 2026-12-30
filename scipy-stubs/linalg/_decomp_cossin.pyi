from collections.abc import Sequence
from typing import Any, Literal, overload

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc
import optype.typing as opt

from scipy._typing import JustAnyShape, Tuple2, XPArray

__all__ = ["cossin"]

###

type _ToBlocks[T] = T | Sequence[T]

###

@overload  # array API
def cossin[ArrayT: XPArray](
    X: _ToBlocks[ArrayT],
    p: opt.AnyInt | None = None,
    q: opt.AnyInt | None = None,
    separate: Literal[False] = False,
    swap_sign: bool = False,
    compute_u: bool = True,
    compute_vh: bool = True,
) -> tuple[ArrayT, ArrayT, ArrayT]: ...
@overload  # array API
def cossin[ArrayT: XPArray](
    X: _ToBlocks[ArrayT],
    p: opt.AnyInt | None = None,
    q: opt.AnyInt | None = None,
    *,
    separate: Literal[True],
    swap_sign: bool = False,
    compute_u: bool = True,
    compute_vh: bool = True,
) -> tuple[Tuple2[ArrayT], ArrayT, Tuple2[ArrayT]]: ...
@overload  # +f64, ?d
def cossin(
    X: onp.ArrayND[npc.floating | npc.integer | np.bool, JustAnyShape],
    p: opt.AnyInt | None = None,
    q: opt.AnyInt | None = None,
    separate: Literal[False] = False,
    swap_sign: bool = False,
    compute_u: bool = True,
    compute_vh: bool = True,
) -> tuple[onp.ArrayND[np.float64 | Any], onp.ArrayND[np.float64 | Any], onp.ArrayND[np.float64 | Any]]: ...
@overload  # +f64, 2d
def cossin(
    X: _ToBlocks[onp.ToFloatStrict2D],
    p: opt.AnyInt | None = None,
    q: opt.AnyInt | None = None,
    separate: Literal[False] = False,
    swap_sign: bool = False,
    compute_u: bool = True,
    compute_vh: bool = True,
) -> tuple[onp.Array2D[np.float64 | Any], onp.Array2D[np.float64 | Any], onp.Array2D[np.float64 | Any]]: ...
@overload  # +f64, nd
def cossin(
    X: _ToBlocks[onp.ToFloatND],
    p: opt.AnyInt | None = None,
    q: opt.AnyInt | None = None,
    separate: Literal[False] = False,
    swap_sign: bool = False,
    compute_u: bool = True,
    compute_vh: bool = True,
) -> tuple[onp.ArrayND[np.float64 | Any], onp.ArrayND[np.float64 | Any], onp.ArrayND[np.float64 | Any]]: ...
@overload  # +f64, ?d, separate=True
def cossin(
    X: onp.ArrayND[npc.floating | npc.integer | np.bool, JustAnyShape],
    p: opt.AnyInt | None = None,
    q: opt.AnyInt | None = None,
    *,
    separate: Literal[True],
    swap_sign: bool = False,
    compute_u: bool = True,
    compute_vh: bool = True,
) -> tuple[Tuple2[onp.ArrayND[np.float64 | Any]], onp.ArrayND[np.float64 | Any], Tuple2[onp.ArrayND[np.float64 | Any]]]: ...
@overload  # +f64, 2d, separate=True
def cossin(
    X: _ToBlocks[onp.ToFloatStrict2D],
    p: opt.AnyInt | None = None,
    q: opt.AnyInt | None = None,
    *,
    separate: Literal[True],
    swap_sign: bool = False,
    compute_u: bool = True,
    compute_vh: bool = True,
) -> tuple[Tuple2[onp.Array2D[np.float64 | Any]], onp.Array1D[np.float64 | Any], Tuple2[onp.Array2D[np.float64 | Any]]]: ...
@overload  # +f64, nd, separate=True
def cossin(
    X: _ToBlocks[onp.ToFloatND],
    p: opt.AnyInt | None = None,
    q: opt.AnyInt | None = None,
    *,
    separate: Literal[True],
    swap_sign: bool = False,
    compute_u: bool = True,
    compute_vh: bool = True,
) -> tuple[Tuple2[onp.ArrayND[np.float64 | Any]], onp.ArrayND[np.float64 | Any], Tuple2[onp.ArrayND[np.float64 | Any]]]: ...
@overload  # ~c128, ?d
def cossin(
    X: onp.ArrayND[npc.complexfloating, JustAnyShape],
    p: opt.AnyInt | None = None,
    q: opt.AnyInt | None = None,
    separate: Literal[False] = False,
    swap_sign: bool = False,
    compute_u: bool = True,
    compute_vh: bool = True,
) -> tuple[onp.ArrayND[np.complex128 | Any], onp.ArrayND[np.float64 | Any], onp.ArrayND[np.complex128 | Any]]: ...
@overload  # +c128, 2d
def cossin(
    X: _ToBlocks[onp.ToComplexStrict2D],
    p: opt.AnyInt | None = None,
    q: opt.AnyInt | None = None,
    separate: Literal[False] = False,
    swap_sign: bool = False,
    compute_u: bool = True,
    compute_vh: bool = True,
) -> tuple[onp.Array2D[np.complex128 | Any], onp.Array2D[np.float64 | Any], onp.Array2D[np.complex128 | Any]]: ...
@overload  # +c128, nd
def cossin(
    X: _ToBlocks[onp.ToComplexND],
    p: opt.AnyInt | None = None,
    q: opt.AnyInt | None = None,
    separate: Literal[False] = False,
    swap_sign: bool = False,
    compute_u: bool = True,
    compute_vh: bool = True,
) -> tuple[onp.ArrayND[np.complex128 | Any], onp.ArrayND[np.float64 | Any], onp.ArrayND[np.complex128 | Any]]: ...
@overload  # ~c128, ?d, separate=True
def cossin(
    X: onp.ArrayND[npc.complexfloating, JustAnyShape],
    p: opt.AnyInt | None = None,
    q: opt.AnyInt | None = None,
    *,
    separate: Literal[True],
    swap_sign: bool = False,
    compute_u: bool = True,
    compute_vh: bool = True,
) -> tuple[Tuple2[onp.ArrayND[np.complex128 | Any]], onp.ArrayND[np.float64 | Any], Tuple2[onp.ArrayND[np.complex128 | Any]]]: ...
@overload  # +c128, 2d, separate=True
def cossin(
    X: _ToBlocks[onp.ToComplexStrict2D],
    p: opt.AnyInt | None = None,
    q: opt.AnyInt | None = None,
    *,
    separate: Literal[True],
    swap_sign: bool = False,
    compute_u: bool = True,
    compute_vh: bool = True,
) -> tuple[Tuple2[onp.Array2D[np.complex128 | Any]], onp.Array1D[np.float64 | Any], Tuple2[onp.Array2D[np.complex128 | Any]]]: ...
@overload  # +c128, nd, separate=True
def cossin(
    X: _ToBlocks[onp.ToComplexND],
    p: opt.AnyInt | None = None,
    q: opt.AnyInt | None = None,
    *,
    separate: Literal[True],
    swap_sign: bool = False,
    compute_u: bool = True,
    compute_vh: bool = True,
) -> tuple[Tuple2[onp.ArrayND[np.complex128 | Any]], onp.ArrayND[np.float64 | Any], Tuple2[onp.ArrayND[np.complex128 | Any]]]: ...
