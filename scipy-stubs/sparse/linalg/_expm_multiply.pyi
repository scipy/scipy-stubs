from typing import Any, SupportsIndex, overload

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc

from ._interface import LinearOperator
from scipy.sparse._base import _spbase

__all__ = ["expm_multiply"]

###

type _ToLinearOperator[ScalarT: npc.number | np.bool] = (
    LinearOperator[ScalarT] | _spbase[ScalarT, tuple[int, int]] | onp.ArrayND[ScalarT]
)
type _SparseOrDense[ScalarT: npc.number | np.bool, ShapeT: tuple[Any, ...]] = (
    _spbase[ScalarT, ShapeT] | onp.ArrayND[ScalarT, ShapeT]
)

type _AsFloat64 = np.float64 | npc.integer | np.bool
type _ToFloat64 = _AsFloat64 | np.float32 | np.float16
type _ToComplex128 = np.complex128 | np.complex64 | _ToFloat64

###

# NOTE: mypy incorrectly sees disjoint dtypes like `np.complex64` and `np.complex128` as overlapping if `numpy>=2.2,<2.5`
# mypy: disable-error-code=overload-overlap

@overload  # start: <given>, +f64
def expm_multiply(
    A: _ToLinearOperator[_ToFloat64],
    B: _SparseOrDense[_ToFloat64, tuple[Any, ...]],
    start: onp.ToFloat,
    stop: onp.ToFloat,
    num: SupportsIndex | None = None,
    endpoint: bool | None = None,
    traceA: onp.ToFloat | None = None,
) -> onp.ArrayND[np.float64]: ...
@overload  # start: <given>, fallback
def expm_multiply(
    A: _ToLinearOperator[npc.number | np.bool],
    B: _SparseOrDense[npc.number | np.bool, tuple[Any, ...]],
    start: onp.ToFloat,
    stop: onp.ToFloat,
    num: SupportsIndex | None = None,
    endpoint: bool | None = None,
    traceA: onp.ToComplex | None = None,
) -> onp.ArrayND[np.complex128 | Any]: ...
@overload  # ~sparse, +f64, +f64
def expm_multiply(
    A: _ToLinearOperator[_AsFloat64],
    B: _spbase[_ToFloat64, tuple[int, int]],
    start: None = None,
    stop: None = None,
    num: None = None,
    endpoint: None = None,
    traceA: onp.ToFloat | None = None,
) -> _spbase[np.float64, tuple[int, int]]: ...
@overload  # ~sparse, T@inexact, +f32
def expm_multiply[InexactT: npc.inexact](
    A: _spbase[InexactT, tuple[int, int]] | onp.ArrayND[InexactT],
    B: _spbase[np.float32 | np.float16 | npc.integer16 | npc.integer8 | np.bool, tuple[int, int]],
    start: None = None,
    stop: None = None,
    num: None = None,
    endpoint: None = None,
    traceA: onp.ToComplex | None = None,
) -> _spbase[InexactT, tuple[int, int]]: ...
@overload  # ~sparse, ~f32 | ~c64, ~c64
def expm_multiply(
    A: _ToLinearOperator[npc.inexact32],
    B: _spbase[npc.complexfloating64, tuple[int, int]],
    start: None = None,
    stop: None = None,
    num: None = None,
    endpoint: None = None,
    traceA: onp.ToComplex | None = None,
) -> _spbase[np.complex64 | Any, tuple[int, int]]: ...
@overload  # ~sparse, ~c128, +c128
def expm_multiply(
    A: _ToLinearOperator[np.complex128],
    B: _spbase[_ToComplex128, tuple[int, int]],
    start: None = None,
    stop: None = None,
    num: None = None,
    endpoint: None = None,
    traceA: onp.ToComplex | None = None,
) -> _spbase[np.complex128, tuple[int, int]]: ...
@overload  # ~sparse, +c128, ~c128
def expm_multiply(
    A: _ToLinearOperator[_ToComplex128],
    B: _spbase[np.complex128, tuple[int, int]],
    start: None = None,
    stop: None = None,
    num: None = None,
    endpoint: None = None,
    traceA: onp.ToComplex | None = None,
) -> _spbase[np.complex128, tuple[int, int]]: ...
@overload  # ~sparse, fallback
def expm_multiply(
    A: _ToLinearOperator[npc.number | np.bool],
    B: _spbase[npc.number | np.bool, tuple[int, int]],
    start: None = None,
    stop: None = None,
    num: None = None,
    endpoint: None = None,
    traceA: onp.ToComplex | None = None,
) -> _spbase[Any, tuple[int, int]]: ...
@overload  # ~dense, +f64, +f64
def expm_multiply[ShapeT: tuple[int, ...]](
    A: _ToLinearOperator[_AsFloat64],
    B: onp.ArrayND[_ToFloat64, ShapeT],
    start: None = None,
    stop: None = None,
    num: None = None,
    endpoint: None = None,
    traceA: onp.ToFloat | None = None,
) -> onp.ArrayND[np.float64, ShapeT]: ...
@overload  # ~dense, T@inexact, +f32
def expm_multiply[InexactT: npc.inexact, ShapeT: tuple[int, ...]](
    A: _spbase[InexactT, tuple[int, int]] | onp.ArrayND[InexactT],
    B: onp.ArrayND[np.float32 | np.float16 | npc.integer16 | npc.integer8 | np.bool, ShapeT],
    start: None = None,
    stop: None = None,
    num: None = None,
    endpoint: None = None,
    traceA: onp.ToComplex | None = None,
) -> onp.ArrayND[InexactT, ShapeT]: ...
@overload  # ~dense, ~f32 | ~c64, ~c64
def expm_multiply[ShapeT: tuple[int, ...]](
    A: _ToLinearOperator[npc.inexact32],
    B: onp.ArrayND[npc.complexfloating64, ShapeT],
    start: None = None,
    stop: None = None,
    num: None = None,
    endpoint: None = None,
    traceA: onp.ToComplex | None = None,
) -> onp.ArrayND[np.complex64 | Any, ShapeT]: ...
@overload  # ~dense, ~c128, +c128
def expm_multiply[ShapeT: tuple[int, ...]](
    A: _ToLinearOperator[np.complex128],
    B: onp.ArrayND[_ToComplex128, ShapeT],
    start: None = None,
    stop: None = None,
    num: None = None,
    endpoint: None = None,
    traceA: onp.ToComplex | None = None,
) -> onp.ArrayND[np.complex128, ShapeT]: ...
@overload  # ~dense, +c128, ~c128
def expm_multiply[ShapeT: tuple[int, ...]](
    A: _ToLinearOperator[_ToComplex128],
    B: onp.ArrayND[np.complex128, ShapeT],
    start: None = None,
    stop: None = None,
    num: None = None,
    endpoint: None = None,
    traceA: onp.ToComplex | None = None,
) -> onp.ArrayND[np.complex128, ShapeT]: ...
@overload  # ~dense, fallback
def expm_multiply[ShapeT: tuple[int, ...]](
    A: _ToLinearOperator[npc.number | np.bool],
    B: onp.ArrayND[npc.number | np.bool, ShapeT],
    start: None = None,
    stop: None = None,
    num: None = None,
    endpoint: None = None,
    traceA: onp.ToComplex | None = None,
) -> onp.ArrayND[Any, ShapeT]: ...
