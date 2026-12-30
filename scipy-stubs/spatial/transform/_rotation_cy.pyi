from types import EllipsisType
from typing import Literal, Never, overload

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc

from scipy._typing import Float1D, Float2D, Float3D, FloatND

###

type _bint = bool | Literal[0, 1]  # ruff: ignore[snake-case-type-alias]

type _bool_1d = onp.Array1D[np.bool]  # ruff: ignore[snake-case-type-alias]
type _f64_xd = onp.Array[tuple[Never, ...], np.float64]  # ruff: ignore[snake-case-type-alias]
type _isize_2d = onp.Array2D[np.intp]  # ruff: ignore[snake-case-type-alias]

type _Indexer = int | slice | EllipsisType | None
type _Order = Literal["e", "extrinsic", "i", "intrinsic"]

###

def compose_quat(p: Float2D, q: Float2D) -> Float2D: ...
def from_quat(quat: Float2D, normalize: _bint = True, copy: _bint = True, scalar_first: _bint = False) -> Float2D: ...

#
@overload  # workaround for https://github.com/microsoft/pyright/issues/10232
def from_euler(seq: str, angles: onp.Array[tuple[Never, ...], npc.floating], degrees: _bint = False) -> FloatND: ...
@overload
def from_euler(seq: str, angles: onp.ToFloat | onp.ToFloatStrict1D, degrees: _bint = False) -> Float1D: ...
@overload
def from_euler(seq: str, angles: onp.ToFloatStrict2D, degrees: _bint = False) -> Float2D: ...

#
@overload  # workaround for https://github.com/microsoft/pyright/issues/10232
def from_matrix(matrix: onp.Array[tuple[Never, ...], npc.floating], assume_valid: _bint = False) -> FloatND: ...
@overload
def from_matrix(matrix: onp.ToFloatStrict2D, assume_valid: _bint = False) -> Float1D: ...
@overload
def from_matrix(matrix: onp.ToFloatStrict3D, assume_valid: _bint = False) -> Float2D: ...

#
@overload  # workaround for https://github.com/microsoft/pyright/issues/10232
def _from_matrix_orthogonal(matrix: _f64_xd) -> FloatND: ...
@overload
def _from_matrix_orthogonal(matrix: Float2D) -> Float1D: ...
@overload
def _from_matrix_orthogonal(matrix: Float3D) -> Float2D: ...

#
def from_rotvec(rotvec: onp.ToFloatStrict1D | onp.ToFloatStrict2D, degrees: _bint = False) -> Float2D: ...
def from_mrp(mrp: onp.ToFloatStrict1D | onp.ToFloatStrict2D) -> Float2D: ...

#
def as_quat(quat: Float2D, canonical: _bint = False, *, scalar_first: _bint = False) -> Float2D: ...
def as_matrix(quat: Float2D) -> Float3D: ...
def as_rotvec(quat: Float2D, degrees: _bint = False) -> Float2D: ...
def as_mrp(quat: Float2D) -> Float2D: ...
def as_euler(quat: Float2D, seq: str, degrees: _bint = False, suppress_warnings: _bint = False) -> Float2D: ...
def as_davenport(
    quat: Float2D, axes: Float2D, order: _Order, degrees: _bint = False, suppress_warnings: _bint = False
) -> Float2D: ...

#
def inv(quat: Float2D) -> Float2D: ...

#
@overload
def random(
    num: int, rng: onp.random.ToRNG | None = None, shape: None = None, *, random_state: onp.random.ToRNG | None = None
) -> Float2D: ...
@overload
def random(
    num: None = None,
    rng: onp.random.ToRNG | None = None,
    shape: tuple[()] | None = None,
    *,
    random_state: onp.random.ToRNG | None = None,
) -> Float1D: ...
@overload
def random(
    num: None = None,
    rng: onp.random.ToRNG | None = None,
    *,
    shape: int | tuple[int],
    random_state: onp.random.ToRNG | None = None,
) -> Float2D: ...
@overload
def random(
    num: None = None, rng: onp.random.ToRNG | None = None, *, shape: tuple[int, int], random_state: onp.random.ToRNG | None = None
) -> Float3D: ...
@overload
def random(
    num: None = None, rng: onp.random.ToRNG | None = None, *, shape: tuple[int, ...], random_state: onp.random.ToRNG | None = None
) -> FloatND: ...

#
@overload
def identity(num: int, shape: None = None) -> Float2D: ...
@overload
def identity(num: None, shape: tuple[()] | None = None) -> Float1D: ...
@overload
def identity(num: None, shape: int | tuple[int]) -> Float2D: ...
@overload
def identity(num: None, shape: tuple[int, int]) -> Float3D: ...
@overload
def identity(num: None, shape: tuple[int, ...]) -> FloatND: ...

#
def magnitude(quat: Float2D) -> Float2D: ...
def approx_equal(quat: Float2D, other: Float2D, atol: float | None = None, degrees: _bint = False) -> _bool_1d: ...

#
@overload  # actually returns `_cyutility._memoryviewslice` if `axis=()`, but we cannot express that here
def mean(quat: Float2D, weights: Float1D | None = None, *, axis: tuple[()]) -> Float2D: ...
@overload
def mean(quat: Float2D, weights: Float1D | None = None, axis: Literal[0] | tuple[Literal[0]] | None = None) -> Float1D: ...

#
@overload  # left: None, right: None
def reduce(quat: Float2D, left: None = None, right: None = None) -> tuple[Float2D, None, None]: ...
@overload  # left: f64[:, :]
def reduce(quat: Float2D, left: Float2D, right: Float2D | None = None) -> tuple[Float2D, _isize_2d, _isize_2d]: ...
@overload  # right: f64[:, :] (positional)
def reduce(quat: Float2D, left: Float2D | None, right: Float2D) -> tuple[Float2D, _isize_2d, _isize_2d]: ...
@overload  # right: f64[:, :] (keyword)
def reduce(quat: Float2D, left: Float2D | None = None, *, right: Float2D) -> tuple[Float2D, _isize_2d, _isize_2d]: ...

#
def apply(quat: Float2D, vectors: Float2D, inverse: _bint = False) -> Float2D: ...
def setitem(quat: Float2D, value: Float2D, indexer: _Indexer) -> Float2D: ...

#
@overload
def align_vectors(
    a: onp.ToFloat1D | onp.ToFloat2D,
    b: onp.ToFloat1D | onp.ToFloat2D,
    weights: onp.ToFloatStrict1D | None = None,
    return_sensitivity: Literal[False, 0] = False,
) -> tuple[Float2D, float, None]: ...
@overload
def align_vectors(
    a: onp.ToFloat1D | onp.ToFloat2D,
    b: onp.ToFloat1D | onp.ToFloat2D,
    weights: onp.ToFloatStrict1D | None = None,
    *,
    return_sensitivity: Literal[True, 1],
) -> tuple[Float2D, float, Float2D]: ...

#
def pow(quat: Float2D, n: int) -> Float2D: ...

#
@overload  # workaround for https://github.com/microsoft/pyright/issues/10232
def from_davenport(
    axes: onp.ToIntStrict1D | onp.ToIntStrict2D,
    order: _Order,
    angles: onp.Array[tuple[Never, Never, Never], npc.floating],
    degrees: _bint = False,
) -> Float1D: ...
@overload
def from_davenport(
    axes: onp.ToIntStrict1D | onp.ToIntStrict2D, order: _Order, angles: onp.ToFloatStrict1D, degrees: _bint = False
) -> Float1D: ...
@overload
def from_davenport(
    axes: onp.ToIntStrict1D | onp.ToIntStrict2D, order: _Order, angles: onp.ToFloatStrict2D, degrees: _bint = False
) -> Float2D: ...
