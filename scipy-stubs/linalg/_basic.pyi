# mypy: disable-error-code=overload-overlap

from _typeshed import Incomplete
from collections.abc import Sequence
from typing import Any, Literal, Never, SupportsIndex, overload

import numpy as np
import optype as op
import optype.numpy as onp
import optype.numpy.compat as npc

from ._misc import LinAlgError as LinAlgError, LinAlgWarning as LinAlgWarning
from .lapack import get_lapack_funcs as get_lapack_funcs
from scipy._typing import XPArray

__all__ = [
    "det",
    "inv",
    "lstsq",
    "matmul_toeplitz",
    "matrix_balance",
    "pinv",
    "pinvh",
    "solve",
    "solve_banded",
    "solve_circulant",
    "solve_toeplitz",
    "solve_triangular",
    "solveh_banded",
]

###

type _Tuple2[T] = tuple[T, T]
type _COrCR[T] = T | _Tuple2[T]
type _JustCOrCR[JustT, T] = JustT | tuple[JustT, T] | tuple[T, JustT]

# TODO(@jorenham): better naming

type _InputFloat = onp.ToArrayND[float, np.float64 | npc.floating80 | npc.integer | np.bool]
type _InputFloatStrict1D = onp.ToArrayStrict1D[float, np.float64 | npc.floating80 | npc.integer | np.bool]
type _InputFloatStrict2D = onp.ToArrayStrict2D[float, np.float64 | npc.floating80 | npc.integer | np.bool]

type _InputF64 = onp.ToArrayND[float, np.float64 | npc.integer | np.bool]
type _InputF64Strict1D = onp.ToArrayStrict1D[float, np.float64 | npc.integer | np.bool]
type _InputF64Strict2D = onp.ToArrayStrict2D[float, np.float64 | npc.integer | np.bool]

type _InputComplex = onp.ToArrayND[op.JustComplex, np.complex128 | npc.complexfloating160]
type _InputComplexStrict1D = onp.ToArrayStrict1D[op.JustComplex, np.complex128 | npc.complexfloating160]
type _InputComplexStrict2D = onp.ToArrayStrict2D[op.JustComplex, np.complex128 | npc.complexfloating160]

type _AssumeA = Literal[
    "diagonal",
    "tridiagonal",
    "banded",
    "upper triangular",
    "lower triangular",
    "symmetric", "sym",
    "hermitian", "her",
    "positive definite", "pos",
    "general", "gen",
]  # fmt: skip
type _AssumeAInv = Literal["diagonal", "upper triangular", "lower triangular", "sym", "her", "pos", "general", "gen"]
type _TransSystem = Literal[0, "N", 1, "T", 2, "C"]
type _Singular = Literal["lstsq", "raise"]
type _LapackDriver = Literal["gelsd", "gelsy", "gelss"]
type _LapackDriverDS = Literal["gelsd", "gelss"]
type _LapackDriverY = Literal["gelsy"]

type _ToIntMaxND = onp.ToInt | onp.ToIntND
type _AsF64 = np.float64 | npc.floating80 | npc.integer32 | npc.integer64

# `lstsq` inputs, named after the scalar-type of the result they produce
type _CoFloat64 = np.float64 | npc.floating80 | npc.integer | np.bool

type _AsFloat64Strict1D = onp.ToArrayStrict1D[float, _CoFloat64]
type _AsFloat64Strict2D = onp.ToArrayStrict2D[float, _CoFloat64]
type _AsFloat64_ND = onp.ToArrayND[float, _CoFloat64]

type _AsFloat32Strict1D = onp.ToJustFloat32Strict1D | onp.ToJustFloat16Strict1D
type _AsFloat32Strict2D = onp.ToJustFloat32Strict2D | onp.ToJustFloat16Strict2D
type _AsFloat32_ND = onp.ToJustFloat32_ND | onp.ToJustFloat16_ND

type _AsComplex128Strict1D = onp.ToJustComplex128Strict1D | onp.ToJustCLongDoubleStrict1D
type _AsComplex128Strict2D = onp.ToJustComplex128Strict2D | onp.ToJustCLongDoubleStrict2D
type _AsComplex128_ND = onp.ToJustComplex128_ND | onp.ToJustCLongDoubleND

type _AsComplex64Strict1D = onp.ToJustComplex64Strict1D | _AsFloat32Strict1D
type _AsComplex64Strict2D = onp.ToJustComplex64Strict2D | _AsFloat32Strict2D
type _AsComplex64_ND = onp.ToJustComplex64_ND | _AsFloat32_ND

type _LstSqResult11[ScalarT: np.generic] = tuple[onp.Array1D[ScalarT], onp.Array1D[ScalarT], np.int64, None]  # gelsy
type _LstSqResult1N[ScalarT: np.generic, T] = tuple[onp.Array1D[ScalarT], onp.ArrayND[ScalarT], np.int64, T]
type _LstSqResult21[ScalarT: np.generic, T] = tuple[onp.Array2D[ScalarT], onp.Array1D[ScalarT], np.int64, T]
type _LstSqResultND[ScalarT: np.generic, T] = tuple[onp.ArrayND[ScalarT], onp.ArrayND[ScalarT], np.int64 | Any, T]

type _JustAnyShape = tuple[Never, Never, Never, Never]

###

@overload  # array API
def solve[ArrayT: XPArray](
    a: ArrayT,
    b: XPArray,
    lower: bool = False,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    assume_a: _AssumeA | None = None,
    transposed: bool = False,
) -> ArrayT: ...
@overload  # Nd ~float64, ?d +float64  (workaround)
def solve(
    a: _InputFloat,
    b: onp.ArrayND[npc.floating | npc.integer | np.bool, _JustAnyShape],
    lower: bool = False,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    assume_a: _AssumeA | None = None,
    transposed: bool = False,
) -> onp.ArrayND[np.float64]: ...
@overload  # 2d ~float64, 1d +float64
def solve(
    a: _InputFloatStrict2D,
    b: onp.ToFloatStrict1D,
    lower: bool = False,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    assume_a: _AssumeA | None = None,
    transposed: bool = False,
) -> onp.Array1D[np.float64]: ...
@overload  # 2d ~float64, 2d +float64
def solve(
    a: _InputFloatStrict2D,
    b: onp.ToFloatStrict2D,
    lower: bool = False,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    assume_a: _AssumeA | None = None,
    transposed: bool = False,
) -> onp.Array2D[np.float64]: ...
@overload  # Nd ~float64, Nd +float64
def solve(
    a: _InputFloat,
    b: onp.ToFloatND,
    lower: bool = False,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    assume_a: _AssumeA | None = None,
    transposed: bool = False,
) -> onp.ArrayND[np.float64]: ...
@overload  # Nd ~complex128, ?d +float64 | ~complex128  (workaround)
def solve(
    a: _InputComplex,
    b: onp.ArrayND[np.complex128 | npc.complexfloating160 | npc.floating | npc.integer | np.bool, _JustAnyShape],
    lower: bool = False,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    assume_a: _AssumeA | None = None,
    transposed: bool = False,
) -> onp.ArrayND[np.complex128]: ...
@overload  # Nd +complexfloating, ?d +complexfloating  (workaround)
def solve(
    a: onp.ToComplexND,
    b: onp.ArrayND[npc.number | np.bool, _JustAnyShape],
    lower: bool = False,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    assume_a: _AssumeA | None = None,
    transposed: bool = False,
) -> onp.ArrayND[Any]: ...
@overload  # 2d +float64, 1d ~float64
def solve(
    a: onp.ToFloatStrict2D,
    b: _InputFloatStrict1D,
    lower: bool = False,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    assume_a: _AssumeA | None = None,
    transposed: bool = False,
) -> onp.Array1D[np.float64]: ...
@overload  # 2d +float64, 2d ~float64
def solve(
    a: onp.ToFloatStrict2D,
    b: _InputFloatStrict2D,
    lower: bool = False,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    assume_a: _AssumeA | None = None,
    transposed: bool = False,
) -> onp.Array2D[np.float64]: ...
@overload  # Nd +float64, Nd ~float64
def solve(
    a: onp.ToFloatND,
    b: _InputFloat,
    lower: bool = False,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    assume_a: _AssumeA | None = None,
    transposed: bool = False,
) -> onp.ArrayND[np.float64]: ...
@overload  # 2d ~complex128, 1d +complex128
def solve(
    a: _InputComplexStrict2D,
    b: onp.ToComplexStrict1D,
    lower: bool = False,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    assume_a: _AssumeA | None = None,
    transposed: bool = False,
) -> onp.Array1D[np.complex128]: ...
@overload  # 2d ~complex128, 2d +complex128
def solve(
    a: _InputComplexStrict2D,
    b: onp.ToComplexStrict2D,
    lower: bool = False,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    assume_a: _AssumeA | None = None,
    transposed: bool = False,
) -> onp.Array2D[np.complex128]: ...
@overload  # Nd ~complex128, Nd +complex128
def solve(
    a: _InputComplex,
    b: onp.ToComplexND,
    lower: bool = False,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    assume_a: _AssumeA | None = None,
    transposed: bool = False,
) -> onp.ArrayND[np.complex128]: ...
@overload  # 2d +complex128, 1d ~complex128
def solve(
    a: onp.ToComplexStrict2D,
    b: _InputComplexStrict1D,
    lower: bool = False,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    assume_a: _AssumeA | None = None,
    transposed: bool = False,
) -> onp.Array1D[np.complex128]: ...
@overload  # 2d +complex128, 2d ~complex128
def solve(
    a: onp.ToComplexStrict2D,
    b: _InputComplexStrict2D,
    lower: bool = False,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    assume_a: _AssumeA | None = None,
    transposed: bool = False,
) -> onp.Array2D[np.complex128]: ...
@overload  # Nd +complex128, Nd ~complex128
def solve(
    a: onp.ToComplexND,
    b: _InputComplex,
    lower: bool = False,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    assume_a: _AssumeA | None = None,
    transposed: bool = False,
) -> onp.ArrayND[np.complex128]: ...
@overload  # 2d T:inexact32, 1d|2d T:inexact32
def solve[InexactT: npc.inexact32, ShapeT: tuple[int] | tuple[int, int]](
    a: onp.Array2D[InexactT],
    b: op.Just[onp.ArrayND[InexactT, ShapeT]],
    lower: bool = False,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    assume_a: _AssumeA | None = None,
    transposed: bool = False,
) -> onp.ArrayND[InexactT, ShapeT]: ...
@overload  # Nd T:inexact32, Nd T:inexact32
def solve[InexactT: npc.inexact32](
    a: onp.ArrayND[InexactT],
    b: op.Just[onp.ArrayND[InexactT]],
    lower: bool = False,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    assume_a: _AssumeA | None = None,
    transposed: bool = False,
) -> onp.ArrayND[InexactT]: ...
@overload  # 2d +floating, 1d +floating
def solve(
    a: onp.ToFloatStrict2D,
    b: onp.ToFloatStrict1D,
    lower: bool = False,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    assume_a: _AssumeA | None = None,
    transposed: bool = False,
) -> onp.Array1D[np.float64 | Any]: ...
@overload  # 2d +floating, 2d +floating
def solve(
    a: onp.ToFloatStrict2D,
    b: onp.ToFloatStrict2D,
    lower: bool = False,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    assume_a: _AssumeA | None = None,
    transposed: bool = False,
) -> onp.Array2D[np.float64 | Any]: ...
@overload  # Nd +floating, Nd +floating
def solve(
    a: onp.ToFloat | onp.ToFloatND,
    b: onp.ToFloat | onp.ToFloatND,
    lower: bool = False,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    assume_a: _AssumeA | None = None,
    transposed: bool = False,
) -> onp.ArrayND[np.float64 | Any]: ...
@overload  # 2d +complexfloating, 1d ~complexfloating
def solve(
    a: onp.ToComplexStrict2D,
    b: onp.ToJustComplexStrict1D,
    lower: bool = False,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    assume_a: _AssumeA | None = None,
    transposed: bool = False,
) -> onp.Array1D[np.complex128 | Any]: ...
@overload  # 2d +complexfloating, 2d ~complexfloating
def solve(
    a: onp.ToComplexStrict2D,
    b: onp.ToJustComplexStrict2D,
    lower: bool = False,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    assume_a: _AssumeA | None = None,
    transposed: bool = False,
) -> onp.Array2D[np.complex128 | Any]: ...
@overload  # Nd +complexfloating, Nd ~complexfloating
def solve(
    a: onp.ToComplexND,
    b: onp.ToJustComplexND,
    lower: bool = False,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    assume_a: _AssumeA | None = None,
    transposed: bool = False,
) -> onp.ArrayND[np.complex128 | Any]: ...
@overload  # Nd +complexfloating, Nd +complexfloating
def solve(
    a: onp.ToComplex | onp.ToComplexND,
    b: onp.ToComplex | onp.ToComplexND,
    lower: bool = False,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    assume_a: _AssumeA | None = None,
    transposed: bool = False,
) -> onp.ArrayND[Any]: ...

#
@overload  # array API
def solve_triangular[ArrayT: XPArray](
    a: ArrayT,
    b: XPArray,
    trans: _TransSystem = 0,
    lower: bool = False,
    unit_diagonal: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
) -> ArrayT: ...
@overload  # ?d ~float64, +float64  (workaround)
def solve_triangular(
    a: onp.ToArrayND[float, _AsF64],
    b: onp.ArrayND[npc.floating | npc.integer | np.bool, _JustAnyShape],
    trans: _TransSystem = 0,
    lower: bool = False,
    unit_diagonal: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
) -> onp.ArrayND[np.float64]: ...
@overload  # 1D ~float64, +float64
def solve_triangular(
    a: onp.ToArrayStrict2D[float, _AsF64],
    b: onp.ToFloatStrict1D,
    trans: _TransSystem = 0,
    lower: bool = False,
    unit_diagonal: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
) -> onp.Array1D[np.float64]: ...
@overload  # 2D ~float64, +float64
def solve_triangular(
    a: onp.ToArrayStrict2D[float, _AsF64],
    b: onp.ToFloatStrict2D,
    trans: _TransSystem = 0,
    lower: bool = False,
    unit_diagonal: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
) -> onp.Array2D[np.float64]: ...
@overload  # Nd ~float64, +float64
def solve_triangular(
    a: onp.ToArrayND[float, _AsF64],
    b: onp.ToFloatND,
    trans: _TransSystem = 0,
    lower: bool = False,
    unit_diagonal: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
) -> onp.ArrayND[np.float64]: ...
@overload  # ?d +complexfloating, +complexfloating  (workaround)
def solve_triangular(
    a: onp.ToComplexND,
    b: onp.ArrayND[npc.number | np.bool, _JustAnyShape],
    trans: _TransSystem = 0,
    lower: bool = False,
    unit_diagonal: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
) -> onp.ArrayND[Any]: ...
@overload  # 1d +float64, ~float64
def solve_triangular(
    a: onp.ToFloatStrict2D,
    b: onp.ToArrayStrict1D[float, _AsF64],
    trans: _TransSystem = 0,
    lower: bool = False,
    unit_diagonal: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
) -> onp.Array1D[np.float64]: ...
@overload  # 2d +float64, ~float64
def solve_triangular(
    a: onp.ToFloatStrict2D,
    b: onp.ToArrayStrict2D[float, _AsF64],
    trans: _TransSystem = 0,
    lower: bool = False,
    unit_diagonal: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
) -> onp.Array2D[np.float64]: ...
@overload  # Nd +float64, ~float64
def solve_triangular(
    a: onp.ToFloatND,
    b: onp.ToArrayND[float, _AsF64],
    trans: _TransSystem = 0,
    lower: bool = False,
    unit_diagonal: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
) -> onp.ArrayND[np.float64]: ...
@overload  # 1d ~complex128, +complex128
def solve_triangular(
    a: _InputComplexStrict2D,
    b: onp.ToComplexStrict1D,
    trans: _TransSystem = 0,
    lower: bool = False,
    unit_diagonal: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
) -> onp.Array1D[np.complex128]: ...
@overload  # 2d ~complex128, +complex128
def solve_triangular(
    a: _InputComplexStrict2D,
    b: onp.ToComplexStrict2D,
    trans: _TransSystem = 0,
    lower: bool = False,
    unit_diagonal: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
) -> onp.Array2D[np.complex128]: ...
@overload  # Nd ~complex128, +complex128
def solve_triangular(
    a: _InputComplex,
    b: onp.ToComplexND,
    trans: _TransSystem = 0,
    lower: bool = False,
    unit_diagonal: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
) -> onp.ArrayND[np.complex128]: ...
@overload  # 1d +complex128, ~complex128
def solve_triangular(
    a: onp.ToComplexStrict2D,
    b: _InputComplexStrict1D,
    trans: _TransSystem = 0,
    lower: bool = False,
    unit_diagonal: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
) -> onp.Array1D[np.complex128]: ...
@overload  # 2d +complex128, ~complex128
def solve_triangular(
    a: onp.ToComplexStrict2D,
    b: _InputComplexStrict2D,
    trans: _TransSystem = 0,
    lower: bool = False,
    unit_diagonal: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
) -> onp.Array2D[np.complex128]: ...
@overload  # Nd +complex128, ~complex128
def solve_triangular(
    a: onp.ToComplexND,
    b: _InputComplex,
    trans: _TransSystem = 0,
    lower: bool = False,
    unit_diagonal: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
) -> onp.ArrayND[np.complex128]: ...
@overload  # 2d T:inexact32, 1d|2d T:inexact32
def solve_triangular[InexactT: npc.inexact32, ShapeT: tuple[int] | tuple[int, int]](
    a: onp.Array2D[InexactT],
    b: op.Just[onp.ArrayND[InexactT, ShapeT]],
    trans: _TransSystem = 0,
    lower: bool = False,
    unit_diagonal: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
) -> onp.ArrayND[InexactT, ShapeT]: ...
@overload  # Nd T:inexact32, Nd T:inexact32
def solve_triangular[InexactT: npc.inexact32](
    a: onp.ArrayND[InexactT],
    b: op.Just[onp.ArrayND[InexactT]],
    trans: _TransSystem = 0,
    lower: bool = False,
    unit_diagonal: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
) -> onp.ArrayND[InexactT]: ...
@overload  # Nd ~float32, ~float32
def solve_triangular(
    a: onp.ToFloat32_ND,
    b: onp.ToFloat32_ND,
    trans: _TransSystem = 0,
    lower: bool = False,
    unit_diagonal: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
) -> onp.ArrayND[np.float32]: ...
@overload  # 1d +floating, +floating
def solve_triangular(
    a: onp.ToFloatStrict2D,
    b: onp.ToFloatStrict1D,
    trans: _TransSystem = 0,
    lower: bool = False,
    unit_diagonal: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
) -> onp.Array1D[np.float64 | Any]: ...
@overload  # 2d +floating, +floating
def solve_triangular(
    a: onp.ToFloatStrict2D,
    b: onp.ToFloatStrict2D,
    trans: _TransSystem = 0,
    lower: bool = False,
    unit_diagonal: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
) -> onp.Array2D[np.float64 | Any]: ...
@overload  # Nd +floating, +floating
def solve_triangular(
    a: onp.ToFloatND,
    b: onp.ToFloatND,
    trans: _TransSystem = 0,
    lower: bool = False,
    unit_diagonal: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
) -> onp.ArrayND[np.float64 | Any]: ...
@overload  # 1d +complexfloating, ~complexfloating
def solve_triangular(
    a: onp.ToComplexStrict2D,
    b: onp.ToJustComplexStrict1D,
    trans: _TransSystem = 0,
    lower: bool = False,
    unit_diagonal: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
) -> onp.Array1D[np.complex128 | Any]: ...
@overload  # 2d +complexfloating, ~complexfloating
def solve_triangular(
    a: onp.ToComplexStrict2D,
    b: onp.ToJustComplexStrict2D,
    trans: _TransSystem = 0,
    lower: bool = False,
    unit_diagonal: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
) -> onp.Array2D[np.complex128 | Any]: ...
@overload  # Nd +complexfloating, ~complexfloating
def solve_triangular(
    a: onp.ToComplexND,
    b: onp.ToJustComplexND,
    trans: _TransSystem = 0,
    lower: bool = False,
    unit_diagonal: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
) -> onp.ArrayND[np.complex128 | Any]: ...
@overload  # Nd +complexfloating, +complexfloating
def solve_triangular(
    a: onp.ToComplexND,
    b: onp.ToComplexND,
    trans: _TransSystem = 0,
    lower: bool = False,
    unit_diagonal: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
) -> onp.ArrayND[Any]: ...

# NOTE: keep overload structure consistent with `solveh_banded` below
@overload  # array API
def solve_banded[ArrayT: XPArray](
    l_and_u: _Tuple2[_ToIntMaxND],
    ab: ArrayT,
    b: XPArray,
    overwrite_ab: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
) -> ArrayT: ...
@overload  # ?d ~float64, +float64  (workaround)
def solve_banded(
    l_and_u: _Tuple2[_ToIntMaxND],
    ab: _InputFloat,
    b: onp.ArrayND[npc.floating | npc.integer | np.bool, _JustAnyShape],
    overwrite_ab: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
) -> onp.ArrayND[np.float64]: ...
@overload  # 1D ~float64, +float64
def solve_banded(
    l_and_u: _Tuple2[onp.ToInt],
    ab: _InputFloatStrict2D,
    b: onp.ToFloatStrict1D,
    overwrite_ab: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
) -> onp.Array1D[np.float64]: ...
@overload  # 2D ~float64, +float64
def solve_banded(
    l_and_u: _Tuple2[onp.ToInt],
    ab: _InputFloatStrict2D,
    b: onp.ToFloatStrict2D,
    overwrite_ab: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
) -> onp.Array2D[np.float64]: ...
@overload  # Nd ~float64, +float64
def solve_banded(
    l_and_u: _Tuple2[_ToIntMaxND],
    ab: _InputFloat,
    b: onp.ToFloatND,
    overwrite_ab: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
) -> onp.ArrayND[np.float64]: ...
@overload  # ?d +complexfloating, +complexfloating  (workaround)
def solve_banded(
    l_and_u: _Tuple2[_ToIntMaxND],
    ab: onp.ToComplexND,
    b: onp.ArrayND[npc.number | np.bool, _JustAnyShape],
    overwrite_ab: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
) -> onp.ArrayND[Any]: ...
@overload  # 1d +float64, ~float64
def solve_banded(
    l_and_u: _Tuple2[onp.ToInt],
    ab: onp.ToFloatStrict2D,
    b: _InputFloatStrict1D,
    overwrite_ab: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
) -> onp.Array1D[np.float64]: ...
@overload  # 2d +float64, ~float64
def solve_banded(
    l_and_u: _Tuple2[onp.ToInt],
    ab: onp.ToFloatStrict2D,
    b: _InputFloatStrict2D,
    overwrite_ab: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
) -> onp.Array2D[np.float64]: ...
@overload  # Nd +float64, ~float64
def solve_banded(
    l_and_u: _Tuple2[_ToIntMaxND],
    ab: onp.ToFloatND,
    b: _InputFloat,
    overwrite_ab: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
) -> onp.ArrayND[np.float64]: ...
@overload  # 1d ~complex128, +complex128
def solve_banded(
    l_and_u: _Tuple2[onp.ToInt],
    ab: _InputComplexStrict2D,
    b: onp.ToComplexStrict1D,
    overwrite_ab: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
) -> onp.Array1D[np.complex128]: ...
@overload  # 2d ~complex128, +complex128
def solve_banded(
    l_and_u: _Tuple2[onp.ToInt],
    ab: _InputComplexStrict2D,
    b: onp.ToComplexStrict2D,
    overwrite_ab: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
) -> onp.Array2D[np.complex128]: ...
@overload  # Nd ~complex128, +complex128
def solve_banded(
    l_and_u: _Tuple2[_ToIntMaxND],
    ab: _InputComplex,
    b: onp.ToComplexND,
    overwrite_ab: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
) -> onp.ArrayND[np.complex128]: ...
@overload  # 1d +complex128, ~complex128
def solve_banded(
    l_and_u: _Tuple2[onp.ToInt],
    ab: onp.ToComplexStrict2D,
    b: _InputComplexStrict1D,
    overwrite_ab: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
) -> onp.Array1D[np.complex128]: ...
@overload  # 2d +complex128, ~complex128
def solve_banded(
    l_and_u: _Tuple2[onp.ToInt],
    ab: onp.ToComplexStrict2D,
    b: _InputComplexStrict2D,
    overwrite_ab: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
) -> onp.Array2D[np.complex128]: ...
@overload  # Nd +complex128, ~complex128
def solve_banded(
    l_and_u: _Tuple2[_ToIntMaxND],
    ab: onp.ToComplexND,
    b: _InputComplex,
    overwrite_ab: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
) -> onp.ArrayND[np.complex128]: ...
@overload  # 2d T:inexact32, 1d|2d T:inexact32
def solve_banded[InexactT: npc.inexact32, ShapeT: tuple[int] | tuple[int, int]](
    l_and_u: _Tuple2[onp.ToInt],
    ab: onp.Array2D[InexactT],
    b: op.Just[onp.ArrayND[InexactT, ShapeT]],
    overwrite_ab: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
) -> onp.ArrayND[InexactT, ShapeT]: ...
@overload  # Nd T:inexact32, Nd T:inexact32
def solve_banded[InexactT: npc.inexact32](
    l_and_u: _Tuple2[_ToIntMaxND],
    ab: onp.ArrayND[InexactT],
    b: op.Just[onp.ArrayND[InexactT]],
    overwrite_ab: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
) -> onp.ArrayND[InexactT]: ...
@overload  # 1d +floating, +floating
def solve_banded(
    l_and_u: _Tuple2[onp.ToInt],
    ab: onp.ToFloatStrict2D,
    b: onp.ToFloatStrict1D,
    overwrite_ab: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
) -> onp.Array1D[np.float64 | Any]: ...
@overload  # 2d +floating, +floating
def solve_banded(
    l_and_u: _Tuple2[onp.ToInt],
    ab: onp.ToFloatStrict2D,
    b: onp.ToFloatStrict2D,
    overwrite_ab: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
) -> onp.Array2D[np.float64 | Any]: ...
@overload  # Nd +floating, +floating
def solve_banded(
    l_and_u: _Tuple2[_ToIntMaxND],
    ab: onp.ToFloatND,
    b: onp.ToFloatND,
    overwrite_ab: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
) -> onp.ArrayND[np.float64 | Any]: ...
@overload  # 1d +complexfloating, ~complexfloating
def solve_banded(
    l_and_u: _Tuple2[onp.ToInt],
    ab: onp.ToComplexStrict2D,
    b: onp.ToJustComplexStrict1D,
    overwrite_ab: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
) -> onp.Array1D[np.complex128 | Any]: ...
@overload  # 2d +complexfloating, ~complexfloating
def solve_banded(
    l_and_u: _Tuple2[onp.ToInt],
    ab: onp.ToComplexStrict2D,
    b: onp.ToJustComplexStrict2D,
    overwrite_ab: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
) -> onp.Array2D[np.complex128 | Any]: ...
@overload  # Nd +complexfloating, ~complexfloating
def solve_banded(
    l_and_u: _Tuple2[_ToIntMaxND],
    ab: onp.ToComplexND,
    b: onp.ToJustComplexND,
    overwrite_ab: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
) -> onp.ArrayND[np.complex128 | Any]: ...
@overload  # Nd +complexfloating, +complexfloating
def solve_banded(
    l_and_u: _Tuple2[_ToIntMaxND],
    ab: onp.ToComplexND,
    b: onp.ToComplexND,
    overwrite_ab: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
) -> onp.ArrayND[Any]: ...

# NOTE: keep overload structure consistent with `solve_banded` above
@overload  # array API
def solveh_banded[ArrayT: XPArray](
    ab: ArrayT, b: XPArray, overwrite_ab: bool = False, overwrite_b: bool = False, lower: bool = False, check_finite: bool = True
) -> ArrayT: ...
@overload  # ?d ~float64, +float64  (workaround)
def solveh_banded(
    ab: onp.ToArrayND[float, _AsF64],
    b: onp.ArrayND[npc.floating | npc.integer | np.bool, _JustAnyShape],
    overwrite_ab: bool = False,
    overwrite_b: bool = False,
    lower: bool = False,
    check_finite: bool = True,
) -> onp.ArrayND[np.float64]: ...
@overload  # 1D ~float64, +float64
def solveh_banded(
    ab: onp.ToArrayStrict2D[float, _AsF64],
    b: onp.ToFloatStrict1D,
    overwrite_ab: bool = False,
    overwrite_b: bool = False,
    lower: bool = False,
    check_finite: bool = True,
) -> onp.Array1D[np.float64]: ...
@overload  # 2D ~float64, +float64
def solveh_banded(
    ab: onp.ToArrayStrict2D[float, _AsF64],
    b: onp.ToFloatStrict2D,
    overwrite_ab: bool = False,
    overwrite_b: bool = False,
    lower: bool = False,
    check_finite: bool = True,
) -> onp.Array2D[np.float64]: ...
@overload  # Nd ~float64, +float64
def solveh_banded(
    ab: onp.ToArrayND[float, _AsF64],
    b: onp.ToFloatND,
    overwrite_ab: bool = False,
    overwrite_b: bool = False,
    lower: bool = False,
    check_finite: bool = True,
) -> onp.ArrayND[np.float64]: ...
@overload  # ?d +complexfloating, +complexfloating  (workaround)
def solveh_banded(
    ab: onp.ToComplexND,
    b: onp.ArrayND[npc.number | np.bool, _JustAnyShape],
    overwrite_ab: bool = False,
    overwrite_b: bool = False,
    lower: bool = False,
    check_finite: bool = True,
) -> onp.ArrayND[Any]: ...
@overload  # 1d +float64, ~float64
def solveh_banded(
    ab: onp.ToFloatStrict2D,
    b: onp.ToArrayStrict1D[float, _AsF64],
    overwrite_ab: bool = False,
    overwrite_b: bool = False,
    lower: bool = False,
    check_finite: bool = True,
) -> onp.Array1D[np.float64]: ...
@overload  # 2d +float64, ~float64
def solveh_banded(
    ab: onp.ToFloatStrict2D,
    b: onp.ToArrayStrict2D[float, _AsF64],
    overwrite_ab: bool = False,
    overwrite_b: bool = False,
    lower: bool = False,
    check_finite: bool = True,
) -> onp.Array2D[np.float64]: ...
@overload  # Nd +float64, ~float64
def solveh_banded(
    ab: onp.ToFloatND,
    b: onp.ToArrayND[float, _AsF64],
    overwrite_ab: bool = False,
    overwrite_b: bool = False,
    lower: bool = False,
    check_finite: bool = True,
) -> onp.ArrayND[np.float64]: ...
@overload  # 1d ~complex128, +complex128
def solveh_banded(
    ab: _InputComplexStrict2D,
    b: onp.ToComplexStrict1D,
    overwrite_ab: bool = False,
    overwrite_b: bool = False,
    lower: bool = False,
    check_finite: bool = True,
) -> onp.Array1D[np.complex128]: ...
@overload  # 2d ~complex128, +complex128
def solveh_banded(
    ab: _InputComplexStrict2D,
    b: onp.ToComplexStrict2D,
    overwrite_ab: bool = False,
    overwrite_b: bool = False,
    lower: bool = False,
    check_finite: bool = True,
) -> onp.Array2D[np.complex128]: ...
@overload  # Nd ~complex128, +complex128
def solveh_banded(
    ab: _InputComplex,
    b: onp.ToComplexND,
    overwrite_ab: bool = False,
    overwrite_b: bool = False,
    lower: bool = False,
    check_finite: bool = True,
) -> onp.ArrayND[np.complex128]: ...
@overload  # 1d +complex128, ~complex128
def solveh_banded(
    ab: onp.ToComplexStrict2D,
    b: _InputComplexStrict1D,
    overwrite_ab: bool = False,
    overwrite_b: bool = False,
    lower: bool = False,
    check_finite: bool = True,
) -> onp.Array1D[np.complex128]: ...
@overload  # 2d +complex128, ~complex128
def solveh_banded(
    ab: onp.ToComplexStrict2D,
    b: _InputComplexStrict2D,
    overwrite_ab: bool = False,
    overwrite_b: bool = False,
    lower: bool = False,
    check_finite: bool = True,
) -> onp.Array2D[np.complex128]: ...
@overload  # Nd +complex128, ~complex128
def solveh_banded(
    ab: onp.ToComplexND,
    b: _InputComplex,
    overwrite_ab: bool = False,
    overwrite_b: bool = False,
    lower: bool = False,
    check_finite: bool = True,
) -> onp.ArrayND[np.complex128]: ...
@overload  # 2d T:inexact32, 1d|2d T:inexact32
def solveh_banded[InexactT: npc.inexact32, ShapeT: tuple[int] | tuple[int, int]](
    ab: onp.Array2D[InexactT],
    b: op.Just[onp.ArrayND[InexactT, ShapeT]],
    overwrite_ab: bool = False,
    overwrite_b: bool = False,
    lower: bool = False,
    check_finite: bool = True,
) -> onp.ArrayND[InexactT, ShapeT]: ...
@overload  # Nd T:inexact32, Nd T:inexact32
def solveh_banded[InexactT: npc.inexact32](
    ab: onp.ArrayND[InexactT],
    b: op.Just[onp.ArrayND[InexactT]],
    overwrite_ab: bool = False,
    overwrite_b: bool = False,
    lower: bool = False,
    check_finite: bool = True,
) -> onp.ArrayND[InexactT]: ...
@overload  # Nd ~float32, ~float32
def solveh_banded(
    ab: onp.ToFloat32_ND,
    b: onp.ToFloat32_ND,
    overwrite_ab: bool = False,
    overwrite_b: bool = False,
    lower: bool = False,
    check_finite: bool = True,
) -> onp.ArrayND[np.float32]: ...
@overload  # 1d +floating, +floating
def solveh_banded(
    ab: onp.ToFloatStrict2D,
    b: onp.ToFloatStrict1D,
    overwrite_ab: bool = False,
    overwrite_b: bool = False,
    lower: bool = False,
    check_finite: bool = True,
) -> onp.Array1D[np.float64 | Any]: ...
@overload  # 2d +floating, +floating
def solveh_banded(
    ab: onp.ToFloatStrict2D,
    b: onp.ToFloatStrict2D,
    overwrite_ab: bool = False,
    overwrite_b: bool = False,
    lower: bool = False,
    check_finite: bool = True,
) -> onp.Array2D[np.float64 | Any]: ...
@overload  # Nd +floating, +floating
def solveh_banded(
    ab: onp.ToFloatND,
    b: onp.ToFloatND,
    overwrite_ab: bool = False,
    overwrite_b: bool = False,
    lower: bool = False,
    check_finite: bool = True,
) -> onp.ArrayND[np.float64 | Any]: ...
@overload  # 1d +complexfloating, ~complexfloating
def solveh_banded(
    ab: onp.ToComplexStrict2D,
    b: onp.ToJustComplexStrict1D,
    overwrite_ab: bool = False,
    overwrite_b: bool = False,
    lower: bool = False,
    check_finite: bool = True,
) -> onp.Array1D[np.complex128 | Any]: ...
@overload  # 2d +complexfloating, ~complexfloating
def solveh_banded(
    ab: onp.ToComplexStrict2D,
    b: onp.ToJustComplexStrict2D,
    overwrite_ab: bool = False,
    overwrite_b: bool = False,
    lower: bool = False,
    check_finite: bool = True,
) -> onp.Array2D[np.complex128 | Any]: ...
@overload  # Nd +complexfloating, ~complexfloating
def solveh_banded(
    ab: onp.ToComplexND,
    b: onp.ToJustComplexND,
    overwrite_ab: bool = False,
    overwrite_b: bool = False,
    lower: bool = False,
    check_finite: bool = True,
) -> onp.ArrayND[np.complex128 | Any]: ...
@overload  # Nd +complexfloating, +complexfloating
def solveh_banded(
    ab: onp.ToComplexND,
    b: onp.ToComplexND,
    overwrite_ab: bool = False,
    overwrite_b: bool = False,
    lower: bool = False,
    check_finite: bool = True,
) -> onp.ArrayND[Any]: ...

#
@overload  # array API
def solve_toeplitz[ArrayT: XPArray](
    c_or_cr: ArrayT | tuple[ArrayT, XPArray], b: XPArray, check_finite: bool = True
) -> ArrayT: ...
@overload  # Nd T@f32, Nd T
def solve_toeplitz[ScalarT: npc.floating32](
    c_or_cr: _COrCR[onp.ArrayND[ScalarT]], b: onp.ArrayND[ScalarT], check_finite: bool = True
) -> onp.ArrayND[ScalarT]: ...
@overload  # Nd ~f32|~c64, Nd ~c64
def solve_toeplitz(
    c_or_cr: _COrCR[onp.ArrayND[npc.inexact32]], b: onp.ArrayND[np.complex64], check_finite: bool = True
) -> onp.ArrayND[np.complex64]: ...
@overload  # ?d ~f64, Nd +float  (workaround)
def solve_toeplitz(
    c_or_cr: _COrCR[onp.ArrayND[_AsF64, _JustAnyShape]], b: onp.ToFloatND, check_finite: bool = True
) -> onp.ArrayND[np.float64]: ...
@overload  # Nd ~f64, ?d +float  (workaround)
def solve_toeplitz(
    c_or_cr: _COrCR[onp.ToArrayND[float, _AsF64]],
    b: onp.ArrayND[npc.floating | npc.integer | np.bool, _JustAnyShape],
    check_finite: bool = True,
) -> onp.ArrayND[np.float64]: ...
@overload  # 1d ~f64, 1d +float
def solve_toeplitz(
    c_or_cr: _COrCR[onp.ToArrayStrict1D[float, _AsF64]], b: onp.ToFloatStrict1D, check_finite: bool = True
) -> onp.Array1D[np.float64]: ...
@overload  # 1d ~f64, 2d +float
def solve_toeplitz(
    c_or_cr: _COrCR[onp.ToArrayStrict1D[float, _AsF64]], b: onp.ToFloatStrict2D, check_finite: bool = True
) -> onp.Array2D[np.float64]: ...
@overload  # Nd ~f64, Nd +float
def solve_toeplitz(
    c_or_cr: _COrCR[onp.ToArrayND[float, _AsF64]], b: onp.ToFloatND, check_finite: bool = True
) -> onp.ArrayND[np.float64]: ...
@overload  # Nd ~c128, Nd +complex
def solve_toeplitz(
    c_or_cr: _JustCOrCR[_InputComplex, onp.ToComplexND], b: onp.ToComplexND, check_finite: bool = True
) -> onp.ArrayND[np.complex128]: ...
@overload  # Nd +complex, Nd ~c128
def solve_toeplitz(
    c_or_cr: _COrCR[onp.ToComplexND], b: _InputComplex, check_finite: bool = True
) -> onp.ArrayND[np.complex128]: ...
@overload  # Nd +float, Nd +float  (fallback)
def solve_toeplitz(
    c_or_cr: _COrCR[onp.ToFloatND], b: onp.ToFloatND, check_finite: bool = True
) -> onp.ArrayND[np.float64 | Any]: ...
@overload  # Nd +complex, Nd +complex  (fallback)
def solve_toeplitz(
    c_or_cr: _COrCR[onp.ToComplexND], b: onp.ToComplexND, check_finite: bool = True
) -> onp.ArrayND[np.complex128 | Any]: ...

#
@overload  # array API
def solve_circulant[ArrayT: XPArray](
    c: ArrayT,
    b: XPArray,
    singular: _Singular = "raise",
    tol: onp.ToFloat | None = None,
    caxis: int = -1,
    baxis: int = 0,
    outaxis: int = 0,
) -> ArrayT: ...
@overload  # 1D ~float64, +float64
def solve_circulant(
    c: _InputF64Strict1D,
    b: onp.ToFloat64Strict1D,
    singular: _Singular = "raise",
    tol: onp.ToFloat | None = None,
    caxis: int = -1,
    baxis: int = 0,
    outaxis: int = 0,
) -> onp.Array1D[np.float64]: ...
@overload  # 2D ~float64, +float64
def solve_circulant(
    c: _InputF64Strict1D,
    b: onp.ToFloat64Strict2D,
    singular: _Singular = "raise",
    tol: onp.ToFloat | None = None,
    caxis: int = -1,
    baxis: int = 0,
    outaxis: int = 0,
) -> onp.Array2D[np.float64]: ...
@overload  # Nd ~float64, +float64
def solve_circulant(
    c: _InputF64,
    b: onp.ToFloat64_ND,
    singular: _Singular = "raise",
    tol: onp.ToFloat | None = None,
    caxis: int = -1,
    baxis: int = 0,
    outaxis: int = 0,
) -> onp.ArrayND[np.float64]: ...
@overload  # 1d +float64, ~float64
def solve_circulant(
    c: onp.ToFloat64Strict1D,
    b: _InputF64Strict1D,
    singular: _Singular = "raise",
    tol: onp.ToFloat | None = None,
    caxis: int = -1,
    baxis: int = 0,
    outaxis: int = 0,
) -> onp.Array1D[np.float64]: ...
@overload  # 2d +float64, ~float64
def solve_circulant(
    c: onp.ToFloat64Strict1D,
    b: _InputF64Strict2D,
    singular: _Singular = "raise",
    tol: onp.ToFloat | None = None,
    caxis: int = -1,
    baxis: int = 0,
    outaxis: int = 0,
) -> onp.Array2D[np.float64]: ...
@overload  # Nd +float64, ~float64
def solve_circulant(
    c: onp.ToFloatND,
    b: _InputF64,
    singular: _Singular = "raise",
    tol: onp.ToFloat | None = None,
    caxis: int = -1,
    baxis: int = 0,
    outaxis: int = 0,
) -> onp.ArrayND[np.float64]: ...
@overload  # 1d ~complex128, +complex128
def solve_circulant(
    c: onp.ToJustComplex128Strict1D,
    b: onp.ToComplex128Strict1D,
    singular: _Singular = "raise",
    tol: onp.ToFloat | None = None,
    caxis: int = -1,
    baxis: int = 0,
    outaxis: int = 0,
) -> onp.Array1D[np.complex128]: ...
@overload  # 2d ~complex128, +complex128
def solve_circulant(
    c: onp.ToJustComplex128Strict1D,
    b: onp.ToComplex128Strict2D,
    singular: _Singular = "raise",
    tol: onp.ToFloat | None = None,
    caxis: int = -1,
    baxis: int = 0,
    outaxis: int = 0,
) -> onp.Array2D[np.complex128]: ...
@overload  # Nd ~complex128, +complex128
def solve_circulant(
    c: onp.ToJustComplex128_ND,
    b: onp.ToComplex128_ND,
    singular: _Singular = "raise",
    tol: onp.ToFloat | None = None,
    caxis: int = -1,
    baxis: int = 0,
    outaxis: int = 0,
) -> onp.ArrayND[np.complex128]: ...
@overload  # 1d +complex128, ~complex128
def solve_circulant(
    c: onp.ToComplex128Strict1D,
    b: onp.ToJustComplex128Strict1D,
    singular: _Singular = "raise",
    tol: onp.ToFloat | None = None,
    caxis: int = -1,
    baxis: int = 0,
    outaxis: int = 0,
) -> onp.Array1D[np.complex128]: ...
@overload  # 2d +complex128, ~complex128
def solve_circulant(
    c: onp.ToComplex128Strict1D,
    b: onp.ToJustComplex128Strict2D,
    singular: _Singular = "raise",
    tol: onp.ToFloat | None = None,
    caxis: int = -1,
    baxis: int = 0,
    outaxis: int = 0,
) -> onp.Array2D[np.complex128]: ...
@overload  # Nd +complex128, ~complex128
def solve_circulant(
    c: onp.ToComplex128_ND,
    b: onp.ToJustComplex128_ND,
    singular: _Singular = "raise",
    tol: onp.ToFloat | None = None,
    caxis: int = -1,
    baxis: int = 0,
    outaxis: int = 0,
) -> onp.ArrayND[np.complex128]: ...
@overload  # 1d T:inexact32, 1d T:inexact32
def solve_circulant[InexactT: npc.inexact32, ShapeT: tuple[int]](
    c: onp.Array1D[InexactT],
    b: op.Just[onp.ArrayND[InexactT, ShapeT]],
    singular: _Singular = "raise",
    tol: onp.ToFloat | None = None,
    caxis: int = -1,
    baxis: int = 0,
    outaxis: int = 0,
) -> onp.Array1D[InexactT]: ...
@overload  # 1d T:inexact32, 2d T:inexact32
def solve_circulant[InexactT: npc.inexact32, ShapeT: tuple[int, int]](
    c: onp.Array1D[InexactT],
    b: op.Just[onp.ArrayND[InexactT, ShapeT]],
    singular: _Singular = "raise",
    tol: onp.ToFloat | None = None,
    caxis: int = -1,
    baxis: int = 0,
    outaxis: int = 0,
) -> onp.Array2D[InexactT]: ...
@overload  # Nd T:inexact32, Nd T:inexact32
def solve_circulant[InexactT: npc.inexact32](
    c: onp.ArrayND[InexactT],
    b: op.Just[onp.ArrayND[InexactT]],
    singular: _Singular = "raise",
    tol: onp.ToFloat | None = None,
    caxis: int = -1,
    baxis: int = 0,
    outaxis: int = 0,
) -> onp.ArrayND[InexactT]: ...
@overload  # 1d +floating, +floating
def solve_circulant(
    c: onp.ToFloatStrict1D,
    b: onp.ToFloatStrict1D,
    singular: _Singular = "raise",
    tol: onp.ToFloat | None = None,
    caxis: SupportsIndex = -1,
    baxis: SupportsIndex = 0,
    outaxis: SupportsIndex = 0,
) -> onp.Array1D[np.float64 | Any]: ...
@overload  # 2d +floating, +floating
def solve_circulant(
    c: onp.ToFloatStrict1D,
    b: onp.ToFloatStrict2D,
    singular: _Singular = "raise",
    tol: onp.ToFloat | None = None,
    caxis: SupportsIndex = -1,
    baxis: SupportsIndex = 0,
    outaxis: SupportsIndex = 0,
) -> onp.Array2D[np.float64 | Any]: ...
@overload  # Nd +floating, +floating
def solve_circulant(
    c: onp.ToFloatND,
    b: onp.ToFloatND,
    singular: _Singular = "raise",
    tol: onp.ToFloat | None = None,
    caxis: int = -1,
    baxis: int = 0,
    outaxis: int = 0,
) -> onp.ArrayND[np.float64 | Any]: ...
@overload  # 1d +complexfloating, ~complexfloating
def solve_circulant(
    c: onp.ToComplexStrict1D,
    b: onp.ToJustComplexStrict1D,
    singular: _Singular = "raise",
    tol: onp.ToFloat | None = None,
    caxis: SupportsIndex = -1,
    baxis: SupportsIndex = 0,
    outaxis: SupportsIndex = 0,
) -> onp.Array1D[np.complex128 | Any]: ...
@overload  # 2d +complexfloating, ~complexfloating
def solve_circulant(
    c: onp.ToComplexStrict1D,
    b: onp.ToJustComplexStrict2D,
    singular: _Singular = "raise",
    tol: onp.ToFloat | None = None,
    caxis: SupportsIndex = -1,
    baxis: SupportsIndex = 0,
    outaxis: SupportsIndex = 0,
) -> onp.Array2D[np.complex128 | Any]: ...
@overload  # Nd +complexfloating, ~complexfloating
def solve_circulant(
    c: onp.ToComplexND,
    b: onp.ToJustComplexND,
    singular: _Singular = "raise",
    tol: onp.ToFloat | None = None,
    caxis: int = -1,
    baxis: int = 0,
    outaxis: int = 0,
) -> onp.ArrayND[np.complex128 | Any]: ...
@overload  # Nd +complexfloating, +complexfloating
def solve_circulant(
    c: onp.ToComplexND,
    b: onp.ToComplexND,
    singular: _Singular = "raise",
    tol: onp.ToFloat | None = None,
    caxis: int = -1,
    baxis: int = 0,
    outaxis: int = 0,
) -> onp.ArrayND[Any]: ...

#
@overload  # array API
def inv[ArrayT: XPArray](
    a: ArrayT, overwrite_a: bool = False, check_finite: bool = True, *, assume_a: _AssumeAInv | None = None, lower: bool = False
) -> ArrayT: ...
@overload  # 2d bool sequence
def inv(
    a: Sequence[Sequence[bool]],
    overwrite_a: bool = False,
    check_finite: bool = True,
    *,
    assume_a: _AssumeAInv | None = None,
    lower: bool = False,
) -> onp.Array2D[np.float32]: ...
@overload  # 3d bool sequence  (not `SequenceND`: mypy workaround)
def inv(
    a: Sequence[Sequence[Sequence[bool]]],
    overwrite_a: bool = False,
    check_finite: bool = True,
    *,
    assume_a: _AssumeAInv | None = None,
    lower: bool = False,
) -> onp.Array3D[np.float32]: ...
@overload  # 2d float or int sequence
def inv(
    a: Sequence[Sequence[op.Just[float] | op.JustInt] | list[float]],
    overwrite_a: bool = False,
    check_finite: bool = True,
    *,
    assume_a: _AssumeAInv | None = None,
    lower: bool = False,
) -> onp.Array2D[np.float64]: ...
@overload  # 3d float or int sequence
def inv(
    a: Sequence[Sequence[Sequence[op.Just[float] | op.JustInt] | list[float]]],
    overwrite_a: bool = False,
    check_finite: bool = True,
    *,
    assume_a: _AssumeAInv | None = None,
    lower: bool = False,
) -> onp.Array3D[np.float64]: ...
@overload  # 2d complex sequence
def inv(
    a: Sequence[Sequence[op.JustComplex] | list[complex]],
    overwrite_a: bool = False,
    check_finite: bool = True,
    *,
    assume_a: _AssumeAInv | None = None,
    lower: bool = False,
) -> onp.Array2D[np.complex128]: ...
@overload  # 3d complex sequence
def inv(
    a: Sequence[Sequence[Sequence[op.JustComplex] | list[complex]]],
    overwrite_a: bool = False,
    check_finite: bool = True,
    *,
    assume_a: _AssumeAInv | None = None,
    lower: bool = False,
) -> onp.Array3D[np.complex128]: ...
@overload  # generic shape, as float64
def inv[ShapeT: tuple[int, ...]](
    a: onp.CanArrayND[np.float64 | npc.floating80 | npc.integer64 | npc.integer32, ShapeT],
    overwrite_a: bool = False,
    check_finite: bool = True,
    *,
    assume_a: _AssumeAInv | None = None,
    lower: bool = False,
) -> onp.ArrayND[np.float64, ShapeT]: ...
@overload  # generic shape, as float32
def inv[ShapeT: tuple[int, ...]](
    a: onp.CanArrayND[np.float32 | np.float16 | npc.integer16 | npc.integer8 | np.bool, ShapeT],
    overwrite_a: bool = False,
    check_finite: bool = True,
    *,
    assume_a: _AssumeAInv | None = None,
    lower: bool = False,
) -> onp.ArrayND[np.float32, ShapeT]: ...
@overload  # generic shape, as complex64
def inv[ShapeT: tuple[int, ...]](
    a: onp.CanArrayND[np.complex64, ShapeT],
    overwrite_a: bool = False,
    check_finite: bool = True,
    *,
    assume_a: _AssumeAInv | None = None,
    lower: bool = False,
) -> onp.ArrayND[np.complex64, ShapeT]: ...
@overload  # generic shape, as complex128
def inv[ShapeT: tuple[int, ...]](
    a: onp.CanArrayND[np.complex128 | npc.complexfloating160, ShapeT],
    overwrite_a: bool = False,
    check_finite: bool = True,
    *,
    assume_a: _AssumeAInv | None = None,
    lower: bool = False,
) -> onp.ArrayND[np.complex128, ShapeT]: ...
@overload  # generic shape, fallback
def inv[ShapeT: tuple[int, ...]](
    a: onp.CanArrayND[npc.number | np.bool, ShapeT],
    overwrite_a: bool = False,
    check_finite: bool = True,
    *,
    assume_a: _AssumeAInv | None = None,
    lower: bool = False,
) -> onp.ArrayND[np.float64 | Any, ShapeT]: ...
@overload  # Nd sequence, fallback
def inv(
    a: Sequence[onp.ToComplexND],
    overwrite_a: bool = False,
    check_finite: bool = True,
    *,
    assume_a: _AssumeAInv | None = None,
    lower: bool = False,
) -> onp.ArrayND[np.float64 | Any]: ...

# NOTE: The order of the overloads has been carefully chosen to avoid triggering a Pyright bug.
@overload  # array API
def det[ArrayT: XPArray](a: ArrayT, overwrite_a: bool = False, check_finite: bool = True) -> ArrayT: ...
@overload  # +float64 2d
def det(a: onp.ToFloat64Strict2D, overwrite_a: bool = False, check_finite: bool = True) -> np.float64: ...
@overload  # complex128 | complex64 2d
def det(
    a: onp.ToArrayStrict2D[op.JustComplex, np.complex128 | np.complex64], overwrite_a: bool = False, check_finite: bool = True
) -> np.complex128: ...
@overload  # +float64 3d
def det(a: onp.ToFloat64Strict3D, overwrite_a: bool = False, check_finite: bool = True) -> onp.Array1D[np.float64]: ...
@overload  # complex128 | complex64 3d
def det(
    a: onp.ToArrayStrict3D[op.JustComplex, np.complex128 | np.complex64], overwrite_a: bool = False, check_finite: bool = True
) -> onp.Array1D[np.complex128]: ...
@overload  # +float64 ND
def det(a: onp.ToFloat64_ND, overwrite_a: bool = False, check_finite: bool = True) -> onp.ArrayND[np.float64] | Any: ...
@overload  # complex128 | complex64 Nd
def det(
    a: onp.ToArrayND[op.JustComplex, np.complex128 | np.complex64], overwrite_a: bool = False, check_finite: bool = True
) -> onp.ArrayND[np.complex128] | Any: ...
@overload  # +complex128 2d
def det(a: onp.ToComplex128Strict2D, overwrite_a: bool = False, check_finite: bool = True) -> np.float64 | np.complex128: ...
@overload  # +complex128 3d
def det(
    a: onp.ToComplex128Strict3D, overwrite_a: bool = False, check_finite: bool = True
) -> onp.Array1D[np.float64 | np.complex128]: ...
@overload  # +complex128 Nd
def det(
    a: onp.ToComplex128_ND, overwrite_a: bool = False, check_finite: bool = True
) -> onp.ArrayND[np.float64 | np.complex128] | Any: ...

#
@overload  # array API
def lstsq[ArrayT: XPArray](
    a: ArrayT,
    b: XPArray,
    cond: onp.ToFloat | None = None,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    lapack_driver: _LapackDriverDS | None = None,
) -> tuple[ArrayT, ArrayT, ArrayT, ArrayT]: ...
@overload  # array API
def lstsq[ArrayT: XPArray](
    a: ArrayT,
    b: XPArray,
    cond: onp.ToFloat | None = None,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    *,
    lapack_driver: _LapackDriverY,
) -> tuple[ArrayT, ArrayT, ArrayT, None]: ...
@overload  # ~f64, +f64 ?d  (workaround)
def lstsq(
    a: _AsFloat64_ND,
    b: onp.ArrayND[npc.floating | npc.integer | np.bool, _JustAnyShape],
    cond: onp.ToFloat | None = None,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    lapack_driver: _LapackDriverDS | None = None,
) -> _LstSqResultND[np.float64, onp.ArrayND[np.float64]]: ...
@overload  # ~f64, +f64 ?d, lapack_driver='gelsy' (keyword)  (workaround)
def lstsq(
    a: _AsFloat64_ND,
    b: onp.ArrayND[npc.floating | npc.integer | np.bool, _JustAnyShape],
    cond: onp.ToFloat | None = None,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    *,
    lapack_driver: _LapackDriverY,
) -> _LstSqResultND[np.float64, None]: ...
@overload  # ~f64, +f64 1d
def lstsq(
    a: _AsFloat64Strict2D,
    b: onp.ToFloatStrict1D,
    cond: onp.ToFloat | None = None,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    lapack_driver: _LapackDriverDS | None = None,
) -> _LstSqResult1N[np.float64, onp.Array1D[np.float64]]: ...
@overload  # ~f64, +f64 1d, lapack_driver='gelsy' (keyword)
def lstsq(
    a: _AsFloat64Strict2D,
    b: onp.ToFloatStrict1D,
    cond: onp.ToFloat | None = None,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    *,
    lapack_driver: _LapackDriverY,
) -> _LstSqResult11[np.float64]: ...
@overload  # ~f64, +f64 2d
def lstsq(
    a: _AsFloat64Strict2D,
    b: onp.ToFloatStrict2D,
    cond: onp.ToFloat | None = None,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    lapack_driver: _LapackDriverDS | None = None,
) -> _LstSqResult21[np.float64, onp.Array1D[np.float64]]: ...
@overload  # ~f64, +f64 2d, lapack_driver='gelsy' (keyword)
def lstsq(
    a: _AsFloat64Strict2D,
    b: onp.ToFloatStrict2D,
    cond: onp.ToFloat | None = None,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    *,
    lapack_driver: _LapackDriverY,
) -> _LstSqResult21[np.float64, None]: ...
@overload  # ~f64, +f64 Nd
def lstsq(
    a: _AsFloat64_ND,
    b: onp.ToFloatND,
    cond: onp.ToFloat | None = None,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    lapack_driver: _LapackDriverDS | None = None,
) -> _LstSqResultND[np.float64, onp.ArrayND[np.float64]]: ...
@overload  # ~f64, +f64 Nd, lapack_driver='gelsy' (keyword)
def lstsq(
    a: _AsFloat64_ND,
    b: onp.ToFloatND,
    cond: onp.ToFloat | None = None,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    *,
    lapack_driver: _LapackDriverY,
) -> _LstSqResultND[np.float64, None]: ...
@overload  # +fallback ?d  (workaround)
def lstsq(
    a: onp.ToComplexND,
    b: onp.ArrayND[npc.number | np.bool, _JustAnyShape],
    cond: onp.ToFloat | None = None,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    lapack_driver: _LapackDriver | None = None,
) -> _LstSqResultND[Incomplete, onp.ArrayND[np.float64 | Any] | Any]: ...
@overload  # +f64, ~f64 1d
def lstsq(
    a: onp.ToFloatStrict2D,
    b: _AsFloat64Strict1D,
    cond: onp.ToFloat | None = None,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    lapack_driver: _LapackDriverDS | None = None,
) -> _LstSqResult1N[np.float64, onp.Array1D[np.float64]]: ...
@overload  # +f64, ~f64 1d, lapack_driver='gelsy' (keyword)
def lstsq(
    a: onp.ToFloatStrict2D,
    b: _AsFloat64Strict1D,
    cond: onp.ToFloat | None = None,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    *,
    lapack_driver: _LapackDriverY,
) -> _LstSqResult11[np.float64]: ...
@overload  # +f64, ~f64 2d
def lstsq(
    a: onp.ToFloatStrict2D,
    b: _AsFloat64Strict2D,
    cond: onp.ToFloat | None = None,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    lapack_driver: _LapackDriverDS | None = None,
) -> _LstSqResult21[np.float64, onp.Array1D[np.float64]]: ...
@overload  # +f64, ~f64 2d, lapack_driver='gelsy' (keyword)
def lstsq(
    a: onp.ToFloatStrict2D,
    b: _AsFloat64Strict2D,
    cond: onp.ToFloat | None = None,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    *,
    lapack_driver: _LapackDriverY,
) -> _LstSqResult21[np.float64, None]: ...
@overload  # +f64, ~f64 Nd
def lstsq(
    a: onp.ToFloatND,
    b: _AsFloat64_ND,
    cond: onp.ToFloat | None = None,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    lapack_driver: _LapackDriverDS | None = None,
) -> _LstSqResultND[np.float64, onp.ArrayND[np.float64]]: ...
@overload  # +f64, ~f64 Nd, lapack_driver='gelsy' (keyword)
def lstsq(
    a: onp.ToFloatND,
    b: _AsFloat64_ND,
    cond: onp.ToFloat | None = None,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    *,
    lapack_driver: _LapackDriverY,
) -> _LstSqResultND[np.float64, None]: ...
@overload  # ~f32 1d
def lstsq(
    a: _AsFloat32Strict2D,
    b: _AsFloat32Strict1D,
    cond: onp.ToFloat | None = None,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    lapack_driver: _LapackDriverDS | None = None,
) -> _LstSqResult1N[np.float32, onp.Array1D[np.float32]]: ...
@overload  # ~f32 1d, lapack_driver='gelsy' (keyword)
def lstsq(
    a: _AsFloat32Strict2D,
    b: _AsFloat32Strict1D,
    cond: onp.ToFloat | None = None,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    *,
    lapack_driver: _LapackDriverY,
) -> _LstSqResult11[np.float32]: ...
@overload  # ~f32 2d
def lstsq(
    a: _AsFloat32Strict2D,
    b: _AsFloat32Strict2D,
    cond: onp.ToFloat | None = None,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    lapack_driver: _LapackDriverDS | None = None,
) -> _LstSqResult21[np.float32, onp.Array1D[np.float32]]: ...
@overload  # ~f32 2d, lapack_driver='gelsy' (keyword)
def lstsq(
    a: _AsFloat32Strict2D,
    b: _AsFloat32Strict2D,
    cond: onp.ToFloat | None = None,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    *,
    lapack_driver: _LapackDriverY,
) -> _LstSqResult21[np.float32, None]: ...
@overload  # ~f32 Nd
def lstsq(
    a: _AsFloat32_ND,
    b: _AsFloat32_ND,
    cond: onp.ToFloat | None = None,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    lapack_driver: _LapackDriverDS | None = None,
) -> _LstSqResultND[np.float32, onp.ArrayND[np.float32]]: ...
@overload  # ~f32 Nd, lapack_driver='gelsy' (keyword)
def lstsq(
    a: _AsFloat32_ND,
    b: _AsFloat32_ND,
    cond: onp.ToFloat | None = None,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    *,
    lapack_driver: _LapackDriverY,
) -> _LstSqResultND[np.float32, None]: ...
@overload  # ~c128, +c128 1d
def lstsq(
    a: _AsComplex128Strict2D,
    b: onp.ToComplexStrict1D,
    cond: onp.ToFloat | None = None,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    lapack_driver: _LapackDriverDS | None = None,
) -> _LstSqResult1N[np.complex128, onp.Array1D[np.float64]]: ...
@overload  # ~c128, +c128 1d, lapack_driver='gelsy' (keyword)
def lstsq(
    a: _AsComplex128Strict2D,
    b: onp.ToComplexStrict1D,
    cond: onp.ToFloat | None = None,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    *,
    lapack_driver: _LapackDriverY,
) -> _LstSqResult11[np.complex128]: ...
@overload  # ~c128, +c128 2d
def lstsq(
    a: _AsComplex128Strict2D,
    b: onp.ToComplexStrict2D,
    cond: onp.ToFloat | None = None,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    lapack_driver: _LapackDriverDS | None = None,
) -> _LstSqResult21[np.complex128, onp.Array1D[np.float64]]: ...
@overload  # ~c128, +c128 2d, lapack_driver='gelsy' (keyword)
def lstsq(
    a: _AsComplex128Strict2D,
    b: onp.ToComplexStrict2D,
    cond: onp.ToFloat | None = None,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    *,
    lapack_driver: _LapackDriverY,
) -> _LstSqResult21[np.complex128, None]: ...
@overload  # ~c128, +c128 Nd
def lstsq(
    a: _AsComplex128_ND,
    b: onp.ToComplexND,
    cond: onp.ToFloat | None = None,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    lapack_driver: _LapackDriverDS | None = None,
) -> _LstSqResultND[np.complex128, onp.ArrayND[np.float64]]: ...
@overload  # ~c128, +c128 Nd, lapack_driver='gelsy' (keyword)
def lstsq(
    a: _AsComplex128_ND,
    b: onp.ToComplexND,
    cond: onp.ToFloat | None = None,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    *,
    lapack_driver: _LapackDriverY,
) -> _LstSqResultND[np.complex128, None]: ...
@overload  # +c128, ~c128 1d
def lstsq(
    a: onp.ToComplexStrict2D,
    b: _AsComplex128Strict1D,
    cond: onp.ToFloat | None = None,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    lapack_driver: _LapackDriverDS | None = None,
) -> _LstSqResult1N[np.complex128, onp.Array1D[np.float64]]: ...
@overload  # +c128, ~c128 1d, lapack_driver='gelsy' (keyword)
def lstsq(
    a: onp.ToComplexStrict2D,
    b: _AsComplex128Strict1D,
    cond: onp.ToFloat | None = None,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    *,
    lapack_driver: _LapackDriverY,
) -> _LstSqResult11[np.complex128]: ...
@overload  # +c128, ~c128 2d
def lstsq(
    a: onp.ToComplexStrict2D,
    b: _AsComplex128Strict2D,
    cond: onp.ToFloat | None = None,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    lapack_driver: _LapackDriverDS | None = None,
) -> _LstSqResult21[np.complex128, onp.Array1D[np.float64]]: ...
@overload  # +c128, ~c128 2d, lapack_driver='gelsy' (keyword)
def lstsq(
    a: onp.ToComplexStrict2D,
    b: _AsComplex128Strict2D,
    cond: onp.ToFloat | None = None,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    *,
    lapack_driver: _LapackDriverY,
) -> _LstSqResult21[np.complex128, None]: ...
@overload  # +c128, ~c128 Nd
def lstsq(
    a: onp.ToComplexND,
    b: _AsComplex128_ND,
    cond: onp.ToFloat | None = None,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    lapack_driver: _LapackDriverDS | None = None,
) -> _LstSqResultND[np.complex128, onp.ArrayND[np.float64]]: ...
@overload  # +c128, ~c128 Nd, lapack_driver='gelsy' (keyword)
def lstsq(
    a: onp.ToComplexND,
    b: _AsComplex128_ND,
    cond: onp.ToFloat | None = None,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    *,
    lapack_driver: _LapackDriverY,
) -> _LstSqResultND[np.complex128, None]: ...
@overload  # ~c64 1d
def lstsq(
    a: onp.ToJustComplex64Strict2D,
    b: _AsComplex64Strict1D,
    cond: onp.ToFloat | None = None,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    lapack_driver: _LapackDriverDS | None = None,
) -> _LstSqResult1N[np.complex64, onp.Array1D[np.float32]]: ...
@overload  # ~c64 1d, lapack_driver='gelsy' (keyword)
def lstsq(
    a: onp.ToJustComplex64Strict2D,
    b: _AsComplex64Strict1D,
    cond: onp.ToFloat | None = None,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    *,
    lapack_driver: _LapackDriverY,
) -> _LstSqResult11[np.complex64]: ...
@overload  # ~c64 2d
def lstsq(
    a: onp.ToJustComplex64Strict2D,
    b: _AsComplex64Strict2D,
    cond: onp.ToFloat | None = None,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    lapack_driver: _LapackDriverDS | None = None,
) -> _LstSqResult21[np.complex64, onp.Array1D[np.float32]]: ...
@overload  # ~c64 2d, lapack_driver='gelsy' (keyword)
def lstsq(
    a: onp.ToJustComplex64Strict2D,
    b: _AsComplex64Strict2D,
    cond: onp.ToFloat | None = None,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    *,
    lapack_driver: _LapackDriverY,
) -> _LstSqResult21[np.complex64, None]: ...
@overload  # ~c64 Nd
def lstsq(
    a: onp.ToJustComplex64_ND,
    b: _AsComplex64_ND,
    cond: onp.ToFloat | None = None,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    lapack_driver: _LapackDriverDS | None = None,
) -> _LstSqResultND[np.complex64, onp.ArrayND[np.float32]]: ...
@overload  # ~c64 Nd, lapack_driver='gelsy' (keyword)
def lstsq(
    a: onp.ToJustComplex64_ND,
    b: _AsComplex64_ND,
    cond: onp.ToFloat | None = None,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    *,
    lapack_driver: _LapackDriverY,
) -> _LstSqResultND[np.complex64, None]: ...
@overload  # +fallback
def lstsq(
    a: onp.ToComplexND,
    b: onp.ToComplexND,
    cond: onp.ToFloat | None = None,
    overwrite_a: bool = False,
    overwrite_b: bool = False,
    check_finite: bool = True,
    lapack_driver: _LapackDriver | None = None,
) -> _LstSqResultND[Incomplete, onp.ArrayND[np.float64 | Any] | Any]: ...

# keep structurally in sync with `pinvh` below
@overload  # array API
def pinv[ArrayT: XPArray](
    a: ArrayT,
    *,
    atol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    return_rank: Literal[False] = False,
    check_finite: bool = True,
) -> ArrayT: ...
@overload  # array API
def pinv[ArrayT: XPArray](
    a: ArrayT,
    *,
    atol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    return_rank: Literal[True],
    check_finite: bool = True,
) -> tuple[ArrayT, ArrayT]: ...
@overload  # Nd ~f64
def pinv[ShapeT: onp.AtLeast2D[Any] | tuple[Any, ...]](  # the strange upper bound is a pyrefly workaround
    a: onp.ArrayND[npc.floating64 | npc.floating80 | npc.integer32 | npc.integer64, ShapeT],
    *,
    atol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    return_rank: Literal[False] = False,
    check_finite: bool = True,
) -> onp.ArrayND[np.float64, ShapeT]: ...
@overload  # Nd ~f32
def pinv[ShapeT: onp.AtLeast2D | tuple[Any, ...]](
    a: onp.ArrayND[npc.floating32 | npc.floating16 | npc.integer16 | npc.integer8 | np.bool, ShapeT],
    *,
    atol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    return_rank: Literal[False] = False,
    check_finite: bool = True,
) -> onp.ArrayND[np.float32, ShapeT]: ...
@overload  # Nd ~c128
def pinv[ShapeT: onp.AtLeast2D | tuple[Any, ...]](
    a: onp.ArrayND[npc.complexfloating128 | npc.complexfloating160, ShapeT],
    *,
    atol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    return_rank: Literal[False] = False,
    check_finite: bool = True,
) -> onp.ArrayND[np.complex128, ShapeT]: ...
@overload  # Nd ~c64
def pinv[ShapeT: onp.AtLeast2D | tuple[Any, ...]](
    a: onp.ArrayND[npc.complexfloating64, ShapeT],
    *,
    atol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    return_rank: Literal[False] = False,
    check_finite: bool = True,
) -> onp.ArrayND[np.complex64, ShapeT]: ...
@overload  # 2d +float
def pinv(
    a: Sequence[Sequence[float]],
    *,
    atol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    return_rank: Literal[False] = False,
    check_finite: bool = True,
) -> onp.Array2D[np.float64]: ...
@overload  # 2d ~complex
def pinv(
    a: Sequence[list[complex]],
    *,
    atol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    return_rank: Literal[False] = False,
    check_finite: bool = True,
) -> onp.Array2D[np.complex128]: ...
@overload  # 3d +float
def pinv(
    a: Sequence[Sequence[Sequence[float]]],
    *,
    atol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    return_rank: Literal[False] = False,
    check_finite: bool = True,
) -> onp.Array3D[np.float64]: ...
@overload  # 3d ~complex
def pinv(
    a: Sequence[Sequence[list[complex]]],
    *,
    atol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    return_rank: Literal[False] = False,
    check_finite: bool = True,
) -> onp.Array3D[np.complex128]: ...
@overload  # Nd +c  (fallback)
def pinv(
    a: onp.ToComplexND,
    *,
    atol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    return_rank: Literal[False] = False,
    check_finite: bool = True,
) -> onp.ArrayND[Any, tuple[int, int] | tuple[Any, ...]]: ...  # pyright workaround on `numpy<2.1`
@overload  # ?d ~f64, return_rank=True
def pinv(
    a: onp.ArrayND[npc.floating64 | npc.floating80 | npc.integer32 | npc.integer64, _JustAnyShape],
    *,
    atol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    return_rank: Literal[True],
    check_finite: bool = True,
) -> tuple[onp.ArrayND[np.float64], np.int_ | Any]: ...
@overload  # ?d ~f32, return_rank=True
def pinv(
    a: onp.ArrayND[npc.floating32 | npc.floating16 | npc.integer16 | npc.integer8 | np.bool, _JustAnyShape],
    *,
    atol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    return_rank: Literal[True],
    check_finite: bool = True,
) -> tuple[onp.ArrayND[np.float32], np.int_ | Any]: ...
@overload  # ?d ~c128, return_rank=True
def pinv(
    a: onp.ArrayND[npc.complexfloating128 | npc.complexfloating160, _JustAnyShape],
    *,
    atol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    return_rank: Literal[True],
    check_finite: bool = True,
) -> tuple[onp.ArrayND[np.complex128], np.int_ | Any]: ...
@overload  # ?d ~c64, return_rank=True
def pinv(
    a: onp.ArrayND[npc.complexfloating64, _JustAnyShape],
    *,
    atol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    return_rank: Literal[True],
    check_finite: bool = True,
) -> tuple[onp.ArrayND[np.complex64], np.int_ | Any]: ...
@overload  # 2d ~f64, return_rank=True
def pinv(
    a: onp.ToArrayStrict2D[float, npc.floating64 | npc.floating80 | npc.integer32 | npc.integer64],
    *,
    atol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    return_rank: Literal[True],
    check_finite: bool = True,
) -> tuple[onp.Array2D[np.float64], np.int_]: ...
@overload  # 2d ~f32, return_rank=True
def pinv(
    a: onp.ToArrayStrict2D[np.float32, npc.floating32 | npc.floating16 | npc.integer16 | npc.integer8 | np.bool],
    *,
    atol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    return_rank: Literal[True],
    check_finite: bool = True,
) -> tuple[onp.Array2D[np.float32], np.int_]: ...
@overload  # 2d ~c128, return_rank=True
def pinv(
    a: onp.ToArrayStrict2D[op.JustComplex, npc.complexfloating128 | npc.complexfloating160],
    *,
    atol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    return_rank: Literal[True],
    check_finite: bool = True,
) -> tuple[onp.Array2D[np.complex128], np.int_]: ...
@overload  # 2d ~c64, return_rank=True
def pinv(
    a: onp.ToJustComplex64Strict2D,
    *,
    atol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    return_rank: Literal[True],
    check_finite: bool = True,
) -> tuple[onp.Array2D[np.complex64], np.int_]: ...
@overload  # 3d ~f64, return_rank=True
def pinv(
    a: onp.ToArrayStrict3D[float, npc.floating64 | npc.floating80 | npc.integer32 | npc.integer64],
    *,
    atol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    return_rank: Literal[True],
    check_finite: bool = True,
) -> tuple[onp.Array3D[np.float64], onp.Array1D[np.int_]]: ...
@overload  # 3d ~f32, return_rank=True
def pinv(
    a: onp.ToArrayStrict3D[np.float32, npc.floating32 | npc.floating16 | npc.integer16 | npc.integer8 | np.bool],
    *,
    atol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    return_rank: Literal[True],
    check_finite: bool = True,
) -> tuple[onp.Array3D[np.float32], onp.Array1D[np.int_]]: ...
@overload  # 3d ~c128, return_rank=True
def pinv(
    a: onp.ToArrayStrict3D[op.JustComplex, npc.complexfloating128 | npc.complexfloating160],
    *,
    atol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    return_rank: Literal[True],
    check_finite: bool = True,
) -> tuple[onp.Array3D[np.complex128], onp.Array1D[np.int_]]: ...
@overload  # 3d ~c64, return_rank=True
def pinv(
    a: onp.ToJustComplex64Strict3D,
    *,
    atol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    return_rank: Literal[True],
    check_finite: bool = True,
) -> tuple[onp.Array3D[np.complex64], onp.Array1D[np.int_]]: ...
@overload  # Nd ~f64, return_rank=True
def pinv(
    a: onp.ToArrayND[float, npc.floating64 | npc.floating80 | npc.integer32 | npc.integer64],
    *,
    atol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    return_rank: Literal[True],
    check_finite: bool = True,
) -> tuple[onp.ArrayND[np.float64], np.int_ | Any]: ...
@overload  # Nd ~f32, return_rank=True
def pinv(
    a: onp.ToArrayND[np.float32, npc.floating32 | npc.floating16 | npc.integer16 | npc.integer8 | np.bool],
    *,
    atol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    return_rank: Literal[True],
    check_finite: bool = True,
) -> tuple[onp.ArrayND[np.float32], np.int_ | Any]: ...
@overload  # Nd ~c128, return_rank=True
def pinv(
    a: onp.ToArrayND[op.JustComplex, npc.complexfloating128 | npc.complexfloating160],
    *,
    atol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    return_rank: Literal[True],
    check_finite: bool = True,
) -> tuple[onp.ArrayND[np.complex128], np.int_ | Any]: ...
@overload  # Nd ~c64, return_rank=True
def pinv(
    a: onp.ToJustComplex64_ND,
    *,
    atol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    return_rank: Literal[True],
    check_finite: bool = True,
) -> tuple[onp.ArrayND[np.complex64], np.int_ | Any]: ...
@overload  # Nd ?, return_rank=True  (fallback)
def pinv(
    a: onp.ToComplexND,
    *,
    atol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    return_rank: Literal[True],
    check_finite: bool = True,
) -> tuple[onp.ArrayND[Any], np.int_ | Any]: ...

# keep structurally in sync with `pinv` above
@overload  # array API
def pinvh[ArrayT: XPArray](
    a: ArrayT,
    atol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    lower: bool = True,
    return_rank: Literal[False] = False,
    check_finite: bool = True,
) -> ArrayT: ...
@overload  # array API
def pinvh[ArrayT: XPArray](
    a: ArrayT,
    atol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    lower: bool = True,
    *,
    return_rank: Literal[True],
    check_finite: bool = True,
) -> tuple[ArrayT, ArrayT]: ...
@overload  # Nd ~f64
def pinvh[ShapeT: onp.AtLeast2D | tuple[Any, ...]](  # the strange upper bound is a pyrefly workaround
    a: onp.ArrayND[npc.floating64 | npc.floating80 | npc.integer32 | npc.integer64, ShapeT],
    atol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    lower: bool = True,
    return_rank: Literal[False] = False,
    check_finite: bool = True,
) -> onp.ArrayND[np.float64, ShapeT]: ...
@overload  # Nd ~f32
def pinvh[ShapeT: onp.AtLeast2D | tuple[Any, ...]](
    a: onp.ArrayND[npc.floating32 | npc.floating16 | npc.integer16 | npc.integer8 | np.bool, ShapeT],
    atol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    lower: bool = True,
    return_rank: Literal[False] = False,
    check_finite: bool = True,
) -> onp.ArrayND[np.float32, ShapeT]: ...
@overload  # Nd ~c128
def pinvh[ShapeT: onp.AtLeast2D | tuple[Any, ...]](
    a: onp.ArrayND[npc.complexfloating128 | npc.complexfloating160, ShapeT],
    atol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    lower: bool = True,
    return_rank: Literal[False] = False,
    check_finite: bool = True,
) -> onp.ArrayND[np.complex128, ShapeT]: ...
@overload  # Nd ~c64
def pinvh[ShapeT: onp.AtLeast2D | tuple[Any, ...]](
    a: onp.ArrayND[npc.complexfloating64, ShapeT],
    atol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    lower: bool = True,
    return_rank: Literal[False] = False,
    check_finite: bool = True,
) -> onp.ArrayND[np.complex64, ShapeT]: ...
@overload  # 2d +float
def pinvh(
    a: Sequence[Sequence[float]],
    atol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    lower: bool = True,
    return_rank: Literal[False] = False,
    check_finite: bool = True,
) -> onp.Array2D[np.float64]: ...
@overload  # 2d ~complex
def pinvh(
    a: Sequence[list[complex]],
    atol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    lower: bool = True,
    return_rank: Literal[False] = False,
    check_finite: bool = True,
) -> onp.Array2D[np.complex128]: ...
@overload  # 3d +float
def pinvh(
    a: Sequence[Sequence[Sequence[float]]],
    atol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    lower: bool = True,
    return_rank: Literal[False] = False,
    check_finite: bool = True,
) -> onp.Array3D[np.float64]: ...
@overload  # 3d ~complex
def pinvh(
    a: Sequence[Sequence[list[complex]]],
    atol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    lower: bool = True,
    return_rank: Literal[False] = False,
    check_finite: bool = True,
) -> onp.Array3D[np.complex128]: ...
@overload  # Nd +c  (fallback)
def pinvh(
    a: onp.ToComplexND,
    atol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    lower: bool = True,
    return_rank: Literal[False] = False,
    check_finite: bool = True,
) -> onp.ArrayND[Any, tuple[int, int] | tuple[Any, ...]]: ...  # pyright workaround on `numpy<2.1`
@overload  # ?d ~f64, return_rank=True
def pinvh(
    a: onp.ArrayND[npc.floating64 | npc.floating80 | npc.integer32 | npc.integer64, _JustAnyShape],
    atol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    lower: bool = True,
    *,
    return_rank: Literal[True],
    check_finite: bool = True,
) -> tuple[onp.ArrayND[np.float64], np.int_ | Any]: ...
@overload  # ?d ~f32, return_rank=True
def pinvh(
    a: onp.ArrayND[npc.floating32 | npc.floating16 | npc.integer16 | npc.integer8 | np.bool, _JustAnyShape],
    atol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    lower: bool = True,
    *,
    return_rank: Literal[True],
    check_finite: bool = True,
) -> tuple[onp.ArrayND[np.float32], np.int_ | Any]: ...
@overload  # ?d ~c128, return_rank=True
def pinvh(
    a: onp.ArrayND[npc.complexfloating128 | npc.complexfloating160, _JustAnyShape],
    atol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    lower: bool = True,
    *,
    return_rank: Literal[True],
    check_finite: bool = True,
) -> tuple[onp.ArrayND[np.complex128], np.int_ | Any]: ...
@overload  # ?d ~c64, return_rank=True
def pinvh(
    a: onp.ArrayND[npc.complexfloating64, _JustAnyShape],
    atol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    lower: bool = True,
    *,
    return_rank: Literal[True],
    check_finite: bool = True,
) -> tuple[onp.ArrayND[np.complex64], np.int_ | Any]: ...
@overload  # 2d ~f64, return_rank=True
def pinvh(
    a: onp.ToArrayStrict2D[float, npc.floating64 | npc.floating80 | npc.integer32 | npc.integer64],
    atol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    lower: bool = True,
    *,
    return_rank: Literal[True],
    check_finite: bool = True,
) -> tuple[onp.Array2D[np.float64], np.int_]: ...
@overload  # 2d ~f32, return_rank=True
def pinvh(
    a: onp.ToArrayStrict2D[np.float32, npc.floating32 | npc.floating16 | npc.integer16 | npc.integer8 | np.bool],
    atol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    lower: bool = True,
    *,
    return_rank: Literal[True],
    check_finite: bool = True,
) -> tuple[onp.Array2D[np.float32], np.int_]: ...
@overload  # 2d ~c128, return_rank=True
def pinvh(
    a: onp.ToArrayStrict2D[op.JustComplex, npc.complexfloating128 | npc.complexfloating160],
    atol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    lower: bool = True,
    *,
    return_rank: Literal[True],
    check_finite: bool = True,
) -> tuple[onp.Array2D[np.complex128], np.int_]: ...
@overload  # 2d ~c64, return_rank=True
def pinvh(
    a: onp.ToJustComplex64Strict2D,
    atol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    lower: bool = True,
    *,
    return_rank: Literal[True],
    check_finite: bool = True,
) -> tuple[onp.Array2D[np.complex64], np.int_]: ...
@overload  # 3d ~f64, return_rank=True
def pinvh(
    a: onp.ToArrayStrict3D[float, npc.floating64 | npc.floating80 | npc.integer32 | npc.integer64],
    atol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    lower: bool = True,
    *,
    return_rank: Literal[True],
    check_finite: bool = True,
) -> tuple[onp.Array3D[np.float64], onp.Array1D[np.int_]]: ...
@overload  # 3d ~f32, return_rank=True
def pinvh(
    a: onp.ToArrayStrict3D[np.float32, npc.floating32 | npc.floating16 | npc.integer16 | npc.integer8 | np.bool],
    atol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    lower: bool = True,
    *,
    return_rank: Literal[True],
    check_finite: bool = True,
) -> tuple[onp.Array3D[np.float32], onp.Array1D[np.int_]]: ...
@overload  # 3d ~c128, return_rank=True
def pinvh(
    a: onp.ToArrayStrict3D[op.JustComplex, npc.complexfloating128 | npc.complexfloating160],
    atol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    lower: bool = True,
    *,
    return_rank: Literal[True],
    check_finite: bool = True,
) -> tuple[onp.Array3D[np.complex128], onp.Array1D[np.int_]]: ...
@overload  # 3d ~c64, return_rank=True
def pinvh(
    a: onp.ToJustComplex64Strict3D,
    atol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    lower: bool = True,
    *,
    return_rank: Literal[True],
    check_finite: bool = True,
) -> tuple[onp.Array3D[np.complex64], onp.Array1D[np.int_]]: ...
@overload  # Nd ~f64, return_rank=True
def pinvh(
    a: onp.ToArrayND[float, npc.floating64 | npc.floating80 | npc.integer32 | npc.integer64],
    atol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    lower: bool = True,
    *,
    return_rank: Literal[True],
    check_finite: bool = True,
) -> tuple[onp.ArrayND[np.float64], np.int_ | Any]: ...
@overload  # Nd ~f32, return_rank=True
def pinvh(
    a: onp.ToArrayND[np.float32, npc.floating32 | npc.floating16 | npc.integer16 | npc.integer8 | np.bool],
    atol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    lower: bool = True,
    *,
    return_rank: Literal[True],
    check_finite: bool = True,
) -> tuple[onp.ArrayND[np.float32], np.int_ | Any]: ...
@overload  # Nd ~c128, return_rank=True
def pinvh(
    a: onp.ToArrayND[op.JustComplex, npc.complexfloating128 | npc.complexfloating160],
    atol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    lower: bool = True,
    *,
    return_rank: Literal[True],
    check_finite: bool = True,
) -> tuple[onp.ArrayND[np.complex128], np.int_ | Any]: ...
@overload  # Nd ~c64, return_rank=True
def pinvh(
    a: onp.ToJustComplex64_ND,
    atol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    lower: bool = True,
    *,
    return_rank: Literal[True],
    check_finite: bool = True,
) -> tuple[onp.ArrayND[np.complex64], np.int_ | Any]: ...
@overload  # Nd ?, return_rank=True  (fallback)
def pinvh(
    a: onp.ToComplexND,
    atol: onp.ToFloat | None = None,
    rtol: onp.ToFloat | None = None,
    lower: bool = True,
    *,
    return_rank: Literal[True],
    check_finite: bool = True,
) -> tuple[onp.ArrayND[Any], np.int_ | Any]: ...

type _ScalePerm1D[ScalarT: np.generic] = tuple[onp.Array1D[ScalarT], onp.Array1D[np.int32]]
type _ScalePermND[ScalarT: np.generic] = tuple[onp.ArrayND[ScalarT], onp.ArrayND[np.int32]]

@overload  # array API
def matrix_balance[ArrayT: XPArray](
    A: ArrayT, permute: bool = True, scale: bool = True, separate: Literal[False] = False, overwrite_a: bool = False
) -> tuple[ArrayT, ArrayT]: ...
@overload  # array API
def matrix_balance[ArrayT: XPArray](
    A: ArrayT, permute: bool = True, scale: bool = True, *, separate: Literal[True], overwrite_a: bool = False
) -> tuple[ArrayT, tuple[ArrayT, ArrayT]]: ...
@overload  # >=2d, T
def matrix_balance[
    ScalarT: npc.inexact64 | npc.inexact32,
    ShapeT: onp.AtLeast2D | tuple[Any, ...],  # the strange ShapeT upper bound is a pyrefly workaround
](
    A: onp.ArrayND[ScalarT, ShapeT],
    permute: bool = True,
    scale: bool = True,
    separate: Literal[False] = False,
    overwrite_a: bool = False,
) -> _Tuple2[onp.ArrayND[ScalarT, ShapeT]]: ...
@overload  # Nd, +f64
def matrix_balance[ShapeT: onp.AtLeast2D | tuple[Any, ...]](
    A: onp.ArrayND[npc.integer64 | npc.integer32, ShapeT],
    permute: bool = True,
    scale: bool = True,
    separate: Literal[False] = False,
    overwrite_a: bool = False,
) -> _Tuple2[onp.ArrayND[np.float64, ShapeT]]: ...
@overload  # Nd, +f32
def matrix_balance[ShapeT: onp.AtLeast2D | tuple[Any, ...]](
    A: onp.ArrayND[npc.integer16 | npc.integer8, ShapeT],
    permute: bool = True,
    scale: bool = True,
    separate: Literal[False] = False,
    overwrite_a: bool = False,
) -> _Tuple2[onp.ArrayND[np.float32, ShapeT]]: ...
@overload  # 2d, +float
def matrix_balance(
    A: Sequence[Sequence[float]],
    permute: bool = True,
    scale: bool = True,
    separate: Literal[False] = False,
    overwrite_a: bool = False,
) -> _Tuple2[onp.Array2D[np.float64]]: ...
@overload  # 3d, +float
def matrix_balance(
    A: Sequence[Sequence[Sequence[float]]],
    permute: bool = True,
    scale: bool = True,
    separate: Literal[False] = False,
    overwrite_a: bool = False,
) -> _Tuple2[onp.Array3D[np.float64]]: ...
@overload  # 2d, ~c128
def matrix_balance(
    A: Sequence[list[complex]],
    permute: bool = True,
    scale: bool = True,
    separate: Literal[False] = False,
    overwrite_a: bool = False,
) -> _Tuple2[onp.Array2D[np.complex128]]: ...
@overload  # 3d, ~c128
def matrix_balance(
    A: Sequence[Sequence[list[complex]]],
    permute: bool = True,
    scale: bool = True,
    separate: Literal[False] = False,
    overwrite_a: bool = False,
) -> _Tuple2[onp.Array3D[np.complex128]]: ...
@overload  # Nd, ?, fallback
def matrix_balance(
    A: onp.ToComplexND, permute: bool = True, scale: bool = True, separate: Literal[False] = False, overwrite_a: bool = False
) -> _Tuple2[onp.ArrayND[Any, tuple[int, int] | tuple[Any, ...]]]: ...
@overload  # 2d, T, separate=True
def matrix_balance[ScalarT: npc.inexact64 | npc.inexact32](
    A: onp.Array2D[ScalarT], permute: bool = True, scale: bool = True, *, separate: Literal[True], overwrite_a: bool = False
) -> tuple[onp.Array2D[ScalarT], _ScalePerm1D[ScalarT]]: ...
@overload  # >=3d, T, separate=True
def matrix_balance[ScalarT: npc.inexact64 | npc.inexact32, ShapeT: onp.AtLeast3D](
    A: onp.ArrayND[ScalarT, ShapeT],
    permute: bool = True,
    scale: bool = True,
    *,
    separate: Literal[True],
    overwrite_a: bool = False,
) -> tuple[onp.ArrayND[ScalarT, ShapeT], _ScalePermND[ScalarT]]: ...
@overload  # 2d, +f64, separate=True
def matrix_balance(
    A: onp.ToArrayStrict2D[float, npc.floating64 | npc.integer64 | npc.integer32],
    permute: bool = True,
    scale: bool = True,
    *,
    separate: Literal[True],
    overwrite_a: bool = False,
) -> tuple[onp.Array2D[np.float64], _ScalePerm1D[np.float64]]: ...
@overload  # 3d, +f64, separate=True
def matrix_balance(
    A: onp.ToArrayStrict3D[float, npc.floating64 | npc.integer64 | npc.integer32],
    permute: bool = True,
    scale: bool = True,
    *,
    separate: Literal[True],
    overwrite_a: bool = False,
) -> tuple[onp.Array3D[np.float64], _ScalePermND[np.float64]]: ...
@overload  # 2d, +f32
def matrix_balance(
    A: onp.ToArrayStrict2D[np.float32, npc.floating32 | npc.integer16 | npc.integer8],
    permute: bool = True,
    scale: bool = True,
    *,
    separate: Literal[True],
    overwrite_a: bool = False,
) -> tuple[onp.Array2D[np.float32], _ScalePerm1D[np.float32]]: ...
@overload  # 3d, +f32
def matrix_balance(
    A: onp.ToArrayStrict3D[np.float32, npc.floating32 | npc.integer16 | npc.integer8],
    permute: bool = True,
    scale: bool = True,
    *,
    separate: Literal[True],
    overwrite_a: bool = False,
) -> tuple[onp.Array3D[np.float32], _ScalePermND[np.float32]]: ...
@overload  # 2d, ~complex, separate=True
def matrix_balance(
    A: Sequence[list[complex]], permute: bool = True, scale: bool = True, *, separate: Literal[True], overwrite_a: bool = False
) -> tuple[onp.Array2D[np.complex128], _ScalePerm1D[np.complex128]]: ...
@overload  # 2d, ?, separate=True  (fallback)
def matrix_balance(
    A: onp.ToComplexStrict2D, permute: bool = True, scale: bool = True, *, separate: Literal[True], overwrite_a: bool = False
) -> tuple[onp.Array2D[Any], _ScalePerm1D[Any]]: ...
@overload  # 3d, ?, separate=True  (fallback)
def matrix_balance(
    A: onp.ToComplexStrict3D, permute: bool = True, scale: bool = True, *, separate: Literal[True], overwrite_a: bool = False
) -> tuple[onp.Array3D[Any], _ScalePermND[Any]]: ...
@overload  # Nd, ?, separate=True  (fallback)
def matrix_balance(
    A: onp.ToComplexND, permute: bool = True, scale: bool = True, *, separate: Literal[True], overwrite_a: bool = False
) -> tuple[onp.ArrayND[Any, tuple[int, int] | tuple[Any, ...]], _ScalePermND[Any]]: ...

#
@overload  # array API
def matmul_toeplitz[ArrayT: XPArray](
    c_or_cr: ArrayT | tuple[ArrayT, XPArray], x: XPArray, check_finite: bool = False, workers: int | None = None
) -> ArrayT: ...
@overload  # Nd T@f32, Nd T
def matmul_toeplitz[ScalarT: npc.floating32](
    c_or_cr: _COrCR[onp.ArrayND[ScalarT]], x: onp.ArrayND[ScalarT], check_finite: bool = False, workers: int | None = None
) -> onp.ArrayND[ScalarT]: ...
@overload  # Nd ~f32|~c64, Nd ~c64
def matmul_toeplitz(
    c_or_cr: _COrCR[onp.ArrayND[npc.inexact32]],
    x: onp.ArrayND[np.complex64],
    check_finite: bool = False,
    workers: int | None = None,
) -> onp.ArrayND[np.complex64]: ...
@overload  # ?d ~f64, Nd +float  (workaround)
def matmul_toeplitz(
    c_or_cr: _COrCR[onp.ArrayND[_AsF64, _JustAnyShape]], x: onp.ToFloatND, check_finite: bool = False, workers: int | None = None
) -> onp.ArrayND[np.float64]: ...
@overload  # Nd ~f64, ?d +float  (workaround)
def matmul_toeplitz(
    c_or_cr: _COrCR[onp.ToArrayND[float, _AsF64]],
    x: onp.ArrayND[npc.floating | npc.integer | np.bool, _JustAnyShape],
    check_finite: bool = False,
    workers: int | None = None,
) -> onp.ArrayND[np.float64]: ...
@overload  # ?d ~c128, Nd +complex  (workaround)
def matmul_toeplitz(
    c_or_cr: _JustCOrCR[onp.ArrayND[np.complex128 | npc.complexfloating160, _JustAnyShape], onp.ToComplexND],
    x: onp.ToComplexND,
    check_finite: bool = False,
    workers: int | None = None,
) -> onp.ArrayND[np.complex128]: ...
@overload  # Nd ~c128, ?d +complex  (workaround)
def matmul_toeplitz(
    c_or_cr: _JustCOrCR[_InputComplex, onp.ToComplexND],
    x: onp.ArrayND[npc.number | np.bool, _JustAnyShape],
    check_finite: bool = False,
    workers: int | None = None,
) -> onp.ArrayND[np.complex128]: ...
@overload  # 1d ~f64, 1d +float
def matmul_toeplitz(
    c_or_cr: _COrCR[onp.ToArrayStrict1D[float, _AsF64]],
    x: onp.ToFloatStrict1D,
    check_finite: bool = False,
    workers: int | None = None,
) -> onp.Array1D[np.float64]: ...
@overload  # 1d ~f64, 2d +float
def matmul_toeplitz(
    c_or_cr: _COrCR[onp.ToArrayStrict1D[float, _AsF64]],
    x: onp.ToFloatStrict2D,
    check_finite: bool = False,
    workers: int | None = None,
) -> onp.Array2D[np.float64]: ...
@overload  # 2d ~f64, 1d +float
def matmul_toeplitz(
    c_or_cr: _COrCR[onp.ToArrayStrict2D[float, _AsF64]],
    x: onp.ToFloatStrict1D,
    check_finite: bool = False,
    workers: int | None = None,
) -> onp.Array2D[np.float64]: ...
@overload  # 2d ~f64, 2d|3d +float
def matmul_toeplitz(
    c_or_cr: _COrCR[onp.ToArrayStrict2D[float, _AsF64]],
    x: onp.ToFloatStrict2D | onp.ToFloatStrict3D,
    check_finite: bool = False,
    workers: int | None = None,
) -> onp.Array3D[np.float64]: ...
@overload  # 3d ~f64, 1d +float
def matmul_toeplitz(
    c_or_cr: _COrCR[onp.ToArrayStrict3D[float, _AsF64]],
    x: onp.ToFloatStrict1D,
    check_finite: bool = False,
    workers: int | None = None,
) -> onp.Array3D[np.float64]: ...
@overload  # 1d ~c128, 1d +complex
def matmul_toeplitz(
    c_or_cr: _JustCOrCR[_InputComplexStrict1D, onp.ToComplexStrict1D],
    x: onp.ToComplexStrict1D,
    check_finite: bool = False,
    workers: int | None = None,
) -> onp.Array1D[np.complex128]: ...
@overload  # 1d ~c128, 2d +complex
def matmul_toeplitz(
    c_or_cr: _JustCOrCR[_InputComplexStrict1D, onp.ToComplexStrict1D],
    x: onp.ToComplexStrict2D,
    check_finite: bool = False,
    workers: int | None = None,
) -> onp.Array2D[np.complex128]: ...
@overload  # 2d ~c128, 1d +complex
def matmul_toeplitz(
    c_or_cr: _JustCOrCR[_InputComplexStrict2D, onp.ToComplexStrict2D],
    x: onp.ToComplexStrict1D,
    check_finite: bool = False,
    workers: int | None = None,
) -> onp.Array2D[np.complex128]: ...
@overload  # 2d ~c128, 2d|3d +complex
def matmul_toeplitz(
    c_or_cr: _JustCOrCR[_InputComplexStrict2D, onp.ToComplexStrict2D],
    x: onp.ToComplexStrict2D | onp.ToComplexStrict3D,
    check_finite: bool = False,
    workers: int | None = None,
) -> onp.Array3D[np.complex128]: ...
@overload  # 3d ~c128, 1d +complex
def matmul_toeplitz(
    c_or_cr: _JustCOrCR[onp.ToArrayStrict3D[op.JustComplex, np.complex128 | npc.complexfloating160], onp.ToComplexStrict3D],
    x: onp.ToComplexStrict1D,
    check_finite: bool = False,
    workers: int | None = None,
) -> onp.Array3D[np.complex128]: ...
@overload  # Nd ~f64, Nd +float
def matmul_toeplitz(
    c_or_cr: _COrCR[onp.ToArrayND[float, _AsF64]], x: onp.ToFloatND, check_finite: bool = False, workers: int | None = None
) -> onp.ArrayND[np.float64]: ...
@overload  # Nd ~c128, Nd +complex
def matmul_toeplitz(
    c_or_cr: _JustCOrCR[_InputComplex, onp.ToComplexND],
    x: onp.ToComplexND,
    check_finite: bool = False,
    workers: int | None = None,
) -> onp.ArrayND[np.complex128]: ...
@overload  # Nd +complex, Nd ~c128
def matmul_toeplitz(
    c_or_cr: _COrCR[onp.ToComplexND], x: _InputComplex, check_finite: bool = False, workers: int | None = None
) -> onp.ArrayND[np.complex128]: ...
@overload  # Nd +float, Nd +float  (fallback)
def matmul_toeplitz(
    c_or_cr: _COrCR[onp.ToFloatND], x: onp.ToFloatND, check_finite: bool = False, workers: int | None = None
) -> onp.ArrayND[np.float64 | Any]: ...
@overload  # Nd +complex, Nd +complex  (fallback)
def matmul_toeplitz(
    c_or_cr: _COrCR[onp.ToComplexND], x: onp.ToComplexND, check_finite: bool = False, workers: int | None = None
) -> onp.ArrayND[np.complex128 | Any]: ...
