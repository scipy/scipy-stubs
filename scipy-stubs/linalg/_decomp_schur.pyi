from collections.abc import Callable
from typing import Any, Literal, Never, overload
from typing_extensions import deprecated

import numpy as np
import optype as op
import optype.numpy as onp
import optype.numpy.compat as npc

from scipy._typing import XPArray

__all__ = ["rsf2csf", "schur"]

###

type _Tuple2[T] = tuple[T, T]
type _Tuple2i[T] = tuple[T, T, int]
type _Tuple2iND[T] = tuple[T, T, onp.ArrayND[np.int64]]
type _Tuple2iAny[T] = tuple[T, T, int | Any]

type _OutputReal = Literal["real", "r"]
type _OutputComplex = Literal["complex", "c"]
type _Output = Literal[_OutputReal, _OutputComplex]

type _Sort = Literal["lhp", "rhp", "iuc", "ouc"] | Callable[[float, float], onp.ToBool] | Callable[[complex], onp.ToBool]

type _NoValueType = op.JustObject

type _as_f32 = np.float32 | np.float16 | np.bool  # ruff: ignore[snake-case-type-alias]
type _as_f64 = npc.floating64 | npc.floating80 | npc.integer  # ruff: ignore[snake-case-type-alias]
type _as_c128 = npc.complexfloating128 | npc.complexfloating160  # ruff: ignore[snake-case-type-alias]
type _as_f32_inexact80 = _as_f32 | npc.floating80 | npc.complexfloating160  # ruff: ignore[snake-case-type-alias]
type _as_inexact64 = npc.floating64 | npc.complexfloating128 | npc.integer  # ruff: ignore[snake-case-type-alias]

# workaround for mypy & pyright's failure to conform to the overload typing specification
type _JustAnyShape = tuple[Never, Never, Never, Never]

###

# NOTE: On numpy<2.1, pyright reports 12 false positive incompatible overload errors here.
# pyright: reportOverlappingOverload=false

# NOTE: 1/10 of mypy's false positive `overload-overlap` errors in this module are only reported with numpy<2.5
# mypy: disable-error-code=overload-overlap

#
@overload  # array API
def schur[ArrayT: XPArray](
    a: ArrayT,
    output: _Output = "real",
    lwork: _NoValueType = ...,
    overwrite_a: bool = False,
    sort: None = None,
    check_finite: bool = True,
) -> _Tuple2[ArrayT]: ...
@overload  # array API
def schur[ArrayT: XPArray](
    a: ArrayT,
    output: _Output = "real",
    lwork: _NoValueType = ...,
    overwrite_a: bool = False,
    *,
    sort: _Sort,
    check_finite: bool = True,
) -> tuple[ArrayT, ArrayT, ArrayT]: ...
@overload  # Nd f64
def schur[Shape2T: tuple[int, int, *tuple[int, ...]]](
    a: onp.ArrayND[_as_f64, Shape2T],
    output: _OutputReal = "real",
    lwork: _NoValueType = ...,
    overwrite_a: bool = False,
    sort: None = None,
    check_finite: bool = True,
) -> _Tuple2[onp.ArrayND[np.float64, Shape2T]]: ...
@overload  # ?d f64, sort=<given>  (workaround)
def schur(
    a: onp.ArrayND[_as_f64, _JustAnyShape],
    output: _OutputReal = "real",
    lwork: _NoValueType = ...,
    overwrite_a: bool = False,
    *,
    sort: _Sort,
    check_finite: bool = True,
) -> _Tuple2iAny[onp.ArrayND[np.float64]]: ...
@overload  # 2d f64, sort=<given>
def schur(
    a: onp.Array2D[_as_f64],
    output: _OutputReal = "real",
    lwork: _NoValueType = ...,
    overwrite_a: bool = False,
    *,
    sort: _Sort,
    check_finite: bool = True,
) -> _Tuple2i[onp.Array2D[np.float64]]: ...
@overload  # >=3d f64, sort=<given>
def schur[ShapeT: onp.AtLeast3D](
    a: onp.ArrayND[_as_f64, ShapeT],
    output: _OutputReal = "real",
    lwork: _NoValueType = ...,
    overwrite_a: bool = False,
    *,
    sort: _Sort,
    check_finite: bool = True,
) -> _Tuple2iND[onp.ArrayND[np.float64, ShapeT]]: ...
@overload  # Nd f64|c128, output="complex"
def schur[Shape2T: tuple[int, int, *tuple[int, ...]]](
    a: onp.ArrayND[_as_inexact64, Shape2T],
    output: _OutputComplex,
    lwork: _NoValueType = ...,
    overwrite_a: bool = False,
    sort: None = None,
    check_finite: bool = True,
) -> _Tuple2[onp.ArrayND[np.complex128, Shape2T]]: ...
@overload  # ?d f64|c128, output="complex", sort=<given>  (workaround)
def schur(
    a: onp.ArrayND[_as_inexact64, _JustAnyShape],
    output: _OutputComplex,
    lwork: _NoValueType = ...,
    overwrite_a: bool = False,
    *,
    sort: _Sort,
    check_finite: bool = True,
) -> _Tuple2iAny[onp.ArrayND[np.complex128]]: ...
@overload  # 2d f64|c128, output="complex", sort=<given>
def schur(
    a: onp.Array2D[_as_inexact64],
    output: _OutputComplex,
    lwork: _NoValueType = ...,
    overwrite_a: bool = False,
    *,
    sort: _Sort,
    check_finite: bool = True,
) -> _Tuple2i[onp.Array2D[np.complex128]]: ...
@overload  # >=3d f64|c128, output="complex", sort=<given>
def schur[ShapeT: onp.AtLeast3D](
    a: onp.ArrayND[_as_inexact64, ShapeT],
    output: _OutputComplex,
    lwork: _NoValueType = ...,
    overwrite_a: bool = False,
    *,
    sort: _Sort,
    check_finite: bool = True,
) -> _Tuple2iND[onp.ArrayND[np.complex128, ShapeT]]: ...
@overload  # Nd f32
def schur[Shape2T: tuple[int, int, *tuple[int, ...]]](
    a: onp.ArrayND[_as_f32, Shape2T],
    output: _OutputReal = "real",
    lwork: _NoValueType = ...,
    overwrite_a: bool = False,
    sort: None = None,
    check_finite: bool = True,
) -> _Tuple2[onp.ArrayND[np.float32, Shape2T]]: ...
@overload  # ?d f32, sort=<given>  (workaround)
def schur(
    a: onp.ArrayND[_as_f32, _JustAnyShape],
    output: _OutputReal = "real",
    lwork: _NoValueType = ...,
    overwrite_a: bool = False,
    *,
    sort: _Sort,
    check_finite: bool = True,
) -> _Tuple2iAny[onp.ArrayND[np.float32]]: ...
@overload  # 2d f32, sort=<given>
def schur(
    a: onp.Array2D[_as_f32],
    output: _OutputReal = "real",
    lwork: _NoValueType = ...,
    overwrite_a: bool = False,
    *,
    sort: _Sort,
    check_finite: bool = True,
) -> _Tuple2i[onp.Array2D[np.float32]]: ...
@overload  # >=3d f32, sort=<given>
def schur[ShapeT: onp.AtLeast3D](
    a: onp.ArrayND[_as_f32, ShapeT],
    output: _OutputReal = "real",
    lwork: _NoValueType = ...,
    overwrite_a: bool = False,
    *,
    sort: _Sort,
    check_finite: bool = True,
) -> _Tuple2iND[onp.ArrayND[np.float32, ShapeT]]: ...
@overload  # Nd f32|inexact80, output="complex"
def schur[Shape2T: tuple[int, int, *tuple[int, ...]]](
    a: onp.ArrayND[_as_f32_inexact80, Shape2T],
    output: _OutputComplex,
    lwork: _NoValueType = ...,
    overwrite_a: bool = False,
    sort: None = None,
    check_finite: bool = True,
) -> _Tuple2[onp.ArrayND[np.complex64, Shape2T]]: ...
@overload  # ?d f32|inexact80, output="complex", sort=<given>  (workaround)
def schur(
    a: onp.ArrayND[_as_f32_inexact80, _JustAnyShape],
    output: _OutputComplex,
    lwork: _NoValueType = ...,
    overwrite_a: bool = False,
    *,
    sort: _Sort,
    check_finite: bool = True,
) -> _Tuple2iAny[onp.ArrayND[np.complex64]]: ...
@overload  # 2d f32|inexact80, output="complex", sort=<given>
def schur(
    a: onp.Array2D[_as_f32_inexact80],
    output: _OutputComplex,
    lwork: _NoValueType = ...,
    overwrite_a: bool = False,
    *,
    sort: _Sort,
    check_finite: bool = True,
) -> _Tuple2i[onp.Array2D[np.complex64]]: ...
@overload  # >=3d f32|inexact80, output="complex", sort=<given>
def schur[ShapeT: onp.AtLeast3D](
    a: onp.ArrayND[_as_f32_inexact80, ShapeT],
    output: _OutputComplex,
    lwork: _NoValueType = ...,
    overwrite_a: bool = False,
    *,
    sort: _Sort,
    check_finite: bool = True,
) -> _Tuple2iND[onp.ArrayND[np.complex64, ShapeT]]: ...
@overload  # Nd c128
def schur[Shape2T: tuple[int, int, *tuple[int, ...]]](
    a: onp.ArrayND[npc.complexfloating128, Shape2T],
    output: _Output = "real",
    lwork: _NoValueType = ...,
    overwrite_a: bool = False,
    sort: None = None,
    check_finite: bool = True,
) -> _Tuple2[onp.ArrayND[np.complex128, Shape2T]]: ...
@overload  # ?d c128, sort=<given>  (workaround)
def schur(
    a: onp.ArrayND[npc.complexfloating128, _JustAnyShape],
    output: _Output = "real",
    lwork: _NoValueType = ...,
    overwrite_a: bool = False,
    *,
    sort: _Sort,
    check_finite: bool = True,
) -> _Tuple2iAny[onp.ArrayND[np.complex128]]: ...
@overload  # 2d c128, sort=<given>
def schur(
    a: onp.Array2D[npc.complexfloating128],
    output: _Output = "real",
    lwork: _NoValueType = ...,
    overwrite_a: bool = False,
    *,
    sort: _Sort,
    check_finite: bool = True,
) -> _Tuple2i[onp.Array2D[np.complex128]]: ...
@overload  # >=3d c128, sort=<given>
def schur[ShapeT: onp.AtLeast3D](
    a: onp.ArrayND[npc.complexfloating128, ShapeT],
    output: _Output = "real",
    lwork: _NoValueType = ...,
    overwrite_a: bool = False,
    *,
    sort: _Sort,
    check_finite: bool = True,
) -> _Tuple2iND[onp.ArrayND[np.complex128, ShapeT]]: ...
@overload  # Nd c64
def schur[Shape2T: tuple[int, int, *tuple[int, ...]]](
    a: onp.ArrayND[np.complex64, Shape2T],
    output: _Output = "real",
    lwork: _NoValueType = ...,
    overwrite_a: bool = False,
    sort: None = None,
    check_finite: bool = True,
) -> _Tuple2[onp.ArrayND[np.complex64, Shape2T]]: ...
@overload  # ?d c64, sort=<given>  (workaround)
def schur(
    a: onp.ArrayND[np.complex64, _JustAnyShape],
    output: _Output = "real",
    lwork: _NoValueType = ...,
    overwrite_a: bool = False,
    *,
    sort: _Sort,
    check_finite: bool = True,
) -> _Tuple2iAny[onp.ArrayND[np.complex64]]: ...
@overload  # 2d c64, sort=<given>
def schur(
    a: onp.Array2D[np.complex64],
    output: _Output = "real",
    lwork: _NoValueType = ...,
    overwrite_a: bool = False,
    *,
    sort: _Sort,
    check_finite: bool = True,
) -> _Tuple2i[onp.Array2D[np.complex64]]: ...
@overload  # >=3d c64, sort=<given>
def schur[ShapeT: onp.AtLeast3D](
    a: onp.ArrayND[np.complex64, ShapeT],
    output: _Output = "real",
    lwork: _NoValueType = ...,
    overwrite_a: bool = False,
    *,
    sort: _Sort,
    check_finite: bool = True,
) -> _Tuple2iND[onp.ArrayND[np.complex64, ShapeT]]: ...
@overload  # Nd c128|c160
def schur[Shape2T: tuple[int, int, *tuple[int, ...]]](
    a: onp.ArrayND[_as_c128, Shape2T],
    output: _OutputReal = "real",
    lwork: _NoValueType = ...,
    overwrite_a: bool = False,
    sort: None = None,
    check_finite: bool = True,
) -> _Tuple2[onp.ArrayND[np.complex128, Shape2T]]: ...
@overload  # ?d c128|c160, sort=<given>  (workaround)
def schur(
    a: onp.ArrayND[_as_c128, _JustAnyShape],
    output: _OutputReal = "real",
    lwork: _NoValueType = ...,
    overwrite_a: bool = False,
    *,
    sort: _Sort,
    check_finite: bool = True,
) -> _Tuple2iAny[onp.ArrayND[np.complex128]]: ...
@overload  # 2d c128|c160, sort=<given>
def schur(
    a: onp.Array2D[_as_c128],
    output: _OutputReal = "real",
    lwork: _NoValueType = ...,
    overwrite_a: bool = False,
    *,
    sort: _Sort,
    check_finite: bool = True,
) -> _Tuple2i[onp.Array2D[np.complex128]]: ...
@overload  # >=3d c128|c160, sort=<given>
def schur[ShapeT: onp.AtLeast3D](
    a: onp.ArrayND[_as_c128, ShapeT],
    output: _OutputReal = "real",
    lwork: _NoValueType = ...,
    overwrite_a: bool = False,
    *,
    sort: _Sort,
    check_finite: bool = True,
) -> _Tuple2iND[onp.ArrayND[np.complex128, ShapeT]]: ...
@overload  # ?d f64
def schur(
    a: onp.ToArrayND[float, _as_f64],
    output: _OutputReal = "real",
    lwork: _NoValueType = ...,
    overwrite_a: bool = False,
    sort: None = None,
    check_finite: bool = True,
) -> _Tuple2[onp.ArrayND[np.float64]]: ...
@overload  # ?d f64, sort=<given>
def schur(
    a: onp.ToArrayND[float, _as_f64],
    output: _OutputReal = "real",
    lwork: _NoValueType = ...,
    overwrite_a: bool = False,
    *,
    sort: _Sort,
    check_finite: bool = True,
) -> _Tuple2iAny[onp.ArrayND[np.float64]]: ...
@overload  # ?d f64|c128, output="complex"
def schur(
    a: onp.ToArrayND[float, _as_inexact64],
    output: _OutputComplex,
    lwork: _NoValueType = ...,
    overwrite_a: bool = False,
    sort: None = None,
    check_finite: bool = True,
) -> _Tuple2[onp.ArrayND[np.complex128]]: ...
@overload  # ?d f64|c128, output="complex", sort=<given>
def schur(
    a: onp.ToArrayND[float, _as_inexact64],
    output: _OutputComplex,
    lwork: _NoValueType = ...,
    overwrite_a: bool = False,
    *,
    sort: _Sort,
    check_finite: bool = True,
) -> _Tuple2iAny[onp.ArrayND[np.complex128]]: ...
@overload  # ?d f32
def schur(
    a: onp.ToArrayND[np.float32, _as_f32],
    output: _OutputReal = "real",
    lwork: _NoValueType = ...,
    overwrite_a: bool = False,
    sort: None = None,
    check_finite: bool = True,
) -> _Tuple2[onp.ArrayND[np.float32]]: ...
@overload  # ?d f32, sort=<given>
def schur(
    a: onp.ToArrayND[np.float32, _as_f32],
    output: _OutputReal = "real",
    lwork: _NoValueType = ...,
    overwrite_a: bool = False,
    *,
    sort: _Sort,
    check_finite: bool = True,
) -> _Tuple2iAny[onp.ArrayND[np.float32]]: ...
@overload  # ?d f32|inexact80, output="complex"
def schur(
    a: onp.ToArrayND[np.float32, _as_f32_inexact80],
    output: _OutputComplex,
    lwork: _NoValueType = ...,
    overwrite_a: bool = False,
    sort: None = None,
    check_finite: bool = True,
) -> _Tuple2[onp.ArrayND[np.complex64]]: ...
@overload  # ?d f32|inexact80, output="complex", sort=<given>
def schur(
    a: onp.ToArrayND[np.float32, _as_f32_inexact80],
    output: _OutputComplex,
    lwork: _NoValueType = ...,
    overwrite_a: bool = False,
    *,
    sort: _Sort,
    check_finite: bool = True,
) -> _Tuple2iAny[onp.ArrayND[np.complex64]]: ...
@overload  # ?d c128
def schur(
    a: onp.ToArrayND[op.JustComplex, npc.complexfloating128],
    output: _Output = "real",
    lwork: _NoValueType = ...,
    overwrite_a: bool = False,
    sort: None = None,
    check_finite: bool = True,
) -> _Tuple2[onp.ArrayND[np.complex128]]: ...
@overload  # ?d c128, sort=<given>
def schur(
    a: onp.ToArrayND[op.JustComplex, npc.complexfloating128],
    output: _Output = "real",
    lwork: _NoValueType = ...,
    overwrite_a: bool = False,
    *,
    sort: _Sort,
    check_finite: bool = True,
) -> _Tuple2iAny[onp.ArrayND[np.complex128]]: ...
@overload  # ?d c64
def schur(
    a: onp.ToJustComplex64_ND,
    output: _Output = "real",
    lwork: _NoValueType = ...,
    overwrite_a: bool = False,
    sort: None = None,
    check_finite: bool = True,
) -> _Tuple2[onp.ArrayND[np.complex64]]: ...
@overload  # ?d c64, sort=<given>
def schur(
    a: onp.ToJustComplex64_ND,
    output: _Output = "real",
    lwork: _NoValueType = ...,
    overwrite_a: bool = False,
    *,
    sort: _Sort,
    check_finite: bool = True,
) -> _Tuple2iAny[onp.ArrayND[np.complex64]]: ...
@overload  # ?d c128|c160
def schur(
    a: onp.ToArrayND[op.JustComplex, _as_c128],
    output: _OutputReal = "real",
    lwork: _NoValueType = ...,
    overwrite_a: bool = False,
    sort: None = None,
    check_finite: bool = True,
) -> _Tuple2[onp.ArrayND[np.complex128]]: ...
@overload  # ?d c128|c160, sort=<given>
def schur(
    a: onp.ToArrayND[op.JustComplex, _as_c128],
    output: _OutputReal = "real",
    lwork: _NoValueType = ...,
    overwrite_a: bool = False,
    *,
    sort: _Sort,
    check_finite: bool = True,
) -> _Tuple2iAny[onp.ArrayND[np.complex128]]: ...
@overload  # fallback
def schur(
    a: onp.ToComplexND,
    output: _Output = "real",
    lwork: _NoValueType = ...,
    overwrite_a: bool = False,
    sort: None = None,
    check_finite: bool = True,
) -> _Tuple2[onp.ArrayND[np.float64 | Any]]: ...
@overload  # fallback, sort=<given>
def schur(
    a: onp.ToComplexND,
    output: _Output = "real",
    lwork: _NoValueType = ...,
    overwrite_a: bool = False,
    *,
    sort: _Sort,
    check_finite: bool = True,
) -> _Tuple2iAny[onp.ArrayND[np.float64 | Any]]: ...
@overload  # lwork=<given>
@deprecated("The `lwork` keyword is deprecated and will be removed in SciPy 2.2.0.")
def schur(
    a: onp.ToComplexND,
    output: _Output = "real",
    *,
    lwork: int | None,
    overwrite_a: bool = False,
    sort: _Sort | None = None,
    check_finite: bool = True,
) -> tuple[Any, ...]: ...

# will raise for dtypes that don't have character code in `ilfdFD`
@overload  # array API
def rsf2csf[ArrayT: XPArray](T: ArrayT, Z: XPArray, check_finite: bool = True) -> _Tuple2[ArrayT]: ...
@overload  # ?d c128|f64|c64|f32|i64|i32, ?d c128|f64|i64|i32
def rsf2csf(
    T: onp.ToArrayND[complex, npc.inexact64 | npc.inexact32 | npc.integer64 | npc.integer32],
    Z: onp.ToArrayND[complex, npc.inexact64 | npc.integer64 | npc.integer32],
    check_finite: bool = True,
) -> _Tuple2[onp.ArrayND[np.complex128]]: ...
@overload  # ?d f32|c64, ?d f32|c64 -> c64
def rsf2csf(
    T: onp.ToArrayND[npc.inexact32, npc.inexact32], Z: onp.ToArrayND[npc.inexact32, npc.inexact32], check_finite: bool = True
) -> _Tuple2[onp.ArrayND[np.complex64]]: ...
