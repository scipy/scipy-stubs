# type-tests for `linalg/_decomp.pyi`

from typing import Any, assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
from array_api_strict._array_object import Array
from optype.test import assert_subtype

from scipy.linalg import (
    cdf2rdf,
    eig,
    eig_banded,
    eigh,
    eigh_tridiagonal,
    eigvals,
    eigvals_banded,
    eigvalsh,
    eigvalsh_tridiagonal,
    hessenberg,
)

###
# Input arrays

_i8_nd: onp.ArrayND[np.int8]
_i32_nd: onp.ArrayND[np.int32]
_f16_nd: onp.ArrayND[np.float16]
_f32_nd: onp.ArrayND[np.float32]
_f64_nd: onp.ArrayND[np.float64]
_f80_nd: onp.ArrayND[np.float128]
_c64_nd: onp.ArrayND[np.complex64]
_c128_nd: onp.ArrayND[np.complex128]
_c160_nd: onp.ArrayND[np.complex256]
_any_nd: onp.ArrayND[Any]

_i64_1d: onp.Array1D[np.int64]
_f64_1d: onp.Array1D[np.float64]

_py_i_1d: list[int]
_py_f_1d: list[float]
_py_f_2d: list[list[float]]
_py_c_2d: list[list[complex]]

###
# eigvals

assert_type(eigvals(_i8_nd), onp.ArrayND[np.complex64])
assert_type(eigvals(_f32_nd), onp.ArrayND[np.complex64])
assert_type(eigvals(_c64_nd), onp.ArrayND[np.complex64])
assert_type(eigvals(_i32_nd), onp.ArrayND[np.complex128])
assert_type(eigvals(_f64_nd), onp.ArrayND[np.complex128])
assert_type(eigvals(_c128_nd), onp.ArrayND[np.complex128])
assert_type(eigvals(_py_f_2d), onp.ArrayND[np.complex128])
assert_type(eigvals(_py_c_2d), onp.ArrayND[np.complex128])
assert_type(eigvals(_f32_nd, homogeneous_eigvals=True), onp.ArrayND[np.complex64])
assert_type(eigvals(_c128_nd, homogeneous_eigvals=True), onp.ArrayND[np.complex128])

# `b` widens the result to `c128` unless it fits in `c64` as well
assert_type(eigvals(_f32_nd, _c64_nd), onp.ArrayND[np.complex64])
assert_type(eigvals(_f32_nd, _f64_nd), onp.ArrayND[np.complex128])
assert_type(eigvals(_f64_nd, _f32_nd), onp.ArrayND[np.complex128])
assert_type(eigvals(_f32_nd, None), onp.ArrayND[np.complex64])

# deprecated input dtypes
assert_type(eigvals(_f16_nd), onp.ArrayND[np.complex64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(eigvals(_f16_nd, _f64_nd), onp.ArrayND[np.complex128])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(eigvals(_f80_nd), onp.ArrayND[np.complex128])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(eigvals(_f32_nd, _f80_nd), onp.ArrayND[np.complex128])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

assert_subtype[onp.ArrayND[np.complex128]](eigvals(_any_nd))
assert_type(eigvals(xp.eye(3)), Array)

###
# eigvalsh

assert_type(eigvalsh(_i8_nd), onp.ArrayND[np.float32])
assert_type(eigvalsh(_f32_nd), onp.ArrayND[np.float32])
assert_type(eigvalsh(_c64_nd), onp.ArrayND[np.float32])
assert_type(eigvalsh(_i32_nd), onp.ArrayND[np.float64])
assert_type(eigvalsh(_f64_nd), onp.ArrayND[np.float64])
assert_type(eigvalsh(_c128_nd), onp.ArrayND[np.float64])
assert_type(eigvalsh(_py_f_2d), onp.ArrayND[np.float64])
assert_type(eigvalsh(_py_c_2d), onp.ArrayND[np.float64])
assert_type(eigvalsh(_f32_nd, subset_by_index=[0, 1], driver="evx"), onp.ArrayND[np.float32])

# `b` widens the result to `f64` unless it fits in `c64` as well
assert_type(eigvalsh(_f32_nd, _c64_nd), onp.ArrayND[np.float32])
assert_type(eigvalsh(_f32_nd, _f64_nd), onp.ArrayND[np.float64])
assert_type(eigvalsh(_f64_nd, _f32_nd), onp.ArrayND[np.float64])
assert_type(eigvalsh(_f32_nd, None), onp.ArrayND[np.float32])

# deprecated input dtypes
assert_type(eigvalsh(_f16_nd), onp.ArrayND[np.float32])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(eigvalsh(_f16_nd, _f64_nd), onp.ArrayND[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(eigvalsh(_f80_nd), onp.ArrayND[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(eigvalsh(_f32_nd, _f80_nd), onp.ArrayND[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

assert_subtype[onp.ArrayND[np.float64]](eigvalsh(_any_nd))
assert_type(eigvalsh(xp.eye(3)), Array)

###
# eigvalsh_tridiagonal

assert_type(eigvalsh_tridiagonal(_i8_nd, _i8_nd), onp.ArrayND[np.float32])
assert_type(eigvalsh_tridiagonal(_f32_nd, _f32_nd), onp.ArrayND[np.float32])
assert_type(eigvalsh_tridiagonal(_i32_nd, _i32_nd), onp.ArrayND[np.float64])
assert_type(eigvalsh_tridiagonal(_f64_nd, _f64_nd), onp.ArrayND[np.float64])
assert_type(eigvalsh_tridiagonal(_py_f_1d, _py_f_1d), onp.ArrayND[np.float64])
assert_type(eigvalsh_tridiagonal(_f64_nd, _f64_nd, lapack_driver="stevd"), onp.ArrayND[np.float64])

assert_type(eigvalsh_tridiagonal(_f32_nd, _i8_nd), onp.ArrayND[np.float32])
assert_type(eigvalsh_tridiagonal(_f32_nd, _f64_nd), onp.ArrayND[np.float64])
assert_type(eigvalsh_tridiagonal(_f64_nd, _f32_nd), onp.ArrayND[np.float64])

assert_type(eigvalsh_tridiagonal(_f32_nd, _f32_nd, "v", _py_f_1d), onp.ArrayND[np.float32])
assert_type(eigvalsh_tridiagonal(_py_f_1d, _py_f_1d, "v", _py_f_1d), onp.ArrayND[np.float64])
assert_type(eigvalsh_tridiagonal(_f32_nd, _f32_nd, "i", _py_i_1d), onp.ArrayND[np.float32])
assert_type(eigvalsh_tridiagonal(_py_f_1d, _py_f_1d, "i", _py_i_1d), onp.ArrayND[np.float64])

assert_type(eigvalsh_tridiagonal(_f16_nd, _f16_nd), onp.ArrayND[np.float32])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(eigvalsh_tridiagonal(_f16_nd, _f64_nd), onp.ArrayND[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(eigvalsh_tridiagonal(_f64_nd, _f16_nd), onp.ArrayND[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(eigvalsh_tridiagonal(_f80_nd, _f32_nd), onp.ArrayND[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(eigvalsh_tridiagonal(_f32_nd, _f80_nd), onp.ArrayND[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

eigvalsh_tridiagonal(_c128_nd, _c128_nd)  # type: ignore[arg-type, type-var]  # pyright:ignore[reportArgumentType, reportCallIssue] # pyrefly:ignore[no-matching-overload]

assert_subtype[onp.ArrayND[np.float64]](eigvalsh_tridiagonal(_any_nd, _any_nd))
assert_subtype[onp.ArrayND[np.float64]](eigvalsh_tridiagonal(_any_nd, _any_nd, "v", _py_f_1d))
assert_subtype[onp.ArrayND[np.float64]](eigvalsh_tridiagonal(_any_nd, _any_nd, "i", _py_i_1d))
assert_type(eigvalsh_tridiagonal(_f32_nd, _f64_nd, "v", _py_f_1d), onp.ArrayND[np.float64])
assert_type(eigvalsh_tridiagonal(_f32_nd, _f64_nd, "i", _py_i_1d), onp.ArrayND[np.float64])
assert_type(eigvalsh_tridiagonal(xp.ones(3), xp.ones(2)), Array)

###
# eigvals_banded

assert_type(eigvals_banded(_i8_nd), onp.ArrayND[np.float32])
assert_type(eigvals_banded(_f32_nd), onp.ArrayND[np.float32])
assert_type(eigvals_banded(_c64_nd), onp.ArrayND[np.float32])
assert_type(eigvals_banded(_i32_nd), onp.ArrayND[np.float64])
assert_type(eigvals_banded(_f64_nd), onp.ArrayND[np.float64])
assert_type(eigvals_banded(_c128_nd), onp.ArrayND[np.float64])
assert_type(eigvals_banded(_py_f_2d), onp.ArrayND[np.float64])
assert_type(eigvals_banded(_py_c_2d), onp.ArrayND[np.float64])

assert_type(eigvals_banded(_f32_nd, select="v", select_range=[0.5, 1.5]), onp.ArrayND[np.float32])
assert_type(eigvals_banded(_f32_nd, select="v", select_range=_f64_1d), onp.ArrayND[np.float32])
assert_type(eigvals_banded(_py_f_2d, select="v", select_range=[0.5, 1.5]), onp.ArrayND[np.float64])
assert_type(eigvals_banded(_f32_nd, select="i", select_range=[0, 2]), onp.ArrayND[np.float32])
assert_type(eigvals_banded(_f32_nd, select="i", select_range=_i64_1d), onp.ArrayND[np.float32])
assert_type(eigvals_banded(_py_f_2d, select="i", select_range=[0, 2]), onp.ArrayND[np.float64])
assert_type(eigvals_banded(_c64_nd, select="i", select_range=[0, 2]), onp.ArrayND[np.float32])
assert_type(eigvals_banded(_c128_nd, select="v", select_range=[0.5, 1.5]), onp.ArrayND[np.float64])

assert_type(eigvals_banded(_f16_nd), onp.ArrayND[np.float32])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(eigvals_banded(_f80_nd), onp.ArrayND[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(eigvals_banded(_c160_nd), onp.ArrayND[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

assert_subtype[onp.ArrayND[np.float64]](eigvals_banded(_any_nd))
assert_subtype[onp.ArrayND[np.float64]](eigvals_banded(_any_nd, select="v", select_range=[0.5, 1.5]))
assert_subtype[onp.ArrayND[np.float64]](eigvals_banded(_any_nd, select="i", select_range=[0, 2]))
assert_type(eigvals_banded(xp.ones((1, 3))), Array)

###
# eigh_tridiagonal

assert_type(eigh_tridiagonal(_i8_nd, _i8_nd), tuple[onp.ArrayND[np.float32], onp.ArrayND[np.float32]])
assert_type(eigh_tridiagonal(_f32_nd, _f32_nd), tuple[onp.ArrayND[np.float32], onp.ArrayND[np.float32]])
assert_type(eigh_tridiagonal(_i32_nd, _i32_nd), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]])
assert_type(eigh_tridiagonal(_f64_nd, _f64_nd), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]])
assert_type(eigh_tridiagonal(_py_f_1d, _py_f_1d), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]])

assert_type(eigh_tridiagonal(_f32_nd, _i8_nd), tuple[onp.ArrayND[np.float32], onp.ArrayND[np.float32]])
assert_type(eigh_tridiagonal(_f32_nd, _f64_nd), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]])
assert_type(eigh_tridiagonal(_f64_nd, _f32_nd), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]])

assert_type(eigh_tridiagonal(_f32_nd, _f32_nd, True), onp.ArrayND[np.float32])
assert_type(eigh_tridiagonal(_f64_nd, _f32_nd, True), onp.ArrayND[np.float64])
assert_type(eigh_tridiagonal(_py_f_1d, _py_f_1d, True), onp.ArrayND[np.float64])

assert_type(eigh_tridiagonal(_f32_nd, _f32_nd, False, "v", _py_f_1d), tuple[onp.ArrayND[np.float32], onp.ArrayND[np.float32]])
assert_type(eigh_tridiagonal(_py_f_1d, _py_f_1d, False, "i", _py_i_1d), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]])
assert_type(eigh_tridiagonal(_f32_nd, _f32_nd, True, "v", _py_f_1d), onp.ArrayND[np.float32])
assert_type(eigh_tridiagonal(_py_f_1d, _py_f_1d, True, "i", _py_i_1d), onp.ArrayND[np.float64])

assert_type(eigh_tridiagonal(_f16_nd, _f16_nd), tuple[onp.ArrayND[np.float32], onp.ArrayND[np.float32]])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(eigh_tridiagonal(_f80_nd, _f32_nd), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(eigh_tridiagonal(_f32_nd, _f80_nd), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(eigh_tridiagonal(_f16_nd, _f16_nd, True), onp.ArrayND[np.float32])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

eigh_tridiagonal(_c128_nd, _c128_nd)  # type: ignore[arg-type, type-var]  # pyright:ignore[reportArgumentType, reportCallIssue] # pyrefly:ignore[no-matching-overload]

assert_subtype[tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]]](eigh_tridiagonal(_any_nd, _any_nd))
assert_subtype[onp.ArrayND[np.float64]](eigh_tridiagonal(_any_nd, _any_nd, True))
assert_type(eigh_tridiagonal(_f32_nd, _f64_nd, True), onp.ArrayND[np.float64])
assert_type(eigh_tridiagonal(xp.ones(3), xp.ones(2)), tuple[Array, Array])
assert_type(eigh_tridiagonal(xp.ones(3), xp.ones(2), True), Array)

###
# eigh

assert_type(eigh(_i8_nd), tuple[onp.ArrayND[np.float32], onp.ArrayND[np.float32]])
assert_type(eigh(_f32_nd), tuple[onp.ArrayND[np.float32], onp.ArrayND[np.float32]])
assert_type(eigh(_c64_nd), tuple[onp.ArrayND[np.float32], onp.ArrayND[np.complex64]])
assert_type(eigh(_i32_nd), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]])
assert_type(eigh(_f64_nd), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]])
assert_type(eigh(_c128_nd), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.complex128]])
assert_type(eigh(_py_f_2d), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]])
assert_type(eigh(_py_c_2d), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.complex128]])

assert_type(eigh(_f32_nd, _c64_nd), tuple[onp.ArrayND[np.float32], onp.ArrayND[np.complex64]])
assert_type(eigh(_c64_nd, _f32_nd), tuple[onp.ArrayND[np.float32], onp.ArrayND[np.complex64]])
assert_type(eigh(_f32_nd, _f64_nd), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]])
assert_type(eigh(_c64_nd, _f64_nd), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.complex128]])
assert_type(eigh(_f64_nd, _c64_nd), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.complex128]])
assert_type(eigh(_f64_nd, _c128_nd), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.complex128]])
assert_type(eigh(_f32_nd, None), tuple[onp.ArrayND[np.float32], onp.ArrayND[np.float32]])

assert_type(eigh(_f32_nd, eigvals_only=True), onp.ArrayND[np.float32])
assert_type(eigh(_c64_nd, eigvals_only=True), onp.ArrayND[np.float32])
assert_type(eigh(_f64_nd, eigvals_only=True), onp.ArrayND[np.float64])
assert_type(eigh(_c128_nd, eigvals_only=True), onp.ArrayND[np.float64])
assert_type(eigh(_f32_nd, _f64_nd, eigvals_only=True), onp.ArrayND[np.float64])
assert_type(eigh(_f32_nd, subset_by_index=[0, 1], driver="evx"), tuple[onp.ArrayND[np.float32], onp.ArrayND[np.float32]])

assert_type(eigh(_f16_nd), tuple[onp.ArrayND[np.float32], onp.ArrayND[np.float32]])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(eigh(_f16_nd, _c64_nd), tuple[onp.ArrayND[np.float32], onp.ArrayND[np.complex64]])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(eigh(_f16_nd, _f64_nd), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(eigh(_f80_nd), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(eigh(_f80_nd, _c64_nd), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.complex128]])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(eigh(_c64_nd, _f80_nd), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.complex128]])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(eigh(_c160_nd), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.complex128]])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(eigh(_f16_nd, eigvals_only=True), onp.ArrayND[np.float32])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(eigh(_c160_nd, eigvals_only=True), onp.ArrayND[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

assert_subtype[tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]]](eigh(_any_nd))
assert_subtype[onp.ArrayND[np.float64]](eigh(_any_nd, eigvals_only=True))
assert_type(eigh(xp.eye(3)), tuple[Array, Array])
assert_type(eigh(xp.eye(3), eigvals_only=True), Array)

###
# eig

assert_type(eig(_i8_nd), tuple[onp.ArrayND[np.complex64], onp.ArrayND[np.complex64]])
assert_type(eig(_f32_nd), tuple[onp.ArrayND[np.complex64], onp.ArrayND[np.complex64]])
assert_type(eig(_c64_nd), tuple[onp.ArrayND[np.complex64], onp.ArrayND[np.complex64]])
assert_type(eig(_i32_nd), tuple[onp.ArrayND[np.complex128], onp.ArrayND[np.complex128]])
assert_type(eig(_f64_nd), tuple[onp.ArrayND[np.complex128], onp.ArrayND[np.complex128]])
assert_type(eig(_c128_nd), tuple[onp.ArrayND[np.complex128], onp.ArrayND[np.complex128]])
assert_type(eig(_py_f_2d), tuple[onp.ArrayND[np.complex128], onp.ArrayND[np.complex128]])
assert_type(eig(_py_c_2d), tuple[onp.ArrayND[np.complex128], onp.ArrayND[np.complex128]])

assert_type(eig(_f32_nd, _c64_nd), tuple[onp.ArrayND[np.complex64], onp.ArrayND[np.complex64]])
assert_type(eig(_f32_nd, _f64_nd), tuple[onp.ArrayND[np.complex128], onp.ArrayND[np.complex128]])
assert_type(eig(_f64_nd, _f32_nd), tuple[onp.ArrayND[np.complex128], onp.ArrayND[np.complex128]])
assert_type(eig(_f32_nd, None), tuple[onp.ArrayND[np.complex64], onp.ArrayND[np.complex64]])

assert_type(eig(_f32_nd, right=False), onp.ArrayND[np.complex64])
assert_type(eig(_c128_nd, right=False), onp.ArrayND[np.complex128])
assert_type(eig(_f32_nd, left=False, right=False), onp.ArrayND[np.complex64])
assert_type(eig(_f32_nd, right=0), onp.ArrayND[np.complex64])
assert_type(eig(_c128_nd, left=0, right=0), onp.ArrayND[np.complex128])

assert_type(eig(_f32_nd, left=False, right=True), tuple[onp.ArrayND[np.complex64], onp.ArrayND[np.complex64]])
assert_type(eig(_c128_nd, left=False, right=True), tuple[onp.ArrayND[np.complex128], onp.ArrayND[np.complex128]])

assert_type(eig(_f32_nd, left=True, right=False), tuple[onp.ArrayND[np.complex64], onp.ArrayND[np.complex64]])
assert_type(eig(_c128_nd, left=True, right=False), tuple[onp.ArrayND[np.complex128], onp.ArrayND[np.complex128]])
assert_type(eig(_f32_nd, left=1, right=0), tuple[onp.ArrayND[np.complex64], onp.ArrayND[np.complex64]])

assert_type(eig(_f32_nd, left=True), tuple[onp.ArrayND[np.complex64], onp.ArrayND[np.complex64], onp.ArrayND[np.complex64]])
assert_type(
    eig(_c128_nd, left=True, right=True),
    tuple[onp.ArrayND[np.complex128], onp.ArrayND[np.complex128], onp.ArrayND[np.complex128]],
)

assert_type(eig(_f16_nd), tuple[onp.ArrayND[np.complex64], onp.ArrayND[np.complex64]])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(eig(_f32_nd, _f16_nd), tuple[onp.ArrayND[np.complex64], onp.ArrayND[np.complex64]])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(eig(_f80_nd), tuple[onp.ArrayND[np.complex128], onp.ArrayND[np.complex128]])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(eig(_c160_nd), tuple[onp.ArrayND[np.complex128], onp.ArrayND[np.complex128]])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(eig(_f16_nd, right=False), onp.ArrayND[np.complex64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

assert_subtype[tuple[onp.ArrayND[np.complex128], onp.ArrayND[np.complex128]]](eig(_any_nd))
assert_subtype[onp.ArrayND[np.complex128]](eig(_any_nd, right=False))
assert_subtype[tuple[onp.ArrayND[np.complex128], onp.ArrayND[np.complex128]]](eig(_any_nd, left=True, right=False))
assert_subtype[tuple[onp.ArrayND[np.complex128], onp.ArrayND[np.complex128], onp.ArrayND[np.complex128]]](eig(_any_nd, left=True))
assert_type(eig(_f64_nd, _c128_nd, right=False), onp.ArrayND[np.complex128])
assert_type(eig(_f64_nd, _c128_nd, left=True, right=False), tuple[onp.ArrayND[np.complex128], onp.ArrayND[np.complex128]])
assert_type(
    eig(_f64_nd, _c128_nd, left=True), tuple[onp.ArrayND[np.complex128], onp.ArrayND[np.complex128], onp.ArrayND[np.complex128]]
)
assert_type(eig(xp.eye(3), right=False), Array)
assert_type(eig(xp.eye(3)), tuple[Array, Array])
assert_type(eig(xp.eye(3), left=True, right=False), tuple[Array, Array])
assert_type(eig(xp.eye(3), left=True), tuple[Array, Array, Array])

###
# eig_banded

assert_type(eig_banded(_i8_nd), tuple[onp.ArrayND[np.float32], onp.ArrayND[np.float32]])
assert_type(eig_banded(_f32_nd), tuple[onp.ArrayND[np.float32], onp.ArrayND[np.float32]])
assert_type(eig_banded(_i32_nd), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]])
assert_type(eig_banded(_f64_nd), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]])
assert_type(eig_banded(_py_f_2d), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]])
assert_type(eig_banded(_c64_nd), tuple[onp.ArrayND[np.float32], onp.ArrayND[np.complex64]])
assert_type(eig_banded(_c128_nd), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.complex128]])
assert_type(eig_banded(_py_c_2d), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.complex128]])

# the eigenvalues are always real, so complex input does not widen the result here
assert_type(eig_banded(_f32_nd, eigvals_only=True), onp.ArrayND[np.float32])
assert_type(eig_banded(_c64_nd, eigvals_only=True), onp.ArrayND[np.float32])
assert_type(eig_banded(_f64_nd, eigvals_only=True), onp.ArrayND[np.float64])
assert_type(eig_banded(_py_f_2d, eigvals_only=True), onp.ArrayND[np.float64])
assert_type(eig_banded(_c128_nd, True, True), onp.ArrayND[np.float64])

assert_type(eig_banded(_f32_nd, select="v", select_range=_py_f_1d), tuple[onp.ArrayND[np.float32], onp.ArrayND[np.float32]])
assert_type(eig_banded(_c128_nd, select="i", select_range=_py_i_1d), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.complex128]])
assert_type(eig_banded(_c64_nd, eigvals_only=True, select="v", select_range=_py_f_1d), onp.ArrayND[np.float32])
assert_type(eig_banded(_f64_nd, True, True, select="i", select_range=_py_i_1d), onp.ArrayND[np.float64])

assert_type(eig_banded(_f16_nd), tuple[onp.ArrayND[np.float32], onp.ArrayND[np.float32]])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(eig_banded(_f80_nd), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(eig_banded(_c160_nd), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.complex128]])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(eig_banded(_f16_nd, eigvals_only=True), onp.ArrayND[np.float32])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(eig_banded(_c160_nd, eigvals_only=True), onp.ArrayND[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

assert_subtype[tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]]](eig_banded(_any_nd))
assert_subtype[onp.ArrayND[np.float64]](eig_banded(_any_nd, True, True))
assert_subtype[onp.ArrayND[np.float64]](eig_banded(_any_nd, eigvals_only=True))
assert_type(eig_banded(_f32_nd, True, True), onp.ArrayND[np.float32])
assert_type(eig_banded(xp.ones((1, 3))), tuple[Array, Array])
assert_type(eig_banded(xp.ones((1, 3)), eigvals_only=True), Array)

###
# hessenberg

assert_type(hessenberg(_i8_nd), onp.ArrayND[np.float32])
assert_type(hessenberg(_f32_nd), onp.ArrayND[np.float32])
assert_type(hessenberg(_i32_nd), onp.ArrayND[np.float64])
assert_type(hessenberg(_f64_nd), onp.ArrayND[np.float64])
assert_type(hessenberg(_py_f_2d), onp.ArrayND[np.float64])
assert_type(hessenberg(_c64_nd), onp.ArrayND[np.complex64])
assert_type(hessenberg(_c128_nd), onp.ArrayND[np.complex128])
assert_type(hessenberg(_py_c_2d), onp.ArrayND[np.complex128])

assert_type(hessenberg(_f32_nd, True), tuple[onp.ArrayND[np.float32], onp.ArrayND[np.float32]])
assert_type(hessenberg(_f64_nd, True), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]])
assert_type(hessenberg(_c64_nd, True), tuple[onp.ArrayND[np.complex64], onp.ArrayND[np.complex64]])
assert_type(hessenberg(_c128_nd, calc_q=True), tuple[onp.ArrayND[np.complex128], onp.ArrayND[np.complex128]])

assert_type(hessenberg(_f16_nd), onp.ArrayND[np.float32])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(hessenberg(_f80_nd), onp.ArrayND[np.float64])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(hessenberg(_c160_nd), onp.ArrayND[np.complex128])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

assert_subtype[onp.ArrayND[np.float64]](hessenberg(_any_nd))
assert_subtype[tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]]](hessenberg(_any_nd, True))
assert_type(hessenberg(xp.eye(3)), Array)
assert_type(hessenberg(xp.eye(3), True), tuple[Array, Array])

###
# cdf2rdf

assert_type(cdf2rdf(_c128_nd, _c128_nd), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]])
assert_type(cdf2rdf(_c64_nd, _c64_nd), tuple[onp.ArrayND[np.float32], onp.ArrayND[np.float64]])
assert_type(cdf2rdf(_i32_nd, _f64_nd), tuple[onp.ArrayND[np.float64 | Any], onp.ArrayND[np.float64 | Any]])
assert_type(cdf2rdf(xp.ones(3), xp.eye(3)), tuple[Array, Array])
