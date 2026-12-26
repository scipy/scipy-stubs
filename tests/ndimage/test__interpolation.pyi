# type-tests for `ndimage/_interpolation.pyi`

import ctypes as ct
from typing import Any, assert_type
from typing_extensions import CapsuleType

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
from array_api_strict._array_object import Array

from scipy import LowLevelCallable
from scipy.ndimage import (
    affine_transform,
    geometric_transform,
    map_coordinates,
    rotate,
    shift,
    spline_filter,
    spline_filter1d,
    zoom,
)

###

_i: int
_i64: np.int64
_shape: list[int] | None
_shape_np: tuple[np.int64, np.int64]

_i64_1d: onp.Array1D[np.int64]
_bool_2d: onp.Array2D[np.bool]
_i16_2d: onp.Array2D[np.int16]
_f32_2d: onp.Array2D[np.float32]
_f64_2d: onp.Array2D[np.float64]
_c64_2d: onp.Array2D[np.complex64]
_c128_2d: onp.Array2D[np.complex128]

_py_i_1d: list[int]
_py_i_2d: list[list[int]]
_py_f_2d: list[list[float]]
_py_c_2d: list[list[complex]]

_dtype: str

def _mapping(output_coords: tuple[int, ...]) -> tuple[float, ...]: ...
def _mapping_2d(output_coords: tuple[int, int]) -> tuple[float, float]: ...

_mapping_llc: LowLevelCallable[CapsuleType, ct.c_void_p]

###

# spline_filter1d

assert_type(spline_filter1d(_f64_2d), onp.ArrayND[np.float64])
assert_type(spline_filter1d(_py_f_2d), onp.ArrayND[np.float64])

assert_type(spline_filter1d(_f64_2d, output=complex), onp.ArrayND[np.complex128])
assert_type(spline_filter1d(_f64_2d, output=float), onp.ArrayND[np.float64])
assert_type(spline_filter1d(_f64_2d, output=int), onp.ArrayND[Any])
assert_type(spline_filter1d(_f64_2d, output=_dtype), onp.ArrayND[Any])

assert_type(spline_filter1d(_f64_2d, 3, -1, np.dtype(np.float32)), onp.ArrayND[np.float32])
assert_type(spline_filter1d(_f64_2d, output=np.dtype(np.complex64)), onp.ArrayND[np.complex64])
assert_type(spline_filter1d(_f64_2d, _i), onp.ArrayND[np.float64])
assert_type(spline_filter1d(_f64_2d, axis=_i64), onp.ArrayND[np.float64])
assert_type(spline_filter1d(xp.eye(3)), Array)

# spline_filter

assert_type(spline_filter(_f64_2d), onp.ArrayND[np.float64])
assert_type(spline_filter(_py_f_2d), onp.ArrayND[np.float64])

assert_type(spline_filter(_f64_2d, output=complex), onp.ArrayND[np.complex128])
assert_type(spline_filter(_f64_2d, output=float), onp.ArrayND[np.float64])
assert_type(spline_filter(_f64_2d, output=int), onp.ArrayND[Any])
assert_type(spline_filter(_f64_2d, output=_dtype), onp.ArrayND[Any])

assert_type(spline_filter(_f64_2d, 3, np.dtype(np.float32)), onp.ArrayND[np.float32])
assert_type(spline_filter(_f64_2d, output=np.dtype(np.complex64)), onp.ArrayND[np.complex64])
assert_type(spline_filter(_f64_2d, _i), onp.ArrayND[np.float64])
assert_type(spline_filter(xp.eye(3)), Array)

# geometric_transform

assert_type(geometric_transform(_i16_2d, _mapping), onp.Array2D[np.int16])
assert_type(geometric_transform(_f32_2d, _mapping), onp.Array2D[np.float32])
assert_type(geometric_transform(_f64_2d, _mapping), onp.Array2D[np.float64])
assert_type(geometric_transform(_c64_2d, _mapping), onp.Array2D[np.complex64])
assert_type(geometric_transform(_c128_2d, _mapping), onp.Array2D[np.complex128])
assert_type(geometric_transform(_py_i_2d, _mapping), onp.ArrayND[np.int_])
assert_type(geometric_transform(_py_f_2d, _mapping), onp.ArrayND[np.float64])
assert_type(geometric_transform(_py_c_2d, _mapping), onp.ArrayND[np.complex128])
assert_type(geometric_transform(_f64_2d, _mapping_2d), onp.Array2D[np.float64])
assert_type(geometric_transform(_f64_2d, lambda c: (c[0] - 0.5, c[1])), onp.Array2D[np.float64])

assert_type(geometric_transform(_f64_2d, _mapping, output=bool), onp.ArrayND[np.bool])
assert_type(geometric_transform(_f64_2d, _mapping, output=int), onp.ArrayND[np.int_])
assert_type(geometric_transform(_f64_2d, _mapping, output=float), onp.ArrayND[np.float64])
assert_type(geometric_transform(_f64_2d, _mapping, output=complex), onp.ArrayND[np.complex128])
assert_type(geometric_transform(_f64_2d, _mapping, output=_dtype), onp.ArrayND[Any])
assert_type(geometric_transform(_f64_2d, _mapping, None, _dtype), onp.ArrayND[Any])
assert_type(geometric_transform(_f64_2d, _mapping, None, np.dtype(np.float32)), onp.ArrayND[np.float32])
assert_type(geometric_transform(_f64_2d, _mapping, output=np.dtype(np.float32)), onp.ArrayND[np.float32])
assert_type(geometric_transform(_f64_2d, _mapping_llc), onp.Array2D[np.float64])
assert_type(geometric_transform(_f64_2d, _mapping, order=_i), onp.Array2D[np.float64])
assert_type(geometric_transform(_f64_2d, _mapping, output_shape=_py_i_1d), onp.ArrayND[np.float64])
assert_type(geometric_transform(_f64_2d, _mapping, output_shape=_shape), onp.ArrayND[np.float64])
assert_type(geometric_transform(_f64_2d, _mapping, output_shape=_shape_np), onp.ArrayND[np.float64])
assert_type(geometric_transform(xp.eye(3), _mapping), Array)

# map_coordinates

assert_type(map_coordinates(_bool_2d, _f64_2d), onp.ArrayND[np.bool])
assert_type(map_coordinates(_i16_2d, _f64_2d), onp.ArrayND[np.int16])
assert_type(map_coordinates(_f32_2d, _f64_2d), onp.ArrayND[np.float32])
assert_type(map_coordinates(_f64_2d, _f64_2d), onp.ArrayND[np.float64])
assert_type(map_coordinates(_c64_2d, _f64_2d), onp.ArrayND[np.complex64])
assert_type(map_coordinates(_c128_2d, _f64_2d), onp.ArrayND[np.complex128])
assert_type(map_coordinates(_py_i_2d, _f64_2d), onp.ArrayND[np.int_])
assert_type(map_coordinates(_py_f_2d, _f64_2d), onp.ArrayND[np.float64])
assert_type(map_coordinates(_py_c_2d, _f64_2d), onp.ArrayND[np.complex128])

assert_type(map_coordinates(_f64_2d, _f64_2d, output=bool), onp.ArrayND[np.bool])
assert_type(map_coordinates(_f64_2d, _f64_2d, output=int), onp.ArrayND[np.int_])
assert_type(map_coordinates(_f64_2d, _f64_2d, output=float), onp.ArrayND[np.float64])
assert_type(map_coordinates(_f64_2d, _f64_2d, output=complex), onp.ArrayND[np.complex128])
assert_type(map_coordinates(_f64_2d, _f64_2d, output=_dtype), onp.ArrayND[Any])
assert_type(map_coordinates(_f64_2d, _f64_2d, np.dtype(np.float32)), onp.ArrayND[np.float32])
assert_type(map_coordinates(_f64_2d, _f64_2d, order=_i), onp.ArrayND[np.float64])
assert_type(map_coordinates(xp.eye(3), xp.ones((2, 1)), order=1), Array)

# affine_transform

assert_type(affine_transform(_bool_2d, _f64_2d), onp.Array2D[np.bool])
assert_type(affine_transform(_i16_2d, _f64_2d), onp.Array2D[np.int16])
assert_type(affine_transform(_f32_2d, _f64_2d), onp.Array2D[np.float32])
assert_type(affine_transform(_f64_2d, _f64_2d), onp.Array2D[np.float64])
assert_type(affine_transform(_c64_2d, _f64_2d), onp.Array2D[np.complex64])
assert_type(affine_transform(_c128_2d, _f64_2d), onp.Array2D[np.complex128])
assert_type(affine_transform(_py_i_2d, _f64_2d), onp.ArrayND[np.int_])
assert_type(affine_transform(_py_f_2d, _f64_2d), onp.ArrayND[np.float64])
assert_type(affine_transform(_py_c_2d, _f64_2d), onp.ArrayND[np.complex128])

assert_type(affine_transform(_f64_2d, _f64_2d, output=bool), onp.ArrayND[np.bool])
assert_type(affine_transform(_f64_2d, _f64_2d, output=int), onp.ArrayND[np.int_])
assert_type(affine_transform(_f64_2d, _f64_2d, output=float), onp.ArrayND[np.float64])
assert_type(affine_transform(_f64_2d, _f64_2d, output=complex), onp.ArrayND[np.complex128])
assert_type(affine_transform(_f64_2d, _f64_2d, output=_dtype), onp.ArrayND[Any])
assert_type(affine_transform(_f64_2d, _f64_2d, 0.0, None, _dtype), onp.ArrayND[Any])
assert_type(affine_transform(_f64_2d, _f64_2d, output=np.dtype(np.float32)), onp.ArrayND[np.float32])
assert_type(affine_transform(_f64_2d, _f64_2d, order=_i), onp.Array2D[np.float64])
assert_type(affine_transform(_f64_2d, _f64_2d, output_shape=_py_i_1d), onp.ArrayND[np.float64])
assert_type(affine_transform(_f64_2d, _f64_2d, output_shape=_i64_1d), onp.ArrayND[np.float64])
assert_type(affine_transform(xp.eye(2), xp.eye(2)), Array)

# shift

assert_type(shift(_i16_2d, 1.0), onp.Array2D[np.int16])
assert_type(shift(_f32_2d, 1.0), onp.Array2D[np.float32])
assert_type(shift(_f64_2d, 1.0), onp.Array2D[np.float64])
assert_type(shift(_c64_2d, 1.0), onp.Array2D[np.complex64])
assert_type(shift(_c128_2d, 1.0), onp.Array2D[np.complex128])
assert_type(shift(_py_i_2d, 1.0), onp.ArrayND[np.int_])
assert_type(shift(_py_f_2d, 1.0), onp.ArrayND[np.float64])
assert_type(shift(_py_c_2d, 1.0), onp.ArrayND[np.complex128])

assert_type(shift(_f64_2d, 1.0, output=bool), onp.ArrayND[np.bool])
assert_type(shift(_f64_2d, 1.0, output=int), onp.ArrayND[np.int_])
assert_type(shift(_f64_2d, 1.0, output=float), onp.ArrayND[np.float64])
assert_type(shift(_f64_2d, 1.0, output=complex), onp.ArrayND[np.complex128])
assert_type(shift(_f64_2d, 1.0, output=_dtype), onp.ArrayND[Any])
assert_type(shift(_f64_2d, 1.0, np.dtype(np.float32)), onp.ArrayND[np.float32])
assert_type(shift(_f64_2d, 1.0, order=_i), onp.Array2D[np.float64])
assert_type(shift(xp.eye(3), 1.0), Array)

# zoom

assert_type(zoom(_i16_2d, 2.0), onp.Array2D[np.int16])
assert_type(zoom(_f32_2d, 2.0), onp.Array2D[np.float32])
assert_type(zoom(_f64_2d, 2.0), onp.Array2D[np.float64])
assert_type(zoom(_c64_2d, 2.0), onp.Array2D[np.complex64])
assert_type(zoom(_c128_2d, 2.0), onp.Array2D[np.complex128])
assert_type(zoom(_py_i_2d, 2.0), onp.ArrayND[np.int_])
assert_type(zoom(_py_f_2d, 2.0), onp.ArrayND[np.float64])
assert_type(zoom(_py_c_2d, 2.0), onp.ArrayND[np.complex128])

assert_type(zoom(_f64_2d, 2.0, output=bool), onp.ArrayND[np.bool])
assert_type(zoom(_f64_2d, 2.0, output=int), onp.ArrayND[np.int_])
assert_type(zoom(_f64_2d, 2.0, output=float), onp.ArrayND[np.float64])
assert_type(zoom(_f64_2d, 2.0, output=complex), onp.ArrayND[np.complex128])
assert_type(zoom(_f64_2d, 2.0, output=_dtype), onp.ArrayND[Any])
assert_type(zoom(_f64_2d, 2.0, np.dtype(np.float32)), onp.ArrayND[np.float32])
assert_type(zoom(_f64_2d, 2.0, order=_i), onp.Array2D[np.float64])
assert_type(zoom(xp.eye(3), 2.0), Array)

# rotate

assert_type(rotate(_i16_2d, 2.0), onp.Array2D[np.int16])
assert_type(rotate(_f32_2d, 2.0), onp.Array2D[np.float32])
assert_type(rotate(_f64_2d, 2.0), onp.Array2D[np.float64])
assert_type(rotate(_c64_2d, 2.0), onp.Array2D[np.complex64])
assert_type(rotate(_c128_2d, 2.0), onp.Array2D[np.complex128])
assert_type(rotate(_py_i_2d, 2.0), onp.ArrayND[np.int_])
assert_type(rotate(_py_f_2d, 2.0), onp.ArrayND[np.float64])
assert_type(rotate(_py_c_2d, 2.0), onp.ArrayND[np.complex128])

assert_type(rotate(_f64_2d, 2.0, output=bool), onp.ArrayND[np.bool])
assert_type(rotate(_f64_2d, 2.0, output=int), onp.ArrayND[np.int_])
assert_type(rotate(_f64_2d, 2.0, output=float), onp.ArrayND[np.float64])
assert_type(rotate(_f64_2d, 2.0, output=complex), onp.ArrayND[np.complex128])
assert_type(rotate(_f64_2d, 2.0, output=_dtype), onp.ArrayND[Any])
assert_type(rotate(_f64_2d, 2.0, (1, 0), True, _dtype), onp.ArrayND[Any])
assert_type(rotate(_f64_2d, 2.0, output=np.dtype(np.float32)), onp.ArrayND[np.float32])
assert_type(rotate(_f64_2d, 2.0, order=_i), onp.Array2D[np.float64])
assert_type(rotate(_f64_2d, 2.0, axes=(_i64, 0)), onp.Array2D[np.float64])
assert_type(rotate(xp.eye(3), 30.0), Array)
