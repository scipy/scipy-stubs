# type-tests for `ndimage/_morphology.pyi`

from typing import Any, assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
from array_api_strict._array_object import Array

from scipy.ndimage import (
    binary_closing,
    binary_dilation,
    binary_erosion,
    binary_fill_holes,
    binary_hit_or_miss,
    binary_opening,
    binary_propagation,
    black_tophat,
    distance_transform_bf,
    distance_transform_cdt,
    distance_transform_edt,
    generate_binary_structure,
    grey_closing,
    grey_dilation,
    grey_erosion,
    grey_opening,
    iterate_structure,
    morphological_gradient,
    morphological_laplace,
    white_tophat,
)

###

_bool_1d: onp.Array1D[np.bool]
_bool_2d: onp.Array2D[np.bool]
_bool_nd: onp.ArrayND[np.bool]

_u32_2d: onp.Array2D[np.uint32]
_i32_2d: onp.Array2D[np.int32]
_i32_nd: onp.ArrayND[np.int32]

_f64_1d: onp.Array1D[np.float64]
_f64_2d: onp.Array2D[np.float64]
_f64_nd: onp.ArrayND[np.float64]

_py_b_2d: list[list[bool]]
_py_i_2d: list[list[int]]
_py_f_2d: list[list[float]]
_py_f64_2d: list[onp.Array1D[np.float64]]

_axes: list[int]

_i32: np.int32
_i32_1d: onp.Array1D[np.int32]

###

# iterate_structure
assert_type(iterate_structure(_bool_1d, 1), onp.Array1D[np.bool])
assert_type(iterate_structure(_bool_2d, 1), onp.Array2D[np.bool])
assert_type(iterate_structure(_bool_nd, 1), onp.ArrayND[np.bool])
assert_type(iterate_structure(_bool_1d, 1, origin=0), onp.Array1D[np.bool])
assert_type(iterate_structure(_bool_2d, 1, origin=0), onp.Array2D[np.bool])
assert_type(iterate_structure(_bool_nd, 1, origin=0), onp.ArrayND[np.bool])
assert_type(iterate_structure(_bool_nd, 1, origin=_i32), onp.ArrayND[np.bool])
assert_type(iterate_structure(_f64_2d, 1), onp.Array2D[np.float64])
assert_type(iterate_structure(_f64_2d, 1, origin=0), onp.Array2D[np.float64])
assert_type(iterate_structure(_py_f_2d, 1), onp.ArrayND[Any])
assert_type(iterate_structure(_py_f_2d, 1, origin=0), onp.ArrayND[Any])
assert_type(iterate_structure(_f64_2d, 2), onp.Array2D[np.bool])
assert_type(iterate_structure(_py_f_2d, 2), onp.ArrayND[np.bool])
assert_type(iterate_structure(_bool_2d, _i32), onp.Array2D[np.bool])
assert_type(iterate_structure(_bool_2d, 2, origin=0), tuple[onp.Array2D[np.bool], list[int]])
assert_type(iterate_structure(_bool_2d, _i32, origin=_i32), tuple[onp.Array2D[np.bool], list[np.int32]])
assert_type(iterate_structure(_py_f_2d, 2, origin=_i32), tuple[onp.ArrayND[np.bool], list[np.int32]])
assert_type(iterate_structure(xp.eye(3), 2), Array)
assert_type(iterate_structure(xp.eye(3), 2, 0), tuple[Array, list[int]])

# generate_binary_structure
assert_type(generate_binary_structure(-3, 1), onp.Array0D[np.bool])
assert_type(generate_binary_structure(-2, 1), onp.Array0D[np.bool])
assert_type(generate_binary_structure(-1, 1), onp.Array0D[np.bool])
assert_type(generate_binary_structure(0, 1), onp.Array0D[np.bool])
assert_type(generate_binary_structure(1, 1), onp.Array1D[np.bool])
assert_type(generate_binary_structure(2, 1), onp.Array2D[np.bool])
assert_type(generate_binary_structure(3, 2), onp.Array3D[np.bool])
assert_type(generate_binary_structure(42, 2), onp.ArrayND[np.bool])
assert_type(generate_binary_structure(2, _i32), onp.Array2D[np.bool])
assert_type(generate_binary_structure(_i32, 1), onp.ArrayND[np.bool])

# binary_erosion
assert_type(binary_erosion(_py_i_2d), onp.ArrayND[np.bool])
assert_type(binary_erosion(_py_f_2d), onp.ArrayND[np.bool])
assert_type(binary_erosion(_f64_nd), onp.ArrayND[np.bool])
assert_type(binary_erosion(_f64_2d), onp.Array2D[np.bool])
assert_type(binary_erosion(_py_i_2d, output=_f64_2d), onp.Array2D[np.float64])
assert_type(binary_erosion(_py_f_2d, output=_f64_2d), onp.Array2D[np.float64])
assert_type(binary_erosion(_f64_2d, output=_f64_2d), onp.Array2D[np.float64])
assert_type(binary_erosion(_f64_2d, structure=_f64_2d, mask=_f64_2d), onp.Array2D[np.bool])
assert_type(binary_erosion(_f64_2d, structure=_f64_2d, mask=_f64_2d, output=_f64_2d), onp.Array2D[np.float64])
assert_type(binary_erosion(_f64_2d, origin=_i32_1d), onp.Array2D[np.bool])
assert_type(binary_erosion(_f64_2d, axes=_axes), onp.Array2D[np.bool])
assert_type(binary_erosion(_f64_2d, border_value=_i32), onp.Array2D[np.bool])
assert_type(binary_erosion(xp.eye(3)), Array)

# binary_dilation (same as above)
assert_type(binary_dilation(_py_i_2d), onp.ArrayND[np.bool])
assert_type(binary_dilation(_py_f_2d), onp.ArrayND[np.bool])
assert_type(binary_dilation(_f64_nd), onp.ArrayND[np.bool])
assert_type(binary_dilation(_f64_2d), onp.Array2D[np.bool])
assert_type(binary_dilation(_py_i_2d, output=_f64_2d), onp.Array2D[np.float64])
assert_type(binary_dilation(_py_f_2d, output=_f64_2d), onp.Array2D[np.float64])
assert_type(binary_dilation(_f64_2d, output=_f64_2d), onp.Array2D[np.float64])
assert_type(binary_dilation(_f64_2d, structure=_f64_2d, mask=_f64_2d), onp.Array2D[np.bool])
assert_type(binary_dilation(_f64_2d, structure=_f64_2d, mask=_f64_2d, output=_f64_2d), onp.Array2D[np.float64])
assert_type(binary_dilation(xp.eye(3)), Array)

# binary_opening (same as above)
assert_type(binary_opening(_py_i_2d), onp.ArrayND[np.bool])
assert_type(binary_opening(_py_f_2d), onp.ArrayND[np.bool])
assert_type(binary_opening(_f64_2d), onp.ArrayND[np.bool])
assert_type(binary_opening(_py_i_2d, output=_f64_2d), onp.Array2D[np.float64])
assert_type(binary_opening(_py_f_2d, output=_f64_2d), onp.Array2D[np.float64])
assert_type(binary_opening(_f64_2d, output=_f64_2d), onp.Array2D[np.float64])
assert_type(binary_opening(_f64_2d, structure=_f64_2d, mask=_f64_2d), onp.ArrayND[np.bool])
assert_type(binary_opening(_f64_2d, structure=_f64_2d, mask=_f64_2d, output=_f64_2d), onp.Array2D[np.float64])
assert_type(binary_opening(xp.eye(3)), Array)

# binary_closing (same as above)
assert_type(binary_closing(_py_i_2d), onp.ArrayND[np.bool])
assert_type(binary_closing(_py_f_2d), onp.ArrayND[np.bool])
assert_type(binary_closing(_f64_2d), onp.ArrayND[np.bool])
assert_type(binary_closing(_py_i_2d, output=_f64_2d), onp.Array2D[np.float64])
assert_type(binary_closing(_py_f_2d, output=_f64_2d), onp.Array2D[np.float64])
assert_type(binary_closing(_f64_2d, output=_f64_2d), onp.Array2D[np.float64])
assert_type(binary_closing(_f64_2d, structure=_f64_2d, mask=_f64_2d), onp.ArrayND[np.bool])
assert_type(binary_closing(_f64_2d, structure=_f64_2d, mask=_f64_2d, output=_f64_2d), onp.Array2D[np.float64])
assert_type(binary_closing(xp.eye(3)), Array)

# binary_hit_or_miss (same as above)
assert_type(binary_hit_or_miss(_py_i_2d), onp.ArrayND[np.bool])
assert_type(binary_hit_or_miss(_py_f_2d), onp.ArrayND[np.bool])
assert_type(binary_hit_or_miss(_f64_2d), onp.ArrayND[np.bool])
assert_type(binary_hit_or_miss(_py_i_2d, output=_f64_2d), None)
assert_type(binary_hit_or_miss(_py_f_2d, output=_f64_2d), None)
assert_type(binary_hit_or_miss(_f64_2d, output=_f64_2d), None)
assert_type(binary_hit_or_miss(_f64_2d, structure1=_f64_2d, structure2=_f64_2d), onp.ArrayND[np.bool])
assert_type(binary_hit_or_miss(_f64_2d, structure1=_f64_2d, structure2=_f64_2d, output=_f64_2d), None)
assert_type(binary_hit_or_miss(xp.eye(3)), Array)

# binary_propagation (same as above)
assert_type(binary_propagation(_py_i_2d), onp.ArrayND[np.bool])
assert_type(binary_propagation(_py_f_2d), onp.ArrayND[np.bool])
assert_type(binary_propagation(_f64_2d), onp.ArrayND[np.bool])
assert_type(binary_propagation(_py_i_2d, output=_f64_2d), onp.Array2D[np.float64])
assert_type(binary_propagation(_py_f_2d, output=_f64_2d), onp.Array2D[np.float64])
assert_type(binary_propagation(_f64_2d, output=_f64_2d), onp.Array2D[np.float64])
assert_type(binary_propagation(_f64_2d, structure=_f64_2d, mask=_f64_2d), onp.ArrayND[np.bool])
assert_type(binary_propagation(_f64_2d, structure=_f64_2d, mask=_f64_2d, output=_f64_2d), onp.Array2D[np.float64])
assert_type(binary_propagation(xp.eye(3)), Array)

# binary_fill_holes (same as above)
assert_type(binary_fill_holes(_py_i_2d), onp.ArrayND[np.bool])
assert_type(binary_fill_holes(_py_f_2d), onp.ArrayND[np.bool])
assert_type(binary_fill_holes(_f64_nd), onp.ArrayND[np.bool])
assert_type(binary_fill_holes(_f64_2d), onp.Array2D[np.bool])
assert_type(binary_fill_holes(_py_i_2d, output=_f64_2d), None)
assert_type(binary_fill_holes(_py_f_2d, output=_f64_2d), None)
assert_type(binary_fill_holes(_f64_2d, output=_f64_2d), None)
assert_type(binary_fill_holes(_f64_2d, structure=_f64_2d), onp.Array2D[np.bool])
assert_type(binary_fill_holes(_f64_2d, structure=_f64_2d, output=_f64_2d), None)
assert_type(binary_fill_holes(xp.eye(3)), Array)

# grey_erosion
assert_type(grey_erosion(_bool_1d), onp.Array1D[np.bool])
assert_type(grey_erosion(_bool_2d), onp.Array2D[np.bool])
assert_type(grey_erosion(_bool_nd), onp.ArrayND[np.bool])
assert_type(grey_erosion(_f64_1d), onp.Array1D[np.float64])
assert_type(grey_erosion(_f64_2d), onp.Array2D[np.float64])
assert_type(grey_erosion(_f64_nd), onp.ArrayND[np.float64])
assert_type(grey_erosion(_py_b_2d), onp.ArrayND[np.bool])
assert_type(grey_erosion(_py_i_2d), onp.ArrayND[np.int_])
assert_type(grey_erosion(_py_f_2d), onp.ArrayND[np.float64])
assert_type(grey_erosion(_py_f64_2d), onp.ArrayND[Any])
assert_type(grey_erosion(_py_b_2d, output=_f64_2d), onp.Array2D[np.float64])
assert_type(grey_erosion(_py_i_2d, output=_f64_2d), onp.Array2D[np.float64])
assert_type(grey_erosion(_py_f_2d, output=_f64_2d), onp.Array2D[np.float64])
assert_type(grey_erosion(_f64_2d, footprint=_f64_2d, structure=_f64_2d), onp.Array2D[np.float64])
assert_type(grey_erosion(_f64_2d, size=3), onp.Array2D[np.float64])
assert_type(grey_erosion(_f64_2d, size=3, axes=1), onp.Array2D[np.float64])
assert_type(grey_erosion(_f64_2d, size=3, mode="constant", cval=_i32), onp.Array2D[np.float64])
assert_type(grey_erosion(xp.eye(3), 2), Array)

# grey_dilation (same as above)
assert_type(grey_dilation(_bool_1d), onp.Array1D[np.bool])
assert_type(grey_dilation(_bool_2d), onp.Array2D[np.bool])
assert_type(grey_dilation(_bool_nd), onp.ArrayND[np.bool])
assert_type(grey_dilation(_f64_1d), onp.Array1D[np.float64])
assert_type(grey_dilation(_f64_2d), onp.Array2D[np.float64])
assert_type(grey_dilation(_f64_nd), onp.ArrayND[np.float64])
assert_type(grey_dilation(_py_b_2d), onp.ArrayND[np.bool])
assert_type(grey_dilation(_py_i_2d), onp.ArrayND[np.int_])
assert_type(grey_dilation(_py_f_2d), onp.ArrayND[np.float64])
assert_type(grey_dilation(_py_f64_2d), onp.ArrayND[Any])
assert_type(grey_dilation(_py_b_2d, output=_f64_2d), onp.Array2D[np.float64])
assert_type(grey_dilation(_py_i_2d, output=_f64_2d), onp.Array2D[np.float64])
assert_type(grey_dilation(_py_f_2d, output=_f64_2d), onp.Array2D[np.float64])
assert_type(grey_dilation(_f64_2d, footprint=_f64_2d, structure=_f64_2d), onp.Array2D[np.float64])
assert_type(grey_dilation(_f64_2d, size=3), onp.Array2D[np.float64])
assert_type(grey_dilation(_f64_2d, size=(_i32, _i32)), onp.Array2D[np.float64])
assert_type(grey_dilation(xp.eye(3), 2), Array)

# grey_opening (same as above)
assert_type(grey_opening(_bool_1d), onp.Array1D[np.bool])
assert_type(grey_opening(_bool_2d), onp.Array2D[np.bool])
assert_type(grey_opening(_bool_nd), onp.ArrayND[np.bool])
assert_type(grey_opening(_f64_1d), onp.Array1D[np.float64])
assert_type(grey_opening(_f64_2d), onp.Array2D[np.float64])
assert_type(grey_opening(_f64_nd), onp.ArrayND[np.float64])
assert_type(grey_opening(_py_b_2d), onp.ArrayND[np.bool])
assert_type(grey_opening(_py_i_2d), onp.ArrayND[np.int_])
assert_type(grey_opening(_py_f_2d), onp.ArrayND[np.float64])
assert_type(grey_opening(_py_f64_2d), onp.ArrayND[Any])
assert_type(grey_opening(_py_b_2d, output=_f64_2d), onp.Array2D[np.float64])
assert_type(grey_opening(_py_i_2d, output=_f64_2d), onp.Array2D[np.float64])
assert_type(grey_opening(_py_f_2d, output=_f64_2d), onp.Array2D[np.float64])
assert_type(grey_opening(_f64_2d, footprint=_f64_2d, structure=_f64_2d), onp.Array2D[np.float64])
assert_type(grey_opening(_f64_2d, size=3), onp.Array2D[np.float64])
assert_type(grey_opening(xp.eye(3), 2), Array)

# grey_closing (same as above)
assert_type(grey_closing(_bool_1d), onp.Array1D[np.bool])
assert_type(grey_closing(_bool_2d), onp.Array2D[np.bool])
assert_type(grey_closing(_bool_nd), onp.ArrayND[np.bool])
assert_type(grey_closing(_f64_1d), onp.Array1D[np.float64])
assert_type(grey_closing(_f64_2d), onp.Array2D[np.float64])
assert_type(grey_closing(_f64_nd), onp.ArrayND[np.float64])
assert_type(grey_closing(_py_b_2d), onp.ArrayND[np.bool])
assert_type(grey_closing(_py_i_2d), onp.ArrayND[np.int_])
assert_type(grey_closing(_py_f_2d), onp.ArrayND[np.float64])
assert_type(grey_closing(_py_f64_2d), onp.ArrayND[Any])
assert_type(grey_closing(_py_b_2d, output=_f64_2d), onp.Array2D[np.float64])
assert_type(grey_closing(_py_i_2d, output=_f64_2d), onp.Array2D[np.float64])
assert_type(grey_closing(_py_f_2d, output=_f64_2d), onp.Array2D[np.float64])
assert_type(grey_closing(_f64_2d, footprint=_f64_2d, structure=_f64_2d), onp.Array2D[np.float64])
assert_type(grey_closing(_f64_2d, size=3), onp.Array2D[np.float64])
assert_type(grey_closing(xp.eye(3), 2), Array)

# morphological_gradient (same as above)
assert_type(morphological_gradient(_f64_1d), onp.Array1D[np.float64])
assert_type(morphological_gradient(_f64_2d), onp.Array2D[np.float64])
assert_type(morphological_gradient(_f64_nd), onp.ArrayND[np.float64])
assert_type(morphological_gradient(_py_i_2d), onp.ArrayND[np.int_])
assert_type(morphological_gradient(_py_f_2d), onp.ArrayND[np.float64])
assert_type(morphological_gradient(_py_f64_2d), onp.ArrayND[Any])
assert_type(morphological_gradient(_py_b_2d, output=_f64_2d), onp.Array2D[np.float64])
assert_type(morphological_gradient(_py_i_2d, output=_f64_2d), onp.Array2D[np.float64])
assert_type(morphological_gradient(_py_f_2d, output=_f64_2d), onp.Array2D[np.float64])
assert_type(morphological_gradient(_f64_2d, footprint=_f64_2d, structure=_f64_2d), onp.Array2D[np.float64])
assert_type(morphological_gradient(_f64_2d, size=3), onp.Array2D[np.float64])
assert_type(morphological_gradient(xp.eye(3), 2), Array)

# morphological_laplace (same as above)
assert_type(morphological_laplace(_f64_1d), onp.Array1D[np.float64])
assert_type(morphological_laplace(_f64_2d), onp.Array2D[np.float64])
assert_type(morphological_laplace(_f64_nd), onp.ArrayND[np.float64])
assert_type(morphological_laplace(_py_i_2d), onp.ArrayND[np.int_])
assert_type(morphological_laplace(_py_f_2d), onp.ArrayND[np.float64])
assert_type(morphological_laplace(_py_f64_2d), onp.ArrayND[Any])
assert_type(morphological_laplace(_py_b_2d, output=_f64_2d), onp.Array2D[np.float64])
assert_type(morphological_laplace(_py_i_2d, output=_f64_2d), onp.Array2D[np.float64])
assert_type(morphological_laplace(_py_f_2d, output=_f64_2d), onp.Array2D[np.float64])
assert_type(morphological_laplace(_f64_2d, footprint=_f64_2d, structure=_f64_2d), onp.Array2D[np.float64])
assert_type(morphological_laplace(_f64_2d, size=3), onp.Array2D[np.float64])
assert_type(morphological_laplace(xp.eye(3), 2), Array)

# white_tophat (same as above)
assert_type(white_tophat(_bool_1d), onp.Array1D[np.bool])
assert_type(white_tophat(_bool_2d), onp.Array2D[np.bool])
assert_type(white_tophat(_bool_nd), onp.ArrayND[np.bool])
assert_type(white_tophat(_f64_1d), onp.Array1D[np.float64])
assert_type(white_tophat(_f64_2d), onp.Array2D[np.float64])
assert_type(white_tophat(_f64_nd), onp.ArrayND[np.float64])
assert_type(white_tophat(_py_b_2d), onp.ArrayND[np.bool])
assert_type(white_tophat(_py_i_2d), onp.ArrayND[np.int_])
assert_type(white_tophat(_py_f_2d), onp.ArrayND[np.float64])
assert_type(white_tophat(_py_f64_2d), onp.ArrayND[Any])
assert_type(white_tophat(_py_b_2d, output=_f64_2d), onp.Array2D[np.float64])
assert_type(white_tophat(_py_i_2d, output=_f64_2d), onp.Array2D[np.float64])
assert_type(white_tophat(_py_f_2d, output=_f64_2d), onp.Array2D[np.float64])
assert_type(white_tophat(_f64_2d, footprint=_f64_2d, structure=_f64_2d), onp.Array2D[np.float64])
assert_type(white_tophat(_f64_2d, size=3), onp.Array2D[np.float64])
assert_type(white_tophat(xp.eye(3), 2), Array)

# black_tophat (same as above)
assert_type(black_tophat(_bool_1d), onp.Array1D[np.bool])
assert_type(black_tophat(_bool_2d), onp.Array2D[np.bool])
assert_type(black_tophat(_bool_nd), onp.ArrayND[np.bool])
assert_type(black_tophat(_f64_1d), onp.Array1D[np.float64])
assert_type(black_tophat(_f64_2d), onp.Array2D[np.float64])
assert_type(black_tophat(_f64_nd), onp.ArrayND[np.float64])
assert_type(black_tophat(_py_b_2d), onp.ArrayND[np.bool])
assert_type(black_tophat(_py_i_2d), onp.ArrayND[np.int_])
assert_type(black_tophat(_py_f_2d), onp.ArrayND[np.float64])
assert_type(black_tophat(_py_f64_2d), onp.ArrayND[Any])
assert_type(black_tophat(_py_b_2d, output=_f64_2d), onp.Array2D[np.float64])
assert_type(black_tophat(_py_i_2d, output=_f64_2d), onp.Array2D[np.float64])
assert_type(black_tophat(_py_f_2d, output=_f64_2d), onp.Array2D[np.float64])
assert_type(black_tophat(_f64_2d, footprint=_f64_2d, structure=_f64_2d), onp.Array2D[np.float64])
assert_type(black_tophat(_f64_2d, size=3), onp.Array2D[np.float64])
assert_type(black_tophat(xp.eye(3), 2), Array)

# distance_transform_bf
assert_type(distance_transform_bf(_f64_2d), onp.ArrayND[np.float64])
assert_type(distance_transform_bf(_f64_2d, distances=_f64_2d), None)
assert_type(distance_transform_bf(_f64_2d, return_distances=False, return_indices=True), onp.ArrayND[np.int32])
assert_type(distance_transform_bf(_f64_2d, distances=_f64_2d, return_indices=True), onp.ArrayND[np.int32])
assert_type(distance_transform_bf(_f64_2d, return_indices=True), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.int32]])
assert_type(distance_transform_bf(_f64_2d, return_indices=1), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.int32]])
assert_type(distance_transform_bf(_f64_2d, return_distances=0, return_indices=True), onp.ArrayND[np.int32])
assert_type(distance_transform_bf(_f64_2d, "taxicab"), onp.ArrayND[np.uint32])
assert_type(distance_transform_bf(_f64_2d, "taxicab", distances=_u32_2d), None)
assert_type(distance_transform_bf(_f64_2d, "taxicab", return_distances=False, return_indices=True), onp.ArrayND[np.int32])
assert_type(distance_transform_bf(_f64_2d, "taxicab", distances=_u32_2d, return_indices=True), onp.ArrayND[np.int32])
assert_type(distance_transform_bf(_f64_2d, "taxicab", return_indices=True), tuple[onp.ArrayND[np.uint32], onp.ArrayND[np.int32]])
assert_type(distance_transform_bf(_f64_2d, return_indices=True, indices=_i32_nd), onp.ArrayND[np.float64])
assert_type(distance_transform_bf(_f64_2d, "taxicab", return_indices=True, indices=_i32_nd), onp.ArrayND[np.uint32])
assert_type(distance_transform_bf(_f64_2d, return_indices=True, indices=_i32_nd, distances=_f64_2d), None)
assert_type(distance_transform_bf(_f64_2d, return_distances=False, return_indices=True, indices=_i32_nd), None)
assert_type(distance_transform_bf(xp.eye(3)), Array)
assert_type(distance_transform_bf(xp.eye(3), return_indices=True), tuple[Array, Array])
assert_type(distance_transform_bf(xp.eye(3), return_distances=False, return_indices=True), Array)

# distance_transform_cdt
assert_type(distance_transform_cdt(_f64_2d), onp.Array2D[np.int32])
assert_type(distance_transform_cdt(_f64_nd), onp.ArrayND[np.int32])
assert_type(distance_transform_cdt(_py_f_2d), onp.ArrayND[np.int32])
assert_type(distance_transform_cdt(_f64_2d, distances=_i32_2d), None)
assert_type(distance_transform_cdt(_f64_2d, return_distances=False, return_indices=True), onp.ArrayND[np.int32])
assert_type(distance_transform_cdt(_f64_2d, distances=_i32_2d, return_indices=True), onp.ArrayND[np.int32])
assert_type(distance_transform_cdt(_f64_2d, return_indices=True), tuple[onp.ArrayND[np.int32], onp.ArrayND[np.int32]])
assert_type(distance_transform_cdt(_f64_2d, return_indices=1), tuple[onp.ArrayND[np.int32], onp.ArrayND[np.int32]])
assert_type(distance_transform_cdt(_f64_2d, return_distances=0, return_indices=True), onp.ArrayND[np.int32])
assert_type(distance_transform_cdt(_f64_2d, return_indices=True, indices=_i32_nd), onp.ArrayND[np.int32])
assert_type(distance_transform_cdt(_f64_2d, return_indices=True, indices=_i32_nd, distances=_i32_2d), None)
assert_type(distance_transform_cdt(_f64_2d, return_distances=False, return_indices=True, indices=_i32_nd), None)
assert_type(distance_transform_cdt(xp.eye(3)), Array)
assert_type(distance_transform_cdt(xp.eye(3), return_indices=True), tuple[Array, Array])
assert_type(distance_transform_cdt(xp.eye(3), return_distances=False, return_indices=True), Array)

# distance_transform_edt
assert_type(distance_transform_edt(_f64_2d), onp.Array2D[np.float64])
assert_type(distance_transform_edt(_f64_nd), onp.ArrayND[np.float64])
assert_type(distance_transform_edt(_py_f_2d), onp.ArrayND[np.float64])
assert_type(distance_transform_edt(_f64_2d, distances=_f64_2d), None)
assert_type(distance_transform_edt(_f64_2d, return_distances=False, return_indices=True), onp.ArrayND[np.int32])
assert_type(distance_transform_edt(_f64_2d, distances=_f64_2d, return_indices=True), onp.ArrayND[np.int32])
assert_type(distance_transform_edt(_f64_2d, return_indices=True), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.int32]])
assert_type(distance_transform_edt(_f64_2d, return_indices=1), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.int32]])
assert_type(distance_transform_edt(_f64_2d, return_distances=0, return_indices=True), onp.ArrayND[np.int32])
assert_type(distance_transform_edt(_f64_2d, return_indices=True, indices=_i32_nd), onp.ArrayND[np.float64])
assert_type(distance_transform_edt(_f64_2d, return_indices=True, indices=_i32_nd, distances=_f64_2d), None)
assert_type(distance_transform_edt(_f64_2d, return_distances=False, return_indices=True, indices=_i32_nd), None)
assert_type(distance_transform_edt(xp.eye(3)), Array)
assert_type(distance_transform_edt(xp.eye(3), return_indices=True), tuple[Array, Array])
assert_type(distance_transform_edt(xp.eye(3), return_distances=False, return_indices=True), Array)
