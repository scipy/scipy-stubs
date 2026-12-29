# type-tests for `spatial/transform/_rotation.pyi`

from typing import Any, Literal, assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
from array_api_strict._array_object import Array
from optype.test import assert_subtype

from scipy.spatial.transform import Rotation, Slerp

_f32: np.float32
_i64: np.int64

_i64_1d: onp.Array1D[np.int64]
_f64_0d: onp.Array0D[np.float64]
_f64_1d: onp.Array1D[np.float64]
_f64_2d: onp.Array2D[np.float64]
_f64_3d: onp.Array3D[np.float64]
_f64_nd: onp.ArrayND[np.float64]

_1d: tuple[int]
_2d: tuple[int, int]
_3d: tuple[int, int, int]

###
# Rotation

_rot_nd: Rotation
_rot_0d: Rotation[tuple[()]]
_rot_1d: Rotation[tuple[int]]
_rot_2d: Rotation[tuple[int, int]]
_rot_4d: Rotation[tuple[int, int, int, int]]
_rot_xp: Rotation[tuple[Any, ...], Array]

# __init__

assert_type(Rotation(_f64_1d), Rotation[tuple[()]])
assert_type(Rotation(_f64_2d), Rotation[tuple[int]])
assert_type(Rotation(_f64_nd), Rotation[tuple[Any, ...]])
assert_type(Rotation(xp.eye(4)), Rotation[tuple[Any, ...], Array])

# from_*

assert_type(Rotation.from_quat(_f64_1d), Rotation[tuple[()]])
assert_type(Rotation.from_quat(_f64_2d), Rotation[tuple[int]])
assert_type(Rotation.from_quat(_f64_nd), Rotation)
assert_type(Rotation.from_quat(xp.eye(4)), Rotation[tuple[Any, ...], Array])

assert_type(Rotation.from_matrix(_f64_2d), Rotation[tuple[()]])
assert_type(Rotation.from_matrix(_f64_3d), Rotation[tuple[int]])
assert_type(Rotation.from_matrix(xp.eye(3)), Rotation[tuple[Any, ...], Array])

assert_type(Rotation.from_rotvec(_f64_1d), Rotation[tuple[()]])
assert_type(Rotation.from_rotvec(_f64_2d), Rotation[tuple[int]])
assert_type(Rotation.from_rotvec(_f64_nd), Rotation)
assert_type(Rotation.from_rotvec(xp.ones(3)), Rotation[tuple[Any, ...], Array])

assert_type(Rotation.from_mrp(_f64_1d), Rotation[tuple[()]])
assert_type(Rotation.from_mrp(_f64_2d), Rotation[tuple[int]])
assert_type(Rotation.from_mrp(_f64_nd), Rotation)
assert_type(Rotation.from_mrp(xp.ones(3)), Rotation[tuple[Any, ...], Array])

assert_type(Rotation.from_euler("xyz", 0.0), Rotation[tuple[()]])
assert_type(Rotation.from_euler("xyz", _f64_1d), Rotation[tuple[()]])
assert_type(Rotation.from_euler("xyz", _f64_2d), Rotation[tuple[int]])
assert_type(Rotation.from_euler("xyz", _f64_3d), Rotation[tuple[int, int]])
assert_type(Rotation.from_euler("xyz", _f64_nd), Rotation)
assert_type(Rotation.from_euler("xyz", xp.ones(3)), Rotation[tuple[Any, ...], Array])

assert_type(Rotation.from_davenport(_f64_1d, "extrinsic", 0.0), Rotation[tuple[()]])
assert_type(Rotation.from_davenport(_f64_2d, "intrinsic", _f64_1d), Rotation[tuple[()]])
assert_type(Rotation.from_davenport(_f64_2d, "intrinsic", _f64_2d), Rotation[tuple[int]])
assert_type(Rotation.from_davenport(_f64_2d, "intrinsic", _f64_3d), Rotation[tuple[int, int]])
assert_type(Rotation.from_davenport(_f64_2d, "intrinsic", _f64_nd), Rotation)
assert_type(Rotation.from_davenport(_f64_nd, "intrinsic", _f64_1d), Rotation)
assert_type(Rotation.from_davenport(_f64_3d, "intrinsic", _f64_1d), Rotation)
assert_type(Rotation.from_davenport(_f64_3d, "intrinsic", 0.0), Rotation)
assert_type(Rotation.from_davenport(_f64_nd, "intrinsic", 0.0), Rotation)
assert_type(Rotation.from_davenport(xp.eye(3), "intrinsic", xp.ones(3)), Rotation[tuple[Any, ...], Array])

# identity

assert_type(Rotation.identity(), Rotation[tuple[()]])
assert_type(Rotation.identity(4), Rotation[tuple[int]])
assert_type(Rotation.identity(_i64), Rotation[tuple[int]])
assert_type(Rotation.identity(shape=_1d), Rotation[tuple[int]])
assert_type(Rotation.identity(shape=_2d), Rotation[tuple[int, int]])
assert_type(Rotation.identity(shape=_3d), Rotation[tuple[int, int, int]])
assert_type(Rotation.identity(shape=3), Rotation[tuple[int]])

# random

assert_type(Rotation.random(), Rotation[tuple[()]])
assert_type(Rotation.random(4), Rotation[tuple[int]])
assert_type(Rotation.random(_i64), Rotation[tuple[int]])
assert_type(Rotation.random(shape=_1d), Rotation[tuple[int]])
assert_type(Rotation.random(shape=_2d), Rotation[tuple[int, int]])
assert_type(Rotation.random(shape=_3d), Rotation[tuple[int, int, int]])
assert_type(Rotation.random(4, random_state=0), Rotation)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

# concatenate

assert_type(Rotation.concatenate(_rot_nd), Rotation)
assert_type(Rotation.concatenate([_rot_0d, _rot_0d]), Rotation[tuple[int]])
assert_type(Rotation.concatenate([_rot_1d, _rot_1d]), Rotation[tuple[int]])
assert_subtype[Rotation](Rotation.concatenate([_rot_nd, _rot_nd]))
assert_type(Rotation.concatenate([_rot_0d, _rot_1d]), Rotation[tuple[int]])
assert_type(Rotation.concatenate([_rot_xp, _rot_xp]), Rotation[tuple[Any, ...], Array])

# create_group

assert_type(Rotation.create_group("I"), Rotation[tuple[int]])
assert_type(Rotation.create_group("D4", "X"), Rotation[tuple[int]])
assert_type(Rotation.create_group("I", "z"), Rotation[tuple[int]])

# properties

assert_type(_rot_nd.single, bool)
assert_type(_rot_nd.shape, tuple[Any, ...])

# dunders

assert_type(_rot_nd.__bool__(), Literal[True])  # ruff: ignore[unnecessary-dunder-call]
assert_type(len(_rot_nd), int)
assert_type(_rot_nd * _rot_nd, Rotation)
assert_type(_rot_1d * _rot_0d, Rotation[tuple[int]])
assert_type(_rot_0d * _rot_2d, Rotation[tuple[int, int]])
assert_type(_rot_1d * _rot_1d, Rotation[tuple[int]])
assert_type(_rot_nd * _rot_1d, Rotation)
assert_type(_rot_xp * _rot_xp, Rotation[tuple[Any, ...], Array])
assert_type(_rot_xp.mean() * _rot_xp.mean(), Rotation[tuple[()], Array])
assert_type(_rot_nd**2.0, Rotation)
assert_type(_rot_1d**_f64_0d, Rotation[tuple[int]])
assert_type(_rot_xp**2.0, Rotation[tuple[Any, ...], Array])
assert_type(_rot_1d[0], Rotation[tuple[()]])
assert_type(_rot_2d[0], Rotation)
assert_type(_rot_nd[0], Rotation)
assert_type(_rot_nd[0:2], Rotation)
assert_type(_rot_1d[None], Rotation)
assert_type(Rotation.from_quat(xp.eye(4))[0], Rotation[tuple[Any, ...], Array])
_rot_1d[_i64_1d] = _rot_0d
assert_type(next(iter(_rot_1d)), Rotation[tuple[()]])
assert_type(next(iter(_rot_2d)), Rotation)
assert_type(next(iter(_rot_nd)), Rotation)
assert_type(next(iter(_rot_xp)), Rotation[tuple[Any, ...], Array])

# inv

assert_type(_rot_0d.inv(), Rotation[tuple[()]])
assert_type(_rot_1d.inv(), Rotation[tuple[int]])
assert_type(_rot_nd.inv(), Rotation)

# as_quat

assert_type(_rot_0d.as_quat(), onp.Array1D[np.float64])
assert_type(_rot_1d.as_quat(), onp.Array2D[np.float64])
assert_type(_rot_nd.as_quat(), onp.ArrayND[np.float64])
assert_type(_rot_xp.as_quat(), Array)

# as_matrix

assert_type(_rot_0d.as_matrix(), onp.Array2D[np.float64])
assert_type(_rot_1d.as_matrix(), onp.Array3D[np.float64])
assert_type(_rot_nd.as_matrix(), onp.ArrayND[np.float64])
assert_type(_rot_xp.as_matrix(), Array)

# as_rotvec

assert_type(_rot_0d.as_rotvec(), onp.Array1D[np.float64])
assert_type(_rot_1d.as_rotvec(), onp.Array2D[np.float64])
assert_type(_rot_nd.as_rotvec(), onp.ArrayND[np.float64])
assert_type(_rot_xp.as_rotvec(), Array)

# as_mrp

assert_type(_rot_0d.as_mrp(), onp.Array1D[np.float64])
assert_type(_rot_1d.as_mrp(), onp.Array2D[np.float64])
assert_type(_rot_nd.as_mrp(), onp.ArrayND[np.float64])
assert_type(_rot_xp.as_mrp(), Array)

# as_euler

assert_type(_rot_0d.as_euler("xyz"), onp.Array1D[np.float64])
assert_type(_rot_1d.as_euler("xyz"), onp.Array2D[np.float64])
assert_type(_rot_nd.as_euler("xyz"), onp.ArrayND[np.float64])
assert_type(_rot_xp.as_euler("xyz"), Array)

# mean

assert_type(_rot_nd.mean(), Rotation[tuple[()]])
assert_type(_rot_nd.mean(axis=0), Rotation)
assert_type(_rot_xp.mean(), Rotation[tuple[()], Array])

# magnitude

assert_type(_rot_0d.magnitude(), np.float64)
assert_type(_rot_1d.magnitude(), onp.Array1D[np.float64])
assert_type(_rot_2d.magnitude(), onp.Array2D[np.float64])
assert_type(_rot_nd.magnitude(), onp.ArrayND[np.float64] | Any)
assert_type(_rot_xp.magnitude(), Array)

# apply

assert_type(_rot_0d.apply(_f64_1d), onp.Array1D[np.float64])
assert_type(_rot_0d.apply(_f64_2d), onp.Array2D[np.float64])
assert_type(_rot_1d.apply(_f64_2d), onp.Array2D[np.float64])
assert_type(_rot_nd.apply(_f64_nd), onp.ArrayND[np.float64])
assert_type(_rot_0d.apply(_f64_nd), onp.ArrayND[np.float64])
assert_type(_rot_xp.apply(xp.ones(3)), Array)

# approx_equal

assert_type(_rot_0d.approx_equal(_rot_0d), np.bool)
assert_type(_rot_1d.approx_equal(_rot_1d), onp.ArrayND[np.bool])
assert_type(_rot_4d.approx_equal(_rot_4d), onp.ArrayND[np.bool])
# pyrefly:ignore[assert-type]  # https://github.com/facebook/pyrefly/issues/4910
assert_type(_rot_nd.approx_equal(_rot_nd), onp.ArrayND[np.bool] | Any)
assert_type(_rot_nd.approx_equal(_rot_0d), onp.ArrayND[np.bool] | Any)
# pyrefly:ignore[assert-type]  # https://github.com/facebook/pyrefly/issues/4910
assert_type(_rot_0d.approx_equal(_rot_nd), onp.ArrayND[np.bool] | Any)
assert_type(_rot_0d.approx_equal(_rot_0d, atol=_f32), np.bool)
assert_type(_rot_xp.approx_equal(_rot_xp), Array)

# as_* with known shapes

assert_type(_rot_0d.as_davenport(_f64_1d, "extrinsic"), onp.Array1D[np.float64])

assert_type(_rot_1d.as_davenport(_f64_1d, "extrinsic"), onp.Array2D[np.float64])
assert_type(_rot_xp.as_davenport(xp.eye(3), "extrinsic"), Array)

# reduce

assert_type(_rot_nd.reduce(), Rotation)
assert_type(_rot_nd.reduce(left=_rot_nd), Rotation)

assert_type(_rot_nd.reduce(return_indices=True), tuple[Rotation, None, None])
assert_type(_rot_nd.reduce(None, None, True), tuple[Rotation, None, None])
assert_type(_rot_nd.reduce(left=_rot_nd, return_indices=True), tuple[Rotation, onp.Array1D[np.intp], None])
assert_type(_rot_nd.reduce(right=_rot_nd, return_indices=True), tuple[Rotation, None, onp.Array1D[np.intp]])
assert_type(_rot_nd.reduce(_rot_nd, _rot_nd, True), tuple[Rotation, onp.Array1D[np.intp], onp.Array1D[np.intp]])
assert_type(_rot_nd.reduce(_rot_nd, _rot_nd, return_indices=True), tuple[Rotation, onp.Array1D[np.intp], onp.Array1D[np.intp]])
assert_type(_rot_1d.reduce(_rot_1d, None, True), tuple[Rotation[tuple[int]], onp.Array1D[np.intp], None])
assert_type(_rot_1d.reduce(None, _rot_1d, True), tuple[Rotation[tuple[int]], None, onp.Array1D[np.intp]])
assert_type(_rot_xp.reduce(_rot_xp, _rot_xp, True), tuple[Rotation[tuple[Any, ...], Array], Array, Array])
assert_type(_rot_xp.reduce(_rot_xp, return_indices=True), tuple[Rotation[tuple[Any, ...], Array], Array, None])
assert_type(_rot_xp.reduce(right=_rot_xp, return_indices=True), tuple[Rotation[tuple[Any, ...], Array], None, Array])

# align_vectors

_aligned = Rotation.align_vectors(_f64_2d, _f64_2d)
assert_type(_aligned[0], Rotation[tuple[()]])
assert_type(_aligned[1], np.float64)

_aligned_sens = Rotation.align_vectors(_f64_2d, _f64_2d, return_sensitivity=True)
assert_type(_aligned_sens[0], Rotation[tuple[()]])
assert_type(_aligned_sens[1], np.float64)
assert_type(_aligned_sens[2], onp.Array2D[np.float64])
assert_type(Rotation.align_vectors(_f64_2d, _f64_2d, _f64_1d, True)[1], np.float64)

assert_type(Rotation.align_vectors(xp.eye(3), xp.eye(3)), tuple[Rotation[tuple[()], Array], Array])
assert_type(
    Rotation.align_vectors(xp.eye(3), xp.eye(3), return_sensitivity=True), tuple[Rotation[tuple[()], Array], Array, Array]
)
assert_type(Rotation.align_vectors(xp.eye(3), xp.eye(3), None, True), tuple[Rotation[tuple[()], Array], Array, Array])

###
# Slerp

_slerp: Slerp

# __init__

assert_type(Slerp(_f64_1d, _rot_1d), Slerp)
assert_type(Slerp(_f64_1d, _rot_nd), Slerp)
assert_type(Slerp(xp.arange(4.0), _rot_xp), Slerp[Array])

# __call__

assert_type(_slerp(2), Rotation[tuple[()]])
assert_type(_slerp(_f64_1d), Rotation[tuple[int]])
assert_type(Slerp(xp.arange(4.0), _rot_xp)(xp.ones(2)), Rotation[tuple[Any, ...], Array])

# properties

assert_type(_slerp.times, onp.Array1D[np.float64])
assert_type(Slerp(xp.arange(4.0), _rot_xp).times, Array)
assert_type(_slerp.timedelta, onp.Array1D[np.float64])
assert_type(Slerp(xp.arange(4.0), _rot_xp).timedelta, Array)
assert_type(_slerp.rotations, Rotation[tuple[int]])
assert_type(Slerp(xp.arange(4.0), _rot_xp).rotations, Rotation[tuple[int], Array])
assert_type(_slerp.rotvecs, onp.Array2D[np.float64])
assert_type(Slerp(xp.arange(4.0), _rot_xp).rotvecs, Array)
