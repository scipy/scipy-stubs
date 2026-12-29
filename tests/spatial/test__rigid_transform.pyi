# type-tests for `spatial/transform/_rigid_transform.pyi`

from typing import Any, assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
from array_api_strict._array_object import Array
from optype.test import assert_subtype

from scipy.spatial.transform import RigidTransform, Rotation

###

_tf_0d: RigidTransform[tuple[()]]
_tf_1d: RigidTransform[tuple[int]]
_tf_2d: RigidTransform[tuple[int, int]]
_tf_nd: RigidTransform
_tf_xp: RigidTransform[tuple[Any, ...], Array]
_tf_0d_xp: RigidTransform[tuple[()], Array]
_tf_1d_xp: RigidTransform[tuple[int], Array]

_rot_0d: Rotation[tuple[()]]
_rot_1d: Rotation[tuple[int]]
_rot_2d: Rotation[tuple[int, int]]
_rot_nd: Rotation[tuple[Any, ...]]
_rot_xp: Rotation[tuple[Any, ...], Array]
_rot_1d_xp: Rotation[tuple[int], Array]

_i64: np.int64
_i64_2d: onp.Array2D[np.int64]
_f64_1d: onp.Array1D[np.float64]
_f64_2d: onp.Array2D[np.float64]
_f64_3d: onp.Array3D[np.float64]
_f64_nd: onp.ArrayND[np.float64]

# __init__
assert_type(RigidTransform(_f64_2d), RigidTransform[tuple[()]])
assert_type(RigidTransform(_f64_3d), RigidTransform[tuple[int]])
assert_type(RigidTransform(_f64_nd), RigidTransform[tuple[Any, ...]])
assert_type(RigidTransform(xp.eye(4)), RigidTransform[tuple[Any, ...], Array])

# __len__
assert_type(len(_tf_1d), int)
assert_type(len(_tf_2d), int)
assert_type(len(_tf_nd), int)

# __mul__
assert_type(_tf_0d * _tf_0d, RigidTransform[tuple[()]])
assert_type(_tf_0d * _tf_1d, RigidTransform[tuple[int]])
assert_type(_tf_0d * _tf_2d, RigidTransform[tuple[int, int]])
assert_type(_tf_1d * _tf_0d, RigidTransform[tuple[int]])
assert_type(_tf_1d * _tf_1d, RigidTransform[tuple[int]])
assert_type(_tf_1d * _tf_2d, RigidTransform)
assert_type(_tf_2d * _tf_1d, RigidTransform)
assert_type(_tf_2d * _tf_2d, RigidTransform)
assert_type(_tf_nd * _tf_nd, RigidTransform)
assert_type(_rot_0d * _tf_1d, RigidTransform[tuple[int]])
assert_type(_rot_1d * _tf_0d, RigidTransform[tuple[int]])
assert_type(_rot_1d * _tf_1d, RigidTransform[tuple[int]])
assert_type(_rot_2d * _tf_1d, RigidTransform)
assert_type(_tf_xp * _tf_xp, RigidTransform[tuple[Any, ...], Array])
assert_type(_tf_xp * _rot_xp, RigidTransform[tuple[Any, ...], Array])
assert_type(_rot_xp * _tf_xp, RigidTransform[tuple[Any, ...], Array])
assert_type(_tf_0d_xp * _tf_1d_xp, RigidTransform[tuple[int], Array])
assert_type(_tf_1d_xp * _tf_1d_xp, RigidTransform[tuple[int], Array])
assert_type(_rot_1d_xp * _tf_0d_xp, RigidTransform[tuple[int], Array])
assert_type(_rot_1d_xp * _tf_1d_xp, RigidTransform[tuple[int], Array])

# __pow__
assert_type(_tf_0d**2, RigidTransform[tuple[()]])
assert_type(_tf_1d**2, RigidTransform[tuple[int]])
assert_type(_tf_nd**2, RigidTransform)
assert_type(_tf_xp**2, RigidTransform[tuple[Any, ...], Array])

# __getitem__
assert_type(_tf_1d[0], RigidTransform[tuple[()]])
assert_type(_tf_2d[0], RigidTransform[tuple[int]])
assert_type(_tf_nd[0], RigidTransform)
assert_type(_tf_1d[:1], RigidTransform[tuple[int]])
assert_type(_tf_2d[:1], RigidTransform[tuple[int, int]])
assert_type(_tf_nd[:1], RigidTransform)
assert_type(_tf_1d[None], RigidTransform)
assert_type(_tf_nd[None], RigidTransform)
assert_type(_tf_1d[[[0, 1], [1, 0]]], RigidTransform)
assert_type(RigidTransform.from_translation(xp.eye(3))[0], RigidTransform[tuple[Any, ...], Array])
assert_type(_tf_1d_xp[0], RigidTransform[tuple[()], Array])
assert_type(_tf_xp[xp.arange(2)], RigidTransform[tuple[Any, ...], Array])

# __setitem__
_tf_1d[...] = _tf_0d
_tf_1d[None] = _tf_0d
_tf_1d[_i64_2d] = _tf_0d
_tf_xp[0] = _tf_xp.mean()

# __iter__
assert_type(next(iter(_tf_1d)), RigidTransform[tuple[()]])
assert_type(next(iter(_tf_2d)), RigidTransform[tuple[int]])
assert_type(next(iter(_tf_nd)), RigidTransform)
assert_type(next(iter(_tf_1d_xp)), RigidTransform[tuple[()], Array])
assert_type(next(iter(_tf_xp)), RigidTransform[tuple[Any, ...], Array])

# rotation
assert_type(_tf_0d.rotation, Rotation[tuple[()]])
assert_type(_tf_1d.rotation, Rotation[tuple[int]])
assert_type(_tf_nd.rotation, Rotation)
assert_type(_tf_xp.rotation, Rotation[tuple[Any, ...], Array])

# translation
assert_type(_tf_0d.translation, onp.Array1D[np.float64])
assert_type(_tf_1d.translation, onp.Array2D[np.float64])
assert_type(_tf_nd.translation, onp.ArrayND[np.float64])
assert_type(_tf_xp.translation, Array)

# single
assert_type(_tf_0d.single, bool)
assert_type(_tf_1d.single, bool)
assert_type(_tf_nd.single, bool)

# shape
assert_type(_tf_0d.shape, tuple[()])
assert_type(_tf_1d.shape, tuple[int])
assert_type(_tf_nd.shape, tuple[Any, ...])

# from_matrix
assert_type(RigidTransform.from_matrix(_f64_2d), RigidTransform[tuple[()]])
assert_type(RigidTransform.from_matrix(_f64_3d), RigidTransform[tuple[int]])
assert_type(RigidTransform.from_matrix(_f64_nd), RigidTransform)
assert_type(RigidTransform.from_matrix(xp.eye(4)), RigidTransform[tuple[Any, ...], Array])

# from_rotation
assert_type(RigidTransform.from_rotation(_rot_0d), RigidTransform[tuple[()]])
assert_type(RigidTransform.from_rotation(_rot_1d), RigidTransform[tuple[int]])
assert_type(RigidTransform.from_rotation(_rot_nd), RigidTransform)
assert_type(RigidTransform.from_rotation(_rot_xp), RigidTransform[tuple[Any, ...], Array])

# from_translation
assert_type(RigidTransform.from_translation(_f64_1d), RigidTransform[tuple[()]])
assert_type(RigidTransform.from_translation(_f64_2d), RigidTransform[tuple[int]])
assert_type(RigidTransform.from_translation(_f64_nd), RigidTransform)
assert_type(RigidTransform.from_translation(xp.ones(3)), RigidTransform[tuple[Any, ...], Array])

# from_components
assert_type(RigidTransform.from_components(_f64_1d, _rot_0d), RigidTransform[tuple[()]])
assert_type(RigidTransform.from_components(_f64_1d, _rot_1d), RigidTransform[tuple[int]])
assert_type(RigidTransform.from_components(_f64_1d, _rot_nd), RigidTransform)
assert_type(RigidTransform.from_components(_f64_2d, _rot_0d), RigidTransform[tuple[int]])
assert_type(RigidTransform.from_components(_f64_2d, _rot_1d), RigidTransform[tuple[int]])
assert_type(RigidTransform.from_components(_f64_2d, _rot_2d), RigidTransform)
assert_subtype[RigidTransform](RigidTransform.from_components(_f64_2d, _rot_nd))
assert_type(RigidTransform.from_components(_f64_nd, _rot_0d), RigidTransform)
assert_type(RigidTransform.from_components(_f64_nd, _rot_1d), RigidTransform)
assert_type(RigidTransform.from_components(_f64_nd, _rot_nd), RigidTransform)
assert_type(RigidTransform.from_components(xp.ones(3), _rot_xp), RigidTransform[tuple[Any, ...], Array])

# from_exp_coords
assert_type(RigidTransform.from_exp_coords(_f64_1d), RigidTransform[tuple[()]])
assert_type(RigidTransform.from_exp_coords(_f64_2d), RigidTransform[tuple[int]])
assert_type(RigidTransform.from_exp_coords(_f64_nd), RigidTransform)
assert_type(RigidTransform.from_exp_coords(xp.ones(6)), RigidTransform[tuple[Any, ...], Array])

# from_dual_quat
assert_type(RigidTransform.from_dual_quat(_f64_1d), RigidTransform[tuple[()]])
assert_type(RigidTransform.from_dual_quat(_f64_2d, scalar_first=True), RigidTransform[tuple[int]])
assert_type(RigidTransform.from_dual_quat(_f64_nd), RigidTransform)
assert_type(RigidTransform.from_dual_quat(xp.ones(8)), RigidTransform[tuple[Any, ...], Array])

# identity
assert_type(RigidTransform.identity(), RigidTransform[tuple[()]])
assert_type(RigidTransform.identity(4), RigidTransform[tuple[int]])
assert_type(RigidTransform.identity(_i64), RigidTransform[tuple[int]])
assert_type(RigidTransform.identity(shape=4), RigidTransform[tuple[int]])

# concatenate
assert_type(RigidTransform.concatenate(_tf_nd), RigidTransform)
assert_type(RigidTransform.concatenate([_tf_0d, _tf_0d]), RigidTransform[tuple[int]])
assert_type(RigidTransform.concatenate([_tf_1d, _tf_1d]), RigidTransform[tuple[int]])
assert_subtype[RigidTransform](RigidTransform.concatenate([_tf_nd, _tf_nd]))
assert_type(RigidTransform.concatenate([_tf_0d, _tf_1d]), RigidTransform[tuple[int]])
assert_type(RigidTransform.concatenate([_tf_xp, _tf_xp]), RigidTransform[tuple[Any, ...], Array])

# inv
assert_type(_tf_0d.inv(), RigidTransform[tuple[()]])
assert_type(_tf_1d.inv(), RigidTransform[tuple[int]])
assert_type(_tf_nd.inv(), RigidTransform)
assert_type(_tf_xp.inv(), RigidTransform[tuple[Any, ...], Array])

# as_matrix
assert_type(_tf_0d.as_matrix(), onp.Array2D[np.float64])
assert_type(_tf_1d.as_matrix(), onp.Array3D[np.float64])
assert_type(_tf_nd.as_matrix(), onp.ArrayND[np.float64])
assert_type(_tf_xp.as_matrix(), Array)

# as_exp_coords
assert_type(_tf_0d.as_exp_coords(), onp.Array1D[np.float64])
assert_type(_tf_1d.as_exp_coords(), onp.Array2D[np.float64])
assert_type(_tf_nd.as_exp_coords(), onp.ArrayND[np.float64])
assert_type(_tf_xp.as_exp_coords(), Array)

# as_dual_quat
assert_type(_tf_0d.as_dual_quat(), onp.Array1D[np.float64])
assert_type(_tf_1d.as_dual_quat(), onp.Array2D[np.float64])
assert_type(_tf_nd.as_dual_quat(), onp.ArrayND[np.float64])
assert_type(_tf_xp.as_dual_quat(), Array)

# as_components
assert_type(_tf_0d.as_components(), tuple[onp.Array1D[np.float64], Rotation[tuple[()]]])
assert_type(_tf_1d.as_components(), tuple[onp.Array2D[np.float64], Rotation[tuple[int]]])
assert_type(_tf_nd.as_components(), tuple[onp.ArrayND[np.float64], Rotation])
assert_type(_tf_xp.as_components(), tuple[Array, Rotation[tuple[Any, ...], Array]])

# mean
assert_type(_tf_0d.mean(), RigidTransform[tuple[()]])
assert_type(_tf_1d.mean(), RigidTransform[tuple[()]])
assert_type(_tf_nd.mean(), RigidTransform[tuple[()]])
assert_type(_tf_nd.mean(axis=0), RigidTransform)
assert_type(_tf_xp.mean(), RigidTransform[tuple[()], Array])

# apply
assert_type(_tf_0d.apply(_f64_1d), onp.Array1D[np.float64])
assert_type(_tf_0d.apply(_f64_2d), onp.Array2D[np.float64])
assert_type(_tf_1d.apply(_f64_2d), onp.Array2D[np.float64])
assert_type(_tf_nd.apply(_f64_nd), onp.ArrayND[np.float64])
assert_type(_tf_0d.apply(_f64_nd), onp.ArrayND[np.float64])
assert_type(_tf_xp.apply(xp.ones(3)), Array)
