from typing import assert_type

import numpy as np
import optype.numpy as onp

from scipy.io import FortranFile

_f32: np.float32
_py_fields: list[tuple[str, str]]
_i32_1d: onp.Array1D[np.int32]
_i32_dtype: np.dtype[np.int32]
_void_dtype: np.dtype[np.void]

###

_f = FortranFile("test.unf", "w")
assert_type(_f, FortranFile)
assert_type(_f.write_record(_i32_1d), None)
assert_type(_f.write_record(_f32, 1.0), None)

_f.read_record()  # type:ignore[call-overload] # pyright:ignore[reportCallIssue] # pyrefly:ignore[no-matching-overload]

assert_type(_f.read_record(np.float32), onp.Array1D[np.float32])
assert_type(_f.read_record(dtype=np.float64), onp.Array1D[np.float64])
assert_type(_f.read_record(_i32_dtype), onp.Array1D[np.int32])
assert_type(_f.read_record(_void_dtype), onp.ArrayND)
assert_type(_f.read_record(dtype=_void_dtype), onp.ArrayND)
assert_type(_f.read_record("<f4"), onp.ArrayND)
assert_type(_f.read_record(dtype="<f4"), onp.ArrayND)
assert_type(_f.read_record(_py_fields), onp.ArrayND)
assert_type(_f.read_record(dtype=_py_fields), onp.ArrayND)
assert_type(_f.read_record(np.float32, np.int32), tuple[onp.Array1D[np.float32], onp.Array1D[np.int32]])
assert_type(_f.read_record(np.float32, dtype=np.int32), tuple[onp.Array1D[np.float32], onp.Array1D[np.int32]])
assert_type(_f.read_record("<f4", "<i4"), tuple[onp.ArrayND, ...])
assert_type(_f.read_record("<f4", "<i4", "<i2"), tuple[onp.ArrayND, ...])
assert_type(_f.read_record("<f4", dtype="<i4"), tuple[onp.ArrayND, ...])
assert_type(_f.read_record(_void_dtype, _i32_dtype), tuple[onp.ArrayND, ...])
assert_type(_f.read_record(np.int32, _py_fields), tuple[onp.ArrayND, ...])
assert_type(_f.read_record(np.int32, dtype=_py_fields), tuple[onp.ArrayND, ...])
assert_type(_f.read_ints(), onp.Array1D[np.int32])
assert_type(_f.read_ints(np.int16), onp.Array1D[np.int16])
assert_type(_f.read_ints("<i2"), onp.Array1D)
assert_type(_f.read_reals(), onp.Array1D[np.float64])
assert_type(_f.read_reals(np.float32), onp.Array1D[np.float32])
assert_type(_f.read_reals("<f4"), onp.Array1D)
assert_type(_f.close(), None)
