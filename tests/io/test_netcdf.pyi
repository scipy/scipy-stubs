import gzip
from typing import Any, assert_type

import numpy as np
import optype.numpy as onp

from scipy.io import netcdf_file, netcdf_variable

###

_py_f_1d: list[float]

_gzip_file: gzip.GzipFile
_file: netcdf_file

_var_0d_i64: netcdf_variable[tuple[()], np.int64]
_var_1d_i64: netcdf_variable[tuple[()], np.int64]
_var_0d_f32: netcdf_variable[tuple[()], np.float32]
_var_1d_f32: netcdf_variable[tuple[()], np.float32]

_i64: np.int64
_i64_1d: onp.Array1D[np.int64]

###

assert_type(netcdf_file(_gzip_file), netcdf_file)
assert_type(_file.filename, str | Any)
assert_type(_file.version_byte, int | Any)
assert_type(_file.createDimension("time", 10), None)
assert_type(_file.createDimension("time", _i64), None)
assert_type(_file.dimensions["time"], int | Any | None)
assert_type(_file.createVariable("temperature", np.float32, ("time",)), netcdf_variable[tuple[Any, ...], np.float32])
assert_type(_file.history, Any)

assert_type(_var_1d_i64[...], onp.ArrayND[np.int64] | Any)
assert_type(_var_1d_i64[_i64_1d], onp.ArrayND[np.int64] | Any)

assert_type(_var_0d_i64.getValue(), int)
assert_type(_var_1d_i64.getValue(), int)
assert_type(_var_0d_f32.getValue(), float)
assert_type(_var_1d_f32.getValue(), float)
assert_type(_var_1d_f32.units, Any)

_var_1d_f32[0] = -9999
_var_1d_f32[:] = _py_f_1d
