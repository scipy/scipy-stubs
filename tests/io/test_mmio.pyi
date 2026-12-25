import io
from _typeshed import SupportsRead
from typing import Any, Literal, assert_type

import numpy as np
import optype.numpy as onp

from scipy.io import mminfo, mmread, mmwrite
from scipy.io._typing import FileLike
from scipy.sparse import coo_array, coo_matrix

###

_str_io: io.StringIO
_str_file: FileLike[str]
_bytes_reader: SupportsRead[bytes]

_arr_f64_2d: onp.Array2D[np.float64]
_arr_u64_2d: onp.Array2D[np.uint64]
_coo_f64_2d: coo_array[np.float64] | coo_matrix[np.float64]

###

# mminfo
assert_type(
    mminfo(_str_io),
    tuple[
        int,
        int,
        int,
        Literal["coordinate", "array"],
        Literal["real", "complex", "pattern", "integer", "unsigned-integer"],
        Literal["general", "symmetric", "skew-symmetric", "hermitian"],
    ],
)

# mmread
assert_type(mmread("file.mtx"), coo_matrix | Any)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(mmread(_str_io, spmatrix=True), coo_matrix | Any)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(mmread(_str_io, spmatrix=False), coo_array[Any, tuple[int, int]] | Any)
assert_type(mmread(_bytes_reader, spmatrix=False), coo_array[Any, tuple[int, int]] | Any)
mmread(_str_file, spmatrix=False)  # type: ignore[call-overload]  # pyright: ignore[reportArgumentType, reportCallIssue]  # pyrefly: ignore[no-matching-overload]

# mmwrite
assert_type(mmwrite("file_out.mtx", _arr_f64_2d), None)
assert_type(mmwrite("file_out.mtx", _coo_f64_2d), None)
assert_type(mmwrite("file_out.mtx", _arr_u64_2d, field="unsigned-integer"), None)
assert_type(mmwrite("file_out.mtx", _arr_f64_2d, field=mminfo("file.mtx")[4]), None)
