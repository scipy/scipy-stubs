import io
from pathlib import Path
from typing import Any, assert_type

import numpy as np
import optype.numpy as onp

from ._types import (
    _bsr_arr,
    _bsr_mat,
    _coo_arr,
    _coo_mat,
    _csc_arr,
    _csc_mat,
    _csr_arr,
    _csr_mat,
    _dia_arr,
    _dia_mat,
    _dok_arr,
    _dok_mat,
    _lil_arr,
    _lil_mat,
)
from scipy import sparse

type _NpzArray2D = sparse.bsr_array[Any] | sparse.csc_array[Any] | sparse.dia_array[Any]
type _NpzMatrix = (
    sparse.bsr_matrix[Any] | sparse.coo_matrix[Any] | sparse.csc_matrix[Any] | sparse.csr_matrix[Any] | sparse.dia_matrix[Any]
)
type _LoadNpzResult = _NpzArray2D | sparse.coo_array[Any] | sparse.csr_array[Any, tuple[Any, ...]] | _NpzMatrix

_npz_arr_2d: _NpzArray2D
_npz_mat: _NpzMatrix

###
# save_npz

assert_type(sparse.save_npz("", _bsr_mat), None)
assert_type(sparse.save_npz("", _coo_mat), None)
assert_type(sparse.save_npz("", _csc_mat), None)
assert_type(sparse.save_npz("", _csr_mat), None)
assert_type(sparse.save_npz("", _dia_mat), None)
# pyrefly: ignore [bad-argument-type]
sparse.save_npz("", _dok_mat)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]
# pyrefly: ignore [bad-argument-type]
sparse.save_npz("", _lil_mat)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]

assert_type(sparse.save_npz("", _bsr_arr), None)
assert_type(sparse.save_npz("", _coo_arr), None)
assert_type(sparse.save_npz("", _csc_arr), None)
assert_type(sparse.save_npz("", _csr_arr), None)
assert_type(sparse.save_npz("", _dia_arr), None)
# pyrefly: ignore [bad-argument-type]
sparse.save_npz("", _dok_arr)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]
# pyrefly: ignore [bad-argument-type]
sparse.save_npz("", _lil_arr)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]

# pyrefly: ignore [bad-argument-type]
sparse.save_npz(b"", _coo_arr)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]
assert_type(sparse.save_npz(Path(), _coo_arr), None)
assert_type(sparse.save_npz(io.BytesIO(), _coo_arr), None)
assert_type(sparse.save_npz("", _coo_arr, False), None)
assert_type(sparse.save_npz("", _coo_arr, False), None)
assert_type(sparse.save_npz("", _coo_arr, True), None)
assert_type(sparse.save_npz("", _coo_arr, compressed=False), None)
assert_type(sparse.save_npz("", matrix=_coo_arr, compressed=True), None)
assert_type(sparse.save_npz(file="", matrix=_coo_arr, compressed=True), None)

###
# load_npz

assert_type(sparse.load_npz(""), _LoadNpzResult)
assert_type(sparse.load_npz(b""), _LoadNpzResult)
assert_type(sparse.load_npz(Path()), _LoadNpzResult)
assert_type(sparse.load_npz(io.BytesIO()), _LoadNpzResult)
assert_type(
    sparse.load_npz("").tocsr(),
    sparse.csr_array[Any, tuple[int, int]] | sparse.csr_array[Any, tuple[Any, ...]] | sparse.csr_matrix[Any],
)
assert_type(sparse.load_npz("").tocoo(), sparse.coo_array[Any, tuple[int, int]] | sparse.coo_array[Any] | sparse.coo_matrix[Any])
assert_type(_npz_arr_2d.sum(axis=0), onp.Array1D[Any])
assert_type(_npz_mat.sum(axis=0), np.matrix[tuple[int, int], np.dtype[Any]])
