from typing import assert_type

import numpy as np

import scipy.sparse as sparse
from ._types import _ScalarType, _any_arr, _any_mat

_dense_2d: np.ndarray[tuple[int, int], np.dtype[_ScalarType]]
_i64: np.int64

# find
assert_type(
    sparse.find(_any_mat),
    tuple[
        np.ndarray[tuple[int], np.dtype[np.int32]],
        np.ndarray[tuple[int], np.dtype[np.int32]],
        np.ndarray[tuple[int], np.dtype[_ScalarType]],
    ],
)
assert_type(
    sparse.find(_any_arr),
    tuple[
        np.ndarray[tuple[int], np.dtype[np.int32]],
        np.ndarray[tuple[int], np.dtype[np.int32]],
        np.ndarray[tuple[int], np.dtype[_ScalarType]],
    ],
)
assert_type(
    sparse.find(_dense_2d),
    tuple[
        np.ndarray[tuple[int], np.dtype[np.int32]],
        np.ndarray[tuple[int], np.dtype[np.int32]],
        np.ndarray[tuple[int], np.dtype[_ScalarType]],
    ],
)

# tril
assert_type(sparse.tril(_any_mat), sparse.coo_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.tril(_any_mat, 1), sparse.coo_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.tril(_any_mat, k=1), sparse.coo_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.tril(_any_mat, format="bsr"), sparse.bsr_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.tril(_any_mat, format="coo"), sparse.coo_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.tril(_any_mat, format="csc"), sparse.csc_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.tril(_any_mat, format="csr"), sparse.csr_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.tril(_any_mat, format="dia"), sparse.dia_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.tril(_any_mat, format="dok"), sparse.dok_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.tril(_any_mat, format="lil"), sparse.lil_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.tril(_dense_2d), sparse.coo_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.tril(_any_arr), sparse.coo_array[_ScalarType, tuple[int, int]])
assert_type(sparse.tril(_any_arr, 1), sparse.coo_array[_ScalarType, tuple[int, int]])
assert_type(sparse.tril(_any_arr, k=1), sparse.coo_array[_ScalarType, tuple[int, int]])
assert_type(sparse.tril(_any_arr, k=_i64), sparse.coo_array[_ScalarType, tuple[int, int]])
assert_type(sparse.tril(_any_arr, format="bsr"), sparse.bsr_array[_ScalarType])
assert_type(sparse.tril(_any_arr, format="coo"), sparse.coo_array[_ScalarType, tuple[int, int]])
assert_type(sparse.tril(_any_arr, format="csc"), sparse.csc_array[_ScalarType])
assert_type(sparse.tril(_any_arr, format="csr"), sparse.csr_array[_ScalarType])
assert_type(sparse.tril(_any_arr, format="dia"), sparse.dia_array[_ScalarType])
assert_type(sparse.tril(_any_arr, format="dok"), sparse.dok_array[_ScalarType])
assert_type(sparse.tril(_any_arr, format="lil"), sparse.lil_array[_ScalarType])
assert_type(sparse.tril(_any_arr, 1, "bsr"), sparse.bsr_array[_ScalarType])
assert_type(sparse.tril(_any_arr, 1, "coo"), sparse.coo_array[_ScalarType, tuple[int, int]])
assert_type(sparse.tril(_any_arr, 1, "csc"), sparse.csc_array[_ScalarType])
assert_type(sparse.tril(_any_arr, 1, "csr"), sparse.csr_array[_ScalarType])
assert_type(sparse.tril(_any_arr, 1, "dia"), sparse.dia_array[_ScalarType])
assert_type(sparse.tril(_any_arr, 1, "dok"), sparse.dok_array[_ScalarType])
assert_type(sparse.tril(_any_arr, 1, "lil"), sparse.lil_array[_ScalarType])

# triu
assert_type(sparse.triu(_any_mat), sparse.coo_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.triu(_any_mat, 1), sparse.coo_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.triu(_any_mat, k=1), sparse.coo_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.triu(_any_mat, format="bsr"), sparse.bsr_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.triu(_any_mat, format="coo"), sparse.coo_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.triu(_any_mat, format="csc"), sparse.csc_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.triu(_any_mat, format="csr"), sparse.csr_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.triu(_any_mat, format="dia"), sparse.dia_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.triu(_any_mat, format="dok"), sparse.dok_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.triu(_any_mat, format="lil"), sparse.lil_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.triu(_dense_2d), sparse.coo_matrix[_ScalarType])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(sparse.triu(_any_arr), sparse.coo_array[_ScalarType, tuple[int, int]])
assert_type(sparse.triu(_any_arr, 1), sparse.coo_array[_ScalarType, tuple[int, int]])
assert_type(sparse.triu(_any_arr, k=1), sparse.coo_array[_ScalarType, tuple[int, int]])
assert_type(sparse.triu(_any_arr, k=_i64), sparse.coo_array[_ScalarType, tuple[int, int]])
assert_type(sparse.triu(_any_arr, format="bsr"), sparse.bsr_array[_ScalarType])
assert_type(sparse.triu(_any_arr, format="coo"), sparse.coo_array[_ScalarType, tuple[int, int]])
assert_type(sparse.triu(_any_arr, format="csc"), sparse.csc_array[_ScalarType])
assert_type(sparse.triu(_any_arr, format="csr"), sparse.csr_array[_ScalarType])
assert_type(sparse.triu(_any_arr, format="dia"), sparse.dia_array[_ScalarType])
assert_type(sparse.triu(_any_arr, format="dok"), sparse.dok_array[_ScalarType])
assert_type(sparse.triu(_any_arr, format="lil"), sparse.lil_array[_ScalarType])
assert_type(sparse.triu(_any_arr, 1, "bsr"), sparse.bsr_array[_ScalarType])
assert_type(sparse.triu(_any_arr, 1, "coo"), sparse.coo_array[_ScalarType, tuple[int, int]])
assert_type(sparse.triu(_any_arr, 1, "csc"), sparse.csc_array[_ScalarType])
assert_type(sparse.triu(_any_arr, 1, "csr"), sparse.csr_array[_ScalarType])
assert_type(sparse.triu(_any_arr, 1, "dia"), sparse.dia_array[_ScalarType])
assert_type(sparse.triu(_any_arr, 1, "dok"), sparse.dok_array[_ScalarType])
assert_type(sparse.triu(_any_arr, 1, "lil"), sparse.lil_array[_ScalarType])
