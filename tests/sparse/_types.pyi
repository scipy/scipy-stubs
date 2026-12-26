import numpy as np

from scipy import sparse

###

type _ScalarType = np.float32

###

_bsr_mat: sparse.bsr_matrix[_ScalarType]
_coo_mat: sparse.coo_matrix[_ScalarType]
_csc_mat: sparse.csc_matrix[_ScalarType]
_csr_mat: sparse.csr_matrix[_ScalarType]
_dia_mat: sparse.dia_matrix[_ScalarType]
_dok_mat: sparse.dok_matrix[_ScalarType]
_lil_mat: sparse.lil_matrix[_ScalarType]
_any_mat: (
    sparse.bsr_matrix[_ScalarType]
    | sparse.coo_matrix[_ScalarType]
    | sparse.csc_matrix[_ScalarType]
    | sparse.csr_matrix[_ScalarType]
    | sparse.dia_matrix[_ScalarType]
    | sparse.dok_matrix[_ScalarType]
    | sparse.lil_matrix[_ScalarType]
)

_bsr_arr: sparse.bsr_array[_ScalarType]
_coo_arr: sparse.coo_array[_ScalarType, tuple[int, int]]
_csc_arr: sparse.csc_array[_ScalarType]
_csr_arr: sparse.csr_array[_ScalarType, tuple[int, int]]
_dia_arr: sparse.dia_array[_ScalarType]
_dok_arr: sparse.dok_array[_ScalarType, tuple[int, int]]
_lil_arr: sparse.lil_array[_ScalarType]
_any_arr: (
    sparse.bsr_array[_ScalarType]
    | sparse.coo_array[_ScalarType, tuple[int, int]]
    | sparse.csc_array[_ScalarType]
    | sparse.csr_array[_ScalarType, tuple[int, int]]
    | sparse.dia_array[_ScalarType]
    | sparse.dok_array[_ScalarType, tuple[int, int]]
    | sparse.lil_array[_ScalarType]
)

_coo_vec: sparse.coo_array[_ScalarType, tuple[int]]
_csr_vec: sparse.csr_array[_ScalarType, tuple[int]]
_dok_vec: sparse.dok_array[_ScalarType, tuple[int]]
