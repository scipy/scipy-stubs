from typing import Any, assert_type

import numpy as np
import numpy.typing as npt
import optype.numpy as onp

from scipy.sparse import csr_array
from scipy.sparse.linalg import LinearOperator, aslinearoperator
from scipy.sparse.linalg._interface import (
    IdentityOperator,
    MatrixLinearOperator,
    _CustomLinearOperator,
    _ProductLinearOperator,
    _ScaledLinearOperator,
)

_2d: tuple[int, int]
_3d: tuple[int, int, int]
_nd: tuple[int, ...]
_shape_any: Any
_2d_np: tuple[np.int64, np.int64]

_c64: np.complex64

_1d_f64: onp.Array1D[np.float64]
_1d_c128: onp.Array1D[np.complex128]
_2d_bool: onp.Array2D[np.bool]
_2d_i64: onp.Array2D[np.int64]
_2d_f64: onp.Array2D[np.float64]
_2d_c128: onp.Array2D[np.complex128]
_2d_any: onp.Array2D[Any]
_mat_f64: onp.Matrix[np.float64]
_mat_c128: onp.Matrix[np.complex128]

_3d_i64: onp.Array3D[np.int64]
_3d_f64: onp.Array3D[np.float64]
_3d_c128: onp.Array3D[np.complex128]

_sp_i64: csr_array[np.int64]
_sp_f64: csr_array[np.float64]
_sp_c128: csr_array[np.complex128]

_op_i8: LinearOperator[np.int8, tuple[int, int]]
_op_f64: LinearOperator[np.float64, tuple[int, int]]
_op_c128: LinearOperator[np.complex128, tuple[int, int]]

class _MatVec:
    shape: tuple[int, int]
    def matvec(self, x: onp.ArrayND[np.float64], /) -> onp.ArrayND[np.float64]: ...

class _MatVecDType(_MatVec):
    dtype: np.dtype[np.float64]

class _MatVecInt:
    dtype: np.dtype[np.int64]
    shape: tuple[int, int]
    def matvec(self, x: onp.ArrayND[np.float64], /) -> onp.ArrayND[np.int64]: ...

class _MatMat:
    shape: tuple[int, int]
    def matmat(self, X: onp.Array2D[np.float64], /) -> onp.Array2D[np.float64]: ...

class _MatMatDType(_MatMat):
    dtype: np.dtype[np.float64]

class _Diag(LinearOperator[np.float64]):
    def __init__(self, /, n: int) -> None: ...

class _Subclass(LinearOperator[np.float64]): ...

_diag: _Diag

###
# LinearOperator.ndim

assert_type(_op_f64.ndim, int)

###
# LinearOperator.__init__

def _mv(v: npt.NDArray[np.float64 | np.complex128]) -> npt.NDArray[np.float64 | np.complex128]: ...
def _mm(V: onp.Array2D[np.float64 | np.complex128]) -> onp.Array2D[np.float64 | np.complex128]: ...

assert_type(LinearOperator(_2d, matvec=_mv, dtype=np.int16), LinearOperator[np.int16, tuple[int, int]])
assert_type(LinearOperator(_2d, matvec=_mv, dtype=int), LinearOperator[np.int_, tuple[int, int]])
assert_type(LinearOperator(_2d, matvec=_mv, dtype=float), LinearOperator[np.float64, tuple[int, int]])
assert_type(LinearOperator(_2d, matvec=_mv, dtype=complex), LinearOperator[np.complex128, tuple[int, int]])
assert_type(LinearOperator(_2d, matvec=_mv), LinearOperator[np.int8 | Any, tuple[int, int]])

assert_type(LinearOperator(_3d, matvec=_mv, dtype=np.int16), LinearOperator[np.int16, tuple[int, int, int]])
assert_type(LinearOperator(_3d, matvec=_mv, dtype=int), LinearOperator[np.int_, tuple[int, int, int]])
assert_type(LinearOperator(_3d, matvec=_mv, dtype=float), LinearOperator[np.float64, tuple[int, int, int]])
assert_type(LinearOperator(_3d, matvec=_mv, dtype=complex), LinearOperator[np.complex128, tuple[int, int, int]])
assert_type(LinearOperator(_3d, matvec=_mv), LinearOperator[np.int8 | Any, tuple[int, int, int]])

assert_type(LinearOperator(_2d, _mv, None, None, np.int16), LinearOperator[np.int16, tuple[int, int]])
assert_type(LinearOperator(_2d, _mv, None, None, int), LinearOperator[np.int_, tuple[int, int]])
assert_type(LinearOperator(_2d, _mv, None, None, float), LinearOperator[np.float64, tuple[int, int]])
assert_type(LinearOperator(_2d, _mv, None, None, complex), LinearOperator[np.complex128, tuple[int, int]])

assert_type(LinearOperator(_2d, matmat=_mm, dtype=np.int16), LinearOperator[np.int16, tuple[int, int]])
assert_type(LinearOperator(_2d, matmat=_mm), LinearOperator[Any, tuple[int, int]])

assert_type(LinearOperator(_nd, _mv, dtype=np.float64), LinearOperator[Any])
assert_type(LinearOperator(_2d_np, _mv), LinearOperator[Any])
assert_type(LinearOperator(_shape_any, _mv, dtype=np.float64), LinearOperator[np.float64, Any])
LinearOperator(_2d, _mv, dtype=123)  # type:ignore[call-overload]  # pyright:ignore[reportArgumentType, reportCallIssue]  # pyrefly:ignore[no-matching-overload]

assert_type(_Diag(3), _Diag)
assert_type(_Subclass(np.float64, _2d), _Subclass)
assert_type(super(_Diag, _diag).__init__(np.float64, _2d), None)
assert_type(super(_Diag, _diag).__init__(), None)

###
# LinearOperator.matvec

assert_type(_op_i8.matvec(_1d_f64), onp.ArrayND[Any])
assert_type(_op_i8.matvec(_mat_f64), onp.Matrix[Any])
assert_type(_op_f64.matvec(_1d_f64), onp.ArrayND[np.float64])
assert_type(_op_f64.matvec(_mat_f64), onp.Matrix[np.float64])
assert_type(_op_f64.matvec(_1d_c128), onp.ArrayND[np.complex128])
assert_type(_op_f64.matvec(_mat_c128), onp.Matrix[np.complex128])

###
# LinearOperator.matmat

assert_type(_op_i8.matmat(_2d_f64), onp.ArrayND[Any])
assert_type(_op_i8.matmat(_2d_any), onp.ArrayND[Any])
assert_type(_op_f64.matmat(_2d_f64), onp.ArrayND[np.float64])
assert_type(_op_f64.matmat(_2d_c128), onp.ArrayND[np.complex128])

###
# LinearOperator.dot

assert_type(aslinearoperator(_sp_f64).dot(_sp_f64), csr_array[Any] | Any)
assert_type(_op_f64.dot(_c64), _ScaledLinearOperator[Any, tuple[int, int]])
assert_type(_op_i8.dot(0.5), _ScaledLinearOperator[Any, tuple[int, int]])
assert_type(_op_f64.dot(0.5), _ScaledLinearOperator[np.float64, tuple[int, int]])
assert_type(_op_i8.dot(_2d_f64), onp.ArrayND[Any])
assert_type(_op_i8.dot(_2d_any), onp.ArrayND[Any])
assert_type(_op_f64.dot(_2d_f64), onp.ArrayND[np.float64])
assert_type(_op_f64.dot(_op_c128), _ProductLinearOperator[np.float64, np.complex128, tuple[int, int]])
assert_type(_op_f64.dot(1j), _ScaledLinearOperator[np.complex128, tuple[int, int]])
assert_type(_op_f64.dot(_2d_c128), onp.ArrayND[np.complex128])

###
# LinearOperator.rdot

assert_type(_op_f64.rdot(_op_c128), _ProductLinearOperator[np.complex128, np.float64, tuple[int, int]])
assert_type(aslinearoperator(_sp_f64).rdot(_sp_f64), csr_array[Any] | Any)
assert_type(_op_f64.rdot(_c64), _ScaledLinearOperator[Any, tuple[int, int]])
assert_type(_op_i8.rdot(0.5), _ScaledLinearOperator[Any, tuple[int, int]])
assert_type(_op_f64.rdot(0.5), _ScaledLinearOperator[np.float64, tuple[int, int]])
assert_type(_op_i8.rdot(_2d_f64), onp.ArrayND[Any])
assert_type(_op_i8.rdot(_2d_any), onp.ArrayND[Any])
assert_type(_op_f64.rdot(_2d_f64), onp.ArrayND[np.float64])
assert_type(_op_f64.rdot(1j), _ScaledLinearOperator[np.complex128, tuple[int, int]])
assert_type(_op_f64.rdot(_2d_c128), onp.ArrayND[np.complex128])

###
# LinearOperator.__matmul__

assert_type(aslinearoperator(_sp_f64) @ _sp_f64, csr_array[Any] | Any)
assert_type(_op_i8 @ _2d_f64, onp.ArrayND[Any])
assert_type(_op_i8 @ _2d_any, onp.ArrayND[Any])
assert_type(_op_f64 @ _2d_f64, onp.ArrayND[np.float64])
assert_type(_op_f64 @ _op_c128, _ProductLinearOperator[np.float64, np.complex128, tuple[int, int]])
assert_type(_op_f64 @ _2d_c128, onp.ArrayND[np.complex128])

###
# LinearOperator.__rmatmul__

assert_type(_op_f64.__rmatmul__(_op_c128), _ProductLinearOperator[np.complex128, np.float64, tuple[int, int]])  # ruff: ignore[unnecessary-dunder-call]
assert_type(_sp_f64 @ aslinearoperator(_sp_f64), csr_array[Any] | Any)
assert_type(_2d_f64 @ _op_i8, onp.ArrayND[Any])
assert_type(_2d_f64 @ _op_f64, onp.ArrayND[np.float64])
assert_type(_2d_c128 @ _op_f64, onp.ArrayND[np.complex128])

###
# LinearOperator.__truediv__

assert_type(_op_i8 / 0.5, _ScaledLinearOperator[Any, tuple[int, int]])
assert_type(_op_f64 / 0.5, _ScaledLinearOperator[np.float64, tuple[int, int]])
assert_type(_op_f64 / 1j, _ScaledLinearOperator[np.complex128, tuple[int, int]])

###
# IdentityOperator

assert_type(IdentityOperator(_2d, float), IdentityOperator[np.float64, tuple[int, int]])
assert_type(IdentityOperator(_2d), IdentityOperator[Any, tuple[int, int]])

###
# aslinearoperator

assert_type(aslinearoperator(_2d_f64), MatrixLinearOperator[np.float64, tuple[int, int]])
assert_type(aslinearoperator(_2d_c128), MatrixLinearOperator[np.complex128, tuple[int, int]])
assert_type(aslinearoperator(_2d_i64), MatrixLinearOperator[np.int64, tuple[int, int]])
assert_type(aslinearoperator(_2d_bool), MatrixLinearOperator[np.bool, tuple[int, int]])

assert_type(aslinearoperator(_3d_f64), MatrixLinearOperator[np.float64, tuple[int, int, int]])
assert_type(aslinearoperator(_3d_c128), MatrixLinearOperator[np.complex128, tuple[int, int, int]])
assert_type(aslinearoperator(_3d_i64), MatrixLinearOperator[np.int64, tuple[int, int, int]])

assert_type(aslinearoperator(_sp_i64), MatrixLinearOperator[np.int64, tuple[int, int]])
assert_type(aslinearoperator(_sp_f64), MatrixLinearOperator[np.float64, tuple[int, int]])
assert_type(aslinearoperator(_sp_c128), MatrixLinearOperator[np.complex128, tuple[int, int]])

assert_type(aslinearoperator(_op_f64), LinearOperator[np.float64, tuple[int, int]])
assert_type(aslinearoperator(_MatVecDType()), _CustomLinearOperator[np.float64, tuple[int, int]])
assert_type(aslinearoperator(_MatVec()), _CustomLinearOperator[np.float64 | Any, tuple[int, int]])
assert_type(aslinearoperator(_MatVecInt()), _CustomLinearOperator[np.int64, tuple[int, int]])
assert_type(aslinearoperator(_MatMatDType()), _CustomLinearOperator[np.float64, tuple[int, int]])
assert_type(aslinearoperator(_MatMat()), _CustomLinearOperator[np.float64 | Any, tuple[int, int]])
