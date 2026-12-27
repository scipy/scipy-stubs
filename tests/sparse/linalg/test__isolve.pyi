from typing import Any, assert_type

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc

from scipy.sparse import csr_array
from scipy.sparse.linalg import bicg, bicgstab, cg, cgs, gmres, qmr

_i64: np.int64
_py_f_1d: list[float]
_a_f64: csr_array[np.float64]
_a_c128: csr_array[np.complex128]
_a_f32: csr_array[np.float32]
_a_c64: csr_array[np.complex64]
_a_f32_f64: csr_array[np.float32 | np.float64]
_a_c64_c128: csr_array[np.complex64 | np.complex128]
_a_i64: csr_array[np.int64]
_b_f: onp.Array1D[np.float64]
_b_c: onp.Array1D[np.complex128]
_b_c64: onp.Array1D[np.complex64]
_b_f32: onp.Array1D[np.float32]
_b_f32_f64: onp.Array1D[np.float32 | np.float64]

def _callback_x(xk: onp.Array1D[np.float64], /) -> None: ...
def _callback_f(xk: onp.ArrayND[npc.floating], /) -> None: ...

# bicg
assert_type(bicg(_a_f64, _b_f), tuple[onp.Array1D[np.float64], int])
assert_type(bicg(_a_c128, _b_c), tuple[onp.Array1D[np.complex128], int])
assert_type(bicg(_a_c128, _b_c, M=_a_f64), tuple[onp.Array1D[np.complex128], int])
assert_type(bicg(_a_f64, _b_c), tuple[onp.Array1D[np.complex128], int])
assert_type(bicg(_a_f32, _b_f), tuple[onp.Array1D[np.float64], int])
assert_type(bicg(_a_c64, _b_c64), tuple[onp.Array1D[np.complex64], int])
assert_type(bicg(_a_c64, _b_f), tuple[onp.Array1D[np.float64 | Any], int])
assert_type(bicg(_a_c64_c128, _b_f), tuple[onp.Array1D[np.float64 | Any], int])
assert_type(bicg(_a_f32_f64, _b_c), tuple[onp.Array1D[np.float64 | Any], int])
assert_type(bicg(_a_i64, _b_f32, callback=_callback_f), tuple[onp.Array1D[np.float64], int])

# bicgstab
assert_type(bicgstab(_a_f64, _b_f), tuple[onp.Array1D[np.float64], int])
assert_type(bicgstab(_a_c128, _b_c), tuple[onp.Array1D[np.complex128], int])
assert_type(bicgstab(_a_c128, _b_c, M=_a_f64), tuple[onp.Array1D[np.complex128], int])
assert_type(bicgstab(_a_f64, _b_c), tuple[onp.Array1D[np.complex128], int])
assert_type(bicgstab(_a_f32, _b_f), tuple[onp.Array1D[np.float64], int])
assert_type(bicgstab(_a_c64, _b_c64), tuple[onp.Array1D[np.complex64], int])
assert_type(bicgstab(_a_c64, _b_f), tuple[onp.Array1D[np.float64 | Any], int])
assert_type(bicgstab(_a_c64_c128, _b_f), tuple[onp.Array1D[np.float64 | Any], int])
assert_type(bicgstab(_a_f32_f64, _b_c), tuple[onp.Array1D[np.float64 | Any], int])
assert_type(bicgstab(_a_i64, _b_f32, callback=_callback_f), tuple[onp.Array1D[np.float64], int])

# cg
assert_type(cg(_a_f64, _b_f), tuple[onp.Array1D[np.float64], int])
assert_type(cg(_a_c128, _b_c), tuple[onp.Array1D[np.complex128], int])
assert_type(cg(_a_c128, _b_c, M=_a_f64), tuple[onp.Array1D[np.complex128], int])
assert_type(cg(_a_f64, _b_c), tuple[onp.Array1D[np.complex128], int])
assert_type(cg(_a_f32, _b_f), tuple[onp.Array1D[np.float64], int])
assert_type(cg(_a_c64, _b_c64), tuple[onp.Array1D[np.complex64], int])
assert_type(cg(_a_c64, _b_f), tuple[onp.Array1D[np.float64 | Any], int])
assert_type(cg(_a_c64_c128, _b_f), tuple[onp.Array1D[np.float64 | Any], int])
assert_type(cg(_a_f32_f64, _b_c), tuple[onp.Array1D[np.float64 | Any], int])
assert_type(cg(_a_f32, _b_f32, callback=lambda _: None), tuple[onp.Array1D[np.float32], int])
assert_type(cg(_a_c128, _b_c, callback=lambda _: None), tuple[onp.Array1D[np.complex128], int])
assert_type(cg(_a_i64, _b_f32, callback=_callback_f), tuple[onp.Array1D[np.float64], int])
assert_type(cg(_a_f32_f64, _b_f32_f64), tuple[onp.Array1D[np.float32 | np.float64], int])
assert_type(cg(_a_f64, _b_f, callback=lambda _: None), tuple[onp.Array1D[np.float64], int])

# cgs
assert_type(cgs(_a_f64, _b_f), tuple[onp.Array1D[np.float64], int])
assert_type(cgs(_a_c128, _b_c), tuple[onp.Array1D[np.complex128], int])
assert_type(cgs(_a_f64, _b_c), tuple[onp.Array1D[np.complex128], int])
assert_type(cgs(_a_f32, _b_f), tuple[onp.Array1D[np.float64], int])
assert_type(cgs(_a_c64, _b_c64), tuple[onp.Array1D[np.complex64], int])
assert_type(cgs(_a_c64, _b_f), tuple[onp.Array1D[np.float64 | Any], int])
assert_type(cgs(_a_c64_c128, _b_f), tuple[onp.Array1D[np.float64 | Any], int])
assert_type(cgs(_a_f32_f64, _b_c), tuple[onp.Array1D[np.float64 | Any], int])
assert_type(cgs(_a_i64, _b_f32, callback=_callback_f), tuple[onp.Array1D[np.float64], int])

# gmres
assert_type(gmres(_a_f64, _b_f), tuple[onp.Array1D[np.float64], int])
assert_type(gmres(_a_f64, _b_f, callback_type="x"), tuple[onp.Array1D[np.float64], int])
assert_type(gmres(_a_c128, _b_c), tuple[onp.Array1D[np.complex128], int])
assert_type(gmres(_a_c128, _b_c, callback_type="x"), tuple[onp.Array1D[np.complex128], int])
assert_type(gmres(_a_c128, _b_c, M=_a_c128), tuple[onp.Array1D[np.complex128], int])
assert_type(gmres(_a_f64, _b_c), tuple[onp.Array1D[np.complex128], int])
assert_type(gmres(_a_f64, _b_c, callback_type="x"), tuple[onp.Array1D[np.complex128], int])
assert_type(gmres(_a_f32, _b_f), tuple[onp.Array1D[np.float64], int])
assert_type(gmres(_a_f32, _b_f, callback_type="x"), tuple[onp.Array1D[np.float64], int])
assert_type(gmres(_a_c64, _b_c64), tuple[onp.Array1D[np.complex64], int])
assert_type(gmres(_a_c64, _b_f), tuple[onp.Array1D[np.float64 | Any], int])
assert_type(gmres(_a_c64_c128, _b_f), tuple[onp.Array1D[np.float64 | Any], int])
assert_type(gmres(_a_f32_f64, _b_c), tuple[onp.Array1D[np.float64 | Any], int])
assert_type(gmres(_a_i64, _b_f32, callback=_callback_f, callback_type="x"), tuple[onp.Array1D[np.float64], int])
assert_type(gmres(_a_f64, _b_f, callback=_callback_x, callback_type="x"), tuple[onp.Array1D[np.float64], int])
# pyrefly: ignore[no-matching-overload]
gmres(_a_f64, _b_f, callback=_callback_x)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType, reportCallIssue]
assert_type(gmres(_a_f64, _b_f, restart=_i64), tuple[onp.Array1D[np.float64], int])
assert_type(gmres(_a_f64, _py_f_1d), tuple[onp.Array1D[np.float64], int])
assert_type(gmres(_a_c64, _b_c64, callback_type="x"), tuple[onp.Array1D[np.complex64], int])
assert_type(gmres(_a_c64, _b_f, callback_type="x"), tuple[onp.Array1D[np.float64 | Any], int])

# qmr
assert_type(qmr(_a_f64, _b_f), tuple[onp.Array1D[np.float64], int])
assert_type(qmr(_a_c128, _b_c), tuple[onp.Array1D[np.complex128], int])
assert_type(qmr(_a_f64, _b_c), tuple[onp.Array1D[np.complex128], int])
assert_type(qmr(_a_f32, _b_f), tuple[onp.Array1D[np.float64], int])
assert_type(qmr(_a_c64, _b_c64), tuple[onp.Array1D[np.complex64], int])
assert_type(qmr(_a_c64, _b_f), tuple[onp.Array1D[np.float64 | Any], int])
assert_type(qmr(_a_c64_c128, _b_f), tuple[onp.Array1D[np.float64 | Any], int])
assert_type(qmr(_a_f32_f64, _b_c), tuple[onp.Array1D[np.float64 | Any], int])
assert_type(qmr(_a_i64, _b_f32, callback=_callback_f), tuple[onp.Array1D[np.float64], int])
