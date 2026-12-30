# scipy/linalg/_decomp_interpolative.pyx

import numpy as np
import optype.numpy as onp

from scipy._typing import Complex1D, Complex2D, Float1D, Float2D
from scipy.sparse.linalg import LinearOperator

# NOTE: This `__all__` currently does not match with runtime because of
# https://github.com/scipy/scipy/pull/23115 and
# https://github.com/scipy/scipy/pull/23117
__all__ = [
    "idd_diffsnorm",
    "idd_estrank",
    "idd_findrank",
    "idd_id2svd",
    "idd_reconid",
    "idd_snorm",
    "iddp_aid",
    "iddp_asvd",
    "iddp_id",
    "iddp_qrpiv",
    "iddp_rid",
    "iddp_rsvd",
    "iddp_svd",
    "iddr_aid",
    "iddr_asvd",
    "iddr_id",
    "iddr_qrpiv",
    "iddr_rid",
    "iddr_rsvd",
    "iddr_svd",
    "idz_diffsnorm",
    "idz_estrank",
    "idz_findrank",
    "idz_id2svd",
    "idz_reconid",
    "idz_snorm",
    "idzp_aid",
    "idzp_asvd",
    "idzp_id",
    "idzp_qrpiv",
    "idzp_rid",
    "idzp_rsvd",
    "idzp_svd",
    "idzr_aid",
    "idzr_asvd",
    "idzr_id",
    "idzr_qrpiv",
    "idzr_rid",
    "idzr_rsvd",
    "idzr_svd",
]

###
# ruff: file-ignore[snake-case-type-alias]

type _rng = onp.random.ToRNG

type _f64 = np.float64
type _i64_1d = onp.Array1D[np.int64]

###

#
def idd_diffsnorm(A: LinearOperator, B: LinearOperator, *, rng: _rng, its: int = 20) -> _f64: ...  # undocumented
def idz_diffsnorm(A: LinearOperator, B: LinearOperator, *, rng: _rng, its: int = 20) -> _f64: ...  # undocumented
def idd_snorm(A: LinearOperator, *, rng: _rng, its: int = 20) -> _f64: ...  # undocumented
def idz_snorm(A: LinearOperator, *, rng: _rng, its: int = 20) -> _f64: ...  # undocumented

#
def idd_estrank(a: Float2D, eps: float, *, rng: _rng) -> tuple[int, Float2D]: ...  # undocumented
def idz_estrank(a: Complex2D, eps: float, *, rng: _rng) -> tuple[int, Complex2D]: ...  # undocumented
def idd_findrank(A: LinearOperator, eps: float, *, rng: _rng) -> tuple[int, Float2D]: ...  # undocumented
def idz_findrank(A: LinearOperator, eps: float, *, rng: _rng) -> tuple[int, Complex2D]: ...  # undocumented

#
def idd_reconid(B: Float2D, idx: _i64_1d, proj: Float1D | Float2D) -> Float2D: ...  # undocumented
def idz_reconid(B: Complex2D, idx: _i64_1d, proj: Float1D | Float2D | Complex1D | Complex2D) -> Complex2D: ...  # undocumented
def iddp_aid(a: Float2D, eps: float, *, rng: _rng) -> tuple[int, _i64_1d, Float2D]: ...  # undocumented
def idzp_aid(a: Complex2D, eps: float, *, rng: _rng) -> tuple[int, _i64_1d, Complex2D]: ...  # undocumented
def iddr_aid(a: Float2D, krank: int, *, rng: _rng) -> tuple[int, _i64_1d, Float2D]: ...  # undocumented
def idzr_aid(a: Complex2D, krank: int, *, rng: _rng) -> tuple[_i64_1d, Float2D]: ...  # undocumented
def iddp_rid(A: LinearOperator, eps: float, *, rng: _rng) -> tuple[int, _i64_1d, Float2D]: ...  # undocumented
def idzp_rid(A: LinearOperator, eps: float, *, rng: _rng) -> tuple[int, _i64_1d, Complex2D]: ...  # undocumented
def iddr_rid(A: LinearOperator, krank: int, *, rng: _rng) -> tuple[_i64_1d, Float2D]: ...  # undocumented
def idzr_rid(A: LinearOperator, krank: int, *, rng: _rng) -> tuple[_i64_1d, Complex2D]: ...  # undocumented
def iddp_id(a: Float2D, eps: float) -> tuple[int, _i64_1d, Float2D]: ...  # undocumented
def idzp_id(a: Complex2D, eps: float) -> tuple[int, _i64_1d, Complex2D]: ...  # undocumented
def iddr_id(a: Float2D, krank: int) -> tuple[_i64_1d, Float2D]: ...  # undocumented
def idzr_id(a: Complex2D, krank: int) -> tuple[_i64_1d, Complex2D]: ...  # undocumented

#
def iddp_qrpiv(a: Float2D, eps: float) -> tuple[int, Float1D, _i64_1d]: ...  # undocumented
def idzp_qrpiv(a: Complex2D, eps: float) -> tuple[int, Complex1D, _i64_1d]: ...  # undocumented
def iddr_qrpiv(a: Float2D, krank: int) -> tuple[_i64_1d, Float1D]: ...  # undocumented
def idzr_qrpiv(a: Complex2D, krank: int) -> tuple[_i64_1d, Complex1D]: ...  # undocumented

#
def idd_id2svd(cols: Float2D, perms: _i64_1d, proj: Float2D) -> tuple[Float2D, Float1D, Float2D]: ...  # undocumented
def idz_id2svd(cols: Complex2D, perms: _i64_1d, proj: Complex2D) -> tuple[Complex2D, Float1D, Complex2D]: ...  # undocumented
def iddp_asvd(a: Float2D, eps: float, *, rng: _rng) -> tuple[Float2D, Float1D, Float2D]: ...  # undocumented
def idzp_asvd(a: Complex2D, eps: float, *, rng: _rng) -> tuple[Complex2D, Float1D, Complex2D]: ...  # undocumented
def iddr_asvd(a: Float2D, krank: int, *, rng: _rng) -> tuple[Float2D, Float1D, Float2D]: ...  # undocumented
def idzr_asvd(a: Complex2D, krank: int, *, rng: _rng) -> tuple[Complex2D, Float1D, Complex2D]: ...  # undocumented
def iddp_rsvd(A: LinearOperator, eps: float, *, rng: _rng) -> tuple[Float2D, Float1D, Float2D] | None: ...  # undocumented
def idzp_rsvd(A: LinearOperator, eps: float, *, rng: _rng) -> tuple[Complex2D, Float1D, Complex2D] | None: ...  # undocumented
def iddr_rsvd(A: LinearOperator, krank: int, *, rng: _rng) -> tuple[Float2D, Float1D, Float2D]: ...  # undocumented
def idzr_rsvd(A: LinearOperator, krank: int, *, rng: _rng) -> tuple[Complex2D, Float1D, Complex2D]: ...  # undocumented
def iddp_svd(a: Float2D, eps: float) -> tuple[Float2D, Float1D, Float2D]: ...  # undocumented
def idzp_svd(a: Complex2D, eps: float) -> tuple[Complex2D, Float1D, Complex2D]: ...  # undocumented
def iddr_svd(a: Float2D, krank: int) -> tuple[Float2D, Float1D, Float2D]: ...  # undocumented
def idzr_svd(a: Complex2D, krank: int) -> tuple[Complex2D, Float1D, Complex2D]: ...  # undocumented
