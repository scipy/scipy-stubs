from typing import Any, assert_type

import numpy as np
import optype.numpy as onp
from optype.test import assert_subtype

from scipy.optimize import (
    BroydenFirst,
    InverseJacobian,
    KrylovJacobian,
    NoConvergence,
    anderson,
    broyden1,
    broyden2,
    diagbroyden,
    excitingmixing,
    linearmixing,
    newton_krylov,
)
from scipy.sparse import csr_array
from scipy.sparse.linalg import minres

type _Inexact = np.float32 | np.float64 | np.complex64 | np.complex128
type _Float64ND = onp.ArrayND[np.float64 | Any]

def _F(x: onp.ArrayND[np.float64]) -> float: ...
def _F_nd(x: onp.ArrayND[np.float64]) -> onp.ArrayND[np.float64]: ...
def _F_f32(x: onp.ArrayND[np.float32]) -> onp.ArrayND[np.float32]: ...
def _norm(x: onp.Array1D[np.float64]) -> float: ...
def _norm_f32(x: onp.Array1D[np.float32]) -> np.float32: ...
def _callback(x: onp.Array1D[np.float64], f: onp.Array1D[np.float64]) -> None: ...

_f32_1d: onp.Array1D[np.float32]
_M_dense: onp.Array2D[np.float64]
_M_sparse: csr_array[np.float64, tuple[int, int]]

###
# NoConvergence

_exc: NoConvergence
assert_type(_exc, NoConvergence)
assert_subtype[Exception](_exc)

###
# BroydenFirst

_bf: BroydenFirst[Any]
assert_type(BroydenFirst(), BroydenFirst[_Inexact])
assert_type(BroydenFirst(reduction_method=("svd", 2), max_rank=5), BroydenFirst[_Inexact])
assert_type(_bf.max_rank, float)
assert_type(_bf.todense(), onp.Array2D[Any])

###
# InverseJacobian

_ij: InverseJacobian[np.float64]
assert_type(_ij.shape, tuple[int, int])
assert_type(_ij.dtype, np.dtype[np.float64])

###
# KrylovJacobian

assert_type(KrylovJacobian(), KrylovJacobian[_Inexact])
assert_type(KrylovJacobian(method=minres), KrylovJacobian[_Inexact])

###
# broyden1, broyden2, anderson, linearmixing, diagbroyden, excitingmixing, newton_krylov

assert_type(broyden1(_F, 1.0), _Float64ND)
assert_type(broyden1(_F, [1.0, 2.0], tol_norm=_norm), _Float64ND)
assert_type(broyden1(_F, [1.0, 2.0], reduction_method=("svd", 2), max_rank=5), _Float64ND)
assert_type(broyden1(_F_nd, [1.0, 2.0], callback=_callback), _Float64ND)
assert_type(broyden2(_F, [1.0, 2.0], tol_norm=_norm), _Float64ND)
assert_type(anderson(_F, [1.0, 2.0], tol_norm=_norm), _Float64ND)
assert_type(linearmixing(_F, [1.0, 2.0], f_tol=1e-10, tol_norm=_norm), _Float64ND)
assert_type(diagbroyden(_F, [1.0, 2.0], tol_norm=_norm), _Float64ND)
assert_type(excitingmixing(_F, [1.0, 2.0], tol_norm=_norm), _Float64ND)
assert_type(newton_krylov(_F, [1.0, 2.0], tol_norm=_norm), _Float64ND)
assert_type(newton_krylov(_F_nd, [1.0, 2.0]), _Float64ND)
assert_type(newton_krylov(_F_f32, _f32_1d), _Float64ND)
assert_type(newton_krylov(_F_nd, [1.0, 2.0], inner_M=_M_dense), _Float64ND)
assert_type(newton_krylov(_F_nd, [1.0, 2.0], inner_M=_M_sparse), _Float64ND)
assert_type(newton_krylov(_F_nd, [1.0, 2.0], method=minres), _Float64ND)
assert_type(newton_krylov(_F_nd, [1.0, 2.0], method="gmres", inner_atol=1e-8), _Float64ND)
assert_type(newton_krylov(_F_nd, [1.0, 2.0], verbose=1), _Float64ND)
assert_type(newton_krylov(_F_f32, _f32_1d, tol_norm=_norm_f32), _Float64ND)
