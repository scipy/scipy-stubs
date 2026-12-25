from collections.abc import Mapping
from typing import Any, Literal, overload
from typing_extensions import deprecated

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc

from scipy.sparse._base import _spbase
from scipy.sparse.linalg import LinearOperator

__all__ = ["svds"]

###

type _ToMatrix[ScalarT: npc.number] = onp.ArrayND[ScalarT] | LinearOperator[ScalarT] | _spbase[ScalarT]

type _Which = Literal["LM", "SM"]
type _Solver = Literal["arpack", "propack", "lobpcg"]

###

# mypy reports 4 false positive `overload-overlap` errors on numpy>=2.2
# mypy: disable-error-code=overload-overlap

@overload  # return_singular_vectors=True  (default), f64|c128
def svds[ScalarT: npc.inexact64](
    A: _ToMatrix[ScalarT],
    k: onp.ToInt = 6,
    ncv: onp.ToInt | None = None,
    tol: onp.ToFloat = 0,
    which: _Which = "LM",
    v0: onp.ArrayND[ScalarT | npc.floating] | None = None,
    maxiter: onp.ToInt | None = None,
    return_singular_vectors: Literal[True] = True,
    solver: _Solver = "arpack",
    rng: onp.random.ToRNG | None = None,
    options: Mapping[str, object] | None = None,
) -> tuple[onp.Array2D[ScalarT], onp.Array1D[np.float64], onp.Array2D[ScalarT]]: ...
@overload  # return_singular_vectors=True  (default), f32|c64
def svds[ScalarT: npc.inexact32](
    A: _ToMatrix[ScalarT],
    k: onp.ToInt = 6,
    ncv: onp.ToInt | None = None,
    tol: onp.ToFloat = 0,
    which: _Which = "LM",
    v0: onp.ArrayND[ScalarT | npc.floating] | None = None,
    maxiter: onp.ToInt | None = None,
    return_singular_vectors: Literal[True] = True,
    solver: _Solver = "arpack",
    rng: onp.random.ToRNG | None = None,
    options: Mapping[str, object] | None = None,
) -> tuple[onp.Array2D[ScalarT], onp.Array1D[np.float32], onp.Array2D[ScalarT]]: ...
@overload  # return_singular_vectors=True  (default), int|f16
def svds[ScalarT: np.float16 | npc.integer](  # `ScalarT` keeps mypy from matching `Any`-dtype input here
    A: _ToMatrix[ScalarT],
    k: onp.ToInt = 6,
    ncv: onp.ToInt | None = None,
    tol: onp.ToFloat = 0,
    which: _Which = "LM",
    v0: onp.ArrayND[npc.floating] | None = None,
    maxiter: onp.ToInt | None = None,
    return_singular_vectors: Literal[True] = True,
    solver: _Solver = "arpack",
    rng: onp.random.ToRNG | None = None,
    options: Mapping[str, object] | None = None,
) -> tuple[onp.Array2D[np.float64], onp.Array1D[np.float64], onp.Array2D[np.float64]]: ...
@overload  # return_singular_vectors=False, f64|c128|int|f16
def svds(
    A: _ToMatrix[npc.inexact64 | np.float16 | npc.integer],
    k: onp.ToInt = 6,
    ncv: onp.ToInt | None = None,
    tol: onp.ToFloat = 0,
    which: _Which = "LM",
    v0: onp.ArrayND[npc.inexact] | None = None,
    maxiter: onp.ToInt | None = None,
    *,
    return_singular_vectors: Literal[False],
    solver: _Solver = "arpack",
    rng: onp.random.ToRNG | None = None,
    options: Mapping[str, object] | None = None,
) -> onp.Array1D[np.float64]: ...
@overload  # return_singular_vectors=False, f32|c64
def svds(
    A: _ToMatrix[npc.inexact32],
    k: onp.ToInt = 6,
    ncv: onp.ToInt | None = None,
    tol: onp.ToFloat = 0,
    which: _Which = "LM",
    v0: onp.ArrayND[npc.inexact] | None = None,
    maxiter: onp.ToInt | None = None,
    *,
    return_singular_vectors: Literal[False],
    solver: _Solver = "arpack",
    rng: onp.random.ToRNG | None = None,
    options: Mapping[str, object] | None = None,
) -> onp.Array1D[np.float32]: ...
@overload  # return_singular_vectors="u", f64|c128
def svds[ScalarT: npc.inexact64](
    A: _ToMatrix[ScalarT],
    k: onp.ToInt = 6,
    ncv: onp.ToInt | None = None,
    tol: onp.ToFloat = 0,
    which: _Which = "LM",
    v0: onp.ArrayND[ScalarT | npc.floating] | None = None,
    maxiter: onp.ToInt | None = None,
    *,
    return_singular_vectors: Literal["u"],
    solver: _Solver = "arpack",
    rng: onp.random.ToRNG | None = None,
    options: Mapping[str, object] | None = None,
) -> tuple[onp.Array2D[ScalarT], onp.Array1D[np.float64], None]: ...
@overload  # return_singular_vectors="u", f32|c64
def svds[ScalarT: npc.inexact32](
    A: _ToMatrix[ScalarT],
    k: onp.ToInt = 6,
    ncv: onp.ToInt | None = None,
    tol: onp.ToFloat = 0,
    which: _Which = "LM",
    v0: onp.ArrayND[ScalarT | npc.floating] | None = None,
    maxiter: onp.ToInt | None = None,
    *,
    return_singular_vectors: Literal["u"],
    solver: _Solver = "arpack",
    rng: onp.random.ToRNG | None = None,
    options: Mapping[str, object] | None = None,
) -> tuple[onp.Array2D[ScalarT], onp.Array1D[np.float32], None]: ...
@overload  # return_singular_vectors="u", int|f16
def svds[ScalarT: np.float16 | npc.integer](  # `ScalarT` keeps mypy from matching `Any`-dtype input here
    A: _ToMatrix[ScalarT],
    k: onp.ToInt = 6,
    ncv: onp.ToInt | None = None,
    tol: onp.ToFloat = 0,
    which: _Which = "LM",
    v0: onp.ArrayND[npc.floating] | None = None,
    maxiter: onp.ToInt | None = None,
    *,
    return_singular_vectors: Literal["u"],
    solver: _Solver = "arpack",
    rng: onp.random.ToRNG | None = None,
    options: Mapping[str, object] | None = None,
) -> tuple[onp.Array2D[np.float64], onp.Array1D[np.float64], None]: ...
@overload  # return_singular_vectors="vh", f64|c128
def svds[ScalarT: npc.inexact64](
    A: _ToMatrix[ScalarT],
    k: onp.ToInt = 6,
    ncv: onp.ToInt | None = None,
    tol: onp.ToFloat = 0,
    which: _Which = "LM",
    v0: onp.ArrayND[ScalarT | npc.floating] | None = None,
    maxiter: onp.ToInt | None = None,
    *,
    return_singular_vectors: Literal["vh"],
    solver: _Solver = "arpack",
    rng: onp.random.ToRNG | None = None,
    options: Mapping[str, object] | None = None,
) -> tuple[None, onp.Array1D[np.float64], onp.Array2D[ScalarT]]: ...
@overload  # return_singular_vectors="vh", f32|c64
def svds[ScalarT: npc.inexact32](
    A: _ToMatrix[ScalarT],
    k: onp.ToInt = 6,
    ncv: onp.ToInt | None = None,
    tol: onp.ToFloat = 0,
    which: _Which = "LM",
    v0: onp.ArrayND[ScalarT | npc.floating] | None = None,
    maxiter: onp.ToInt | None = None,
    *,
    return_singular_vectors: Literal["vh"],
    solver: _Solver = "arpack",
    rng: onp.random.ToRNG | None = None,
    options: Mapping[str, object] | None = None,
) -> tuple[None, onp.Array1D[np.float32], onp.Array2D[ScalarT]]: ...
@overload  # return_singular_vectors="vh", int|f16
def svds[ScalarT: np.float16 | npc.integer](  # `ScalarT` keeps mypy from matching `Any`-dtype input here
    A: _ToMatrix[ScalarT],
    k: onp.ToInt = 6,
    ncv: onp.ToInt | None = None,
    tol: onp.ToFloat = 0,
    which: _Which = "LM",
    v0: onp.ArrayND[npc.floating] | None = None,
    maxiter: onp.ToInt | None = None,
    *,
    return_singular_vectors: Literal["vh"],
    solver: _Solver = "arpack",
    rng: onp.random.ToRNG | None = None,
    options: Mapping[str, object] | None = None,
) -> tuple[None, onp.Array1D[np.float64], onp.Array2D[np.float64]]: ...
@overload  # random_state=<given>
@deprecated("The `random_state` keyword is deprecated and will be removed in SciPy 2.4.0. Use `rng` instead.")
def svds(
    A: _ToMatrix[npc.number],
    k: onp.ToInt = 6,
    ncv: onp.ToInt | None = None,
    tol: onp.ToFloat = 0,
    which: _Which = "LM",
    v0: onp.ArrayND[npc.inexact] | None = None,
    maxiter: onp.ToInt | None = None,
    return_singular_vectors: Literal["u", "vh"] | bool = True,
    solver: _Solver = "arpack",
    *,
    random_state: onp.random.ToRNG | None,
    options: Mapping[str, object] | None = None,
) -> tuple[onp.Array2D[Any] | Any, onp.Array1D[np.float64 | Any], onp.Array2D[Any] | Any] | Any: ...
