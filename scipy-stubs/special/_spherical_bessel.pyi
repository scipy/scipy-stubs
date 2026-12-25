from typing import Any, overload

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc

###

type _Inexact = npc.inexact32 | npc.inexact64
type _AsF64 = np.float64 | npc.integer64 | npc.integer32
type _ToF64 = float | _AsF64
type _ToF64_ND = onp.ToArrayND[float, _AsF64]

type _FloatND = onp.ArrayND[np.float64]
type _ComplexND = onp.ArrayND[np.complex128 | Any]

###
# Public functions.
# (with identical signatures)

# NOTE: mypy reports 12 false positive `overload-overlap` errors with `numpy<2.2`
# mypy: disable-error-code=overload-overlap

# pyright reports a false positive `reportOverlappingOverload` error on numpy<2.1
# pyright: reportOverlappingOverload=false

# pyright reports a false positive `reportOverlappingOverload` error on numpy<2.1
# pyright: reportOverlappingOverload=false

#
@overload  # (int, T) -> T
def spherical_jn[ScalarT: _Inexact](n: onp.ToInt, z: ScalarT, derivative: bool = False) -> ScalarT: ...
@overload  # (int, T[:, ...]) -> T[:, ...]
def spherical_jn[ScalarT: _Inexact, ShapeT: tuple[int, ...]](
    n: onp.ToInt, z: onp.ArrayND[ScalarT, ShapeT], derivative: bool = False
) -> onp.ArrayND[ScalarT, ShapeT]: ...
@overload  # (int, array-like T[:, ...]) -> T[:, ...]
def spherical_jn[ScalarT: _Inexact](
    n: onp.ToInt, z: onp.CanArrayND[ScalarT], derivative: bool = False
) -> onp.ArrayND[ScalarT]: ...
@overload  # (int[:, ...], T[...]) -> T[:, ...]
def spherical_jn[ScalarT: _Inexact](
    n: onp.ToIntND, z: ScalarT | onp.CanArrayND[ScalarT], derivative: bool = False
) -> onp.ArrayND[ScalarT]: ...
@overload  # (int, float) -> float
def spherical_jn(n: onp.ToInt, z: _ToF64, derivative: bool = False) -> np.float64: ...
@overload  # (int, float[:, ...]) -> float[:, ...]
def spherical_jn(n: onp.ToInt, z: _ToF64_ND, derivative: bool = False) -> _FloatND: ...
@overload  # (int[:, ...], float[...]) -> float[:, ...]
def spherical_jn(n: onp.ToIntND, z: _ToF64 | _ToF64_ND, derivative: bool = False) -> _FloatND: ...
@overload  # (int, +complex128) -> complex128 | Any
def spherical_jn(n: onp.ToInt, z: onp.ToComplex, derivative: bool = False) -> np.complex128 | Any: ...
@overload  # (int, +complex128[:, ...]) -> (complex128 | Any)[:, ...]
def spherical_jn(n: onp.ToInt, z: onp.ToComplexND, derivative: bool = False) -> _ComplexND: ...
@overload  # (int[:, ...], +complex128[...]) -> (complex128 | Any)[:, ...]
def spherical_jn(n: onp.ToIntND, z: onp.ToComplex | onp.ToComplexND, derivative: bool = False) -> _ComplexND: ...

#
@overload  # (int, T) -> T
def spherical_yn[ScalarT: _Inexact](n: onp.ToInt, z: ScalarT, derivative: bool = False) -> ScalarT: ...
@overload  # (int, T[:, ...]) -> T[:, ...]
def spherical_yn[ScalarT: _Inexact, ShapeT: tuple[int, ...]](
    n: onp.ToInt, z: onp.ArrayND[ScalarT, ShapeT], derivative: bool = False
) -> onp.ArrayND[ScalarT, ShapeT]: ...
@overload  # (int, array-like T[:, ...]) -> T[:, ...]
def spherical_yn[ScalarT: _Inexact](
    n: onp.ToInt, z: onp.CanArrayND[ScalarT], derivative: bool = False
) -> onp.ArrayND[ScalarT]: ...
@overload  # (int[:, ...], T[...]) -> T[:, ...]
def spherical_yn[ScalarT: _Inexact](
    n: onp.ToIntND, z: ScalarT | onp.CanArrayND[ScalarT], derivative: bool = False
) -> onp.ArrayND[ScalarT]: ...
@overload  # (int, float) -> float
def spherical_yn(n: onp.ToInt, z: _ToF64, derivative: bool = False) -> np.float64: ...
@overload  # (int, float[:, ...]) -> float[:, ...]
def spherical_yn(n: onp.ToInt, z: _ToF64_ND, derivative: bool = False) -> _FloatND: ...
@overload  # (int[:, ...], float[...]) -> float[:, ...]
def spherical_yn(n: onp.ToIntND, z: _ToF64 | _ToF64_ND, derivative: bool = False) -> _FloatND: ...
@overload  # (int, +complex128) -> complex128 | Any
def spherical_yn(n: onp.ToInt, z: onp.ToComplex, derivative: bool = False) -> np.complex128 | Any: ...
@overload  # (int, +complex128[:, ...]) -> (complex128 | Any)[:, ...]
def spherical_yn(n: onp.ToInt, z: onp.ToComplexND, derivative: bool = False) -> _ComplexND: ...
@overload  # (int[:, ...], +complex128[...]) -> (complex128 | Any)[:, ...]
def spherical_yn(n: onp.ToIntND, z: onp.ToComplex | onp.ToComplexND, derivative: bool = False) -> _ComplexND: ...

#
@overload  # (int, T) -> T
def spherical_in[ScalarT: _Inexact](n: onp.ToInt, z: ScalarT, derivative: bool = False) -> ScalarT: ...
@overload  # (int, T[:, ...]) -> T[:, ...]
def spherical_in[ScalarT: _Inexact, ShapeT: tuple[int, ...]](
    n: onp.ToInt, z: onp.ArrayND[ScalarT, ShapeT], derivative: bool = False
) -> onp.ArrayND[ScalarT, ShapeT]: ...
@overload  # (int, array-like T[:, ...]) -> T[:, ...]
def spherical_in[ScalarT: _Inexact](
    n: onp.ToInt, z: onp.CanArrayND[ScalarT], derivative: bool = False
) -> onp.ArrayND[ScalarT]: ...
@overload  # (int[:, ...], T[...]) -> T[:, ...]
def spherical_in[ScalarT: _Inexact](
    n: onp.ToIntND, z: ScalarT | onp.CanArrayND[ScalarT], derivative: bool = False
) -> onp.ArrayND[ScalarT]: ...
@overload  # (int, float) -> float
def spherical_in(n: onp.ToInt, z: _ToF64, derivative: bool = False) -> np.float64: ...
@overload  # (int, float[:, ...]) -> float[:, ...]
def spherical_in(n: onp.ToInt, z: _ToF64_ND, derivative: bool = False) -> _FloatND: ...
@overload  # (int[:, ...], float[...]) -> float[:, ...]
def spherical_in(n: onp.ToIntND, z: _ToF64 | _ToF64_ND, derivative: bool = False) -> _FloatND: ...
@overload  # (int, +complex128) -> complex128 | Any
def spherical_in(n: onp.ToInt, z: onp.ToComplex, derivative: bool = False) -> np.complex128 | Any: ...
@overload  # (int, +complex128[:, ...]) -> (complex128 | Any)[:, ...]
def spherical_in(n: onp.ToInt, z: onp.ToComplexND, derivative: bool = False) -> _ComplexND: ...
@overload  # (int[:, ...], +complex128[...]) -> (complex128 | Any)[:, ...]
def spherical_in(n: onp.ToIntND, z: onp.ToComplex | onp.ToComplexND, derivative: bool = False) -> _ComplexND: ...

#
@overload  # (int, T) -> T
def spherical_kn[ScalarT: _Inexact](n: onp.ToInt, z: ScalarT, derivative: bool = False) -> ScalarT: ...
@overload  # (int, T[:, ...]) -> T[:, ...]
def spherical_kn[ScalarT: _Inexact, ShapeT: tuple[int, ...]](
    n: onp.ToInt, z: onp.ArrayND[ScalarT, ShapeT], derivative: bool = False
) -> onp.ArrayND[ScalarT, ShapeT]: ...
@overload  # (int, array-like T[:, ...]) -> T[:, ...]
def spherical_kn[ScalarT: _Inexact](
    n: onp.ToInt, z: onp.CanArrayND[ScalarT], derivative: bool = False
) -> onp.ArrayND[ScalarT]: ...
@overload  # (int[:, ...], T[...]) -> T[:, ...]
def spherical_kn[ScalarT: _Inexact](
    n: onp.ToIntND, z: ScalarT | onp.CanArrayND[ScalarT], derivative: bool = False
) -> onp.ArrayND[ScalarT]: ...
@overload  # (int, float) -> float
def spherical_kn(n: onp.ToInt, z: _ToF64, derivative: bool = False) -> np.float64: ...
@overload  # (int, float[:, ...]) -> float[:, ...]
def spherical_kn(n: onp.ToInt, z: _ToF64_ND, derivative: bool = False) -> _FloatND: ...
@overload  # (int[:, ...], float[...]) -> float[:, ...]
def spherical_kn(n: onp.ToIntND, z: _ToF64 | _ToF64_ND, derivative: bool = False) -> _FloatND: ...
@overload  # (int, +complex128) -> complex128 | Any
def spherical_kn(n: onp.ToInt, z: onp.ToComplex, derivative: bool = False) -> np.complex128 | Any: ...
@overload  # (int, +complex128[:, ...]) -> (complex128 | Any)[:, ...]
def spherical_kn(n: onp.ToInt, z: onp.ToComplexND, derivative: bool = False) -> _ComplexND: ...
@overload  # (int[:, ...], +complex128[...]) -> (complex128 | Any)[:, ...]
def spherical_kn(n: onp.ToIntND, z: onp.ToComplex | onp.ToComplexND, derivative: bool = False) -> _ComplexND: ...
