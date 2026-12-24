# turned off for this file: mypy wrongly flags these types as overlapping
# mypy: disable-error-code="overload-overlap"
from typing import overload

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc

__all__ = ["ldl"]

type _Int1D = onp.Array1D[np.int32]
type _IntND = onp.ArrayND[np.int32]

type _Float2D = onp.Array2D[np.float32 | np.float64]
type _FloatND = onp.ArrayND[np.float32 | np.float64]
type _ComplexND = onp.ArrayND[np.complex64 | np.complex128]
type _InexactND = onp.ArrayND[np.float32 | np.float64 | np.complex64 | np.complex128]

###

@overload  # 2d: -> float64
def ldl(
    A: onp.ToArrayStrict2D[float, npc.floating64 | npc.integer64 | npc.integer32],
    lower: onp.ToBool = True,
    hermitian: bool = True,
    overwrite_a: bool = False,
    check_finite: bool = True,
) -> tuple[onp.Array2D[np.float64], onp.Array2D[np.float64], _Int1D]: ...
@overload  # 2d: float32 -> float32
def ldl(
    A: onp.ToArrayStrict2D[np.float32, np.float32],
    lower: onp.ToBool = True,
    hermitian: bool = True,
    overwrite_a: bool = False,
    check_finite: bool = True,
) -> tuple[onp.Array2D[np.float32], onp.Array2D[np.float32], _Int1D]: ...
@overload  # 2d: real -> float32 | float64
def ldl(
    A: onp.ToFloatStrict2D, lower: onp.ToBool = True, hermitian: bool = True, overwrite_a: bool = False, check_finite: bool = True
) -> tuple[_Float2D, _Float2D, _Int1D]: ...
@overload  # nd: -> float64
def ldl(
    A: onp.ToArrayND[float, npc.floating64 | npc.integer64 | npc.integer32],
    lower: onp.ToBool = True,
    hermitian: bool = True,
    overwrite_a: bool = False,
    check_finite: bool = True,
) -> tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64], _IntND]: ...
@overload  # nd: float32 -> float32
def ldl(
    A: onp.ToArrayND[np.float32, np.float32],
    lower: onp.ToBool = True,
    hermitian: bool = True,
    overwrite_a: bool = False,
    check_finite: bool = True,
) -> tuple[onp.ArrayND[np.float32], onp.ArrayND[np.float32], _IntND]: ...
@overload  # nd: real -> float32 | float64
def ldl(
    A: onp.ToFloat | onp.ToFloatND,
    lower: onp.ToBool = True,
    hermitian: bool = True,
    overwrite_a: bool = False,
    check_finite: bool = True,
) -> tuple[_FloatND, _FloatND, _IntND]: ...
@overload  # 2d: -> complex128
def ldl(
    A: onp.ToJustComplex128Strict2D,
    lower: onp.ToBool = True,
    hermitian: bool = True,
    overwrite_a: bool = False,
    check_finite: bool = True,
) -> tuple[onp.Array2D[np.complex128], onp.Array2D[np.complex128], _Int1D]: ...
@overload  # 2d: complex64 -> complex64
def ldl(
    A: onp.ToArrayStrict2D[np.complex64, np.complex64],
    lower: onp.ToBool = True,
    hermitian: bool = True,
    overwrite_a: bool = False,
    check_finite: bool = True,
) -> tuple[onp.Array2D[np.complex64], onp.Array2D[np.complex64], _Int1D]: ...
@overload  # nd: -> complex128
def ldl(
    A: onp.ToJustComplex128_ND,
    lower: onp.ToBool = True,
    hermitian: bool = True,
    overwrite_a: bool = False,
    check_finite: bool = True,
) -> tuple[onp.ArrayND[np.complex128], onp.ArrayND[np.complex128], _IntND]: ...
@overload  # nd: complex64 -> complex64
def ldl(
    A: onp.ToArrayND[np.complex64, np.complex64],
    lower: onp.ToBool = True,
    hermitian: bool = True,
    overwrite_a: bool = False,
    check_finite: bool = True,
) -> tuple[onp.ArrayND[np.complex64], onp.ArrayND[np.complex64], _IntND]: ...
@overload  # nd: complex -> complex64 | complex128
def ldl(
    A: onp.ToJustComplexND, lower: onp.ToBool = True, hermitian: bool = True, overwrite_a: bool = False, check_finite: bool = True
) -> tuple[_ComplexND, _ComplexND, _IntND]: ...
@overload  # nd: -> f32 | f64 | c64 | c128
def ldl(
    A: onp.ToComplex | onp.ToComplexND,
    lower: onp.ToBool = True,
    hermitian: bool = True,
    overwrite_a: bool = False,
    check_finite: bool = True,
) -> tuple[_InexactND, _InexactND, _IntND]: ...
