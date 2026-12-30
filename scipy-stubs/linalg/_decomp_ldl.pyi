# turned off for this file: mypy wrongly flags these types as overlapping
# mypy: disable-error-code="overload-overlap"
from typing import Any, overload

import numpy as np
import optype as op
import optype.numpy as onp
import optype.numpy.compat as npc

from ._typing import as_c128, as_f64
from scipy._typing import XPArray

__all__ = ["ldl"]

type _Int1D = onp.Array1D[np.int32]
type _IntND = onp.ArrayND[np.int32]

###

@overload  # array API
def ldl[ArrayT: XPArray](
    A: ArrayT, lower: onp.ToBool = True, hermitian: bool = True, overwrite_a: bool = False, check_finite: bool = True
) -> tuple[ArrayT, ArrayT, ArrayT]: ...
@overload  # 2d: -> float64
def ldl(
    A: onp.ToArrayStrict2D[float, as_f64],
    lower: onp.ToBool = True,
    hermitian: bool = True,
    overwrite_a: bool = False,
    check_finite: bool = True,
) -> tuple[onp.Array2D[np.float64], onp.Array2D[np.float64], _Int1D]: ...
@overload  # 2d: -> float32
def ldl(
    A: onp.ToArrayStrict2D[np.float32, onp.ToFloat32],
    lower: onp.ToBool = True,
    hermitian: bool = True,
    overwrite_a: bool = False,
    check_finite: bool = True,
) -> tuple[onp.Array2D[np.float32], onp.Array2D[np.float32], _Int1D]: ...
@overload  # 2d: -> complex128
def ldl(
    A: onp.ToArrayStrict2D[op.JustComplex, as_c128],
    lower: onp.ToBool = True,
    hermitian: bool = True,
    overwrite_a: bool = False,
    check_finite: bool = True,
) -> tuple[onp.Array2D[np.complex128], onp.Array2D[np.complex128], _Int1D]: ...
@overload  # 2d: ~complexfloating
def ldl[ScalarT: npc.complexfloating](
    A: onp.ToArrayStrict2D[ScalarT, ScalarT],
    lower: onp.ToBool = True,
    hermitian: bool = True,
    overwrite_a: bool = False,
    check_finite: bool = True,
) -> tuple[onp.Array2D[ScalarT], onp.Array2D[ScalarT], _Int1D]: ...
@overload  # nd: -> float64
def ldl(
    A: onp.ToArrayND[float, as_f64],
    lower: onp.ToBool = True,
    hermitian: bool = True,
    overwrite_a: bool = False,
    check_finite: bool = True,
) -> tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64], _IntND]: ...
@overload  # nd: -> float32
def ldl(
    A: onp.ToArrayND[np.float32, onp.ToFloat32],
    lower: onp.ToBool = True,
    hermitian: bool = True,
    overwrite_a: bool = False,
    check_finite: bool = True,
) -> tuple[onp.ArrayND[np.float32], onp.ArrayND[np.float32], _IntND]: ...
@overload  # nd: -> complex128
def ldl(
    A: onp.ToArrayND[op.JustComplex, as_c128],
    lower: onp.ToBool = True,
    hermitian: bool = True,
    overwrite_a: bool = False,
    check_finite: bool = True,
) -> tuple[onp.ArrayND[np.complex128], onp.ArrayND[np.complex128], _IntND]: ...
@overload  # nd: ~complexfloating
def ldl[ScalarT: npc.complexfloating](
    A: onp.ToArrayND[ScalarT, ScalarT],
    lower: onp.ToBool = True,
    hermitian: bool = True,
    overwrite_a: bool = False,
    check_finite: bool = True,
) -> tuple[onp.ArrayND[ScalarT], onp.ArrayND[ScalarT], _IntND]: ...
@overload  # 2d: real, fallback
def ldl(
    A: onp.ToFloatStrict2D, lower: onp.ToBool = True, hermitian: bool = True, overwrite_a: bool = False, check_finite: bool = True
) -> tuple[onp.Array2D[np.float64 | Any], onp.Array2D[np.float64 | Any], _Int1D]: ...
@overload  # nd: fallback
def ldl(
    A: onp.ToComplexND, lower: onp.ToBool = True, hermitian: bool = True, overwrite_a: bool = False, check_finite: bool = True
) -> tuple[onp.ArrayND[np.float64 | Any], onp.ArrayND[np.float64 | Any], _IntND]: ...
