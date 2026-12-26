# turned off for this file: mypy wrongly flags these disjoint dtype tiers as overlapping
# mypy: disable-error-code="overload-overlap"
from typing import Any, Literal, Never, overload

import numpy as np
import optype as op
import optype.numpy as onp
import optype.numpy.compat as npc

from scipy._typing import XPArray

__all__ = ["polar"]

###

type _Tuple2[T] = tuple[T, T]
type _Side = Literal["left", "right"]

type _ASF64 = npc.floating64 | npc.floating80 | npc.integer64 | npc.integer32
type _AsC128 = npc.complexfloating128 | npc.complexfloating160

# workaround for mypy & pyright's failure to conform to the overload typing specification
type _JustAnyShape = tuple[Never, Never, Never, Never]

###

@overload  # array API
def polar[ArrayT: XPArray](a: ArrayT, side: _Side = "right") -> _Tuple2[ArrayT]: ...
@overload  # ?d ~f32 | ~f64 | ~c64 | ~c128  (workaround)
def polar[ScalarT: npc.inexact64 | npc.inexact32](
    a: onp.ArrayND[ScalarT, _JustAnyShape], side: _Side = "right"
) -> _Tuple2[onp.ArrayND[ScalarT]]: ...
@overload  # 2d +f64
def polar(a: onp.ToArrayStrict2D[float, _ASF64], side: _Side = "right") -> _Tuple2[onp.Array2D[np.float64]]: ...
@overload  # nd +f64
def polar(a: onp.ToArrayND[float, _ASF64], side: _Side = "right") -> _Tuple2[onp.ArrayND[np.float64]]: ...
@overload  # 2d ~f32
def polar(a: onp.ToFloat32Strict2D, side: _Side = "right") -> _Tuple2[onp.Array2D[np.float32]]: ...
@overload  # nd ~f32
def polar(a: onp.ToFloat32_ND, side: _Side = "right") -> _Tuple2[onp.ArrayND[np.float32]]: ...
@overload  # 2d ~c64
def polar(a: onp.ToJustComplex64Strict2D, side: _Side = "right") -> _Tuple2[onp.Array2D[np.complex64]]: ...
@overload  # nd ~c64
def polar(a: onp.ToJustComplex64_ND, side: _Side = "right") -> _Tuple2[onp.ArrayND[np.complex64]]: ...
@overload  # 2d ~c128
def polar(a: onp.ToArrayStrict2D[op.JustComplex, _AsC128], side: _Side = "right") -> _Tuple2[onp.Array2D[np.complex128]]: ...
@overload  # nd ~c128
def polar(a: onp.ToArrayND[op.JustComplex, _AsC128], side: _Side = "right") -> _Tuple2[onp.ArrayND[np.complex128]]: ...
@overload  # nd +complex
def polar(a: onp.ToComplexND, side: _Side = "right") -> _Tuple2[onp.ArrayND[Any]]: ...
