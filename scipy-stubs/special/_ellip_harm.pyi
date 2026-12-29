from typing import Literal, overload

import numpy as np
import optype as op
import optype.numpy as onp

from ._ufuncs import _XPOrFloat
from scipy._typing import XPArray

__all__ = ["ellip_harm", "ellip_harm_2", "ellip_normal"]

#
@overload  # array API
def ellip_harm[ArrayT: XPArray](
    h2: _XPOrFloat[XPArray],
    k2: _XPOrFloat[XPArray],
    n: _XPOrFloat[XPArray],
    p: _XPOrFloat[XPArray],
    s: ArrayT,
    signm: Literal[-1, 1] = 1,
    signn: Literal[-1, 1] = 1,
) -> ArrayT: ...
@overload  # 0d
def ellip_harm(
    h2: onp.ToFloat,
    k2: onp.ToFloat,
    n: onp.ToInt | onp.ToJustFloat64,
    p: onp.ToFloat,
    s: onp.ToFloat,
    signm: Literal[-1, 1] = 1,
    signn: Literal[-1, 1] = 1,
) -> np.float64: ...
@overload  # Nd h2
def ellip_harm(
    h2: onp.ToFloatND,
    k2: onp.ToFloat | onp.ToFloatND,
    n: onp.ToInt | onp.ToIntND | onp.ToJustFloat64 | onp.ToJustFloat64_ND,
    p: onp.ToFloat | onp.ToFloatND,
    s: onp.ToFloat | onp.ToFloatND,
    signm: Literal[-1, 1] = 1,
    signn: Literal[-1, 1] = 1,
) -> onp.ArrayND[np.float64]: ...
@overload  # Nd k2
def ellip_harm(
    h2: onp.ToFloat | onp.ToFloatND,
    k2: onp.ToFloatND,
    n: onp.ToInt | onp.ToIntND | onp.ToJustFloat64 | onp.ToJustFloat64_ND,
    p: onp.ToFloat | onp.ToFloatND,
    s: onp.ToFloat | onp.ToFloatND,
    signm: Literal[-1, 1] = 1,
    signn: Literal[-1, 1] = 1,
) -> onp.ArrayND[np.float64]: ...
@overload  # Nd n
def ellip_harm(
    h2: onp.ToFloat | onp.ToFloatND,
    k2: onp.ToFloat | onp.ToFloatND,
    n: onp.ToIntND | onp.ToJustFloat64_ND,
    p: onp.ToFloat | onp.ToFloatND,
    s: onp.ToFloat | onp.ToFloatND,
    signm: Literal[-1, 1] = 1,
    signn: Literal[-1, 1] = 1,
) -> onp.ArrayND[np.float64]: ...
@overload  # Nd p
def ellip_harm(
    h2: onp.ToFloat | onp.ToFloatND,
    k2: onp.ToFloat | onp.ToFloatND,
    n: onp.ToInt | onp.ToIntND | onp.ToJustFloat64 | onp.ToJustFloat64_ND,
    p: onp.ToFloatND,
    s: onp.ToFloat | onp.ToFloatND,
    signm: Literal[-1, 1] = 1,
    signn: Literal[-1, 1] = 1,
) -> onp.ArrayND[np.float64]: ...
@overload  # Nd s
def ellip_harm(
    h2: onp.ToFloat | onp.ToFloatND,
    k2: onp.ToFloat | onp.ToFloatND,
    n: onp.ToInt | onp.ToIntND | onp.ToJustFloat64 | onp.ToJustFloat64_ND,
    p: onp.ToFloat | onp.ToFloatND,
    s: onp.ToFloatND,
    signm: Literal[-1, 1] = 1,
    signn: Literal[-1, 1] = 1,
) -> onp.ArrayND[np.float64]: ...

#
@overload  # array API
def ellip_harm_2[ArrayT: XPArray](
    h2: _XPOrFloat[XPArray], k2: _XPOrFloat[XPArray], n: _XPOrFloat[XPArray], p: _XPOrFloat[XPArray], s: ArrayT
) -> ArrayT: ...
@overload  # 0d
def ellip_harm_2(h2: onp.ToFloat, k2: onp.ToFloat, n: onp.ToFloat, p: onp.ToFloat, s: onp.ToFloat) -> onp.Array0D[np.float64]: ...
@overload  # Nd
def ellip_harm_2(
    h2: onp.ToFloat | onp.ToFloatND,
    k2: onp.ToFloat | onp.ToFloatND,
    n: onp.ToFloat | onp.ToFloatND,
    p: onp.ToFloat | onp.ToFloatND,
    s: onp.ToFloat | onp.ToFloatND,
) -> onp.ArrayND[np.float64]: ...

#
@overload  # array API
def ellip_normal[ArrayT: XPArray](
    h2: ArrayT, k2: _XPOrFloat[XPArray], n: _XPOrFloat[XPArray], p: _XPOrFloat[XPArray]
) -> ArrayT: ...
@overload  # array API
def ellip_normal[ArrayT: XPArray](
    h2: op.Just[float] | op.JustInt, k2: _XPOrFloat[XPArray], n: _XPOrFloat[XPArray], p: ArrayT
) -> ArrayT: ...
@overload  # 0d
def ellip_normal(h2: onp.ToFloat, k2: onp.ToFloat, n: onp.ToFloat, p: onp.ToFloat) -> onp.Array0D[np.float64]: ...
@overload  # Nd
def ellip_normal(
    h2: onp.ToFloat | onp.ToFloatND,
    k2: onp.ToFloat | onp.ToFloatND,
    n: onp.ToFloat | onp.ToFloatND,
    p: onp.ToFloat | onp.ToFloatND,
) -> onp.ArrayND[np.float64]: ...
