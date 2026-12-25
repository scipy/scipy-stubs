from typing import Any, Never, overload

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc

__all__ = ["ishermitian", "issymmetric"]

###

# see `scipy/linalg/_cythonized_array_utils.pxd`; `np.bool` is also supported
type _Numeric = npc.integer | np.float32 | np.float64 | npc.floating80 | np.complex64 | np.complex128 | np.bool

# workaround for mypy & pyright's failure to conform to the overload typing specification
type _JustAnyShape = tuple[Never, Never]

###

@overload  # ?d  (workaround)
def issymmetric(
    a: onp.ArrayND[_Numeric, _JustAnyShape], atol: onp.ToFloat | None = None, rtol: onp.ToFloat | None = None
) -> bool | Any: ...
@overload  # 2d
def issymmetric(a: onp.Array2D[_Numeric], atol: onp.ToFloat | None = None, rtol: onp.ToFloat | None = None) -> bool: ...
@overload  # >=3d
def issymmetric[ShapeT: onp.AtLeast3D](
    a: onp.ArrayND[_Numeric, ShapeT], atol: onp.ToFloat | None = None, rtol: onp.ToFloat | None = None
) -> onp.ArrayND[np.bool]: ...
@overload  # fallback
def issymmetric(a: onp.CanArrayND[_Numeric], atol: onp.ToFloat | None = None, rtol: onp.ToFloat | None = None) -> bool | Any: ...

#
@overload  # ?d  (workaround)
def ishermitian(
    a: onp.ArrayND[_Numeric, _JustAnyShape], atol: onp.ToFloat | None = None, rtol: onp.ToFloat | None = None
) -> bool | Any: ...
@overload  # 2d
def ishermitian(a: onp.Array2D[_Numeric], atol: onp.ToFloat | None = None, rtol: onp.ToFloat | None = None) -> bool: ...
@overload  # >=3d
def ishermitian[ShapeT: onp.AtLeast3D](
    a: onp.ArrayND[_Numeric, ShapeT], atol: onp.ToFloat | None = None, rtol: onp.ToFloat | None = None
) -> onp.ArrayND[np.bool]: ...
@overload  # fallback
def ishermitian(a: onp.CanArrayND[_Numeric], atol: onp.ToFloat | None = None, rtol: onp.ToFloat | None = None) -> bool | Any: ...
