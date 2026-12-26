from typing import overload

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc

from scipy._typing import XPArray

###

type _ToF32 = np.float32 | np.float16 | npc.integer16 | npc.integer8 | np.bool

###

@overload  # array API
def sepfir2d[ArrayT: XPArray](input: ArrayT, hrow: XPArray, hcol: XPArray) -> ArrayT: ...
@overload  # f64
def sepfir2d(
    input: onp.ToArray2D[float, np.float64 | npc.integer64 | npc.integer32], hrow: onp.ToFloat64_1D, hcol: onp.ToFloat64_1D
) -> onp.Array2D[np.float64]: ...
@overload  # f32
def sepfir2d(
    input: onp.Array2D[_ToF32], hrow: onp.ToArray1D[float, _ToF32], hcol: onp.ToArray1D[float, _ToF32]
) -> onp.Array2D[np.float32]: ...
@overload  # c128
def sepfir2d(
    input: onp.ToJustComplex128_2D, hrow: onp.ToComplex128_1D, hcol: onp.ToComplex128_1D
) -> onp.Array2D[np.complex128]: ...
@overload  # c64
def sepfir2d(
    input: onp.Array2D[npc.complexfloating64],
    hrow: onp.ToArray1D[complex, np.complex64 | _ToF32],
    hcol: onp.ToArray1D[complex, np.complex64 | _ToF32],
) -> onp.Array2D[np.complex64]: ...
@overload  # fallback
def sepfir2d(input: onp.ToComplex2D, hrow: onp.ToComplex1D, hcol: onp.ToComplex1D) -> onp.Array2D: ...

# undocumented
@overload
def symiirorder1_ic(
    input: onp.ArrayND[npc.floating64 | npc.integer, tuple[int] | tuple[int, int]], z1: float, precision: float = -1.0, /
) -> onp.Array2D[np.float64]: ...
@overload
def symiirorder1_ic(
    input: onp.ArrayND[npc.floating32 | npc.floating16, tuple[int] | tuple[int, int]], z1: float, precision: float = -1.0, /
) -> onp.Array2D[np.float32]: ...
@overload
def symiirorder1_ic(
    input: onp.ArrayND[npc.complexfloating128, tuple[int] | tuple[int, int]], z1: float, precision: float = -1.0, /
) -> onp.Array2D[np.complex128]: ...
@overload
def symiirorder1_ic(
    input: onp.ArrayND[npc.complexfloating64, tuple[int] | tuple[int, int]], z1: float, precision: float = -1.0, /
) -> onp.Array2D[np.complex64]: ...

# undocumented
@overload
def symiirorder2_ic_fwd(
    input: onp.ArrayND[npc.floating64 | npc.integer, tuple[int] | tuple[int, int]],
    r: float,
    omega: float,
    precision: float = -1.0,
    /,
) -> onp.Array2D[np.float64]: ...
@overload
def symiirorder2_ic_fwd(
    input: onp.ArrayND[npc.floating32 | npc.floating16, tuple[int] | tuple[int, int]],
    r: float,
    omega: float,
    precision: float = -1.0,
    /,
) -> onp.Array2D[np.float32]: ...
@overload
def symiirorder2_ic_fwd(
    input: onp.ArrayND[npc.complexfloating128, tuple[int] | tuple[int, int]], r: float, omega: float, precision: float = -1.0, /
) -> onp.Array2D[np.complex128]: ...
@overload
def symiirorder2_ic_fwd(
    input: onp.ArrayND[npc.complexfloating64, tuple[int] | tuple[int, int]], r: float, omega: float, precision: float = -1.0, /
) -> onp.Array2D[np.complex64]: ...

# undocumented
@overload
def symiirorder2_ic_bwd(
    input: onp.ArrayND[npc.floating64 | npc.integer, tuple[int] | tuple[int, int]],
    r: float,
    omega: float,
    precision: float = -1.0,
    /,
) -> onp.Array2D[np.float64]: ...
@overload
def symiirorder2_ic_bwd(
    input: onp.ArrayND[npc.floating32 | npc.floating16, tuple[int] | tuple[int, int]],
    r: float,
    omega: float,
    precision: float = -1.0,
    /,
) -> onp.Array2D[np.float32]: ...
@overload
def symiirorder2_ic_bwd(
    input: onp.ArrayND[npc.complexfloating128, tuple[int] | tuple[int, int]], r: float, omega: float, precision: float = -1.0, /
) -> onp.Array2D[np.complex128]: ...
@overload
def symiirorder2_ic_bwd(
    input: onp.ArrayND[npc.complexfloating64, tuple[int] | tuple[int, int]], r: float, omega: float, precision: float = -1.0, /
) -> onp.Array2D[np.complex64]: ...
