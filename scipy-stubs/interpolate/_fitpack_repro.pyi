from collections.abc import Callable, Generator
from typing import Any, Final, Literal, overload, type_check_only

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc

from ._bsplines import BSpline
from scipy._typing import XPArray

type _Float = float | np.float32 | np.float64 | np.longdouble
type _Float64 = float | np.float64

type _BCType = Literal["periodic", "not-a-knot"]

@type_check_only
class _RootRatiBunch(Bunch):
    root: _Float
    converged: bool
    iterations: int
    ier: Literal[0, 2, 3]

###

# private (yet exported) api

TOL: Final = 0.001
MAXIT: Final = 20

class F:  # undocumented
    x: onp.Array1D[np.float64]
    y: onp.Array1D[np.float64]
    t: onp.Array1D[np.float64]
    k: int
    w: onp.Array1D[np.float64] | None
    s: float

    YY: onp.Array2D[np.float64]
    AA: onp.Array2D[np.float64]
    offset: onp.Array1D[np.int64]

    nc: int
    b: onp.Array2D[np.float64]

    spl: BSpline  # set in __call__

    def __init__(
        self,
        /,
        x: onp.Array1D[np.float64],
        y: onp.Array1D[np.float64],
        t: onp.Array1D[np.float64],
        k: int,
        s: _Float64,
        w: onp.Array1D[np.float64] | None = None,
        *,
        R: onp.Array2D[np.float64] | None = None,
        Y: onp.Array2D[np.float64] | None = None,
    ) -> None: ...
    def __call__(self, /, p: float) -> float: ...

class Fperiodic:  # undocumented
    x: onp.Array1D[np.float64]
    y: onp.Array2D[np.float64]
    t: onp.Array1D[np.float64]
    k: int
    s: float
    w: onp.Array1D[np.float64] | None

    G1_: onp.Array2D[np.float64]
    G2_: onp.Array2D[np.float64]
    H1_: onp.Array2D[np.float64]
    H2_: onp.Array2D[np.float64]
    Z_: onp.Array2D[np.float64]
    offset_: onp.Array1D[np.float64]

    def __init__(
        self,
        /,
        x: onp.Array1D[np.float64],
        y: onp.Array2D[np.float64],
        t: onp.Array1D[np.float64],
        k: int,
        s: float,
        w: onp.Array1D[np.float64] | None = None,
        *,
        R: onp.Array2D[np.float64] | None = None,
        Y: onp.Array2D[np.float64] | None = None,
        A1: onp.Array2D[np.float64] | None = None,
        A2: onp.Array2D[np.float64] | None = None,
        Z: onp.Array2D[np.float64] | None = None,
    ) -> None: ...
    def __call__(self, /, p: float) -> float: ...

# undocumented
class Bunch:
    def __init__(self, /, **kwargs: Any) -> None: ...

#
def add_knot(
    x: onp.Array1D[np.float64], t: onp.Array1D[np.float64], k: int, residuals: onp.Array1D[np.float64], periodic: bool = False
) -> onp.Array1D[np.float64]: ...  # undocumented

#
def prodd(t: onp.Array1D[np.float64], i: int, j: int, k: int) -> _Float64: ...  # undocumented

#
def disc(t: onp.ArrayND[npc.floating], k: int) -> tuple[onp.Array2D[np.float64], onp.Array1D[np.int64], int]: ...  # undocumented

#
def fprati(
    p1: onp.ToFloat, f1: onp.ToFloat, p2: onp.ToFloat, f2: onp.ToFloat, p3: onp.ToFloat, f3: onp.ToFloat
) -> _Float: ...  # undocumented

#
def root_rati(
    f: Callable[[float], onp.ToFloat],
    p0: onp.ToFloat,
    bracket: tuple[tuple[onp.ToFloat, onp.ToFloat], tuple[onp.ToFloat, onp.ToFloat]],
    acc: onp.ToFloat,
    maxit: int = 20,
) -> _RootRatiBunch: ...  # undocumented

# public api

@overload  # array API
def generate_knots[ArrayT: XPArray](
    x: ArrayT,
    y: XPArray,
    *,
    w: XPArray | None = None,
    xb: onp.ToFloat | XPArray | None = None,
    xe: onp.ToFloat | XPArray | None = None,
    k: onp.ToJustInt = 3,
    s: onp.ToFloat = 0,
    nest: onp.ToJustInt | None = None,
    bc_type: _BCType | None = None,
) -> Generator[ArrayT]: ...
@overload
def generate_knots(
    x: onp.ToFloat1D,
    y: onp.ToFloat1D,
    *,
    w: onp.ToFloat1D | None = None,
    xb: onp.ToFloat | None = None,
    xe: onp.ToFloat | None = None,
    k: onp.ToJustInt = 3,
    s: onp.ToFloat = 0,
    nest: onp.ToJustInt | None = None,
    bc_type: _BCType | None = None,
) -> Generator[onp.Array1D[np.float64]]: ...

#
@overload  # array API  (`t` is only supported for NumPy)
def make_splrep[ArrayT: XPArray](
    x: ArrayT,
    y: XPArray,
    *,
    w: XPArray | None = None,
    xb: onp.ToFloat | XPArray | None = None,
    xe: onp.ToFloat | XPArray | None = None,
    k: onp.ToJustInt = 3,
    s: onp.ToFloat = 0,
    t: None = None,
    nest: onp.ToJustInt | None = None,
    bc_type: _BCType | None = None,
) -> BSpline[np.float64, ArrayT]: ...
@overload
def make_splrep(
    x: onp.ToFloat1D,
    y: onp.ToFloat1D,
    *,
    w: onp.ToFloat1D | None = None,
    xb: onp.ToFloat | None = None,
    xe: onp.ToFloat | None = None,
    k: onp.ToJustInt = 3,
    s: onp.ToFloat = 0,
    t: onp.ToFloat1D | None = None,
    nest: onp.ToJustInt | None = None,
    bc_type: _BCType | None = None,
) -> BSpline: ...

#
@overload  # array API  (`t` is only supported for NumPy)
def make_splprep[ArrayT: XPArray](
    x: list[ArrayT],
    *,
    w: XPArray | None = None,
    u: XPArray | None = None,
    ub: onp.ToFloat | XPArray | None = None,
    ue: onp.ToFloat | XPArray | None = None,
    k: onp.ToJustInt = 3,
    s: onp.ToFloat = 0,
    t: None = None,
    nest: onp.ToJustInt | None = None,
    bc_type: _BCType | None = None,
) -> tuple[BSpline[np.float64, ArrayT], ArrayT]: ...
@overload
def make_splprep(
    x: onp.ToFloat2D,
    *,
    w: onp.ToFloat1D | None = None,
    u: onp.ToFloat1D | None = None,
    ub: onp.ToFloat | None = None,
    ue: onp.ToFloat | None = None,
    k: onp.ToJustInt = 3,
    s: onp.ToFloat = 0,
    t: onp.ToFloat1D | None = None,
    nest: onp.ToJustInt | None = None,
    bc_type: _BCType | None = None,
) -> tuple[BSpline, onp.Array1D[np.float64]]: ...
