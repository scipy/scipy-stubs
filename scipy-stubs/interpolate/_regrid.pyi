from collections.abc import Sequence
from typing import Final

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc

from ._ndbspline import NdBSpline
from scipy._typing import Float1D, Float2D
from scipy.sparse import csr_array

type _ToBBox = Sequence[onp.ToFloat | None]

###

TOL: Final = 0.001

class PackedMatrix:
    a: Float2D
    offset: onp.Array1D[np.int64]
    nc: int

    @property
    def shape(self, /) -> tuple[int, int]: ...

    #
    def __init__(self, /, a: Float2D, offset: onp.Array1D[np.int64], nc: int) -> None: ...
    def todense(self, /) -> Float2D: ...
    def tocsr(self, /, k: int, m: int, len_t: int) -> csr_array[np.float64, tuple[int, int]]: ...

class F:
    Ax: PackedMatrix
    Dx: PackedMatrix
    Ay: PackedMatrix
    Dy: PackedMatrix
    Q: Float2D
    kx: int
    tx: Float1D
    x_x: Float1D
    ky: int
    ty: Float1D
    x_y: Float1D
    z: Float2D

    C: Float2D  # set in __call__
    fp: float  # set in __call__

    def __init__(
        self,
        /,
        Ax: PackedMatrix,
        Dx: PackedMatrix,
        Ay: PackedMatrix,
        Dy: PackedMatrix,
        Q: Float2D,
        kx: int,
        tx: Float1D,
        x_x: Float1D,
        ky: int,
        ty: Float1D,
        x_y: Float1D,
        z: Float2D,
    ) -> None: ...
    def __call__(self, /, p: float) -> float: ...

#
def _ndbspline_call_like_bivariate[ScalarT: npc.inexact64](
    ndbs: NdBSpline[ScalarT], x: onp.ToFloat1D, y: onp.ToFloat1D, dx: int = 0, dy: int = 0, grid: bool = True
) -> onp.ArrayND[ScalarT]: ...

#
def return_NdBSpline(fp: float, tck: tuple[Float1D, Float1D, Float2D], degrees: tuple[int, int]) -> NdBSpline[np.float64]: ...

#
def _stack_augmented_fitpack(
    A: PackedMatrix, D: PackedMatrix, nc: int, k: int, p: float
) -> tuple[Float2D, onp.Array1D[np.int64], int]: ...

#
def _solve_2d_fitpack(
    Ax: PackedMatrix,
    Ay: PackedMatrix,
    Q: Float2D,
    p: float,
    kx: int,
    tx: Float1D,
    x_x: Float1D,
    ky: int,
    ty: Float1D,
    x_y: Float1D,
    z: Float2D,
    Dx: PackedMatrix | None = None,
    Dy: PackedMatrix | None = None,
) -> tuple[Float2D, float, Float2D]: ...

#
def _p_search_hit_s(
    Ax: PackedMatrix,
    Dx: PackedMatrix,
    Ay: PackedMatrix,
    Dy: PackedMatrix,
    Q: Float2D,
    kx: int,
    tx: Float1D,
    x_x: Float1D,
    ky: int,
    ty: Float1D,
    x_y: Float1D,
    z: Float2D,
    s: float,
    fp0: float | None,
    *,
    p_init: float = 1.0,
    tol_rel: float = 1e-3,
    maxit: int = 40,
) -> tuple[float, Float2D, float]: ...

#
def _apply_bbox_grid(
    x: Float1D, y: Float1D, Z: Float2D, bbox: _ToBBox
) -> tuple[Float1D, Float1D, Float2D, slice | onp.Array1D[np.intp], slice | onp.Array1D[np.intp]]: ...

#
def _build_design_matrices(
    x: Float1D, y: Float1D, z: Float2D, tx: Float1D, ty: Float1D, kx: int, ky: int
) -> tuple[PackedMatrix, PackedMatrix, Float2D]: ...

#
def _initialise_knots(m: int, xb: float, xe: float, k: int, nest: int | None = None) -> tuple[Float1D, int, int, int]: ...

#
def _add_knots(
    x: Float1D,
    k: int,
    s: float,
    t: Float1D,
    nmin: int,
    nmax: int,
    nest: int,
    fp: float,
    fpold: float | None,
    residuals: Float1D,
    nplus: int | None,
) -> tuple[Float1D, int]: ...

#
def _regrid_fitpack(
    x: onp.ToFloat1D,
    y: onp.ToFloat1D,
    Z: onp.ToFloat2D,
    *,
    kx: int = 3,
    ky: int = 3,
    s: float = 0.0,
    maxit: int = 50,
    nestx: int | None = None,
    nesty: int | None = None,
    bbox: _ToBBox | None = None,
) -> NdBSpline[np.float64]: ...

#
def _regrid(
    x: onp.ToFloat1D,
    y: onp.ToFloat1D,
    z: onp.ToFloat2D,
    *,
    bbox: _ToBBox | None = None,
    kx: int = 3,
    ky: int = 3,
    s: float = 0.0,
    maxit: int = 50,
) -> NdBSpline[np.float64]: ...
