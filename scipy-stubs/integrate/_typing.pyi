# type-check-only typing utilities used internally by scipy-stubs, with no guarantee of API stability

from typing import Literal, NotRequired, type_check_only
from typing_extensions import TypedDict

import numpy as np
import optype.numpy as onp

from scipy._typing import FloatLike, IntLike

__all__ = "QuadInfoDict", "QuadOpts", "QuadWeights"

type QuadWeights = Literal["cos", "sin", "alg", "alg-loga", "alg-logb", "alg-log", "cauchy"]

@type_check_only
class QuadOpts(TypedDict, total=False):
    epsabs: FloatLike
    epsrel: FloatLike
    limit: IntLike
    points: onp.ToFloat1D
    weight: QuadWeights
    wvar: FloatLike | tuple[FloatLike, FloatLike]
    wopts: tuple[IntLike, onp.ArrayND[np.float32 | np.float64]]

@type_check_only
class QuadInfoDict(TypedDict, closed=True):
    neval: int
    last: int
    alist: onp.Array1D[np.float64]
    blist: onp.Array1D[np.float64]
    rlist: onp.Array1D[np.float64]
    elist: onp.Array1D[np.float64]
    iord: onp.Array1D[np.int32]

    # if `points` is provided
    pts: NotRequired[onp.Array1D[np.float64]]
    level: NotRequired[onp.Array1D[np.int32]]
    ndin: NotRequired[onp.Array1D[np.int32]]

    # finite integration limits
    momcom: NotRequired[int]
    nnlog: NotRequired[onp.Array1D[np.int32]]
    chebmo: NotRequired[onp.Array2D[np.float64]]

    # single infitite integration limit and numerical error
    lst: NotRequired[int]
    rslst: NotRequired[onp.Array1D[np.float64]]
    erlst: NotRequired[onp.Array1D[np.float64]]
    ierlst: NotRequired[onp.Array1D[np.int32]]
