from collections.abc import Callable, Iterable, Sequence
from typing import Self, type_check_only
from typing_extensions import TypedDict

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc

from ._typing import BunchMixin

__all__ = ["multiscale_graphcorr"]

###

@type_check_only
class _MGCDict(TypedDict, closed=True):
    mgc_map: onp.Array2D[np.float64]
    opt_scale: Sequence[int | np.intp]  # list of size 2
    null_dist: onp.Array1D[np.float64]

###

class MGCResult(BunchMixin[tuple[np.float64, np.float64, _MGCDict]], tuple[np.float64, np.float64, _MGCDict]):
    stat: np.float64  # alias of `statistic` for backwards compatibility

    @property
    def statistic(self, /) -> np.float64: ...
    @property
    def pvalue(self, /) -> np.float64: ...
    @property
    def mgc_dict(self, /) -> _MGCDict: ...

    #
    def __new__(_cls, statistic: np.float64, pvalue: np.float64, mgc_dict: _MGCDict) -> Self: ...
    def __init__(self, /, statistic: np.float64, pvalue: np.float64, mgc_dict: _MGCDict) -> None: ...

def multiscale_graphcorr[T, R](
    x: onp.ArrayND[npc.floating | npc.integer | np.bool],
    y: onp.ArrayND[npc.floating | npc.integer | np.bool],
    compute_distance: Callable[[onp.ArrayND[np.float64]], onp.ArrayND[npc.floating]] | None = ...,
    reps: int = 1000,
    workers: int | Callable[[Callable[[T], R], Iterable[T]], Iterable[R]] = 1,
    is_twosamp: bool = False,
    random_state: onp.random.ToRNG | None = None,
) -> MGCResult: ...
