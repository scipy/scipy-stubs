from typing import Final, Literal, overload

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc

from scipy._typing import Tuple2
from scipy.sparse import csr_array, csr_matrix, sparray, spmatrix
from scipy.sparse._base import _spbase

###

type _Real = np.bool | npc.integer | npc.floating
type _Int1D = onp.Array1D[np.int32]

type _ToGraph = onp.ToFloat2D | _spbase[_Real, tuple[int, int]]

###

DTYPE: Final[type[np.float64]] = ...
ITYPE: Final[type[np.int32]] = ...

@overload
def connected_components(
    csgraph: _ToGraph, directed: bool = True, connection: Literal["weak", "strong"] = "weak", return_labels: Literal[True] = True
) -> tuple[int, _Int1D]: ...
@overload
def connected_components(
    csgraph: _ToGraph, directed: bool, connection: Literal["weak", "strong"], return_labels: Literal[False]
) -> int: ...
@overload
def connected_components(
    csgraph: _ToGraph, directed: bool = True, connection: Literal["weak", "strong"] = "weak", *, return_labels: Literal[False]
) -> int: ...

#
@overload
def breadth_first_tree(csgraph: spmatrix[_Real], i_start: onp.ToInt, directed: bool = True) -> csr_matrix[np.float64]: ...
@overload
def breadth_first_tree(
    csgraph: onp.ToFloat2D | sparray[_Real, tuple[int, int]], i_start: onp.ToInt, directed: bool = True
) -> csr_array[np.float64, tuple[int, int]]: ...

#
@overload
def depth_first_tree(csgraph: spmatrix[_Real], i_start: onp.ToInt, directed: bool = True) -> csr_matrix[np.float64]: ...
@overload
def depth_first_tree(
    csgraph: onp.ToFloat2D | sparray[_Real, tuple[int, int]], i_start: onp.ToInt, directed: bool = True
) -> csr_array[np.float64, tuple[int, int]]: ...

#
@overload
def breadth_first_order(
    csgraph: _ToGraph, i_start: onp.ToInt, directed: bool = True, return_predecessors: onp.ToTrue = True
) -> Tuple2[_Int1D]: ...
@overload
def breadth_first_order(csgraph: _ToGraph, i_start: onp.ToInt, directed: bool, return_predecessors: onp.ToFalse) -> _Int1D: ...
@overload
def breadth_first_order(
    csgraph: _ToGraph, i_start: onp.ToInt, directed: bool = True, *, return_predecessors: onp.ToFalse
) -> _Int1D: ...

#
@overload
def depth_first_order(
    csgraph: _ToGraph, i_start: onp.ToInt, directed: bool = True, return_predecessors: onp.ToTrue = True
) -> Tuple2[_Int1D]: ...
@overload
def depth_first_order(csgraph: _ToGraph, i_start: onp.ToInt, directed: bool, return_predecessors: onp.ToFalse) -> _Int1D: ...
@overload
def depth_first_order(
    csgraph: _ToGraph, i_start: onp.ToInt, directed: bool = True, *, return_predecessors: onp.ToFalse
) -> _Int1D: ...
