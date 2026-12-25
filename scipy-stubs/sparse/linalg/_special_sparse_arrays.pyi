from typing import Any, Final, Generic, Literal, SupportsIndex, overload
from typing_extensions import TypeVar

import numpy as np
import numpy.typing as npt
import optype.numpy as onp
import optype.numpy.compat as npc

from scipy.sparse import csr_array, dia_array
from scipy.sparse.linalg import LinearOperator

__all__ = ["LaplacianNd"]

###

type _ToShape = tuple[SupportsIndex, *tuple[SupportsIndex, ...]]
type _BCs = Literal["dirichlet", "neumann", "periodic"]

_SCT = TypeVar("_SCT", bound=npc.integer | npc.floating, default=Any)

###

class LaplacianNd(LinearOperator[_SCT], Generic[_SCT]):
    grid_shape: Final[onp.AtLeast1D[Any]]
    boundary_conditions: Final[_BCs]

    @overload  # default dtype (int8)
    def __new__(cls, /, grid_shape: _ToShape, *, boundary_conditions: _BCs = "neumann") -> LaplacianNd[np.int8]: ...
    @overload  # know dtype
    def __new__(
        cls, /, grid_shape: _ToShape, *, boundary_conditions: _BCs = "neumann", dtype: onp.ToDType[_SCT]
    ) -> LaplacianNd[_SCT]: ...
    @overload  # unknow dtype
    def __new__(
        cls, /, grid_shape: _ToShape, *, boundary_conditions: _BCs = "neumann", dtype: npt.DTypeLike
    ) -> LaplacianNd[Any]: ...

    #
    @overload  # default dtype (int8)
    def __init__(self: LaplacianNd[np.int8], /, grid_shape: _ToShape, *, boundary_conditions: _BCs = "neumann") -> None: ...
    @overload  # know dtype
    def __init__(self, /, grid_shape: _ToShape, *, boundary_conditions: _BCs = "neumann", dtype: onp.ToDType[_SCT]) -> None: ...
    @overload  # unknow dtype
    def __init__(self, /, grid_shape: _ToShape, *, boundary_conditions: _BCs = "neumann", dtype: npt.DTypeLike) -> None: ...

    #
    def eigenvalues(self, /, m: onp.ToJustInt | None = None) -> onp.Array1D[np.float64]: ...
    def eigenvectors(self, /, m: onp.ToJustInt | None = None) -> onp.Array2D[np.float64]: ...
    def toarray(self, /) -> onp.Array2D[_SCT]: ...
    def tosparse(self, /) -> dia_array[_SCT] | csr_array[_SCT]: ...
