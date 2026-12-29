from collections.abc import Iterator, Sequence
from types import EllipsisType, GenericAlias
from typing import Any, Generic, Never, Protocol, Self, SupportsIndex, overload, override, type_check_only
from typing_extensions import TypeVar

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc

from ._rotation import Rotation
from scipy._typing import XPArray

__all__ = ["RigidTransform"]

###

_ShapeT_co = TypeVar("_ShapeT_co", bound=tuple[int, ...], default=tuple[Any, ...], covariant=True)
# `None` means NumPy; the bound is `Any` for the same reason as in `._rotation`
_ArrayT_co = TypeVar("_ArrayT_co", bound=Any, default=None, covariant=True)

type _JustAnyShape = tuple[Never, Never, Never]
type _ToFloatStrictND = onp.ArrayND[npc.floating | npc.integer, _JustAnyShape]

type _Transformable[ShapeT: tuple[int, ...], ArrayT] = RigidTransform[ShapeT, ArrayT] | Rotation[ShapeT, ArrayT]

###

def normalize_dual_quaternion(dual_quat: onp.ArrayND[np.float64]) -> onp.ArrayND[np.float64]: ...  # undocumented
def _create_transformation_matrix(
    translations: onp.ToFloatND, rotation_matrices: onp.ToFloatND, single: bool
) -> onp.ArrayND[np.float64]: ...  # undocumented

@type_check_only
class _CanAsExpCoords[ArrayT](Protocol):
    def as_exp_coords(self, /) -> ArrayT: ...

class RigidTransform(Generic[_ShapeT_co, _ArrayT_co]):
    @classmethod
    def __class_getitem__(cls, t: object | type, /) -> GenericAlias: ...

    #
    @property
    def single(self, /) -> bool: ...
    @property
    def shape(self, /) -> _ShapeT_co: ...
    @property
    def rotation(self, /) -> Rotation[_ShapeT_co, _ArrayT_co]: ...
    @property  # has the same array type and rank as `as_exp_coords()`
    def translation[ArrayT](self: _CanAsExpCoords[ArrayT], /) -> ArrayT: ...

    #
    @overload  # array API
    def __init__[ArrayT: XPArray](
        self: RigidTransform[tuple[Any, ...], ArrayT], /, matrix: ArrayT, normalize: bool = True, copy: bool = True
    ) -> None: ...
    @overload
    def __init__(self, /, matrix: _ToFloatStrictND, normalize: bool = True, copy: bool = True) -> None: ...
    @overload
    def __init__(
        self: RigidTransform[tuple[()]], /, matrix: onp.ToFloatStrict2D, normalize: bool = True, copy: bool = True
    ) -> None: ...
    @overload
    def __init__(
        self: RigidTransform[tuple[int]], /, matrix: onp.ToFloatStrict3D, normalize: bool = True, copy: bool = True
    ) -> None: ...
    @overload
    def __init__(self, /, matrix: onp.ToFloatND, normalize: bool = True, copy: bool = True) -> None: ...

    #
    def __len__(self: RigidTransform[tuple[int, *tuple[int, ...]], Any], /) -> int: ...

    #
    @overload
    def __iter__(self: RigidTransform[_JustAnyShape, Any], /) -> Iterator[RigidTransform[tuple[Any, ...], _ArrayT_co]]: ...
    @overload
    def __iter__(self: RigidTransform[tuple[int], Any], /) -> Iterator[RigidTransform[tuple[()], _ArrayT_co]]: ...
    @overload
    def __iter__(self: RigidTransform[tuple[int, int], Any], /) -> Iterator[RigidTransform[tuple[int], _ArrayT_co]]: ...
    @overload
    def __iter__(
        self: RigidTransform[tuple[int, *tuple[int, ...]], Any], /
    ) -> Iterator[RigidTransform[tuple[Any, ...], _ArrayT_co]]: ...

    #
    @overload
    def __getitem__(self, indexer: onp.ToInt1D | XPArray | slice, /) -> RigidTransform[_ShapeT_co, _ArrayT_co]: ...
    @overload
    def __getitem__(
        self: RigidTransform[_JustAnyShape, Any], indexer: SupportsIndex, /
    ) -> RigidTransform[tuple[Any, ...], _ArrayT_co]: ...
    @overload
    def __getitem__(
        self: RigidTransform[tuple[int], Any], indexer: SupportsIndex, /
    ) -> RigidTransform[tuple[()], _ArrayT_co]: ...
    @overload
    def __getitem__(
        self: RigidTransform[tuple[int, int], Any], indexer: SupportsIndex, /
    ) -> RigidTransform[tuple[int], _ArrayT_co]: ...
    @overload
    def __getitem__(
        self: RigidTransform[tuple[int, *tuple[int, ...]], Any], indexer: SupportsIndex | onp.ToIntND | None, /
    ) -> RigidTransform[tuple[Any, ...], _ArrayT_co]: ...

    #
    def __setitem__(
        self: RigidTransform[tuple[int, *tuple[int, ...]], Any],
        indexer: SupportsIndex | onp.ToIntND | XPArray | slice | EllipsisType | None,
        value: RigidTransform[Any, Any],
        /,
    ) -> None: ...

    #
    @overload
    def __mul__(
        self, other: _Transformable[_JustAnyShape, _ArrayT_co | None], /
    ) -> RigidTransform[tuple[Any, ...], _ArrayT_co]: ...
    @overload
    def __mul__(self, other: _Transformable[tuple[()], _ArrayT_co | None], /) -> RigidTransform[_ShapeT_co, _ArrayT_co]: ...
    @overload
    def __mul__(
        self: RigidTransform[_JustAnyShape, Any], other: _Transformable[tuple[int, ...], _ArrayT_co | None], /
    ) -> RigidTransform[tuple[Any, ...], _ArrayT_co]: ...
    @overload
    def __mul__[ShapeT: tuple[int, ...]](
        self: RigidTransform[tuple[()], Any], other: _Transformable[ShapeT, _ArrayT_co | None], /
    ) -> RigidTransform[ShapeT, _ArrayT_co]: ...
    @overload
    def __mul__(
        self: RigidTransform[tuple[int], Any], other: _Transformable[tuple[int], _ArrayT_co | None], /
    ) -> RigidTransform[tuple[int], _ArrayT_co]: ...
    @overload
    def __mul__(
        self, other: _Transformable[tuple[int, ...], _ArrayT_co | None], /
    ) -> RigidTransform[tuple[Any, ...], _ArrayT_co]: ...

    #
    @overload
    def __rmul__(self, other: Rotation[_JustAnyShape, _ArrayT_co], /) -> RigidTransform[tuple[Any, ...], _ArrayT_co]: ...
    @overload
    def __rmul__(self, other: Rotation[tuple[()], _ArrayT_co], /) -> RigidTransform[_ShapeT_co, _ArrayT_co]: ...
    @overload
    def __rmul__(
        self: RigidTransform[_JustAnyShape, Any], other: Rotation[tuple[int, ...], _ArrayT_co], /
    ) -> RigidTransform[tuple[Any, ...], _ArrayT_co]: ...
    @overload
    def __rmul__[ShapeT: tuple[int, ...]](
        self: RigidTransform[tuple[()], Any], other: Rotation[ShapeT, _ArrayT_co], /
    ) -> RigidTransform[ShapeT, _ArrayT_co]: ...
    @overload
    def __rmul__(
        self: RigidTransform[tuple[int], Any], other: Rotation[tuple[int], _ArrayT_co], /
    ) -> RigidTransform[tuple[int], _ArrayT_co]: ...
    @overload
    def __rmul__(self, other: Rotation[tuple[int, ...], _ArrayT_co], /) -> RigidTransform[tuple[Any, ...], _ArrayT_co]: ...

    #
    def __pow__(self, n: onp.ToFloat, /) -> Self: ...

    #
    @override
    def __getstate__(self, /) -> dict[str, Any]: ...
    def __setstate__(self, state: dict[str, Any], /) -> None: ...

    #
    @overload  # array API
    @staticmethod
    def from_matrix[ArrayT: XPArray](matrix: ArrayT) -> RigidTransform[tuple[Any, ...], ArrayT]: ...
    @overload
    @staticmethod
    def from_matrix(matrix: _ToFloatStrictND) -> RigidTransform: ...
    @overload
    @staticmethod
    def from_matrix(matrix: onp.ToFloatStrict2D) -> RigidTransform[tuple[()]]: ...
    @overload
    @staticmethod
    def from_matrix(matrix: onp.ToFloatStrict3D) -> RigidTransform[tuple[int]]: ...
    @overload
    @staticmethod
    def from_matrix(matrix: onp.ToFloatND) -> RigidTransform: ...

    #
    @staticmethod
    def from_rotation[ShapeT: tuple[int, ...], ArrayT](rotation: Rotation[ShapeT, ArrayT]) -> RigidTransform[ShapeT, ArrayT]: ...

    #
    @overload  # array API
    @staticmethod
    def from_translation[ArrayT: XPArray](translation: ArrayT) -> RigidTransform[tuple[Any, ...], ArrayT]: ...
    @overload
    @staticmethod
    def from_translation(translation: _ToFloatStrictND) -> RigidTransform: ...
    @overload
    @staticmethod
    def from_translation(translation: onp.ToFloatStrict1D) -> RigidTransform[tuple[()]]: ...
    @overload
    @staticmethod
    def from_translation(translation: onp.ToFloatStrict2D) -> RigidTransform[tuple[int]]: ...
    @overload
    @staticmethod
    def from_translation(translation: onp.ToFloatND) -> RigidTransform: ...

    #
    @overload  # array API
    @staticmethod
    def from_components[ArrayT: XPArray](
        translation: ArrayT, rotation: Rotation[Any, XPArray | None]
    ) -> RigidTransform[tuple[Any, ...], ArrayT]: ...
    @overload
    @staticmethod
    def from_components(translation: _ToFloatStrictND, rotation: Rotation) -> RigidTransform: ...
    @overload
    @staticmethod
    def from_components[ShapeT: tuple[int, ...]](
        translation: onp.ToFloatStrict1D, rotation: Rotation[ShapeT]
    ) -> RigidTransform[ShapeT]: ...
    @overload
    @staticmethod
    def from_components(
        translation: onp.ToFloatStrict2D, rotation: Rotation[tuple[()] | tuple[int]]
    ) -> RigidTransform[tuple[int]]: ...
    @overload
    @staticmethod
    def from_components(translation: onp.ToFloatND, rotation: Rotation) -> RigidTransform: ...

    #
    @overload  # array API
    @staticmethod
    def from_exp_coords[ArrayT: XPArray](exp_coords: ArrayT) -> RigidTransform[tuple[Any, ...], ArrayT]: ...
    @overload
    @staticmethod
    def from_exp_coords(exp_coords: _ToFloatStrictND) -> RigidTransform: ...
    @overload
    @staticmethod
    def from_exp_coords(exp_coords: onp.ToFloatStrict1D) -> RigidTransform[tuple[()]]: ...
    @overload
    @staticmethod
    def from_exp_coords(exp_coords: onp.ToFloatStrict2D) -> RigidTransform[tuple[int]]: ...
    @overload
    @staticmethod
    def from_exp_coords(exp_coords: onp.ToFloatND) -> RigidTransform: ...

    #
    @overload  # array API
    @staticmethod
    def from_dual_quat[ArrayT: XPArray](
        dual_quat: ArrayT, *, scalar_first: bool = False
    ) -> RigidTransform[tuple[Any, ...], ArrayT]: ...
    @overload
    @staticmethod
    def from_dual_quat(dual_quat: _ToFloatStrictND, *, scalar_first: bool = False) -> RigidTransform: ...
    @overload
    @staticmethod
    def from_dual_quat(dual_quat: onp.ToFloatStrict1D, *, scalar_first: bool = False) -> RigidTransform[tuple[()]]: ...
    @overload
    @staticmethod
    def from_dual_quat(dual_quat: onp.ToFloatStrict2D, *, scalar_first: bool = False) -> RigidTransform[tuple[int]]: ...
    @overload
    @staticmethod
    def from_dual_quat(dual_quat: onp.ToFloatND, *, scalar_first: bool = False) -> RigidTransform: ...

    #
    @overload
    @staticmethod
    def identity(num: None = None, *, shape: None = None) -> RigidTransform[tuple[()]]: ...
    @overload
    @staticmethod
    def identity(num: int | npc.integer, *, shape: None = None) -> RigidTransform[tuple[int]]: ...
    @overload
    @staticmethod
    def identity(num: None = None, *, shape: int) -> RigidTransform[tuple[int]]: ...
    @overload
    @staticmethod
    def identity[ShapeT: tuple[int, ...]](num: None = None, *, shape: ShapeT) -> RigidTransform[ShapeT]: ...

    #
    @overload
    @staticmethod
    def concatenate[RigidTransformT: RigidTransform[Any, Any]](transforms: RigidTransformT) -> RigidTransformT: ...
    @overload
    @staticmethod
    def concatenate(transforms: Sequence[RigidTransform[_JustAnyShape]]) -> RigidTransform: ...
    @overload
    @staticmethod
    def concatenate(
        transforms: Sequence[RigidTransform[tuple[()]] | RigidTransform[tuple[int]]],
    ) -> RigidTransform[tuple[int]]: ...
    @overload
    @staticmethod
    def concatenate(transforms: Sequence[RigidTransform[tuple[int, ...]]]) -> RigidTransform: ...
    @overload  # array API
    @staticmethod
    def concatenate[ArrayT: XPArray](
        transforms: Sequence[RigidTransform[Any, ArrayT]],
    ) -> RigidTransform[tuple[Any, ...], ArrayT]: ...

    #
    @overload
    def as_matrix(self: RigidTransform[_JustAnyShape], /) -> onp.ArrayND[np.float64]: ...
    @overload
    def as_matrix(self: RigidTransform[tuple[()]], /) -> onp.Array2D[np.float64]: ...
    @overload
    def as_matrix(self: RigidTransform[tuple[int]], /) -> onp.Array3D[np.float64]: ...
    @overload
    def as_matrix(self: RigidTransform[Any], /) -> onp.ArrayND[np.float64]: ...
    @overload  # array API
    def as_matrix(self: RigidTransform[Any, XPArray], /) -> _ArrayT_co: ...

    #
    @overload
    def as_components(self: RigidTransform[_JustAnyShape], /) -> tuple[onp.ArrayND[np.float64], Rotation]: ...
    @overload
    def as_components(self: RigidTransform[tuple[()]], /) -> tuple[onp.Array1D[np.float64], Rotation[tuple[()]]]: ...
    @overload
    def as_components(self: RigidTransform[tuple[int]], /) -> tuple[onp.Array2D[np.float64], Rotation[tuple[int]]]: ...
    @overload
    def as_components(self: RigidTransform[Any], /) -> tuple[onp.ArrayND[np.float64], Rotation[_ShapeT_co]]: ...
    @overload  # array API
    def as_components(self: RigidTransform[Any, XPArray], /) -> tuple[_ArrayT_co, Rotation[_ShapeT_co, _ArrayT_co]]: ...

    #
    @overload
    def as_exp_coords(self: RigidTransform[_JustAnyShape], /) -> onp.ArrayND[np.float64]: ...
    @overload
    def as_exp_coords(self: RigidTransform[tuple[()]], /) -> onp.Array1D[np.float64]: ...
    @overload
    def as_exp_coords(self: RigidTransform[tuple[int]], /) -> onp.Array2D[np.float64]: ...
    @overload
    def as_exp_coords(self: RigidTransform[Any], /) -> onp.ArrayND[np.float64]: ...
    @overload  # array API
    def as_exp_coords(self: RigidTransform[Any, XPArray], /) -> _ArrayT_co: ...

    #
    @overload
    def as_dual_quat(self: RigidTransform[_JustAnyShape], /, *, scalar_first: bool = False) -> onp.ArrayND[np.float64]: ...
    @overload
    def as_dual_quat(self: RigidTransform[tuple[()]], /, *, scalar_first: bool = False) -> onp.Array1D[np.float64]: ...
    @overload
    def as_dual_quat(self: RigidTransform[tuple[int]], /, *, scalar_first: bool = False) -> onp.Array2D[np.float64]: ...
    @overload
    def as_dual_quat(self: RigidTransform[Any], /, *, scalar_first: bool = False) -> onp.ArrayND[np.float64]: ...
    @overload  # array API
    def as_dual_quat(self: RigidTransform[Any, XPArray], /, *, scalar_first: bool = False) -> _ArrayT_co: ...

    #
    def inv(self, /) -> Self: ...

    #
    @overload
    def mean(
        self, /, weights: onp.ToFloatND | XPArray | None = None, axis: None = None
    ) -> RigidTransform[tuple[()], _ArrayT_co]: ...
    @overload
    def mean(
        self, /, weights: onp.ToFloatND | XPArray | None = None, axis: int | tuple[int, ...] = ...
    ) -> RigidTransform[tuple[Any, ...], _ArrayT_co]: ...

    #
    @overload
    def apply(
        self: RigidTransform[_JustAnyShape], /, vector: onp.ToFloatND, inverse: bool = False
    ) -> onp.ArrayND[np.float64]: ...
    @overload
    def apply(self: RigidTransform[Any], /, vector: _ToFloatStrictND, inverse: bool = False) -> onp.ArrayND[np.float64]: ...
    @overload
    def apply(
        self: RigidTransform[tuple[()]], /, vector: onp.ToFloatStrict1D, inverse: bool = False
    ) -> onp.Array1D[np.float64]: ...
    @overload
    def apply(
        self: RigidTransform[tuple[()] | tuple[int]], /, vector: onp.ToFloatStrict2D, inverse: bool = False
    ) -> onp.Array2D[np.float64]: ...
    @overload
    def apply(self: RigidTransform[Any], /, vector: onp.ToFloatND, inverse: bool = False) -> onp.ArrayND[np.float64]: ...
    @overload  # array API
    def apply(self: RigidTransform[Any, XPArray], /, vector: XPArray, inverse: bool = False) -> _ArrayT_co: ...
