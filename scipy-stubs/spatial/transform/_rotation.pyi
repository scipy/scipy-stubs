from collections.abc import Iterator, Sequence
from types import EllipsisType, GenericAlias, ModuleType
from typing import Any, Final, Generic, Literal as L, Never, Self, SupportsIndex, overload, override, type_check_only
from typing_extensions import TypeVar, deprecated

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc

from scipy._typing import ShapeND, XPArray

###

type _RotOrder = L["e", "extrinsic", "i", "intrinsic"]
type _RotAxisSeq = L[
    "xyz", "xzy", "yxz", "yzx", "zxy", "zyx",
    "xyx", "xzx", "yxy", "yzy", "zxz", "zyz",
    "XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX",
    "XYX", "XZX", "YXY", "YZY", "ZXZ", "ZYZ",
]  # fmt: skip

type _JustAnyShape = tuple[Never, Never, Never, Never]
type _ToFloatStrictND = onp.ArrayND[npc.floating | npc.integer, _JustAnyShape]

_ShapeT_co = TypeVar("_ShapeT_co", bound=tuple[int, ...], default=ShapeND, covariant=True)
# `None` means NumPy; the bound is `Any` because basedpyright narrows `isinstance(_, Rotation)` to the bound, see
# https://docs.basedpyright.com/latest/benefits-over-pyright/improved-generic-narrowing/#narrowing-of-covariant-generics
_ArrayT_co = TypeVar("_ArrayT_co", bound=Any, default=None, covariant=True)

###

backend_registry: Final[dict[ModuleType, ModuleType]] = ...  # undocumented
rotation_extra_note: Final[str] = ...  # undocumented

# either `._rotation_cy` or `._rotation_xp`
def select_backend(xp: ModuleType, cython_compatible: bool) -> ModuleType: ...  # undocumented

class Rotation(Generic[_ShapeT_co, _ArrayT_co]):
    @classmethod
    def __class_getitem__(cls, t: object | type, /) -> GenericAlias: ...

    #
    @property
    def single(self, /) -> bool: ...
    @property
    def shape(self, /) -> _ShapeT_co: ...

    #
    @overload  # array API
    def __init__[ArrayT: XPArray](
        self: Rotation[ShapeND, ArrayT], /, quat: ArrayT, normalize: bool = True, copy: bool = True, scalar_first: bool = False
    ) -> None: ...
    @overload
    def __init__(
        self, /, quat: _ToFloatStrictND, normalize: bool = True, copy: bool = True, scalar_first: bool = False
    ) -> None: ...
    @overload
    def __init__(
        self: Rotation[tuple[()]],
        /,
        quat: onp.ToFloatStrict1D,
        normalize: bool = True,
        copy: bool = True,
        scalar_first: bool = False,
    ) -> None: ...
    @overload
    def __init__(
        self: Rotation[tuple[int]],
        /,
        quat: onp.ToFloatStrict2D,
        normalize: bool = True,
        copy: bool = True,
        scalar_first: bool = False,
    ) -> None: ...
    @overload
    def __init__(self, /, quat: onp.ToFloatND, normalize: bool = True, copy: bool = True, scalar_first: bool = False) -> None: ...

    #
    @override
    def __getstate__(self, /) -> dict[str, Any]: ...
    def __setstate__(self, state: dict[str, Any], /) -> None: ...

    #
    def __bool__(self, /) -> L[True]: ...
    def __len__(self, /) -> int: ...

    #
    @overload  # ?d  (workaround)
    def __getitem__(self: Rotation[_JustAnyShape, Any], key: int | npc.integer, /) -> Rotation[ShapeND, _ArrayT_co]: ...
    @overload
    def __getitem__(self: Rotation[tuple[int], Any], key: int | npc.integer, /) -> Rotation[tuple[()], _ArrayT_co]: ...
    @overload
    def __getitem__(
        self, key: SupportsIndex | onp.SequenceND[SupportsIndex] | onp.ToIntND | XPArray | slice | None, /
    ) -> Rotation[ShapeND, _ArrayT_co]: ...

    #
    def __setitem__(
        self, indexer: SupportsIndex | onp.ToIntND | XPArray | slice | EllipsisType | None, value: Rotation[Any, Any], /
    ) -> None: ...

    #
    @overload  # ?d  (workaround)
    def __iter__(self: Rotation[_JustAnyShape, Any]) -> Iterator[Rotation[ShapeND, _ArrayT_co]]: ...
    @overload
    def __iter__(self: Rotation[tuple[int], Any]) -> Iterator[Rotation[tuple[()], _ArrayT_co]]: ...
    @overload
    def __iter__(self) -> Iterator[Rotation[ShapeND, _ArrayT_co]]: ...

    #
    @overload  # Nd, ?d  (workaround)
    def __mul__(self, other: Rotation[_JustAnyShape, _ArrayT_co | None], /) -> Rotation[ShapeND, _ArrayT_co]: ...
    @overload
    def __mul__(self, other: Rotation[tuple[()], _ArrayT_co | None], /) -> Rotation[_ShapeT_co, _ArrayT_co]: ...
    @overload  # ?d, Nd  (workaround)
    def __mul__(
        self: Rotation[_JustAnyShape, Any], other: Rotation[tuple[int, ...], _ArrayT_co | None], /
    ) -> Rotation[ShapeND, _ArrayT_co]: ...
    @overload
    def __mul__[ShapeT: tuple[int, ...]](
        self: Rotation[tuple[()], Any], other: Rotation[ShapeT, _ArrayT_co | None], /
    ) -> Rotation[ShapeT, _ArrayT_co]: ...
    @overload
    def __mul__(
        self: Rotation[tuple[int], Any], other: Rotation[tuple[int], _ArrayT_co | None], /
    ) -> Rotation[tuple[int], _ArrayT_co]: ...
    @overload
    def __mul__(self, other: Rotation[tuple[int, ...], _ArrayT_co | None], /) -> Rotation[ShapeND, _ArrayT_co]: ...

    #
    def __pow__(
        self, n: onp.ToFloat | onp.ArrayND[npc.floating | npc.integer] | XPArray, /, modulus: None = None
    ) -> Rotation[_ShapeT_co, _ArrayT_co]: ...

    #
    def inv(self, /) -> Self: ...

    #
    @overload
    def mean(self, /, weights: onp.ToFloatND | XPArray | None = None, axis: None = None) -> Rotation[tuple[()], _ArrayT_co]: ...
    @overload
    def mean(
        self, /, weights: onp.ToFloatND | XPArray | None = None, axis: int | tuple[int, ...] = ...
    ) -> Rotation[ShapeND, _ArrayT_co]: ...

    #
    @overload
    def as_matrix(self: Rotation[_JustAnyShape], /) -> onp.ArrayND[np.float64]: ...
    @overload
    def as_matrix(self: Rotation[tuple[()]], /) -> onp.Array2D[np.float64]: ...
    @overload
    def as_matrix(self: Rotation[tuple[int]], /) -> onp.Array3D[np.float64]: ...
    @overload
    def as_matrix(self: Rotation[Any], /) -> onp.ArrayND[np.float64]: ...
    @overload  # array API
    def as_matrix(self: Rotation[Any, XPArray], /) -> _ArrayT_co: ...

    #
    @overload
    def as_mrp(self: Rotation[_JustAnyShape], /) -> onp.ArrayND[np.float64]: ...
    @overload
    def as_mrp(self: Rotation[tuple[()]], /) -> onp.Array1D[np.float64]: ...
    @overload
    def as_mrp(self: Rotation[tuple[int]], /) -> onp.Array2D[np.float64]: ...
    @overload
    def as_mrp(self: Rotation[Any], /) -> onp.ArrayND[np.float64]: ...
    @overload  # array API
    def as_mrp(self: Rotation[Any, XPArray], /) -> _ArrayT_co: ...

    #
    @overload
    def as_rotvec(self: Rotation[_JustAnyShape], /, degrees: bool = False) -> onp.ArrayND[np.float64]: ...
    @overload
    def as_rotvec(self: Rotation[tuple[()]], /, degrees: bool = False) -> onp.Array1D[np.float64]: ...
    @overload
    def as_rotvec(self: Rotation[tuple[int]], /, degrees: bool = False) -> onp.Array2D[np.float64]: ...
    @overload
    def as_rotvec(self: Rotation[Any], /, degrees: bool = False) -> onp.ArrayND[np.float64]: ...
    @overload  # array API
    def as_rotvec(self: Rotation[Any, XPArray], /, degrees: bool = False) -> _ArrayT_co: ...

    #
    @overload
    def as_euler(
        self: Rotation[_JustAnyShape], /, seq: _RotAxisSeq, degrees: bool = False, *, suppress_warnings: bool = False
    ) -> onp.ArrayND[np.float64]: ...
    @overload
    def as_euler(
        self: Rotation[tuple[()]], /, seq: _RotAxisSeq, degrees: bool = False, *, suppress_warnings: bool = False
    ) -> onp.Array1D[np.float64]: ...
    @overload
    def as_euler(
        self: Rotation[tuple[int]], /, seq: _RotAxisSeq, degrees: bool = False, *, suppress_warnings: bool = False
    ) -> onp.Array2D[np.float64]: ...
    @overload
    def as_euler(
        self: Rotation[Any], /, seq: _RotAxisSeq, degrees: bool = False, *, suppress_warnings: bool = False
    ) -> onp.ArrayND[np.float64]: ...
    @overload  # array API
    def as_euler(
        self: Rotation[Any, XPArray], /, seq: _RotAxisSeq, degrees: bool = False, *, suppress_warnings: bool = False
    ) -> _ArrayT_co: ...

    #
    @overload
    def as_quat(
        self: Rotation[_JustAnyShape], /, canonical: bool = False, *, scalar_first: bool = False
    ) -> onp.ArrayND[np.float64]: ...
    @overload
    def as_quat(
        self: Rotation[tuple[()]], /, canonical: bool = False, *, scalar_first: bool = False
    ) -> onp.Array1D[np.float64]: ...
    @overload
    def as_quat(
        self: Rotation[tuple[int]], /, canonical: bool = False, *, scalar_first: bool = False
    ) -> onp.Array2D[np.float64]: ...
    @overload
    def as_quat(self: Rotation[Any], /, canonical: bool = False, *, scalar_first: bool = False) -> onp.ArrayND[np.float64]: ...
    @overload  # array API
    def as_quat(self: Rotation[Any, XPArray], /, canonical: bool = False, *, scalar_first: bool = False) -> _ArrayT_co: ...

    #
    @overload
    def as_davenport(
        self: Rotation[_JustAnyShape],
        /,
        axes: onp.ToFloatND,
        order: _RotOrder,
        degrees: bool = False,
        *,
        suppress_warnings: bool = False,
    ) -> onp.ArrayND[np.float64]: ...
    @overload
    def as_davenport(
        self: Rotation[tuple[()]],
        /,
        axes: onp.ToFloatND,
        order: _RotOrder,
        degrees: bool = False,
        *,
        suppress_warnings: bool = False,
    ) -> onp.Array1D[np.float64]: ...
    @overload
    def as_davenport(
        self: Rotation[tuple[int]],
        /,
        axes: onp.ToFloatND,
        order: _RotOrder,
        degrees: bool = False,
        *,
        suppress_warnings: bool = False,
    ) -> onp.Array2D[np.float64]: ...
    @overload
    def as_davenport(
        self: Rotation[Any], /, axes: onp.ToFloatND, order: _RotOrder, degrees: bool = False, *, suppress_warnings: bool = False
    ) -> onp.ArrayND[np.float64]: ...
    @overload  # array API
    def as_davenport(
        self: Rotation[Any, XPArray],
        /,
        axes: onp.ToFloatND | XPArray,
        order: _RotOrder,
        degrees: bool = False,
        *,
        suppress_warnings: bool = False,
    ) -> _ArrayT_co: ...

    #
    @overload
    def magnitude(self: Rotation[_JustAnyShape], /) -> onp.ArrayND[np.float64] | Any: ...
    @overload
    def magnitude(self: Rotation[tuple[()]], /) -> np.float64: ...
    @overload
    def magnitude(self: Rotation[tuple[int]], /) -> onp.Array1D[np.float64]: ...
    @overload
    def magnitude(self: Rotation[tuple[int, int]], /) -> onp.Array2D[np.float64]: ...
    @overload
    def magnitude(self: Rotation[Any], /) -> onp.ArrayND[np.float64] | Any: ...
    @overload  # array API
    def magnitude(self: Rotation[Any, XPArray], /) -> _ArrayT_co: ...

    #
    @overload
    def apply(self: Rotation[_JustAnyShape], /, vectors: onp.ToFloatND, inverse: bool = False) -> onp.ArrayND[np.float64]: ...
    @overload
    def apply(self: Rotation[Any], /, vectors: _ToFloatStrictND, inverse: bool = False) -> onp.ArrayND[np.float64]: ...
    @overload
    def apply(self: Rotation[tuple[()]], /, vectors: onp.ToFloatStrict1D, inverse: bool = False) -> onp.Array1D[np.float64]: ...
    @overload
    def apply(
        self: Rotation[tuple[()] | tuple[int]], /, vectors: onp.ToFloatStrict2D, inverse: bool = False
    ) -> onp.Array2D[np.float64]: ...
    @overload
    def apply(self: Rotation[Any], /, vectors: onp.ToFloatND, inverse: bool = False) -> onp.ArrayND[np.float64]: ...
    @overload  # array API
    def apply(self: Rotation[Any, XPArray], /, vectors: onp.ToFloatND | XPArray, inverse: bool = False) -> _ArrayT_co: ...

    # returns `np.bool` if both are single since 1.18.0
    @overload  # ?d, 0d|?d  (workaround)
    def approx_equal(
        self: Rotation[_JustAnyShape],
        /,
        other: Rotation[tuple[()] | _JustAnyShape],
        atol: onp.ToFloat | None = None,
        degrees: bool = False,
    ) -> onp.ArrayND[np.bool] | Any: ...
    @overload  # 0d, ?d  (workaround)
    def approx_equal(
        self: Rotation[tuple[()]], /, other: Rotation[_JustAnyShape], atol: onp.ToFloat | None = None, degrees: bool = False
    ) -> onp.ArrayND[np.bool] | Any: ...
    @overload
    def approx_equal(
        self: Rotation[tuple[()]], /, other: Rotation[tuple[()]], atol: onp.ToFloat | None = None, degrees: bool = False
    ) -> np.bool: ...
    @overload
    def approx_equal(
        self: Rotation[tuple[int, *tuple[int, ...]]], /, other: Rotation, atol: onp.ToFloat | None = None, degrees: bool = False
    ) -> onp.ArrayND[np.bool]: ...
    @overload
    def approx_equal(
        self, /, other: Rotation[tuple[int, *tuple[int, ...]]], atol: onp.ToFloat | None = None, degrees: bool = False
    ) -> onp.ArrayND[np.bool]: ...
    @overload  # array API
    def approx_equal(
        self: Rotation[Any, XPArray],
        /,
        other: Rotation[Any, _ArrayT_co],
        atol: onp.ToFloat | XPArray | None = None,
        degrees: bool = False,
    ) -> _ArrayT_co: ...

    #
    @overload  # return_indices: False
    def reduce(
        self,
        /,
        left: Rotation[Any, _ArrayT_co] | None = None,
        right: Rotation[Any, _ArrayT_co] | None = None,
        return_indices: L[False] = False,
    ) -> Self: ...
    @overload  # left, right
    def reduce(
        self, /, left: Rotation, right: Rotation, return_indices: L[True]
    ) -> tuple[Self, onp.Array1D[np.intp], onp.Array1D[np.intp]]: ...
    @overload  # left
    def reduce(self, /, left: Rotation, right: None, return_indices: L[True]) -> tuple[Self, onp.Array1D[np.intp], None]: ...
    @overload  # left (keyword)
    def reduce(
        self, /, left: Rotation, right: None = None, *, return_indices: L[True]
    ) -> tuple[Self, onp.Array1D[np.intp], None]: ...
    @overload  # right
    def reduce(self, /, left: None, right: Rotation, return_indices: L[True]) -> tuple[Self, None, onp.Array1D[np.intp]]: ...
    @overload  # right (keyword)
    def reduce(
        self, /, left: None = None, *, right: Rotation, return_indices: L[True]
    ) -> tuple[Self, None, onp.Array1D[np.intp]]: ...
    @overload  # neither
    def reduce(self, /, left: None, right: None, return_indices: L[True]) -> tuple[Self, None, None]: ...
    @overload  # neither (keyword)
    def reduce(self, /, left: None = None, right: None = None, *, return_indices: L[True]) -> tuple[Self, None, None]: ...
    @overload  # array API: left, right
    def reduce(
        self: Rotation[Any, XPArray],
        /,
        left: Rotation[Any, _ArrayT_co],
        right: Rotation[Any, _ArrayT_co],
        return_indices: L[True],
    ) -> tuple[Rotation[_ShapeT_co, _ArrayT_co], _ArrayT_co, _ArrayT_co]: ...
    @overload  # array API: left
    def reduce(
        self: Rotation[Any, XPArray], /, left: Rotation[Any, _ArrayT_co], right: None = None, *, return_indices: L[True]
    ) -> tuple[Rotation[_ShapeT_co, _ArrayT_co], _ArrayT_co, None]: ...
    @overload  # array API: right
    def reduce(
        self: Rotation[Any, XPArray], /, left: None = None, *, right: Rotation[Any, _ArrayT_co], return_indices: L[True]
    ) -> tuple[Rotation[_ShapeT_co, _ArrayT_co], None, _ArrayT_co]: ...

    #
    @overload  # array API
    @staticmethod
    def from_matrix[ArrayT: XPArray](matrix: ArrayT, *, assume_valid: bool = False) -> Rotation[ShapeND, ArrayT]: ...
    @overload
    @staticmethod
    def from_matrix(matrix: _ToFloatStrictND, *, assume_valid: bool = False) -> Rotation: ...
    @overload
    @staticmethod
    def from_matrix(matrix: onp.ToFloatStrict2D, *, assume_valid: bool = False) -> Rotation[tuple[()]]: ...
    @overload
    @staticmethod
    def from_matrix(matrix: onp.ToFloatStrict3D, *, assume_valid: bool = False) -> Rotation[tuple[int]]: ...
    @overload
    @staticmethod
    def from_matrix(matrix: onp.ToFloatND, *, assume_valid: bool = False) -> Rotation: ...

    #
    @overload  # array API
    @staticmethod
    def from_mrp[ArrayT: XPArray](mrp: ArrayT) -> Rotation[ShapeND, ArrayT]: ...
    @overload
    @staticmethod
    def from_mrp(mrp: _ToFloatStrictND) -> Rotation: ...
    @overload
    @staticmethod
    def from_mrp(mrp: onp.ToFloatStrict1D) -> Rotation[tuple[()]]: ...
    @overload
    @staticmethod
    def from_mrp(mrp: onp.ToFloatStrict2D) -> Rotation[tuple[int]]: ...
    @overload
    @staticmethod
    def from_mrp(mrp: onp.ToFloatND) -> Rotation: ...

    #
    @overload  # array API
    @staticmethod
    def from_quat[ArrayT: XPArray](quat: ArrayT, *, scalar_first: bool = False) -> Rotation[ShapeND, ArrayT]: ...
    @overload
    @staticmethod
    def from_quat(quat: _ToFloatStrictND, *, scalar_first: bool = False) -> Rotation: ...
    @overload
    @staticmethod
    def from_quat(quat: onp.ToFloatStrict1D, *, scalar_first: bool = False) -> Rotation[tuple[()]]: ...
    @overload
    @staticmethod
    def from_quat(quat: onp.ToFloatStrict2D, *, scalar_first: bool = False) -> Rotation[tuple[int]]: ...
    @overload
    @staticmethod
    def from_quat(quat: onp.ToFloatND, *, scalar_first: bool = False) -> Rotation: ...

    #
    @overload  # array API
    @staticmethod
    def from_rotvec[ArrayT: XPArray](rotvec: ArrayT, degrees: bool = False) -> Rotation[ShapeND, ArrayT]: ...
    @overload
    @staticmethod
    def from_rotvec(rotvec: _ToFloatStrictND, degrees: bool = False) -> Rotation: ...
    @overload
    @staticmethod
    def from_rotvec(rotvec: onp.ToFloatStrict1D, degrees: bool = False) -> Rotation[tuple[()]]: ...
    @overload
    @staticmethod
    def from_rotvec(rotvec: onp.ToFloatStrict2D, degrees: bool = False) -> Rotation[tuple[int]]: ...
    @overload
    @staticmethod
    def from_rotvec(rotvec: onp.ToFloatND, degrees: bool = False) -> Rotation: ...

    #
    @overload  # array API
    @staticmethod
    def from_euler[ArrayT: XPArray](seq: str, angles: ArrayT, degrees: bool = False) -> Rotation[ShapeND, ArrayT]: ...
    @overload
    @staticmethod
    def from_euler(seq: str, angles: onp.ToFloat, degrees: bool = False) -> Rotation[tuple[()]]: ...
    @overload
    @staticmethod
    def from_euler(seq: str, angles: _ToFloatStrictND, degrees: bool = False) -> Rotation: ...
    @overload
    @staticmethod
    def from_euler(seq: str, angles: onp.ToFloatStrict1D, degrees: bool = False) -> Rotation[tuple[()]]: ...
    @overload
    @staticmethod
    def from_euler(seq: str, angles: onp.ToFloatStrict2D, degrees: bool = False) -> Rotation[tuple[int]]: ...
    @overload
    @staticmethod
    def from_euler(seq: str, angles: onp.ToFloatStrict3D, degrees: bool = False) -> Rotation[tuple[int, int]]: ...
    @overload
    @staticmethod
    def from_euler(seq: str, angles: onp.ToFloatND, degrees: bool = False) -> Rotation: ...

    #
    @overload  # array API
    @staticmethod
    def from_davenport[ArrayT: XPArray](
        axes: ArrayT, order: _RotOrder, angles: onp.ToFloat | onp.ToFloatND | XPArray, degrees: bool = False
    ) -> Rotation[ShapeND, ArrayT]: ...
    @overload
    @staticmethod
    def from_davenport(axes: onp.ToFloatND, order: _RotOrder, angles: _ToFloatStrictND, degrees: bool = False) -> Rotation: ...
    @overload
    @staticmethod
    def from_davenport(
        axes: _ToFloatStrictND, order: _RotOrder, angles: onp.ToFloat | onp.ToFloatND, degrees: bool = False
    ) -> Rotation: ...
    @overload
    @staticmethod
    def from_davenport(
        axes: onp.ToFloatStrict1D | onp.ToFloatStrict2D, order: _RotOrder, angles: onp.ToFloat, degrees: bool = False
    ) -> Rotation[tuple[()]]: ...
    @overload
    @staticmethod
    def from_davenport(
        axes: onp.ToFloatStrict1D | onp.ToFloatStrict2D, order: _RotOrder, angles: onp.ToFloatStrict1D, degrees: bool = False
    ) -> Rotation[tuple[()]]: ...
    @overload
    @staticmethod
    def from_davenport(
        axes: onp.ToFloatStrict1D | onp.ToFloatStrict2D, order: _RotOrder, angles: onp.ToFloatStrict2D, degrees: bool = False
    ) -> Rotation[tuple[int]]: ...
    @overload
    @staticmethod
    def from_davenport(
        axes: onp.ToFloatStrict1D | onp.ToFloatStrict2D, order: _RotOrder, angles: onp.ToFloatStrict3D, degrees: bool = False
    ) -> Rotation[tuple[int, int]]: ...
    @overload
    @staticmethod
    def from_davenport(
        axes: onp.ToFloatND, order: _RotOrder, angles: onp.ToFloat | onp.ToFloatND, degrees: bool = False
    ) -> Rotation: ...

    #
    @overload
    @staticmethod
    def concatenate[RotationT: Rotation[Any, Any]](rotations: RotationT) -> RotationT: ...
    @overload
    @staticmethod
    def concatenate(rotations: Sequence[Rotation[_JustAnyShape]]) -> Rotation: ...
    @overload
    @staticmethod
    def concatenate(rotations: Sequence[Rotation[tuple[()]] | Rotation[tuple[int]]]) -> Rotation[tuple[int]]: ...
    @overload
    @staticmethod
    def concatenate(rotations: Sequence[Rotation[tuple[int, ...]]]) -> Rotation: ...
    @overload  # array API
    @staticmethod
    def concatenate[ArrayT: XPArray](rotations: Sequence[Rotation[Any, ArrayT]]) -> Rotation[ShapeND, ArrayT]: ...

    #
    @classmethod
    def create_group(cls, group: str, axis: L["x", "y", "z", "X", "Y", "Z"] = "Z") -> Rotation[tuple[int]]: ...

    #
    @overload
    @staticmethod
    def identity(num: None = None, *, shape: None = None) -> Rotation[tuple[()]]: ...
    @overload
    @staticmethod
    def identity(num: int | npc.integer, *, shape: None = None) -> Rotation[tuple[int]]: ...
    @overload
    @staticmethod
    def identity(num: None = None, *, shape: int) -> Rotation[tuple[int]]: ...
    @overload
    @staticmethod
    def identity[ShapeT: tuple[int, ...]](num: None = None, *, shape: ShapeT) -> Rotation[ShapeT]: ...

    #
    @overload
    @staticmethod
    def random(num: None = None, rng: onp.random.ToRNG | None = None, *, shape: None = None) -> Rotation[tuple[()]]: ...
    @overload
    @staticmethod
    def random(num: int | npc.integer, rng: onp.random.ToRNG | None = None, *, shape: None = None) -> Rotation[tuple[int]]: ...
    @overload
    @staticmethod
    def random[ShapeT: tuple[int, ...]](
        num: None = None, rng: onp.random.ToRNG | None = None, *, shape: ShapeT
    ) -> Rotation[ShapeT]: ...
    @overload  # random_state=<given>
    @staticmethod
    @deprecated("The `random_state` keyword is deprecated and will be removed in SciPy 2.4.0. Use `rng` instead.")
    def random(
        num: int | npc.integer | None = None, *, shape: int | tuple[int, ...] | None = None, random_state: onp.random.ToRNG | None
    ) -> Rotation: ...

    #
    @overload  # array API
    @staticmethod
    def align_vectors[ArrayT: XPArray](
        a: ArrayT,
        b: onp.ToFloat1D | onp.ToFloat2D | XPArray,
        weights: onp.ToFloat1D | XPArray | None = None,
        return_sensitivity: L[False] = False,
    ) -> tuple[Rotation[tuple[()], ArrayT], ArrayT]: ...
    @overload  # array API
    @staticmethod
    def align_vectors[ArrayT: XPArray](
        a: ArrayT,
        b: onp.ToFloat1D | onp.ToFloat2D | XPArray,
        weights: onp.ToFloat1D | XPArray | None = None,
        *,
        return_sensitivity: L[True],
    ) -> tuple[Rotation[tuple[()], ArrayT], ArrayT, ArrayT]: ...
    @overload  # array API
    @staticmethod
    def align_vectors[ArrayT: XPArray](
        a: ArrayT,
        b: onp.ToFloat1D | onp.ToFloat2D | XPArray,
        weights: onp.ToFloat1D | XPArray | None,
        return_sensitivity: L[True],
    ) -> tuple[Rotation[tuple[()], ArrayT], ArrayT, ArrayT]: ...
    @overload
    @staticmethod
    def align_vectors(
        a: onp.ToFloat1D | onp.ToFloat2D,
        b: onp.ToFloat1D | onp.ToFloat2D,
        weights: onp.ToFloat1D | None = None,
        return_sensitivity: L[False] = False,
    ) -> tuple[Rotation[tuple[()]], np.float64]: ...
    @overload
    @staticmethod
    def align_vectors(
        a: onp.ToFloat1D | onp.ToFloat2D,
        b: onp.ToFloat1D | onp.ToFloat2D,
        weights: onp.ToFloat1D | None = None,
        *,
        return_sensitivity: L[True],
    ) -> tuple[Rotation[tuple[()]], np.float64, onp.Array2D[np.float64]]: ...
    @overload
    @staticmethod
    def align_vectors(
        a: onp.ToFloat1D | onp.ToFloat2D,
        b: onp.ToFloat1D | onp.ToFloat2D,
        weights: onp.ToFloat1D | None,
        return_sensitivity: L[True],
    ) -> tuple[Rotation[tuple[()]], np.float64, onp.Array2D[np.float64]]: ...

# emulates an overloaded read-only attribute
@type_check_only
class _SlerpArray[NumPyT]:
    @overload
    def __get__(self, obj: Slerp, tp: type | None = None, /) -> NumPyT: ...
    @overload  # array API
    def __get__[ArrayT: XPArray](self, obj: Slerp[ArrayT], tp: type | None = None, /) -> ArrayT: ...

class Slerp(Generic[_ArrayT_co]):
    times: _SlerpArray[onp.Array1D[np.float64]]
    timedelta: _SlerpArray[onp.Array1D[np.float64]]
    rotations: Rotation[tuple[int], _ArrayT_co]
    rotvecs: _SlerpArray[onp.Array2D[np.float64]]

    def __init__(self, /, times: onp.ToFloat1D | XPArray, rotations: Rotation[tuple[int], _ArrayT_co]) -> None: ...

    #
    @overload  # array API
    def __call__(self, /, times: XPArray) -> Rotation[ShapeND, _ArrayT_co]: ...
    @overload
    def __call__(self, /, times: onp.ToFloat) -> Rotation[tuple[()], _ArrayT_co]: ...
    @overload
    def __call__(self, /, times: onp.ToFloat1D) -> Rotation[tuple[int], _ArrayT_co]: ...
