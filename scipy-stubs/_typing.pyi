# NOTE(scipy-stubs): This private module should not be used outside of scipy-stubs

from collections.abc import Callable, Sequence
from enum import Enum
from types import TracebackType
from typing import Any, Concatenate, Never, Protocol, SupportsIndex, final, type_check_only

import numpy as np
import optype as op
import optype.numpy as onp
import optype.numpy.compat as npc
from optype.dlpack import CanDLPackDevice

__all__ = [
    "AsF64IntND",
    "AsF64ND",
    "CanStack",
    "Complex1D",
    "Complex2D",
    "ComplexND",
    "ExitMixin",
    "Float0D",
    "Float1D",
    "Float2D",
    "Float3D",
    "FloatLike",
    "FloatND",
    "Fn1",
    "Fn2",
    "IntLike",
    "JustAnyShape",
    "NoValueType",
    "PyrightShapeND",
    "ShapeND",
    "ToComplex0D",
    "ToComplexMax1D",
    "ToComplexMax2D",
    "ToComplexMaxND",
    "ToFloat0D",
    "ToFloatJustND",
    "ToFloatMax1D",
    "ToFloatMax2D",
    "ToFloatMaxND",
    "ToIntMaxND",
    "ToJustIntMaxND",
    "ToShape",
    "Tuple2",
    "Tuple3",
    "Tuple4",
    "XPArray",
    "to_float64",
    "to_floating",
    "to_integer",
    "to_number",
]

# helper mixins
@type_check_only
class ExitMixin:
    @final
    def __exit__(self, /, type: type[BaseException] | None, value: BaseException | None, tb: TracebackType | None) -> None: ...

type ToShape = SupportsIndex | Sequence[SupportsIndex] | onp.Array1D[npc.integer]

# Using an alias keeps mypy 2.5 from treating overloaded self types as ambiguous.
type ShapeND = tuple[Any, ...]

# Only matches arrays of unknown rank: workaround for https://github.com/microsoft/pyright/issues/10232
type JustAnyShape = tuple[Never, Never, Never, Never]

# https://data-apis.org/array-api/latest/API_specification/generated/array_api.stack.html
@type_check_only
class CanStack[ArrayT](Protocol):
    def stack(self, arrays: Any, /) -> ArrayT: ...

# jax, array-api-strict, and dask (`ndarray.__array__` accepts only one positional argument)
# https://data-apis.org/array-api/latest/API_specification/generated/array_api.array.__array_namespace__.html
@type_check_only
class _CanArrayNamespace(Protocol):
    def __array_namespace__(self, /, *, api_version: str | None) -> Any: ...
    def __array__(self, dtype: None, copy: None, /) -> Any: ...

@type_check_only
class _TorchDevice(Protocol):
    @property
    def type(self, /) -> str: ...

# torch (`ndarray.device` is a `str`)
@type_check_only
class _HasTorchDevice(Protocol):
    @property
    def device(self, /) -> _TorchDevice: ...
    def __dlpack_device__(self, /) -> Any: ...

# `ndarray` matches none of these. They overlap on purpose, so that a changed annotation in another library doesn't break it.
# https://data-apis.org/array-api/latest/API_specification/generated/array_api.array.__dlpack_device__.html
# NOTE: This is broader than what SciPy promises to support.
type XPArray = CanDLPackDevice[Enum] | _CanArrayNamespace | _HasTorchDevice

type ToIntMaxND = onp.ToInt | onp.ToIntND
type ToJustIntMaxND = onp.ToJustInt | onp.ToJustIntND
type ToFloatMax1D = onp.ToFloat | onp.ToFloat1D
type ToFloatMax2D = onp.ToFloat | onp.ToFloat1D | onp.ToFloat2D
type ToFloatMaxND = onp.ToFloat | onp.ToFloatND
type ToComplexMax1D = onp.ToComplex | onp.ToComplex1D
type ToComplexMax2D = onp.ToComplex | onp.ToComplex1D | onp.ToComplex2D
type ToComplexMaxND = onp.ToComplex | onp.ToComplexND

type Tuple2[T] = tuple[T, T]
type Tuple3[T] = tuple[T, T, T]
type Tuple4[T] = tuple[T, T, T, T]

type ToFloat0D = onp.ToFloat | onp.Array0D[npc.floating | npc.integer | np.bool]
type ToComplex0D = onp.ToComplex | onp.Array0D[to_number]

type NoValueType = op.JustObject

# workaround for https://github.com/python/mypy/issues/22723
type Fn1[InT, OutT] = Callable[Concatenate[InT, ...], OutT] | Callable[[InT], OutT]
type Fn2[In1T, In2T, OutT] = Callable[Concatenate[In1T, In2T, ...], OutT] | Callable[[In1T, In2T], OutT]

type IntLike = int | npc.integer
type FloatLike = float | npc.floating

type Float0D = float | np.float64  # equivalent to `np.float64` in `numpy>=2.2`
type Float1D = onp.Array1D[np.float64]
type Float2D = onp.Array2D[np.float64]
type Float3D = onp.Array3D[np.float64]
type FloatND = onp.ArrayND[np.float64]
type Complex1D = onp.Array1D[np.complex128]
type Complex2D = onp.Array2D[np.complex128]
type ComplexND = onp.ArrayND[np.complex128]

# workaround for a strange bug in pyright's overlapping overload detection with `numpy<2.1`
type PyrightShapeND = tuple[int] | tuple[Any, ...]

type AsF64ND = onp.ToArrayND[float, npc.floating64 | npc.integer64 | npc.integer32]
type AsF64IntND = onp.ToArrayND[float, npc.floating64 | npc.integer | np.bool]

# NumPy scalar types that can be safely cast to the type in the name
type to_integer = npc.integer | np.bool  # ruff: ignore[snake-case-type-alias]
type to_float64 = npc.floating64 | npc.floating32 | npc.floating16 | to_integer  # ruff: ignore[snake-case-type-alias]
type to_floating = npc.floating | to_integer  # ruff: ignore[snake-case-type-alias]
type to_number = npc.number | np.bool  # ruff: ignore[snake-case-type-alias]

type ToFloatJustND = onp.ArrayND[to_floating, JustAnyShape]
