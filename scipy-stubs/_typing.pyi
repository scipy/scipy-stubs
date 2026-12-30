# NOTE(scipy-stubs): This private module should not be used outside of scipy-stubs

from collections.abc import Sequence
from enum import IntEnum
from types import TracebackType
from typing import Any, Never, Protocol, SupportsIndex, final, type_check_only

import optype.numpy as onp
import optype.numpy.compat as npc
from optype.dlpack import CanDLPackDevice

__all__ = "CanStack", "ExitMixin", "JustAnyShape", "ShapeND", "ToShape", "XPArray"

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

# https://data-apis.org/array-api/latest/API_specification/generated/array_api.array.__dlpack_device__.html
# NOTE: This is broader than what SciPy promises to support.
type XPArray = CanDLPackDevice[IntEnum]
