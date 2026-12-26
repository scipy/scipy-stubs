# NOTE(scipy-stubs): This private module should not be used outside of scipy-stubs

from collections.abc import Sequence
from types import TracebackType
from typing import Any, Protocol, SupportsIndex, final, type_check_only

__all__ = "AnyShape", "CanStack", "ExitMixin", "ShapeND"

# helper mixins
@type_check_only
class ExitMixin:
    @final
    def __exit__(self, /, type: type[BaseException] | None, value: BaseException | None, tb: TracebackType | None) -> None: ...

# equivalent to `numpy._typing._shape._ShapeLike`
type AnyShape = SupportsIndex | Sequence[SupportsIndex]

# Using an alias keeps mypy 2.5 from treating overloaded self types as ambiguous.
type ShapeND = tuple[Any, ...]

# the `xp` module; mypy only finds `matmul` and `stack` when it matches `torch` with a protocol
# https://data-apis.org/array-api/latest/API_specification/generated/array_api.stack.html
@type_check_only
class CanStack[ArrayT](Protocol):
    def stack(self, arrays: Any, /) -> ArrayT: ...
