# NOTE(scipy-stubs): This module only exists `if typing.TYPE_CHECKING: ...`, and has no stable API.

from collections.abc import Sequence
from typing import Literal, Never, Protocol, SupportsIndex, final, type_check_only
from typing_extensions import TypeVar

import optype.numpy as onp
import optype.numpy.compat as npc

from ._base import _spbase, sparray
from .linalg import LinearOperator
from scipy._typing import to_number

__all__ = (
    "_1D",
    "_2D",
    "_AtLeast3D",
    "_CanAsAny",
    "_CanStack",
    "_CanStackAs",
    "_Format",
    "_NeitherD",
    "_SeqMax2D",
    "_Sparse2D",
    "_ToIndices",
    "_ToLinearOperator",
    "_ToShape1D",
    "_ToShape2D",
    "_ToShapeND",
)

###

type _SeqMax2D[T] = Sequence[T] | Sequence[Sequence[T]]
type _Sparse2D[_ScalarT: to_number] = _spbase[_ScalarT, tuple[int, int]] | sparray[_ScalarT]

type _ToLinearOperator[ScalarT: to_number] = onp.CanArrayND[ScalarT] | _spbase[ScalarT] | LinearOperator[ScalarT]

type _1D = tuple[int]  # ruff: ignore[snake-case-type-alias]
type _2D = tuple[int, int]  # ruff: ignore[snake-case-type-alias]
type _AtLeast3D = tuple[int, int, int, *tuple[int, ...]]

# workaround for the typing-spec non-conformance regarding overload behavior of mypy and pyright
type _NeitherD = tuple[Never] | tuple[Never, Never]

type _ToShape1D = tuple[SupportsIndex]  # ndim == 1
type _ToShape2D = tuple[SupportsIndex, SupportsIndex]  # ndim == 2
type _ToShapeND = Sequence[SupportsIndex] | onp.ToJustInt1D

type _ToIndices = onp.ToJustInt1D | onp.CanArrayND[npc.integer | npc.floating]  # floats will be cast to integers

type _Format = Literal["bsr", "coo", "csc", "csr", "dia", "dok", "lil"]

###
# Interfaces for emulated dependent associated types

_AssocT_co = TypeVar("_AssocT_co", covariant=True)
_FormatT_co = TypeVar("_FormatT_co", bound=_Format, default=_Format, covariant=True)
_ScalarT_contra = TypeVar("_ScalarT_contra", bound=to_number, contravariant=True)

# same kind, same scalar-type, 2d shape-type
@final
@type_check_only
class _CanStack(Protocol[_AssocT_co]):
    @type_check_only
    def __assoc_stacked__(self, /) -> _AssocT_co: ...

# same kind, mapped scalar-type, 2d shape-type
@final
@type_check_only
class _CanStackAs(Protocol[_ScalarT_contra, _AssocT_co]):
    @type_check_only
    def __assoc_stacked_as__(self, sctype: _ScalarT_contra, /) -> _AssocT_co: ...

# same kind, `Any` scalar-type, same shape-type
@final
@type_check_only
class _CanAsAny(Protocol[_AssocT_co, _FormatT_co]):
    @property
    def format(self, /) -> _FormatT_co: ...
    @type_check_only
    def __assoc_as_any__(self, /) -> _AssocT_co: ...
