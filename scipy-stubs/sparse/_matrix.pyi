# needed (once) for `numpy>=2.2.0`
# mypy: disable-error-code="overload-overlap"

from types import GenericAlias
from typing import Any, Generic, Literal, Never, SupportsIndex, overload, override, type_check_only
from typing_extensions import TypeVar

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc

from ._base import _CanAsFloat64, _CanCS, _CanDTypeToCSR, _CanTranspose, _spbase
from ._bsr import bsr_matrix
from ._coo import coo_matrix
from ._csc import csc_matrix
from ._csr import csr_matrix
from ._data import _CanAsFloat32
from ._dia import dia_matrix
from ._dok import dok_matrix
from ._lil import lil_matrix
from ._typing import _CanAsAny, _Format
from scipy._typing import to_number

###

type _StackedSparseMatrix[ST: to_number] = coo_matrix[ST] | csc_matrix[ST] | csr_matrix[ST]

_ScalarT_co = TypeVar("_ScalarT_co", bound=to_number, default=Any, covariant=True)

###

class spmatrix(_spbase[_ScalarT_co, tuple[int, int]], Generic[_ScalarT_co]):
    # NOTE: These four methods do not exist at runtime.
    # See the relevant comment in `sparse._base._spbase` for more information.
    @override
    @type_check_only
    def __assoc_stacked__(self, /) -> _StackedSparseMatrix[_ScalarT_co]: ...
    @override
    @type_check_only
    def __assoc_stacked_as__[ST: to_number](self, sctype: ST, /) -> _StackedSparseMatrix[ST]: ...
    @override
    @type_check_only
    def __assoc_cs_as_any__(self, /) -> spmatrix[Any]: ...
    @override
    @type_check_only
    def __assoc_as_any__(self, /) -> spmatrix[Any]: ...

    #
    def __init__(self, /, *args: Any, **kwargs: Any) -> None: ...

    #
    @property
    def _bsr_container(self, /) -> bsr_matrix[_ScalarT_co]: ...
    @property
    def _coo_container(self, /) -> coo_matrix[_ScalarT_co]: ...
    @property
    def _csc_container(self, /) -> csc_matrix[_ScalarT_co]: ...
    @property
    def _csr_container(self, /) -> csr_matrix[_ScalarT_co]: ...
    @property
    def _dia_container(self, /) -> dia_matrix[_ScalarT_co]: ...
    @property
    def _dok_container(self, /) -> dok_matrix[_ScalarT_co]: ...
    @property
    def _lil_container(self, /) -> lil_matrix[_ScalarT_co]: ...

    #
    @property
    @override
    def shape(self, /) -> tuple[int, int]: ...
    def get_shape(self, /) -> tuple[int, int]: ...
    def set_shape(self, /, shape: tuple[SupportsIndex, SupportsIndex]) -> None: ...

    #
    def getmaxprint(self, /) -> int: ...
    def getformat(self, /) -> _Format: ...
    # NOTE: `axis` is only supported by `{coo,csc,csr,lil}_matrix`
    def getnnz(self, /, axis: None = None) -> int: ...
    @overload  # {dok,lil}_matrix ?  (workaround)
    def getH(self: _CanDTypeToCSR[Never, Any, Literal["dok", "lil"]], /) -> Any: ...
    @overload  # {dok,lil}_matrix ~complex -> csc_matrix
    def getH[OutT](self: _CanDTypeToCSR[npc.complexfloating, _CanTranspose[OutT], Literal["dok", "lil"]], /) -> OutT: ...
    @overload  # otherwise
    def getH[OutT](self: _CanTranspose[OutT], /) -> OutT: ...

    #
    def getcol[OutT](self: _CanCS[Any, OutT], /, j: onp.ToJustInt) -> OutT: ...

    #
    def getrow(self, /, i: onp.ToJustInt) -> csr_matrix[_ScalarT_co]: ...

    #
    @overload  # ~inexact
    def asfptype[SelfT: spmatrix[npc.inexact]](self: SelfT, /) -> SelfT: ...
    @overload  # +int16
    def asfptype[OutT](self: _CanAsFloat32[npc.integer16 | npc.integer8 | np.bool, OutT], /) -> OutT: ...
    @overload  # ~int32 | ~int64
    def asfptype[OutT](self: _CanAsFloat64[npc.integer64 | npc.integer32, OutT], /) -> OutT: ...
    @overload  # fallback
    def asfptype[OutT](self: _CanAsAny[OutT, Any], /) -> OutT: ...

    #
    @classmethod
    def __class_getitem__(cls, arg: type | object, /) -> GenericAlias: ...
