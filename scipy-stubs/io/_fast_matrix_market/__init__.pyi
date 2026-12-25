import io
from _typeshed import SupportsRead
from typing import IO, Any, Final, Literal, Unpack, overload, override, type_check_only
from typing_extensions import TypedDict, deprecated

import optype as op
import optype.numpy as onp

from scipy.io._typing import FileLike, FileName
from scipy.sparse import coo_array, coo_matrix, sparray, spmatrix

__all__ = ["mminfo", "mmread", "mmwrite"]

type _Source = FileName | SupportsRead[bytes] | IO[str]
type _NoValueType = op.JustObject

type _Format = Literal["coordinate", "array"]
type _Field = Literal["real", "complex", "pattern", "integer", "unsigned-integer"]
type _Symmetry = Literal["general", "symmetric", "skew-symmetric", "hermitian"]
type _Info = tuple[int, int, int, _Format, _Field, _Symmetry]

@type_check_only
class _TextToBytesWrapperKwargs(TypedDict, total=False):
    buffer_size: int

###

PARALLELISM: Final = 0
ALWAYS_FIND_SYMMETRY: Final = False

class _TextToBytesWrapper(io.BufferedReader):
    encoding: Final[str]
    errors: Final[str]

    def __init__(
        self,
        /,
        text_io_buffer: io.TextIOBase,
        encoding: str | None = None,
        errors: str | None = None,
        **kwargs: Unpack[_TextToBytesWrapperKwargs],
    ) -> None: ...
    @override
    def read(self, /, size: int | None = -1) -> bytes: ...
    @override
    def read1(self, /, size: int = -1) -> bytes: ...
    @override
    def peek(self, /, size: int = -1) -> bytes: ...
    @override
    # pyrefly: ignore [bad-override]
    def seek(self, /, offset: int, whence: int = 0) -> None: ...  # type: ignore[override]  # pyright: ignore[reportIncompatibleMethodOverride]  # ty: ignore[incompatible-method-override]

#
@overload
@deprecated(
    "The default value for `spmatrix` is changing to `False` in v2.1. That means the default return type will be a sparse "
    "array. Unless you use * instead of @, ** for matrix power, or you depend on 2D shapes from e.g. `A.sum(axis=0)` it may not "
    "matter to you. See the spmatrix to sparray migration guide for details. "
    "https://docs.scipy.org/doc/scipy/reference/sparse.migration_to_sparray.html"
)
def mmread(source: _Source, *, spmatrix: _NoValueType = ...) -> coo_matrix | Any: ...
@overload
@deprecated("The value `spmatrix=True` will no longer be supported in v2.2.")
def mmread(source: _Source, *, spmatrix: Literal[True]) -> coo_matrix | Any: ...
@overload
def mmread(source: _Source, *, spmatrix: Literal[False]) -> coo_array[Any, tuple[int, int]] | Any: ...

# these defaults are different in `io._mmio`, so we don't specify them to avoid duplicate definitions
def mmwrite(
    target: FileLike[bytes],
    a: onp.ToArray2D | spmatrix | sparray,
    comment: str | None = ...,  # stubdefaulter: ignore[missing-default]
    field: _Field | None = None,
    precision: int | None = None,
    symmetry: _Symmetry | Literal["AUTO"] | None = ...,  # stubdefaulter: ignore[missing-default]
) -> None: ...

#
def mminfo(source: _Source) -> _Info: ...
