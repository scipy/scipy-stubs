from typing import IO, Literal, Self, overload

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc

from scipy._typing import ExitMixin
from scipy.io._typing import FileName

__all__ = ["FortranEOFError", "FortranFile", "FortranFormattingError"]

# excludes `np.void`, because a dtype with a subarray adds dimensions to the output
type _NonVoid = np.bool | npc.number | np.character | np.datetime64 | np.timedelta64

###

class FortranEOFError(TypeError, OSError): ...
class FortranFormattingError(TypeError, OSError): ...

class FortranFile(ExitMixin):
    def __init__(
        self,
        /,
        filename: FileName | IO[bytes],
        mode: Literal["r", "w"] = "r",
        header_dtype: onp.AnyDType = np.uint32,  # ruff: ignore[complex-default-for-annotated-parameter-in-stub]
    ) -> None: ...

    #
    def __enter__(self, /) -> Self: ...
    def close(self, /) -> None: ...

    #
    def write_record(self, /, *items: onp.ToScalar | onp.ToArrayND) -> None: ...

    #
    @overload
    def read_record[ScalarT: _NonVoid](self, dtype0: onp.ToDType[ScalarT], /, *, dtype: None = None) -> onp.Array1D[ScalarT]: ...
    @overload
    def read_record[ScalarT: _NonVoid](self, /, *, dtype: onp.ToDType[ScalarT]) -> onp.Array1D[ScalarT]: ...
    @overload
    def read_record(self, dtype0: onp.AnyDType, /, *, dtype: None = None) -> onp.ArrayND: ...
    @overload
    def read_record(self, /, *, dtype: onp.AnyDType) -> onp.ArrayND: ...
    @overload
    def read_record[T1: _NonVoid, T2: _NonVoid](
        self, dtype0: onp.ToDType[T1], dtype1: onp.ToDType[T2], /, *, dtype: None = None
    ) -> tuple[onp.Array1D[T1], onp.Array1D[T2]]: ...
    @overload
    def read_record[T1: _NonVoid, T2: _NonVoid](
        self, dtype0: onp.ToDType[T1], /, *, dtype: onp.ToDType[T2]
    ) -> tuple[onp.Array1D[T1], onp.Array1D[T2]]: ...
    @overload
    def read_record(
        self, dtype0: onp.AnyDType, dtype1: onp.AnyDType, /, *dtypes: onp.AnyDType, dtype: onp.AnyDType | None = None
    ) -> tuple[onp.ArrayND, ...]: ...
    @overload
    def read_record(self, dtype0: onp.AnyDType, /, *, dtype: onp.AnyDType) -> tuple[onp.ArrayND, ...]: ...

    #
    @overload
    def read_ints(self, /) -> onp.Array1D[np.int32]: ...
    @overload
    def read_ints[IntegerT: npc.integer](self, /, dtype: onp.ToDType[IntegerT]) -> onp.Array1D[IntegerT]: ...
    @overload
    def read_ints(self, /, dtype: str | type) -> onp.Array1D: ...

    #
    @overload
    def read_reals(self, /) -> onp.Array1D[np.float64]: ...
    @overload
    def read_reals[FloatingT: npc.floating](self, /, dtype: onp.ToDType[FloatingT]) -> onp.Array1D[FloatingT]: ...
    @overload
    def read_reals(self, /, dtype: str | type) -> onp.Array1D: ...
