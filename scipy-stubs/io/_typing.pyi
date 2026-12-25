# NOTE(scipy-stubs): This private module should not be used outside of scipy-stubs

from _typeshed import Unused
from typing import Literal, Protocol, type_check_only

import optype as op

__all__ = "ByteOrder", "FileLike", "FileName"

type ByteOrder = Literal["S", "<", "little", ">", "big", "=", "native", "|", "I"]

type FileName = str | op.io.CanFSPath[str]
type FileLike[ByteSOrStr: (bytes, str)] = FileName | _FileObject[ByteSOrStr]

@type_check_only
class _FileObject[ByteSOrStr: (bytes, str)](Protocol):
    def read(self, n: int, /) -> ByteSOrStr: ...
    def write(self, s: ByteSOrStr, /) -> Unused: ...
    def seek(self, offset: int, whence: int = 0, /) -> Unused: ...
    def tell(self, /) -> int: ...
