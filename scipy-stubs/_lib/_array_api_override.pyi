import enum
import types
from typing import Any

type Array = Any  # evil; do not use
type ArrayLike = Any  # evil; do not use

class _ArrayClsInfo(enum.Enum):
    skip = 0
    numpy = 1
    array_like = 2
    linop = 3
    unknown = 4

def _validate_array_cls(cls: type, sparse_ok: bool = False, masked_ok: bool = False, linop_ok: bool = False) -> _ArrayClsInfo: ...
def array_namespace(
    *arrays: Any, sparse_ok: bool = False, masked_ok: bool = False, linop_ok: bool = False
) -> types.ModuleType: ...
