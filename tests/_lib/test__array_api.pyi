# each of these matches exactly one of the protocols in `scipy._typing.XPArray`

from enum import Enum
from types import ModuleType
from typing import Any, assert_type

import numpy.typing as npt

from scipy.special import softmax

class _DLPackArray:
    def __dlpack_device__(self, /) -> tuple[Enum, int]: ...

class _JAXArray:
    def __array_namespace__(self, /, *, api_version: str | None = None) -> ModuleType: ...
    def __array__(self, dtype: Any = None, context: None = None, copy: bool | None = None) -> npt.NDArray[Any]: ...
    def __len__(self, /) -> int: ...

class _DaskArray:
    def __array_namespace__(self, /, *, api_version: str | None = None) -> ModuleType: ...
    def __array__(self, dtype: Any = None, copy: Any = None, **kwargs: Any) -> npt.NDArray[Any]: ...
    def __len__(self, /) -> int: ...

class _TorchDevice:
    type: str

class _TorchArray:
    @property
    def device(self, /) -> _TorchDevice: ...
    def __array__(self, dtype: Any = None) -> npt.NDArray[Any]: ...
    def __dlpack_device__(self, /) -> tuple[int, int]: ...
    def __len__(self, /) -> int: ...

_dlpack: _DLPackArray
_jax: _JAXArray
_dask: _DaskArray
_torch: _TorchArray

###

assert_type(softmax(_dlpack), _DLPackArray)
assert_type(softmax(_jax), _JAXArray)
assert_type(softmax(_dask), _DaskArray)
assert_type(softmax(_torch), _TorchArray)
