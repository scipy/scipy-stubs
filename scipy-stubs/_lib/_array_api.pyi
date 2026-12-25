import dataclasses
import re
from _typeshed import IdentityFunction, Incomplete
from collections.abc import Callable, Sequence
from contextlib import _GeneratorContextManager
from types import ModuleType
from typing import Any, Final, Literal, Never

import _pytest.mark
import optype.numpy as onp
import pytest
from array_api_compat import (
    is_array_api_strict_namespace as is_array_api_strict,
    is_cupy_namespace as is_cupy,
    is_dask_namespace as is_dask,
    is_jax_namespace as is_jax,
    is_numpy_namespace as is_numpy,
    is_torch_namespace as is_torch,
    numpy as np_compat,
    size as xp_size,
)

from ._array_api_override import array_namespace

type _CapabilitiesTable = dict[Callable[..., Any], dict[str, Any]]

###

__all__ = [
    "SCIPY_DEVICE",
    "_asarray",
    "array_namespace",
    "assert_almost_equal",
    "assert_array_almost_equal",
    "default_xp",
    "eager_warns",
    "enter_numpy_sandwich",
    "enter_numpy_sandwich_with_sequence_args",
    "exit_numpy_sandwich",
    "get_native_namespace_name",
    "is_array_api_strict",
    "is_complex",
    "is_cupy",
    "is_dask",
    "is_jax",
    "is_lazy_array",
    "is_marray",
    "is_numeric_scalar_or_ndarray",
    "is_numpy",
    "is_pydata_sparse_array",
    "is_torch",
    "make_xp_pytest_marks",
    "make_xp_pytest_param",
    "make_xp_test_case",
    "np_compat",
    "scipy_namespace_for",
    "tuple_aware_to_xp",
    "tuple_aware_xp_assert_close",
    "xp_assert_close",
    "xp_assert_equal",
    "xp_assert_less",
    "xp_capabilities",
    "xp_compat_namespace",
    "xp_copy",
    "xp_copy_to_numpy",
    "xp_device",
    "xp_promote",
    "xp_ravel",
    "xp_result_device",
    "xp_result_type",
    "xp_size",
    "xp_take",
    "xp_unsupported_param_msg",
    "xp_vector_norm",
]

SCIPY_DEVICE: Final[str] = ...

type Array = Incomplete

def _asarray(
    array: Any,
    dtype: Any = None,
    order: Literal["K", "A", "C", "F"] | None = None,
    copy: bool | None = None,
    *,
    xp: ModuleType | None = None,
    check_finite: bool = False,
    subok: bool = False,
    device: Any = None,
) -> Array: ...
def xp_copy(x: Array, *, xp: ModuleType | None = None) -> Array: ...
def xp_copy_to_numpy(x: Array) -> onp.ArrayND[Any]: ...
def default_xp(xp: ModuleType) -> _GeneratorContextManager[None]: ...
def eager_warns(
    warning_type: type[Warning] | tuple[type[Warning], ...], *, match: str | re.Pattern[str] | None = None, xp: ModuleType
) -> _GeneratorContextManager[None]: ...  # _pytest.recwarn.WarningsChecker
def xp_assert_equal(
    actual: object,
    desired: object,
    *,
    check_dtype: bool = True,
    check_shape: bool = True,
    check_0d: bool = True,
    err_msg: str = "",
    xp: ModuleType | None = None,
) -> None: ...
def xp_assert_close(
    actual: object,
    desired: object,
    *,
    rtol: Incomplete | None = None,
    atol: int = 0,
    check_dtype: bool = True,
    check_shape: bool = True,
    check_0d: bool = True,
    err_msg: str = "",
    xp: ModuleType | None = None,
) -> None: ...
def xp_assert_less(
    actual: object,
    desired: object,
    *,
    check_dtype: bool = True,
    check_shape: bool = True,
    check_0d: bool = True,
    err_msg: str = "",
    verbose: bool = True,
    xp: ModuleType | None = None,
) -> None: ...
def xp_assert_less_equal(
    actual: object,
    desired: object,
    *,
    check_dtype: bool = True,
    check_shape: bool = True,
    check_0d: bool = True,
    err_msg: str = "",
    verbose: bool = True,
    xp: ModuleType | None = None,
) -> None: ...
def assert_array_almost_equal(
    actual: object,
    desired: object,
    decimal: int = 6,
    *args: Never,
    check_0d: bool = True,
    err_msg: str = "",
    xp: ModuleType | None = None,
) -> None: ...
def assert_almost_equal(
    actual: object,
    desired: object,
    decimal: int = 7,
    *args: Never,
    check_0d: bool = True,
    err_msg: str = "",
    xp: ModuleType | None = None,
) -> None: ...
def xp_unsupported_param_msg(param: Incomplete) -> str: ...
def is_complex(x: Array, xp: ModuleType) -> bool: ...
def get_native_namespace_name(xp: ModuleType) -> str: ...
def scipy_namespace_for(xp: ModuleType) -> ModuleType | None: ...
def xp_vector_norm(
    x: Array,
    /,
    *,
    axis: int | tuple[int, ...] | None = None,
    keepdims: bool = False,
    ord: float = 2,
    xp: ModuleType | None = None,
) -> Array: ...
def xp_ravel(x: Array, /, *, xp: ModuleType | None = None) -> Array: ...
def xp_result_type(*args: Incomplete, force_floating: bool = False, xp: ModuleType) -> type: ...
def xp_promote(
    *args: Incomplete,
    broadcast: bool = False,
    force_floating: bool = False,
    order: Literal["K", "A", "C", "F"] | None = None,
    xp: ModuleType | None,
) -> Array: ...
def xp_compat_namespace(xp: ModuleType | None) -> ModuleType: ...
def xp_result_device(*args: Incomplete) -> Incomplete: ...
def is_marray(xp: ModuleType) -> bool: ...

@dataclasses.dataclass(repr=False)
class _XPSphinxCapability:
    cpu: bool | None
    gpu: bool | None
    warnings: list[str] = ...

    def _render(self, /, value: object) -> str: ...

def xp_capabilities(
    *,
    capabilities_table: _CapabilitiesTable | None = None,
    skip_backends: Sequence[tuple[str, str]] | None = None,
    xfail_backends: Sequence[tuple[str, str]] | None = None,
    cpu_only: bool = False,
    np_only: bool = False,
    reason: str | None = None,
    out_of_scope: bool = False,
    exceptions: Sequence[str] = (),
    warnings: Sequence[tuple[str, str]] = (),
    allow_dask_compute: bool = False,
    jax_jit: bool = True,
    update_docstring: bool = True,
    extra_note: str | None = None,
    method_capabilities: dict[str, dict[str, Any]] | None = None,
    marray: bool = False,
    mparray: bool = False,
) -> IdentityFunction: ...

#
def make_xp_test_case(
    *funcs: Callable[..., Any], capabilities_table: _CapabilitiesTable | None = None
) -> Callable[[Callable[..., None]], Callable[..., None]]: ...
def make_xp_pytest_param(
    func: Callable[..., Any],
    *args: Any,
    additional_marks: pytest.MarkDecorator | Sequence[pytest.MarkDecorator] | None = None,
    capabilities_table: _CapabilitiesTable | None = None,
) -> _pytest.mark.ParameterSet: ...
def make_xp_pytest_marks(
    *funcs: Callable[..., Any], capabilities_table: _CapabilitiesTable | None = None
) -> Sequence[pytest.MarkDecorator]: ...

xp_capabilities_table: Final[_CapabilitiesTable] = ...

def xp_device_type(a: Array) -> Literal["cpu", "cuda"] | None: ...
def xp_isscalar(x: object) -> bool: ...

# we can't import these from `array_api_compat` due to incomplete annotations, which pyright will complain about
def xp_device(x: object, /) -> Incomplete: ...
def is_lazy_array(x: object) -> bool: ...
def is_pydata_sparse_array(x: object) -> bool: ...

#
def xp_take(
    data: Array, indices: Array, axis: int | None = None, mode: Literal["raise", "clip", "wrap"] = "raise", *, xp: ModuleType
) -> Array: ...
def is_numeric_scalar_or_ndarray(x: object) -> bool: ...

#
def enter_numpy_sandwich(
    *args: Incomplete, sparse_ok: bool = False, linop_ok: bool = False
) -> tuple[tuple[Incomplete, ...], ModuleType, Incomplete]: ...
def enter_numpy_sandwich_with_sequence_args(
    *args: Incomplete, sequence_args: Sequence[int] = (), sparse_ok: bool = False, linop_ok: bool = False
) -> tuple[tuple[Incomplete, ...], ModuleType, Incomplete]: ...
def exit_numpy_sandwich(res: Incomplete, xp: ModuleType, device: Incomplete) -> Incomplete: ...

#
def tuple_aware_to_xp(x: Incomplete, xp: ModuleType, *, device: Incomplete = None) -> Incomplete: ...
def tuple_aware_xp_assert_close(actual: object, desired: object, **kwargs: Incomplete) -> None: ...
