from collections.abc import Callable
from typing import Any, ClassVar, Final, Generic, Never, overload
from typing_extensions import TypeVar

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc

from .base import DenseOutput, OdeSolver

_ScalarT_co = TypeVar("_ScalarT_co", bound=npc.inexact64, default=np.float64 | Any, covariant=True)

###

SAFETY: Final = 0.9
MIN_FACTOR: Final = 0.2
MAX_FACTOR: Final = 10

class RungeKutta(OdeSolver[_ScalarT_co], Generic[_ScalarT_co]):
    C: ClassVar[onp.ArrayND[np.float64]]
    A: ClassVar[onp.ArrayND[np.float64]]
    B: ClassVar[onp.ArrayND[np.float64]]
    E: ClassVar[onp.ArrayND[np.float64]]
    P: ClassVar[onp.ArrayND[np.float64]]
    order: ClassVar[int]
    error_estimator_order: ClassVar[int]
    n_stages: ClassVar[int]

    y_old: onp.ArrayND[_ScalarT_co] | None
    f: onp.ArrayND[_ScalarT_co]
    K: onp.ArrayND[_ScalarT_co]
    max_step: float
    rtol: float
    atol: onp.ArrayND[np.float64]
    h_abs: float
    error_exponent: float
    h_previous: float | None

    @overload
    def __init__(
        self: RungeKutta[np.float64],
        /,
        fun: Callable[[float, onp.ArrayND[np.float64]], onp.ToFloatND],
        t0: float,
        y0: onp.ToFloatND,
        t_bound: float,
        max_step: float = ...,
        rtol: float | onp.ToFloat1D = 0.001,
        atol: float | onp.ToFloat1D = 1e-06,
        vectorized: bool = False,
        first_step: float | None = None,
        **extraneous: Never,
    ) -> None: ...
    @overload
    def __init__(
        self: RungeKutta[np.complex128],
        /,
        fun: Callable[[float, onp.ArrayND[np.complex128]], onp.ToComplexND],
        t0: float,
        y0: onp.ToJustComplexND,
        t_bound: float,
        max_step: float = ...,
        rtol: float | onp.ToFloat1D = 0.001,
        atol: float | onp.ToFloat1D = 1e-06,
        vectorized: bool = False,
        first_step: float | None = None,
        **extraneous: Never,
    ) -> None: ...

class RK23(RungeKutta[_ScalarT_co], Generic[_ScalarT_co]):
    @overload  # unknown dtype  (workaround)
    def __init__(
        self: RK23[np.float64 | Any],
        /,
        fun: Callable[[float, onp.ArrayND[Any]], onp.ToComplexND],
        t0: float,
        y0: onp.ArrayND[Never],
        t_bound: float,
        max_step: float = ...,
        rtol: float | onp.ToFloat1D = 0.001,
        atol: float | onp.ToFloat1D = 1e-06,
        vectorized: bool = False,
        first_step: float | None = None,
        **extraneous: Never,
    ) -> None: ...
    @overload
    def __init__(
        self: RK23[np.float64],
        /,
        fun: Callable[[float, onp.ArrayND[np.float64]], onp.ToFloatND],
        t0: float,
        y0: onp.ToFloatND,
        t_bound: float,
        max_step: float = ...,
        rtol: float | onp.ToFloat1D = 0.001,
        atol: float | onp.ToFloat1D = 1e-06,
        vectorized: bool = False,
        first_step: float | None = None,
        **extraneous: Never,
    ) -> None: ...
    @overload
    def __init__(
        self: RK23[np.complex128],
        /,
        fun: Callable[[float, onp.ArrayND[np.complex128]], onp.ToComplexND],
        t0: float,
        y0: onp.ToJustComplexND,
        t_bound: float,
        max_step: float = ...,
        rtol: float | onp.ToFloat1D = 0.001,
        atol: float | onp.ToFloat1D = 1e-06,
        vectorized: bool = False,
        first_step: float | None = None,
        **extraneous: Never,
    ) -> None: ...

class RK45(RungeKutta[_ScalarT_co], Generic[_ScalarT_co]):
    @overload  # unknown dtype  (workaround)
    def __init__(
        self: RK45[np.float64 | Any],
        /,
        fun: Callable[[float, onp.ArrayND[Any]], onp.ToComplexND],
        t0: float,
        y0: onp.ArrayND[Never],
        t_bound: float,
        max_step: float = ...,
        rtol: float | onp.ToFloat1D = 0.001,
        atol: float | onp.ToFloat1D = 1e-06,
        vectorized: bool = False,
        first_step: float | None = None,
        **extraneous: Never,
    ) -> None: ...
    @overload
    def __init__(
        self: RK45[np.float64],
        /,
        fun: Callable[[float, onp.ArrayND[np.float64]], onp.ToFloatND],
        t0: float,
        y0: onp.ToFloatND,
        t_bound: float,
        max_step: float = ...,
        rtol: float | onp.ToFloat1D = 0.001,
        atol: float | onp.ToFloat1D = 1e-06,
        vectorized: bool = False,
        first_step: float | None = None,
        **extraneous: Never,
    ) -> None: ...
    @overload
    def __init__(
        self: RK45[np.complex128],
        /,
        fun: Callable[[float, onp.ArrayND[np.complex128]], onp.ToComplexND],
        t0: float,
        y0: onp.ToJustComplexND,
        t_bound: float,
        max_step: float = ...,
        rtol: float | onp.ToFloat1D = 0.001,
        atol: float | onp.ToFloat1D = 1e-06,
        vectorized: bool = False,
        first_step: float | None = None,
        **extraneous: Never,
    ) -> None: ...

class DOP853(RungeKutta[_ScalarT_co], Generic[_ScalarT_co]):
    E3: ClassVar[onp.ArrayND[np.float64]]
    E5: ClassVar[onp.ArrayND[np.float64]]
    D: ClassVar[onp.ArrayND[np.float64]]
    A_EXTRA: ClassVar[onp.ArrayND[np.float64]]
    C_EXTRA: ClassVar[onp.ArrayND[np.float64]]

    K_extended: onp.ArrayND[_ScalarT_co]

    @overload  # unknown dtype  (workaround)
    def __init__(
        self: DOP853[np.float64 | Any],
        /,
        fun: Callable[[float, onp.ArrayND[Any]], onp.ToComplexND],
        t0: float,
        y0: onp.ArrayND[Never],
        t_bound: float,
        max_step: float = ...,
        rtol: float | onp.ToFloat1D = 0.001,
        atol: float | onp.ToFloat1D = 1e-06,
        vectorized: bool = False,
        first_step: float | None = None,
        **extraneous: Never,
    ) -> None: ...
    @overload
    def __init__(
        self: DOP853[np.float64],
        /,
        fun: Callable[[float, onp.ArrayND[np.float64]], onp.ToFloatND],
        t0: float,
        y0: onp.ToFloatND,
        t_bound: float,
        max_step: float = ...,
        rtol: float | onp.ToFloat1D = 0.001,
        atol: float | onp.ToFloat1D = 1e-06,
        vectorized: bool = False,
        first_step: float | None = None,
        **extraneous: Never,
    ) -> None: ...
    @overload
    def __init__(
        self: DOP853[np.complex128],
        /,
        fun: Callable[[float, onp.ArrayND[np.complex128]], onp.ToComplexND],
        t0: float,
        y0: onp.ToJustComplexND,
        t_bound: float,
        max_step: float = ...,
        rtol: float | onp.ToFloat1D = 0.001,
        atol: float | onp.ToFloat1D = 1e-06,
        vectorized: bool = False,
        first_step: float | None = None,
        **extraneous: Never,
    ) -> None: ...

class RkDenseOutput(DenseOutput[_ScalarT_co], Generic[_ScalarT_co]):
    h: float
    order: int
    Q: onp.ArrayND[_ScalarT_co]
    y_old: onp.ArrayND[_ScalarT_co]

    def __init__(self, /, t_old: float, t: float, y_old: onp.ArrayND[_ScalarT_co], Q: onp.ArrayND[_ScalarT_co]) -> None: ...

class Dop853DenseOutput(DenseOutput[_ScalarT_co], Generic[_ScalarT_co]):
    h: float
    F: onp.ArrayND[_ScalarT_co]
    y_old: onp.ArrayND[_ScalarT_co]

    def __init__(self, /, t_old: float, t: float, y_old: onp.ArrayND[_ScalarT_co], F: onp.ArrayND[_ScalarT_co]) -> None: ...

@overload
def rk_step(
    fun: Callable[[float, onp.ArrayND[np.float64]], onp.ArrayND[np.float64]],
    t: float,
    y: onp.ArrayND[np.float64],
    f: onp.ArrayND[np.float64],
    h: float,
    A: onp.ArrayND[np.float64],
    B: onp.ArrayND[np.float64],
    C: onp.ArrayND[np.float64],
    K: onp.ArrayND[np.float64],
) -> tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]]: ...
@overload
def rk_step(
    fun: Callable[[float, onp.ArrayND[np.complex128]], onp.ArrayND[np.complex128]],
    t: float,
    y: onp.ArrayND[np.complex128],
    f: onp.ArrayND[np.complex128],
    h: float,
    A: onp.ArrayND[np.float64],
    B: onp.ArrayND[np.float64],
    C: onp.ArrayND[np.float64],
    K: onp.ArrayND[np.float64],
) -> tuple[onp.ArrayND[np.complex128], onp.ArrayND[np.complex128]]: ...
