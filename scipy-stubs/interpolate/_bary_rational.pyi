import types
from typing import Any, Generic, Never, overload
from typing_extensions import TypeVar

import numpy as np
import optype as op
import optype.numpy as onp
import optype.numpy.compat as npc

__all__ = ["AAA", "FloaterHormannInterpolator"]

_ScalarT_co = TypeVar("_ScalarT_co", bound=npc.inexact, default=Any, covariant=True)
_ShapeT_co = TypeVar("_ShapeT_co", bound=tuple[int, ...], default=tuple[Any, ...], covariant=True)

# workaround for https://github.com/microsoft/pyright/issues/10232
type _JustAnyShape = tuple[Never, Never, Never]

###

# NOTE: We disable `overload-overlap` here because these false positives only occur with numpy>=2.2
# mypy: disable-error-code="overload-overlap"

class _BarycentricRational(Generic[_ScalarT_co, _ShapeT_co]):
    @classmethod
    def __class_getitem__(cls, arg: object, /) -> types.GenericAlias: ...

    #
    def __init__(self, /, x: onp.ToComplex1D, y: onp.ToComplexND, axis: int = 0) -> None: ...

    #
    @overload  # ?d  (workaround)
    def __call__[ST: npc.inexact](self: _BarycentricRational[ST, _JustAnyShape], /, z: onp.ArrayND[ST]) -> onp.ArrayND[ST]: ...
    @overload
    def __call__[ST: npc.inexact, ShapeT: tuple[int, ...]](
        self: _BarycentricRational[ST, tuple[int]], /, z: onp.ArrayND[ST, ShapeT]
    ) -> onp.ArrayND[ST, ShapeT]: ...
    @overload
    def __call__(self: _BarycentricRational[np.float64], /, z: onp.ToFloat64 | onp.ToFloat64_ND) -> onp.ArrayND[np.float64]: ...
    @overload
    def __call__(
        self: _BarycentricRational[np.float32],
        /,
        z: float | npc.floating64 | npc.integer | onp.ToArrayND[float, npc.floating64 | npc.integer | np.bool],
    ) -> onp.ArrayND[np.float64]: ...
    @overload
    def __call__(
        self: _BarycentricRational[np.float32],
        /,
        z: npc.floating32 | np.float16 | onp.ToArrayND[npc.floating32 | np.float16, npc.floating32 | np.float16],
    ) -> onp.ArrayND[np.float32]: ...
    @overload
    def __call__(
        self: _BarycentricRational[np.float32], /, z: onp.ToJustComplex128 | onp.ToJustComplex128_ND
    ) -> onp.ArrayND[np.complex128]: ...
    @overload
    def __call__(self: _BarycentricRational[npc.floating80], /, z: onp.ToFloat | onp.ToFloatND) -> onp.ArrayND[np.longdouble]: ...
    @overload
    def __call__(
        self: _BarycentricRational[np.complex128], /, z: onp.ToComplex128 | onp.ToComplex128_ND
    ) -> onp.ArrayND[np.complex128]: ...
    @overload
    def __call__(
        self: _BarycentricRational[np.complex64],
        /,
        z: complex | npc.inexact64 | npc.integer | onp.ToArrayND[complex, npc.inexact64 | npc.integer | np.bool],
    ) -> onp.ArrayND[np.complex128]: ...
    @overload
    def __call__(
        self: _BarycentricRational[np.complex64],
        /,
        z: npc.inexact32 | np.float16 | onp.ToArrayND[npc.inexact32 | np.float16, npc.inexact32 | np.float16],
    ) -> onp.ArrayND[np.complex64]: ...
    @overload
    def __call__(
        self: _BarycentricRational[npc.complexfloating160], /, z: onp.ToComplex | onp.ToComplexND
    ) -> onp.ArrayND[np.clongdouble]: ...
    @overload
    def __call__(
        self: _BarycentricRational[npc.floating], /, z: onp.ToFloat | onp.ToFloatND
    ) -> onp.ArrayND[np.float64 | Any]: ...
    @overload
    def __call__(self, /, z: onp.ToComplex | onp.ToComplexND) -> onp.ArrayND[np.complex128 | Any]: ...

    #
    @overload
    def residues[ShapeT: tuple[int, ...]](
        self: _BarycentricRational[npc.inexact64, ShapeT], /
    ) -> onp.ArrayND[np.complex128, ShapeT]: ...
    @overload
    def residues[ShapeT: tuple[int, ...]](
        self: _BarycentricRational[npc.inexact32 | np.float16, ShapeT], /
    ) -> onp.ArrayND[np.complex64, ShapeT]: ...
    @overload
    def residues[ShapeT: tuple[int, ...]](
        self: _BarycentricRational[npc.inexact, ShapeT], /
    ) -> onp.ArrayND[np.complex128 | Any, ShapeT]: ...

    #
    @overload
    def poles(self: _BarycentricRational[npc.inexact80 | npc.inexact64], /) -> onp.Array1D[np.complex128]: ...
    @overload
    def poles(self: _BarycentricRational[npc.inexact32 | np.float16], /) -> onp.Array1D[np.complex64]: ...
    @overload
    def poles(self: _BarycentricRational[npc.inexact], /) -> onp.Array1D[np.complex128 | Any]: ...

    #
    @overload
    def roots[ShapeT: tuple[int, ...]](
        self: _BarycentricRational[npc.inexact80 | npc.inexact64, ShapeT], /
    ) -> onp.ArrayND[np.complex128, ShapeT]: ...
    @overload
    def roots[ShapeT: tuple[int, ...]](
        self: _BarycentricRational[npc.inexact32 | np.float16, ShapeT], /
    ) -> onp.ArrayND[np.complex64, ShapeT]: ...
    @overload
    def roots[ShapeT: tuple[int, ...]](
        self: _BarycentricRational[npc.inexact, ShapeT], /
    ) -> onp.ArrayND[np.complex128 | Any, ShapeT]: ...

class AAA(_BarycentricRational[_ScalarT_co, tuple[int]], Generic[_ScalarT_co]):
    weights: onp.Array1D[_ScalarT_co]
    errors: onp.Array1D[np.float64 | Any]

    @property
    def support_points(self, /) -> onp.Array1D[_ScalarT_co]: ...
    @property
    def support_values(self, /) -> onp.Array1D[_ScalarT_co]: ...

    #
    @overload
    def __init__(
        self: AAA[np.float64],
        /,
        x: onp.ToArray1D[float, npc.floating64 | npc.floating16 | npc.integer | np.bool],
        y: onp.ToArray1D[float, npc.floating64 | npc.floating16 | npc.integer | np.bool],
        *,
        rtol: float | None = None,
        max_terms: int = 100,
        clean_up: bool = True,
        clean_up_tol: float = 1e-13,
        return_best: bool = False,
    ) -> None: ...
    @overload
    def __init__(
        self: AAA[np.float64],
        /,
        x: onp.ToArray1D[float, npc.floating64 | npc.floating16 | npc.integer64 | npc.integer32],
        y: onp.ToFloat64_1D,
        *,
        rtol: float | None = None,
        max_terms: int = 100,
        clean_up: bool = True,
        clean_up_tol: float = 1e-13,
        return_best: bool = False,
    ) -> None: ...
    @overload
    def __init__(
        self: AAA[np.float64],
        /,
        x: onp.ToFloat64_1D,
        y: onp.ToArray1D[float, npc.floating64 | npc.floating16 | npc.integer64 | npc.integer32],
        *,
        rtol: float | None = None,
        max_terms: int = 100,
        clean_up: bool = True,
        clean_up_tol: float = 1e-13,
        return_best: bool = False,
    ) -> None: ...
    @overload
    def __init__(
        self: AAA[np.complex128],
        /,
        x: onp.ToJustComplex128_1D,
        y: onp.ToComplex128_1D,
        *,
        rtol: float | None = None,
        max_terms: int = 100,
        clean_up: bool = True,
        clean_up_tol: float = 1e-13,
        return_best: bool = False,
    ) -> None: ...
    @overload
    def __init__(
        self: AAA[np.complex128],
        /,
        x: onp.ToComplex128_1D,
        y: onp.ToJustComplex128_1D,
        *,
        rtol: float | None = None,
        max_terms: int = 100,
        clean_up: bool = True,
        clean_up_tol: float = 1e-13,
        return_best: bool = False,
    ) -> None: ...
    @overload
    def __init__(
        self,
        /,
        x: onp.ToArray1D[_ScalarT_co, _ScalarT_co],
        y: onp.ToArray1D[_ScalarT_co, _ScalarT_co],
        *,
        rtol: float | None = None,
        max_terms: int = 100,
        clean_up: bool = True,
        clean_up_tol: float = 1e-13,
        return_best: bool = False,
    ) -> None: ...

    #
    def clean_up(self, /, cleanup_tol: float = 1e-13) -> int: ...

class FloaterHormannInterpolator(_BarycentricRational[_ScalarT_co, _ShapeT_co], Generic[_ScalarT_co, _ShapeT_co]):
    weights: onp.Array1D[_ScalarT_co]

    @overload
    def __init__[ST: npc.inexact, ShapeT: tuple[int, ...]](
        self: FloaterHormannInterpolator[ST, ShapeT],
        /,
        points: op.Just[onp.ArrayND[ST]],
        values: onp.ArrayND[ST, ShapeT],
        *,
        d: int = 3,
        axis: int = 0,
    ) -> None: ...
    @overload  # ?d  (workaround)
    def __init__[ST: npc.inexact64](
        self: FloaterHormannInterpolator[ST],
        /,
        points: onp.ToFloat64_1D,
        values: onp.ArrayND[ST, _JustAnyShape],
        *,
        d: int = 3,
        axis: int = 0,
    ) -> None: ...
    @overload  # ?d  (workaround)
    def __init__(
        self: FloaterHormannInterpolator[np.float64],
        /,
        points: onp.ToArray1D[float, npc.floating64],
        values: onp.ArrayND[npc.floating64 | npc.floating32 | npc.floating16 | npc.integer | np.bool, _JustAnyShape],
        *,
        d: int = 3,
        axis: int = 0,
    ) -> None: ...
    @overload  # ?d  (workaround)
    def __init__(
        self: FloaterHormannInterpolator[Any],
        /,
        points: onp.ToComplex1D,
        values: onp.ArrayND[npc.number | np.bool, _JustAnyShape],
        *,
        d: int = 3,
        axis: int = 0,
    ) -> None: ...
    @overload
    def __init__[ShapeT: tuple[int, ...]](
        self: FloaterHormannInterpolator[np.float32, ShapeT],
        /,
        points: onp.ToArray1D[npc.floating32 | npc.floating16, npc.floating32 | npc.floating16],
        values: onp.ArrayND[npc.floating32 | npc.floating16, ShapeT],
        *,
        d: int = 3,
        axis: int = 0,
    ) -> None: ...
    @overload
    def __init__(
        self: FloaterHormannInterpolator[np.float64, tuple[int]],
        /,
        points: onp.ToFloat64_1D,
        values: onp.ToFloat64Strict1D,
        *,
        d: int = 3,
        axis: int = 0,
    ) -> None: ...
    @overload
    def __init__(
        self: FloaterHormannInterpolator[np.float64, tuple[int, int]],
        /,
        points: onp.ToFloat64_1D,
        values: onp.ToFloat64Strict2D,
        *,
        d: int = 3,
        axis: int = 0,
    ) -> None: ...
    @overload
    def __init__(
        self: FloaterHormannInterpolator[np.complex128, tuple[int]],
        /,
        points: onp.ToArray1D[complex, npc.inexact64 | npc.integer | np.bool],
        values: onp.ToComplex128Strict1D,
        *,
        d: int = 3,
        axis: int = 0,
    ) -> None: ...
    @overload
    def __init__(
        self: FloaterHormannInterpolator[np.complex128, tuple[int, int]],
        /,
        points: onp.ToArray1D[complex, npc.inexact64 | npc.integer | np.bool],
        values: onp.ToComplex128Strict2D,
        *,
        d: int = 3,
        axis: int = 0,
    ) -> None: ...
    @overload
    def __init__(self, /, points: onp.ToComplex1D, values: onp.ToComplexND, *, d: int = 3, axis: int = 0) -> None: ...
