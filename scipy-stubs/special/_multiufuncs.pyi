# pyright: reportIncompatibleMethodOverride=false

# mypy reports false positive `overload-overlap` errors on `numpy<2.5`
# mypy: disable-error-code=overload-overlap

from collections.abc import Callable, Iterable
from typing import Any, Final, Literal as L, overload, override, type_check_only

import numpy as np
import optype as op
import optype.numpy as onp
import optype.numpy.compat as npc

from ._ufuncs import _XPOrFloat
from scipy._typing import ToComplexMaxND, ToFloatMaxND, ToIntMaxND, XPArray

__all__ = [
    "assoc_legendre_p",
    "assoc_legendre_p_all",
    "legendre_p",
    "legendre_p_all",
    "sph_harm_y",
    "sph_harm_y_all",
    "sph_legendre_p",
    "sph_legendre_p_all",
]

###

type _AsF64 = float | npc.floating64 | npc.integer | np.bool
type _AsF64ND = onp.ToArrayND[_AsF64, npc.floating64 | npc.integer | np.bool]
type _AsF64_D = _AsF64 | _AsF64ND

type _ToJustFloat32_D = onp.ToJustFloat32 | onp.ToJustFloat32_ND

type _ArrayMin1D[ScalarT: np.generic] = onp.ArrayND[ScalarT, tuple[int, *tuple[Any, ...]]]
type _ArrayMin2D[ScalarT: np.generic] = onp.ArrayND[ScalarT, tuple[int, int, *tuple[Any, ...]]]
type _ArrayMin3D[ScalarT: np.generic] = onp.ArrayND[ScalarT, tuple[int, int, int, *tuple[Any, ...]]]
type _ArrayMin4D[ScalarT: np.generic] = onp.ArrayND[ScalarT, tuple[int, int, int, int, *tuple[Any, ...]]]
type _ArrayMin5D[ScalarT: np.generic] = onp.ArrayND[ScalarT, tuple[int, int, int, int, int, *tuple[Any, ...]]]

type _Branch = L[2, 3]
type _Branch_D = _Branch | onp.SequenceND[_Branch] | onp.CanArrayND[npc.integer]

###

class MultiUFunc:  # undocumented
    @property
    @override
    # pyrefly: ignore[bad-override]
    def __doc__(self, /) -> str | None: ...  # type: ignore[override]  # pyright: ignore[reportIncompatibleVariableOverride]

    #
    def __init__(
        self,
        /,
        ufunc_or_ufuncs: Callable[..., object] | Iterable[Callable[..., object]],
        name: str | None = None,
        doc: str | None = None,
        *,
        force_complex_output: bool = False,
        **default_kwargs: object,
    ) -> None: ...
    def __call__(self, /, *args: Any, **kwargs: Any) -> Any: ...

@type_check_only
class _LegendreP(MultiUFunc):
    @override
    @overload  # 0d, 0d +f64
    def __call__(self, /, n: onp.ToInt, z: _AsF64, *, diff_n: onp.ToInt = 0) -> onp.Array1D[np.float64]: ...
    @overload  # array API
    def __call__[T1: XPArray, T2: XPArray](
        self, n: T1 | op.JustInt, z: _XPOrFloat[T2], /, *, diff_n: onp.ToInt = 0
    ) -> T1 | T2: ...
    @overload  # 0d, 0d ~f32
    def __call__(self, /, n: onp.ToInt, z: onp.ToJustFloat32, *, diff_n: onp.ToInt = 0) -> onp.Array1D[np.float32]: ...
    @overload  # 0d, >0d +f64
    def __call__(self, /, n: onp.ToInt, z: _AsF64ND, *, diff_n: onp.ToInt = 0) -> _ArrayMin2D[np.float64]: ...
    @overload  # 0d, >0d ~f32
    def __call__(self, /, n: onp.ToInt, z: onp.ToJustFloat32_ND, *, diff_n: onp.ToInt = 0) -> _ArrayMin2D[np.float32]: ...
    @overload  # >0d, >=0d +f64
    def __call__(self, /, n: onp.ToIntND, z: _AsF64_D, *, diff_n: onp.ToInt = 0) -> _ArrayMin2D[np.float64]: ...
    @overload  # >0d, >=0d ~f32
    def __call__(self, /, n: onp.ToIntND, z: _ToJustFloat32_D, *, diff_n: onp.ToInt = 0) -> _ArrayMin2D[np.float32]: ...
    @overload  # fallback
    def __call__(self, /, n: ToIntMaxND, z: ToFloatMaxND, *, diff_n: onp.ToInt = 0) -> onp.ArrayND[Any]: ...

@type_check_only
class _LegendrePAll(MultiUFunc):
    @override
    @overload  # array API
    def __call__[ArrayT: XPArray](self, n: onp.ToInt, z: ArrayT, /, *, diff_n: onp.ToInt = 0) -> ArrayT: ...
    @overload  # 0d +f64
    def __call__(self, /, n: onp.ToInt, z: _AsF64, *, diff_n: onp.ToInt = 0) -> onp.Array2D[np.float64]: ...
    @overload  # 0d ~c128
    def __call__(self, /, n: onp.ToInt, z: onp.ToJustComplex128, *, diff_n: onp.ToInt = 0) -> onp.Array2D[np.complex128]: ...
    @overload  # 0d T:f32|c64
    def __call__[InexactT: npc.inexact32](
        self, /, n: onp.ToInt, z: InexactT, *, diff_n: onp.ToInt = 0
    ) -> onp.Array2D[InexactT]: ...
    @overload  # >0d +f64
    def __call__(self, /, n: onp.ToInt, z: _AsF64ND, *, diff_n: onp.ToInt = 0) -> _ArrayMin3D[np.float64]: ...
    @overload  # >0d ~c128
    def __call__(self, /, n: onp.ToInt, z: onp.ToJustComplex128_ND, *, diff_n: onp.ToInt = 0) -> _ArrayMin3D[np.complex128]: ...
    @overload  # >0d T:f32|c64
    def __call__[InexactT: npc.inexact32](
        self, /, n: onp.ToInt, z: onp.ToArrayND[InexactT, InexactT], *, diff_n: onp.ToInt = 0
    ) -> _ArrayMin3D[InexactT]: ...
    @overload  # fallback
    def __call__(self, /, n: onp.ToInt, z: ToComplexMaxND, *, diff_n: onp.ToInt = 0) -> onp.ArrayND[Any]: ...

@type_check_only
class _AssocLegendreP(MultiUFunc):
    @override
    @overload  # array API
    def __call__[ArrayT: XPArray](
        self,
        n: XPArray | op.JustInt,
        m: XPArray | op.JustInt,
        z: ArrayT,
        /,
        *,
        branch_cut: XPArray | _Branch = 2,
        norm: bool = False,
        diff_n: onp.ToInt = 0,
    ) -> ArrayT: ...
    @overload  # +f64
    def __call__(
        self,
        /,
        n: ToIntMaxND,
        m: ToIntMaxND,
        z: _AsF64_D,
        *,
        branch_cut: _Branch_D = 2,
        norm: bool = False,
        diff_n: onp.ToInt = 0,
    ) -> _ArrayMin1D[np.float64]: ...
    @overload  # ~c128
    def __call__(
        self,
        /,
        n: ToIntMaxND,
        m: ToIntMaxND,
        z: onp.ToJustComplex128 | onp.ToJustComplex128_ND,
        *,
        branch_cut: _Branch_D = 2,
        norm: bool = False,
        diff_n: onp.ToInt = 0,
    ) -> _ArrayMin1D[np.complex128]: ...
    @overload  # T:f32|c64
    def __call__[InexactT: npc.inexact32](
        self,
        /,
        n: ToIntMaxND,
        m: ToIntMaxND,
        z: InexactT | onp.ToArrayND[InexactT, InexactT],
        *,
        branch_cut: _Branch_D = 2,
        norm: bool = False,
        diff_n: onp.ToInt = 0,
    ) -> _ArrayMin1D[InexactT]: ...
    @overload  # fallback
    def __call__(
        self,
        /,
        n: ToIntMaxND,
        m: ToIntMaxND,
        z: ToComplexMaxND,
        *,
        branch_cut: _Branch_D = 2,
        norm: bool = False,
        diff_n: onp.ToInt = 0,
    ) -> onp.ArrayND[Any]: ...

@type_check_only
class _AssocLegendrePAll(MultiUFunc):
    @override
    @overload  # array API
    def __call__[ArrayT: XPArray](
        self,
        n: onp.ToInt,
        m: onp.ToInt,
        z: ArrayT,
        /,
        *,
        branch_cut: XPArray | _Branch = 2,
        norm: bool = False,
        diff_n: onp.ToInt = 0,
    ) -> ArrayT: ...
    @overload  # 0d +f64
    def __call__(
        self, /, n: onp.ToInt, m: onp.ToInt, z: _AsF64, *, branch_cut: _Branch = 2, norm: bool = False, diff_n: onp.ToInt = 0
    ) -> onp.Array3D[np.float64]: ...
    @overload  # 0d ~c128
    def __call__(
        self,
        /,
        n: onp.ToInt,
        m: onp.ToInt,
        z: onp.ToJustComplex128,
        *,
        branch_cut: _Branch = 2,
        norm: bool = False,
        diff_n: onp.ToInt = 0,
    ) -> onp.Array3D[np.complex128]: ...
    @overload  # 0d T:f32|c64
    def __call__[InexactT: npc.inexact32](
        self, /, n: onp.ToInt, m: onp.ToInt, z: InexactT, *, branch_cut: _Branch = 2, norm: bool = False, diff_n: onp.ToInt = 0
    ) -> onp.Array3D[InexactT]: ...
    @overload  # >=0d +f64
    def __call__(
        self, /, n: onp.ToInt, m: onp.ToInt, z: _AsF64_D, *, branch_cut: _Branch_D = 2, norm: bool = False, diff_n: onp.ToInt = 0
    ) -> _ArrayMin3D[np.float64]: ...
    @overload  # >=0d ~c128
    def __call__(
        self,
        /,
        n: onp.ToInt,
        m: onp.ToInt,
        z: onp.ToJustComplex128_ND,
        *,
        branch_cut: _Branch_D = 2,
        norm: bool = False,
        diff_n: onp.ToInt = 0,
    ) -> _ArrayMin3D[np.complex128]: ...
    @overload  # >=0d T:f32|c64
    def __call__[InexactT: npc.inexact32](
        self,
        /,
        n: onp.ToInt,
        m: onp.ToInt,
        z: InexactT | onp.ToArrayND[InexactT, InexactT],
        *,
        branch_cut: _Branch_D = 2,
        norm: bool = False,
        diff_n: onp.ToInt = 0,
    ) -> _ArrayMin3D[InexactT]: ...
    @overload  # fallback
    def __call__(
        self,
        /,
        n: onp.ToInt,
        m: onp.ToInt,
        z: ToComplexMaxND,
        *,
        branch_cut: _Branch_D = 2,
        norm: bool = False,
        diff_n: onp.ToInt = 0,
    ) -> onp.ArrayND[Any]: ...

@type_check_only
class _SphLegendreP(MultiUFunc):
    @override
    @overload  # 0d, 0d, 0d
    def __call__(
        self, /, n: onp.ToInt, m: onp.ToInt, theta: onp.ToFloat, *, diff_n: onp.ToInt = 0
    ) -> onp.Array1D[np.float64]: ...
    @overload  # array API
    def __call__[T1: XPArray, T2: XPArray, T3: XPArray](
        self, n: T1 | op.JustInt, m: T2 | op.JustInt, theta: _XPOrFloat[T3], /, *, diff_n: onp.ToInt = 0
    ) -> T1 | T2 | T3: ...
    @overload  # >=0d, >=0d, >0d
    def __call__(
        self, /, n: ToIntMaxND, m: ToIntMaxND, theta: onp.ToFloatND, *, diff_n: onp.ToInt = 0
    ) -> _ArrayMin2D[np.float64]: ...
    @overload  # >=0d, >0d, >=0d
    def __call__(
        self, /, n: ToIntMaxND, m: onp.ToIntND, theta: ToFloatMaxND, *, diff_n: onp.ToInt = 0
    ) -> _ArrayMin2D[np.float64]: ...
    @overload  # >0d, >=0d, >=0d
    def __call__(
        self, /, n: onp.ToIntND, m: ToIntMaxND, theta: ToFloatMaxND, *, diff_n: onp.ToInt = 0
    ) -> _ArrayMin2D[np.float64]: ...

@type_check_only
class _SphLegendrePAll(MultiUFunc):
    @override
    @overload  # array API
    def __call__[ArrayT: XPArray](self, n: onp.ToInt, m: onp.ToInt, theta: ArrayT, /, *, diff_n: onp.ToInt = 0) -> ArrayT: ...
    @overload  # 0d +f64
    def __call__(self, /, n: onp.ToInt, m: onp.ToInt, theta: _AsF64, *, diff_n: onp.ToInt = 0) -> onp.Array3D[np.float64]: ...
    @overload  # 0d ~f32
    def __call__(
        self, /, n: onp.ToInt, m: onp.ToInt, theta: onp.ToJustFloat32, *, diff_n: onp.ToInt = 0
    ) -> onp.Array3D[np.float32]: ...
    @overload  # >=0d +f64
    def __call__(self, /, n: onp.ToInt, m: onp.ToInt, theta: _AsF64_D, *, diff_n: onp.ToInt = 0) -> _ArrayMin3D[np.float64]: ...
    @overload  # >=0d ~f32
    def __call__(
        self, /, n: onp.ToInt, m: onp.ToInt, theta: _ToJustFloat32_D, *, diff_n: onp.ToInt = 0
    ) -> _ArrayMin3D[np.float32]: ...
    @overload  # fallback
    def __call__(self, /, n: onp.ToInt, m: onp.ToInt, theta: ToFloatMaxND, *, diff_n: onp.ToInt = 0) -> onp.ArrayND[Any]: ...

@type_check_only
class _SphHarmY(MultiUFunc):
    @override
    @overload  # 0d, 0d, 0d +f64, 0d +f64, diff_n=0
    def __call__(
        self, /, n: onp.ToInt, m: onp.ToInt, theta: _AsF64, phi: _AsF64, *, diff_n: L[0] = 0
    ) -> onp.Array0D[np.complex128]: ...
    @overload  # 0d, 0d, 0d +f64, 0d +f64, diff_n=1
    def __call__(
        self, /, n: onp.ToInt, m: onp.ToInt, theta: _AsF64, phi: _AsF64, *, diff_n: L[1]
    ) -> tuple[onp.Array0D[np.complex128], onp.Array1D[np.complex128]]: ...
    @overload  # 0d, 0d, 0d +f64, 0d +f64, diff_n=2
    def __call__(
        self, /, n: onp.ToInt, m: onp.ToInt, theta: _AsF64, phi: _AsF64, *, diff_n: L[2]
    ) -> tuple[onp.Array0D[np.complex128], onp.Array1D[np.complex128], onp.Array2D[np.complex128]]: ...
    @overload  # array API, diff_n=0
    def __call__[T1: XPArray, T2: XPArray, T3: XPArray, T4: XPArray](
        self, n: T1 | op.JustInt, m: T2 | op.JustInt, theta: _XPOrFloat[T3], phi: _XPOrFloat[T4], /, *, diff_n: L[0] = 0
    ) -> T1 | T2 | T3 | T4: ...
    @overload  # array API, diff_n=1
    def __call__[T1: XPArray, T2: XPArray, T3: XPArray, T4: XPArray](
        self, n: T1 | op.JustInt, m: T2 | op.JustInt, theta: _XPOrFloat[T3], phi: _XPOrFloat[T4], /, *, diff_n: L[1]
    ) -> tuple[T1 | T2 | T3 | T4, T1 | T2 | T3 | T4]: ...
    @overload  # array API, diff_n=2
    def __call__[T1: XPArray, T2: XPArray, T3: XPArray, T4: XPArray](
        self, n: T1 | op.JustInt, m: T2 | op.JustInt, theta: _XPOrFloat[T3], phi: _XPOrFloat[T4], /, *, diff_n: L[2]
    ) -> tuple[T1 | T2 | T3 | T4, T1 | T2 | T3 | T4, T1 | T2 | T3 | T4]: ...
    @overload  # 0d, 0d, 0d ~f32, 0d ~f32, diff_n=0
    def __call__(
        self, /, n: onp.ToInt, m: onp.ToInt, theta: onp.ToJustFloat32, phi: onp.ToJustFloat32, *, diff_n: L[0] = 0
    ) -> onp.Array0D[np.complex64]: ...
    @overload  # 0d, 0d, 0d ~f32, 0d ~f32, diff_n=1
    def __call__(
        self, /, n: onp.ToInt, m: onp.ToInt, theta: onp.ToJustFloat32, phi: onp.ToJustFloat32, *, diff_n: L[1]
    ) -> tuple[onp.Array0D[np.complex64], onp.Array1D[np.complex64]]: ...
    @overload  # 0d, 0d, 0d ~f32, 0d ~f32, diff_n=2
    def __call__(
        self, /, n: onp.ToInt, m: onp.ToInt, theta: onp.ToJustFloat32, phi: onp.ToJustFloat32, *, diff_n: L[2]
    ) -> tuple[onp.Array0D[np.complex64], onp.Array1D[np.complex64], onp.Array2D[np.complex64]]: ...
    @overload  # >=0d, >=0d, >=0d +f64, >0d +f64, diff_n=0
    def __call__(
        self, /, n: ToIntMaxND, m: ToIntMaxND, theta: _AsF64_D, phi: _AsF64ND, *, diff_n: L[0] = 0
    ) -> _ArrayMin1D[np.complex128]: ...
    @overload  # >=0d, >=0d, >=0d +f64, >0d +f64, diff_n=1
    def __call__(
        self, /, n: ToIntMaxND, m: ToIntMaxND, theta: _AsF64_D, phi: _AsF64ND, *, diff_n: L[1]
    ) -> tuple[_ArrayMin1D[np.complex128], _ArrayMin2D[np.complex128]]: ...
    @overload  # >=0d, >=0d, >=0d +f64, >0d +f64, diff_n=2
    def __call__(
        self, /, n: ToIntMaxND, m: ToIntMaxND, theta: _AsF64_D, phi: _AsF64ND, *, diff_n: L[2]
    ) -> tuple[_ArrayMin1D[np.complex128], _ArrayMin2D[np.complex128], _ArrayMin3D[np.complex128]]: ...
    @overload  # >=0d, >=0d, >=0d ~f32, >0d ~f32, diff_n=0
    def __call__(
        self, /, n: ToIntMaxND, m: ToIntMaxND, theta: _ToJustFloat32_D, phi: onp.ToJustFloat32_ND, *, diff_n: L[0] = 0
    ) -> _ArrayMin1D[np.complex64]: ...
    @overload  # >=0d, >=0d, >=0d ~f32, >0d ~f32, diff_n=1
    def __call__(
        self, /, n: ToIntMaxND, m: ToIntMaxND, theta: _ToJustFloat32_D, phi: onp.ToJustFloat32_ND, *, diff_n: L[1]
    ) -> tuple[_ArrayMin1D[np.complex64], _ArrayMin2D[np.complex64]]: ...
    @overload  # >=0d, >=0d, >=0d ~f32, >0d ~f32, diff_n=2
    def __call__(
        self, /, n: ToIntMaxND, m: ToIntMaxND, theta: _ToJustFloat32_D, phi: onp.ToJustFloat32_ND, *, diff_n: L[2]
    ) -> tuple[_ArrayMin1D[np.complex64], _ArrayMin2D[np.complex64], _ArrayMin3D[np.complex64]]: ...
    @overload  # >=0d, >=0d, >0d +f64, >=0d +f64, diff_n=0
    def __call__(
        self, /, n: ToIntMaxND, m: ToIntMaxND, theta: _AsF64ND, phi: _AsF64_D, *, diff_n: L[0] = 0
    ) -> _ArrayMin1D[np.complex128]: ...
    @overload  # >=0d, >=0d, >0d +f64, >=0d +f64, diff_n=1
    def __call__(
        self, /, n: ToIntMaxND, m: ToIntMaxND, theta: _AsF64ND, phi: _AsF64_D, *, diff_n: L[1]
    ) -> tuple[_ArrayMin1D[np.complex128], _ArrayMin2D[np.complex128]]: ...
    @overload  # >=0d, >=0d, >0d +f64, >=0d +f64, diff_n=2
    def __call__(
        self, /, n: ToIntMaxND, m: ToIntMaxND, theta: _AsF64ND, phi: _AsF64_D, *, diff_n: L[2]
    ) -> tuple[_ArrayMin1D[np.complex128], _ArrayMin2D[np.complex128], _ArrayMin3D[np.complex128]]: ...
    @overload  # >=0d, >=0d, >0d ~f32, >=0d ~f32, diff_n=0
    def __call__(
        self, /, n: ToIntMaxND, m: ToIntMaxND, theta: onp.ToJustFloat32_ND, phi: _ToJustFloat32_D, *, diff_n: L[0] = 0
    ) -> _ArrayMin1D[np.complex64]: ...
    @overload  # >=0d, >=0d, >0d ~f32, >=0d ~f32, diff_n=1
    def __call__(
        self, /, n: ToIntMaxND, m: ToIntMaxND, theta: onp.ToJustFloat32_ND, phi: _ToJustFloat32_D, *, diff_n: L[1]
    ) -> tuple[_ArrayMin1D[np.complex64], _ArrayMin2D[np.complex64]]: ...
    @overload  # >=0d, >=0d, >0d ~f32, >=0d ~f32, diff_n=2
    def __call__(
        self, /, n: ToIntMaxND, m: ToIntMaxND, theta: onp.ToJustFloat32_ND, phi: _ToJustFloat32_D, *, diff_n: L[2]
    ) -> tuple[_ArrayMin1D[np.complex64], _ArrayMin2D[np.complex64], _ArrayMin3D[np.complex64]]: ...
    @overload  # >=0d, >0d, >=0d +f64, >=0d +f64, diff_n=0
    def __call__(
        self, /, n: ToIntMaxND, m: onp.ToIntND, theta: _AsF64_D, phi: _AsF64_D, *, diff_n: L[0] = 0
    ) -> _ArrayMin1D[np.complex128]: ...
    @overload  # >=0d, >0d, >=0d +f64, >=0d +f64, diff_n=1
    def __call__(
        self, /, n: ToIntMaxND, m: onp.ToIntND, theta: _AsF64_D, phi: _AsF64_D, *, diff_n: L[1]
    ) -> tuple[_ArrayMin1D[np.complex128], _ArrayMin2D[np.complex128]]: ...
    @overload  # >=0d, >0d, >=0d +f64, >=0d +f64, diff_n=2
    def __call__(
        self, /, n: ToIntMaxND, m: onp.ToIntND, theta: _AsF64_D, phi: _AsF64_D, *, diff_n: L[2]
    ) -> tuple[_ArrayMin1D[np.complex128], _ArrayMin2D[np.complex128], _ArrayMin3D[np.complex128]]: ...
    @overload  # >=0d, >0d, >=0d ~f32, >=0d ~f32, diff_n=0
    def __call__(
        self, /, n: ToIntMaxND, m: onp.ToIntND, theta: _ToJustFloat32_D, phi: _ToJustFloat32_D, *, diff_n: L[0] = 0
    ) -> _ArrayMin1D[np.complex64]: ...
    @overload  # >=0d, >0d, >=0d ~f32, >=0d ~f32, diff_n=1
    def __call__(
        self, /, n: ToIntMaxND, m: onp.ToIntND, theta: _ToJustFloat32_D, phi: _ToJustFloat32_D, *, diff_n: L[1]
    ) -> tuple[_ArrayMin1D[np.complex64], _ArrayMin2D[np.complex64]]: ...
    @overload  # >=0d, >0d, >=0d ~f32, >=0d ~f32, diff_n=2
    def __call__(
        self, /, n: ToIntMaxND, m: onp.ToIntND, theta: _ToJustFloat32_D, phi: _ToJustFloat32_D, *, diff_n: L[2]
    ) -> tuple[_ArrayMin1D[np.complex64], _ArrayMin2D[np.complex64], _ArrayMin3D[np.complex64]]: ...
    @overload  # >0d, >=0d, >=0d +f64, >=0d +f64, diff_n=0
    def __call__(
        self, /, n: onp.ToIntND, m: ToIntMaxND, theta: _AsF64_D, phi: _AsF64_D, *, diff_n: L[0] = 0
    ) -> _ArrayMin1D[np.complex128]: ...
    @overload  # >0d, >=0d, >=0d +f64, >=0d +f64, diff_n=1
    def __call__(
        self, /, n: onp.ToIntND, m: ToIntMaxND, theta: _AsF64_D, phi: _AsF64_D, *, diff_n: L[1]
    ) -> tuple[_ArrayMin1D[np.complex128], _ArrayMin2D[np.complex128]]: ...
    @overload  # >0d, >=0d, >=0d +f64, >=0d +f64, diff_n=2
    def __call__(
        self, /, n: onp.ToIntND, m: ToIntMaxND, theta: _AsF64_D, phi: _AsF64_D, *, diff_n: L[2]
    ) -> tuple[_ArrayMin1D[np.complex128], _ArrayMin2D[np.complex128], _ArrayMin3D[np.complex128]]: ...
    @overload  # >0d, >=0d, >=0d ~f32, >=0d ~f32, diff_n=0
    def __call__(
        self, /, n: onp.ToIntND, m: ToIntMaxND, theta: _ToJustFloat32_D, phi: _ToJustFloat32_D, *, diff_n: L[0] = 0
    ) -> _ArrayMin1D[np.complex64]: ...
    @overload  # >0d, >=0d, >=0d ~f32, >=0d ~f32, diff_n=1
    def __call__(
        self, /, n: onp.ToIntND, m: ToIntMaxND, theta: _ToJustFloat32_D, phi: _ToJustFloat32_D, *, diff_n: L[1]
    ) -> tuple[_ArrayMin1D[np.complex64], _ArrayMin2D[np.complex64]]: ...
    @overload  # >0d, >=0d, >=0d ~f32, >=0d ~f32, diff_n=2
    def __call__(
        self, /, n: onp.ToIntND, m: ToIntMaxND, theta: _ToJustFloat32_D, phi: _ToJustFloat32_D, *, diff_n: L[2]
    ) -> tuple[_ArrayMin1D[np.complex64], _ArrayMin2D[np.complex64], _ArrayMin3D[np.complex64]]: ...
    @overload  # fallback, diff_n=0
    def __call__(
        self, /, n: ToIntMaxND, m: ToIntMaxND, theta: ToFloatMaxND, phi: ToFloatMaxND, *, diff_n: L[0] = 0
    ) -> onp.ArrayND[Any]: ...
    @overload  # fallback, diff_n=1
    def __call__(
        self, /, n: ToIntMaxND, m: ToIntMaxND, theta: ToFloatMaxND, phi: ToFloatMaxND, *, diff_n: L[1]
    ) -> tuple[onp.ArrayND[Any], onp.ArrayND[Any]]: ...
    @overload  # fallback, diff_n=2
    def __call__(
        self, /, n: ToIntMaxND, m: ToIntMaxND, theta: ToFloatMaxND, phi: ToFloatMaxND, *, diff_n: L[2]
    ) -> tuple[onp.ArrayND[Any], onp.ArrayND[Any], onp.ArrayND[Any]]: ...
    @overload  # fallback, diff_n: +int
    def __call__(self, /, n: ToIntMaxND, m: ToIntMaxND, theta: ToFloatMaxND, phi: ToFloatMaxND, *, diff_n: onp.ToInt) -> Any: ...

@type_check_only
class _SphHarmYAll(MultiUFunc):
    @override
    @overload  # 0d +f64, 0d +f64, diff_n=0
    def __call__(
        self, /, n: onp.ToInt, m: onp.ToInt, theta: _AsF64, phi: _AsF64, *, diff_n: L[0] = 0
    ) -> onp.Array2D[np.complex128]: ...
    @overload  # 0d +f64, 0d +f64, diff_n=1
    def __call__(
        self, /, n: onp.ToInt, m: onp.ToInt, theta: _AsF64, phi: _AsF64, *, diff_n: L[1]
    ) -> tuple[onp.Array2D[np.complex128], onp.Array3D[np.complex128]]: ...
    @overload  # 0d +f64, 0d +f64, diff_n=2
    def __call__(
        self, /, n: onp.ToInt, m: onp.ToInt, theta: _AsF64, phi: _AsF64, *, diff_n: L[2]
    ) -> tuple[onp.Array2D[np.complex128], onp.Array3D[np.complex128], onp.Array4D[np.complex128]]: ...
    @overload  # array API, diff_n=0
    def __call__[T1: XPArray, T2: XPArray](
        self, n: onp.ToInt, m: onp.ToInt, theta: _XPOrFloat[T1], phi: _XPOrFloat[T2], /, *, diff_n: L[0] = 0
    ) -> T1 | T2: ...
    @overload  # array API, diff_n=1
    def __call__[T1: XPArray, T2: XPArray](
        self, n: onp.ToInt, m: onp.ToInt, theta: _XPOrFloat[T1], phi: _XPOrFloat[T2], /, *, diff_n: L[1]
    ) -> tuple[T1 | T2, T1 | T2]: ...
    @overload  # array API, diff_n=2
    def __call__[T1: XPArray, T2: XPArray](
        self, n: onp.ToInt, m: onp.ToInt, theta: _XPOrFloat[T1], phi: _XPOrFloat[T2], /, *, diff_n: L[2]
    ) -> tuple[T1 | T2, T1 | T2, T1 | T2]: ...
    @overload  # 0d ~f32, 0d ~f32, diff_n=0
    def __call__(
        self, /, n: onp.ToInt, m: onp.ToInt, theta: onp.ToJustFloat32, phi: onp.ToJustFloat32, *, diff_n: L[0] = 0
    ) -> onp.Array2D[np.complex64]: ...
    @overload  # 0d ~f32, 0d ~f32, diff_n=1
    def __call__(
        self, /, n: onp.ToInt, m: onp.ToInt, theta: onp.ToJustFloat32, phi: onp.ToJustFloat32, *, diff_n: L[1]
    ) -> tuple[onp.Array2D[np.complex64], onp.Array3D[np.complex64]]: ...
    @overload  # 0d ~f32, 0d ~f32, diff_n=2
    def __call__(
        self, /, n: onp.ToInt, m: onp.ToInt, theta: onp.ToJustFloat32, phi: onp.ToJustFloat32, *, diff_n: L[2]
    ) -> tuple[onp.Array2D[np.complex64], onp.Array3D[np.complex64], onp.Array4D[np.complex64]]: ...
    @overload  # >=0d +f64, >0d +f64, diff_n=0
    def __call__(
        self, /, n: onp.ToInt, m: onp.ToInt, theta: _AsF64_D, phi: _AsF64ND, *, diff_n: L[0] = 0
    ) -> _ArrayMin3D[np.complex128]: ...
    @overload  # >=0d +f64, >0d +f64, diff_n=1
    def __call__(
        self, /, n: onp.ToInt, m: onp.ToInt, theta: _AsF64_D, phi: _AsF64ND, *, diff_n: L[1]
    ) -> tuple[_ArrayMin3D[np.complex128], _ArrayMin4D[np.complex128]]: ...
    @overload  # >=0d +f64, >0d +f64, diff_n=2
    def __call__(
        self, /, n: onp.ToInt, m: onp.ToInt, theta: _AsF64_D, phi: _AsF64ND, *, diff_n: L[2]
    ) -> tuple[_ArrayMin3D[np.complex128], _ArrayMin4D[np.complex128], _ArrayMin5D[np.complex128]]: ...
    @overload  # >=0d ~f32, >0d ~f32, diff_n=0
    def __call__(
        self, /, n: onp.ToInt, m: onp.ToInt, theta: _ToJustFloat32_D, phi: onp.ToJustFloat32_ND, *, diff_n: L[0] = 0
    ) -> _ArrayMin3D[np.complex64]: ...
    @overload  # >=0d ~f32, >0d ~f32, diff_n=1
    def __call__(
        self, /, n: onp.ToInt, m: onp.ToInt, theta: _ToJustFloat32_D, phi: onp.ToJustFloat32_ND, *, diff_n: L[1]
    ) -> tuple[_ArrayMin3D[np.complex64], _ArrayMin4D[np.complex64]]: ...
    @overload  # >=0d ~f32, >0d ~f32, diff_n=2
    def __call__(
        self, /, n: onp.ToInt, m: onp.ToInt, theta: _ToJustFloat32_D, phi: onp.ToJustFloat32_ND, *, diff_n: L[2]
    ) -> tuple[_ArrayMin3D[np.complex64], _ArrayMin4D[np.complex64], _ArrayMin5D[np.complex64]]: ...
    @overload  # >0d +f64, >=0d +f64, diff_n=0
    def __call__(
        self, /, n: onp.ToInt, m: onp.ToInt, theta: _AsF64ND, phi: _AsF64_D, *, diff_n: L[0] = 0
    ) -> _ArrayMin3D[np.complex128]: ...
    @overload  # >0d +f64, >=0d +f64, diff_n=1
    def __call__(
        self, /, n: onp.ToInt, m: onp.ToInt, theta: _AsF64ND, phi: _AsF64_D, *, diff_n: L[1]
    ) -> tuple[_ArrayMin3D[np.complex128], _ArrayMin4D[np.complex128]]: ...
    @overload  # >0d +f64, >=0d +f64, diff_n=2
    def __call__(
        self, /, n: onp.ToInt, m: onp.ToInt, theta: _AsF64ND, phi: _AsF64_D, *, diff_n: L[2]
    ) -> tuple[_ArrayMin3D[np.complex128], _ArrayMin4D[np.complex128], _ArrayMin5D[np.complex128]]: ...
    @overload  # >0d ~f32, >=0d ~f32, diff_n=0
    def __call__(
        self, /, n: onp.ToInt, m: onp.ToInt, theta: onp.ToJustFloat32_ND, phi: _ToJustFloat32_D, *, diff_n: L[0] = 0
    ) -> _ArrayMin3D[np.complex64]: ...
    @overload  # >0d ~f32, >=0d ~f32, diff_n=1
    def __call__(
        self, /, n: onp.ToInt, m: onp.ToInt, theta: onp.ToJustFloat32_ND, phi: _ToJustFloat32_D, *, diff_n: L[1]
    ) -> tuple[_ArrayMin3D[np.complex64], _ArrayMin4D[np.complex64]]: ...
    @overload  # >0d ~f32, >=0d ~f32, diff_n=2
    def __call__(
        self, /, n: onp.ToInt, m: onp.ToInt, theta: onp.ToJustFloat32_ND, phi: _ToJustFloat32_D, *, diff_n: L[2]
    ) -> tuple[_ArrayMin3D[np.complex64], _ArrayMin4D[np.complex64], _ArrayMin5D[np.complex64]]: ...
    @overload  # fallback, diff_n=0
    def __call__(
        self, /, n: onp.ToInt, m: onp.ToInt, theta: ToFloatMaxND, phi: ToFloatMaxND, *, diff_n: L[0] = 0
    ) -> onp.ArrayND[Any]: ...
    @overload  # fallback, diff_n=1
    def __call__(
        self, /, n: onp.ToInt, m: onp.ToInt, theta: ToFloatMaxND, phi: ToFloatMaxND, *, diff_n: L[1]
    ) -> tuple[onp.ArrayND[Any], onp.ArrayND[Any]]: ...
    @overload  # fallback, diff_n=2
    def __call__(
        self, /, n: onp.ToInt, m: onp.ToInt, theta: ToFloatMaxND, phi: ToFloatMaxND, *, diff_n: L[2]
    ) -> tuple[onp.ArrayND[Any], onp.ArrayND[Any], onp.ArrayND[Any]]: ...
    @overload  # fallback, diff_n: +int
    def __call__(self, /, n: onp.ToInt, m: onp.ToInt, theta: ToFloatMaxND, phi: ToFloatMaxND, *, diff_n: onp.ToInt) -> Any: ...

###

legendre_p: Final[_LegendreP] = ...
legendre_p_all: Final[_LegendrePAll] = ...

assoc_legendre_p: Final[_AssocLegendreP] = ...
assoc_legendre_p_all: Final[_AssocLegendrePAll] = ...

sph_legendre_p: Final[_SphLegendreP] = ...
sph_legendre_p_all: Final[_SphLegendrePAll] = ...

sph_harm_y: Final[_SphHarmY] = ...
sph_harm_y_all: Final[_SphHarmYAll] = ...
