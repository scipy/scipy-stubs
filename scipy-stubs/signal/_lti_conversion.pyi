from typing import Any, Literal, Protocol, final, overload, type_check_only

import numpy as np
import optype as op
import optype.numpy as onp
import optype.numpy.compat as npc

from ._ltisys import ZerosPolesGainContinuous, ZerosPolesGainDiscrete, dlti, lti

__all__ = ["abcd_normalize", "cont2discrete", "ss2tf", "ss2zpk", "tf2ss", "zpk2ss"]

###

type _ToSS[ScalarT: np.generic, T] = tuple[onp.CanArrayND[ScalarT], T, T, T]

type _JustMaxND[ScalarT: np.generic] = op.Just[onp.ArrayND[ScalarT]] | op.Just[ScalarT] | op.JustFloat | op.JustInt
type _AsF64MaxND = float | npc.floating64 | npc.integer | onp.ToArrayND[float, npc.floating64 | npc.integer | np.bool]
type _AsF64Max1D = float | npc.floating64 | npc.integer | onp.ToArray1D[float, npc.floating64 | npc.integer]
type _AsF64Max2D = (
    npc.floating64 | onp.ToArray1D[float, npc.floating64 | npc.integer] | onp.ToArray2D[float, npc.floating64 | npc.integer]
)
type _ToF64Max2D = onp.ToFloat64 | onp.ToFloat64_1D | onp.ToFloat64_2D
type _ToFloatMax2D = onp.ToFloat | onp.ToFloat1D | onp.ToFloat2D
type _AsC128Max2D = npc.complexfloating128 | onp.ToJustComplex128_1D | onp.ToJustComplex128_2D
type _ToC128Max2D = onp.ToComplex128 | onp.ToComplex128_1D | onp.ToComplex128_2D
type _ToComplexMax2D = onp.ToComplex | onp.ToComplex1D | onp.ToComplex2D

type _SystemTF[InexactT: npc.inexact] = tuple[onp.Array2D[InexactT], onp.Array1D[InexactT]]
type _SystemTFC128 = tuple[onp.Array2D[np.complex128], onp.Array1D[np.complex128 | Any]]
type _SystemSS[InexactT: npc.inexact] = tuple[
    onp.Array2D[InexactT],
    onp.Array2D[InexactT],
    onp.Array2D[InexactT],
    onp.Array2D[InexactT],
]  # fmt: skip

type _DiscretizeMethod = Literal["gbt", "bilinear", "euler", "backward_diff", "foh", "impulse", "zoh"]
type _DiscreteSS[SafeInexactT: npc.inexact64 | npc.inexact32, InexactT: npc.inexact] = tuple[
    onp.Array2D[SafeInexactT],
    onp.Array2D[SafeInexactT],
    onp.Array2D[InexactT],
    onp.Array2D[InexactT],
    float,
]  # fmt: skip

@final
@type_check_only
class _CanToDiscrete[T](Protocol):
    def to_discrete(self, /, dt: float, method: _DiscretizeMethod = "zoh", alpha: float | None = None) -> T: ...

###

# NOTE: `A` only depends on `den`, so it can be real if `num` is complex; `A` and `C` are real if `den` has length 1
@overload  # ~f64, +f64
def tf2ss(num: _AsF64Max2D, den: onp.ToFloat64 | onp.ToFloat64_1D) -> _SystemSS[np.float64]: ...
@overload  # +floating, +floating
def tf2ss(
    num: _ToFloatMax2D, den: onp.ToFloat | onp.ToFloat1D
) -> tuple[
    onp.Array2D[np.float64 | Any], onp.Array2D[np.float64], onp.Array2D[np.float64 | Any], onp.Array2D[np.float64 | Any]
]: ...
@overload  # ~c128, +c128
def tf2ss(
    num: _AsC128Max2D, den: onp.ToComplex128 | onp.ToComplex128_1D
) -> tuple[
    onp.Array2D[np.complex128 | Any], onp.Array2D[np.float64], onp.Array2D[np.complex128 | Any], onp.Array2D[np.complex128]
]: ...
@overload  # ~complexfloating, ~complexfloating
def tf2ss(
    num: onp.ToJustComplex | onp.ToJustComplex1D | onp.ToJustComplex2D, den: onp.ToJustComplex | onp.ToJustComplex1D
) -> tuple[
    onp.Array2D[np.complex128 | Any], onp.Array2D[np.float64], onp.Array2D[np.complex128 | Any], onp.Array2D[np.complex128 | Any]
]: ...
@overload  # +complexfloating, +complexfloating
def tf2ss(
    num: _ToComplexMax2D, den: onp.ToComplex | onp.ToComplex1D
) -> tuple[onp.Array2D[Any], onp.Array2D[np.float64], onp.Array2D[Any], onp.Array2D[Any]]: ...

#
@overload  # +int | ~f64
def abcd_normalize(
    A: _AsF64MaxND | None = None, B: _AsF64MaxND | None = None, C: _AsF64MaxND | None = None, D: _AsF64MaxND | None = None
) -> _SystemSS[np.float64]: ...
@overload  # ~T
def abcd_normalize[InexactT: npc.inexact](
    A: _JustMaxND[InexactT] | None = None,
    B: _JustMaxND[InexactT] | None = None,
    C: _JustMaxND[InexactT] | None = None,
    D: _JustMaxND[InexactT] | None = None,
) -> _SystemSS[InexactT]: ...
@overload  # fallback
def abcd_normalize(
    A: onp.ToComplexND | onp.ToComplex | None = None,
    B: onp.ToComplexND | onp.ToComplex | None = None,
    C: onp.ToComplexND | onp.ToComplex | None = None,
    D: onp.ToComplexND | onp.ToComplex | None = None,
) -> _SystemSS[Any]: ...

# NOTE: the denominator can be real for complex input, depending on the values of `A`
@overload  # ~f64, +f64, +f64, +f64
def ss2tf(A: _AsF64Max2D, B: _ToF64Max2D, C: _ToF64Max2D, D: _ToF64Max2D, input: int = 0) -> _SystemTF[np.float64]: ...
@overload  # +f64, ~f64, +f64, +f64
def ss2tf(A: _ToF64Max2D, B: _AsF64Max2D, C: _ToF64Max2D, D: _ToF64Max2D, input: int = 0) -> _SystemTF[np.float64]: ...
@overload  # +f64, +f64, ~f64, +f64
def ss2tf(A: _ToF64Max2D, B: _ToF64Max2D, C: _AsF64Max2D, D: _ToF64Max2D, input: int = 0) -> _SystemTF[np.float64]: ...
@overload  # +f64, +f64, +f64, ~f64
def ss2tf(A: _ToF64Max2D, B: _ToF64Max2D, C: _ToF64Max2D, D: _AsF64Max2D, input: int = 0) -> _SystemTF[np.float64]: ...
@overload  # +floating, +floating, +floating, +floating
def ss2tf(
    A: _ToFloatMax2D, B: _ToFloatMax2D, C: _ToFloatMax2D, D: _ToFloatMax2D, input: int = 0
) -> _SystemTF[np.float64 | Any]: ...
@overload  # ~c128, +c128, +c128, +c128
def ss2tf(A: _AsC128Max2D, B: _ToC128Max2D, C: _ToC128Max2D, D: _ToC128Max2D, input: int = 0) -> _SystemTFC128: ...
@overload  # +c128, ~c128, +c128, +c128
def ss2tf(A: _ToC128Max2D, B: _AsC128Max2D, C: _ToC128Max2D, D: _ToC128Max2D, input: int = 0) -> _SystemTFC128: ...
@overload  # +c128, +c128, ~c128, +c128
def ss2tf(A: _ToC128Max2D, B: _ToC128Max2D, C: _AsC128Max2D, D: _ToC128Max2D, input: int = 0) -> _SystemTFC128: ...
@overload  # +c128, +c128, +c128, ~c128
def ss2tf(A: _ToC128Max2D, B: _ToC128Max2D, C: _ToC128Max2D, D: _AsC128Max2D, input: int = 0) -> _SystemTFC128: ...
@overload  # +complexfloating, +complexfloating, +complexfloating, +complexfloating
def ss2tf(
    A: _ToComplexMax2D, B: _ToComplexMax2D, C: _ToComplexMax2D, D: _ToComplexMax2D, input: int = 0
) -> _SystemTF[np.complex128 | Any]: ...

#
@overload  # ~f64, +f64
def zpk2ss(z: _AsF64Max1D, p: onp.ToFloat64 | onp.ToFloat64_1D, k: onp.ToFloat64) -> _SystemSS[np.float64]: ...
@overload  # +f64, ~f64
def zpk2ss(z: onp.ToFloat64 | onp.ToFloat64_1D, p: _AsF64Max1D, k: onp.ToFloat64) -> _SystemSS[np.float64]: ...
@overload  # +floating, +floating
def zpk2ss(
    z: onp.ToFloat | onp.ToFloat1D, p: onp.ToFloat | onp.ToFloat1D, k: onp.ToFloat
) -> tuple[
    onp.Array2D[np.float64 | Any], onp.Array2D[np.float64], onp.Array2D[np.float64 | Any], onp.Array2D[np.float64 | Any]
]: ...
@overload  # ~c128, +c128
def zpk2ss(
    z: onp.ToJustComplex128_1D, p: onp.ToComplex128_1D, k: onp.ToComplex
) -> tuple[
    onp.Array2D[np.complex128 | Any], onp.Array2D[np.float64], onp.Array2D[np.complex128 | Any], onp.Array2D[np.complex128 | Any]
]: ...
@overload  # +c128, ~c128
def zpk2ss(
    z: onp.ToComplex128_1D, p: onp.ToJustComplex128_1D, k: onp.ToComplex
) -> tuple[
    onp.Array2D[np.complex128 | Any], onp.Array2D[np.float64], onp.Array2D[np.complex128 | Any], onp.Array2D[np.complex128 | Any]
]: ...
@overload  # +complexfloating, +complexfloating
def zpk2ss(
    z: onp.ToComplex | onp.ToComplex1D, p: onp.ToComplex | onp.ToComplex1D, k: onp.ToComplex
) -> tuple[onp.Array2D[Any], onp.Array2D[np.float64], onp.Array2D[Any], onp.Array2D[Any]]: ...

#
@overload  # ~f64, +f64, +f64, +f64
def ss2zpk(
    A: _AsF64Max2D, B: _ToF64Max2D, C: _ToF64Max2D, D: _ToF64Max2D, input: int = 0
) -> tuple[onp.Array1D[np.float64 | np.complex128], onp.Array1D[np.float64 | np.complex128], np.float64]: ...
@overload  # +f64, ~f64, +f64, +f64
def ss2zpk(
    A: _ToF64Max2D, B: _AsF64Max2D, C: _ToF64Max2D, D: _ToF64Max2D, input: int = 0
) -> tuple[onp.Array1D[np.float64 | np.complex128], onp.Array1D[np.float64 | np.complex128], np.float64]: ...
@overload  # +f64, +f64, ~f64, +f64
def ss2zpk(
    A: _ToF64Max2D, B: _ToF64Max2D, C: _AsF64Max2D, D: _ToF64Max2D, input: int = 0
) -> tuple[onp.Array1D[np.float64 | np.complex128], onp.Array1D[np.float64 | np.complex128], np.float64]: ...
@overload  # +f64, +f64, +f64, ~f64
def ss2zpk(
    A: _ToF64Max2D, B: _ToF64Max2D, C: _ToF64Max2D, D: _AsF64Max2D, input: int = 0
) -> tuple[onp.Array1D[np.float64 | np.complex128], onp.Array1D[np.float64 | np.complex128], np.float64]: ...
@overload  # +floating, +floating, +floating, +floating
def ss2zpk(
    A: _ToFloatMax2D, B: _ToFloatMax2D, C: _ToFloatMax2D, D: _ToFloatMax2D, input: int = 0
) -> tuple[onp.Array1D[np.complex128 | Any], onp.Array1D[np.float64 | Any], np.float64 | Any]: ...
@overload  # ~c128, +c128, +c128, +c128
def ss2zpk(
    A: _AsC128Max2D, B: _ToC128Max2D, C: _ToC128Max2D, D: _ToC128Max2D, input: int = 0
) -> tuple[onp.Array1D[np.complex128], onp.Array1D[np.complex128], np.complex128]: ...
@overload  # +c128, ~c128, +c128, +c128
def ss2zpk(
    A: _ToC128Max2D, B: _AsC128Max2D, C: _ToC128Max2D, D: _ToC128Max2D, input: int = 0
) -> tuple[onp.Array1D[np.complex128], onp.Array1D[np.complex128], np.complex128]: ...
@overload  # +c128, +c128, ~c128, +c128
def ss2zpk(
    A: _ToC128Max2D, B: _ToC128Max2D, C: _AsC128Max2D, D: _ToC128Max2D, input: int = 0
) -> tuple[onp.Array1D[np.complex128], onp.Array1D[np.complex128], np.complex128]: ...
@overload  # +c128, +c128, +c128, ~c128
def ss2zpk(
    A: _ToC128Max2D, B: _ToC128Max2D, C: _ToC128Max2D, D: _AsC128Max2D, input: int = 0
) -> tuple[onp.Array1D[np.complex128], onp.Array1D[np.complex128], np.complex128]: ...
@overload  # +complexfloating, +complexfloating, +complexfloating, +complexfloating
def ss2zpk(
    A: _ToComplexMax2D, B: _ToComplexMax2D, C: _ToComplexMax2D, D: _ToComplexMax2D, input: int = 0
) -> tuple[onp.Array1D[np.complex128 | Any], onp.Array1D[np.complex128 | Any], np.complex128 | Any]: ...

# NOTE: real zeros and poles can become complex, depending on the values
@overload  # ZerosPolesGain: +f64, +f64
def cont2discrete(
    system: ZerosPolesGainContinuous[npc.integer | np.float64, npc.integer | np.float64],
    dt: float,
    method: _DiscretizeMethod = "zoh",
    alpha: float | None = None,
) -> ZerosPolesGainDiscrete[np.float64 | Any, np.float64 | Any, float]: ...
@overload  # lti: ~integer
def cont2discrete(
    system: lti[npc.integer, npc.integer], dt: float, method: _DiscretizeMethod = "zoh", alpha: float | None = None
) -> dlti[np.float64, np.float64, float]: ...
@overload  # lti
def cont2discrete[T](
    system: _CanToDiscrete[T], dt: float, method: _DiscretizeMethod = "zoh", alpha: float | None = None
) -> T: ...
@overload  # (+f64, +f64)
def cont2discrete(
    system: tuple[float | onp.ToFloat64_1D | onp.ToFloat64_2D, float | onp.ToFloat64_1D],
    dt: float,
    method: _DiscretizeMethod = "zoh",
    alpha: float | None = None,
) -> tuple[onp.Array2D[np.float64], onp.Array1D[np.float64], float]: ...
@overload  # (+complex, +complex)
def cont2discrete(
    system: tuple[complex | onp.ToComplex1D | onp.ToComplex2D, complex | onp.ToComplex1D],
    dt: float,
    method: _DiscretizeMethod = "zoh",
    alpha: float | None = None,
) -> tuple[onp.Array2D[np.complex128 | Any], onp.Array1D[np.float64 | Any], float]: ...
@overload  # (+f64, +f64, +f64)
def cont2discrete(
    system: tuple[float | onp.ToFloat64_1D, float | onp.ToFloat64_1D, onp.ToFloat64],
    dt: float,
    method: _DiscretizeMethod = "zoh",
    alpha: float | None = None,
) -> tuple[onp.Array1D[np.float64 | Any], onp.Array1D[np.float64 | Any], np.float64, float]: ...
@overload  # (+complex, +complex, +complex)
def cont2discrete(
    system: tuple[complex | onp.ToComplex1D, complex | onp.ToComplex1D, onp.ToComplex],
    dt: float,
    method: _DiscretizeMethod = "zoh",
    alpha: float | None = None,
) -> tuple[onp.Array1D[np.complex128 | Any], onp.Array1D[np.complex128 | Any], np.complex128 | Any, float]: ...
@overload  # (+int | ~f64, +int | ~f64, ~f64, ~f64)
def cont2discrete(
    system: tuple[
        onp.CanArrayND[npc.floating64 | npc.integer | np.bool],
        onp.ToInt2D | onp.ToJustFloat64_2D,
        onp.ToJustFloat64_2D,
        onp.ToJustFloat64_2D,
    ],
    dt: float,
    method: _DiscretizeMethod = "zoh",
    alpha: float | None = None,
) -> _DiscreteSS[np.float64, np.float64]: ...
@overload  # (+int | ~f64, +int | ~f64, +f64, +f64)
def cont2discrete(
    system: tuple[
        onp.CanArrayND[npc.floating64 | npc.integer | np.bool],
        onp.ToInt2D | onp.ToJustFloat64_2D,
        onp.ToFloat64_2D,
        onp.ToFloat64_2D,
    ],
    dt: float,
    method: _DiscretizeMethod = "zoh",
    alpha: float | None = None,
) -> tuple[
    onp.Array2D[np.float64], onp.Array2D[np.float64], onp.Array2D[np.float64 | Any], onp.Array2D[np.float64 | Any], float
]: ...
@overload  # (~f16; 4), method="zoh"
def cont2discrete(
    system: _ToSS[npc.floating16, onp.ToJustFloat16_2D], dt: float, method: Literal["zoh"] = "zoh", alpha: float | None = None
) -> _DiscreteSS[np.float64, np.float16]: ...
@overload  # (~f32; 4), method="zoh"
def cont2discrete(
    system: _ToSS[npc.floating32, onp.ToJustFloat32_2D], dt: float, method: Literal["zoh"] = "zoh", alpha: float | None = None
) -> _DiscreteSS[np.float64, np.float32]: ...
@overload  # (~c128; 4)
def cont2discrete(
    system: _ToSS[npc.complexfloating128, onp.ToJustComplex128_2D],
    dt: float,
    method: _DiscretizeMethod = "zoh",
    alpha: float | None = None,
) -> _DiscreteSS[np.complex128, np.complex128]: ...
@overload  # (~c64; 4), method="zoh"
def cont2discrete(
    system: _ToSS[npc.complexfloating64, onp.ToJustComplex64_2D],
    dt: float,
    method: Literal["zoh"] = "zoh",
    alpha: float | None = None,
) -> _DiscreteSS[np.complex128, np.complex64]: ...
@overload  # (+complex; 4)
def cont2discrete(
    system: _ToSS[npc.number | np.bool, onp.ToComplex2D], dt: float, method: _DiscretizeMethod = "zoh", alpha: float | None = None
) -> _DiscreteSS[Any, Any]: ...
