import types
from typing import Any, ClassVar, Final, Generic, Literal, Self, final, overload, override, type_check_only
from typing_extensions import TypeVar

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc

from ._lti_conversion import _DiscretizeMethod

__all__ = [
    "StateSpace",
    "TransferFunction",
    "ZerosPolesGain",
    "bode",
    "dbode",
    "dfreqresp",
    "dimpulse",
    "dlsim",
    "dlti",
    "dstep",
    "freqresp",
    "impulse",
    "lsim",
    "lti",
    "place_poles",
    "step",
]

###

_ZerosT_co = TypeVar("_ZerosT_co", bound=npc.inexact32 | npc.inexact64 | npc.integer, default=Any, covariant=True)
_PolesT_co = TypeVar("_PolesT_co", bound=_Inexact | npc.integer, default=np.float64 | Any, covariant=True)
_DTT_co = TypeVar("_DTT_co", bound=onp.ToComplex | None, default=Any, covariant=True)
_RequestedPolesT_co = TypeVar("_RequestedPolesT_co", bound=npc.inexact64, default=np.float64 | np.complex128, covariant=True)

type _Tuple3[T] = tuple[T, T, T]
type _Tuple4[T] = tuple[T, T, T, T]

type _Float = np.float32 | np.float64
type _Complex = np.complex64 | np.complex128
type _Inexact = npc.inexact64 | npc.inexact32
type _Number = npc.integer | _Inexact

type _ToNumber = complex | _Number
type _ToFloatMaxND = float | npc.floating | npc.integer | onp.ArrayND[npc.floating | npc.integer]
type _ToComplexMaxND = complex | npc.number | onp.ArrayND[npc.number]

type _Array12D[ScalarT: np.generic] = onp.ArrayND[ScalarT, tuple[int] | tuple[int, int]]

type _Float1D = onp.Array1D[_Float]
type _Float64_1D = onp.Array1D[np.float64]
type _Float64_2D = onp.Array2D[np.float64]
type _Complex1D = onp.Array1D[_Complex]

type _ToFloat012D = onp.ToFloat | onp.ToFloat1D | onp.ToFloat2D
type _ToFloat01D = onp.ToFloat | onp.ToFloat1D
type _ToComplex12D = onp.ToComplex1D | onp.ToComplex2D
type _ToComplex012D = onp.ToComplex | _ToComplex12D
type _ToComplex01D = onp.ToComplex | onp.ToComplex1D
type _ToC128Max1D = onp.ToComplex128 | onp.ToComplex128_1D
type _ToC128Max2D = _ToC128Max1D | onp.ToComplex128_2D

###

# numerator, denominator
type _ToTFContFloat = tuple[_ToFloat012D, _ToFloat01D]
type _ToTFContInexact = tuple[_ToComplex012D, _ToComplex01D]
type _ToTFContInexact64 = tuple[_ToC128Max2D, _ToC128Max1D]
# numerator, denominator, dt
type _ToTFDisc = tuple[_ToFloat012D, _ToComplex01D, onp.ToFloat]
type _ToTFDiscInexact = tuple[_ToComplex012D, _ToComplex01D, onp.ToFloat]

# zeros, poles, gain
type _ToZPKContFloat = tuple[_ToFloat01D, _ToFloat01D, _ToFloat01D]
type _ToZPKContInexact = tuple[_ToComplex01D, _ToComplex01D, _ToComplex01D]
type _ToZPKContInexact64 = tuple[_ToC128Max1D, _ToC128Max1D, _ToFloat01D]
# zeros, poles, gain, dt
type _ToZPKDisc = tuple[_ToComplex01D, _ToComplex01D, _ToFloat01D, onp.ToFloat]

# A, B, C, D
type _ToSSContInexact32[InexactT: npc.inexact32] = tuple[
    onp.Array2D[InexactT], onp.Array2D[InexactT], onp.Array2D[InexactT], onp.Array2D[InexactT] | float
]
type _ToSSContFloat = _Tuple4[_ToFloat012D]
type _ToSSContInexact = _Tuple4[_ToComplex012D]
type _ToSSContInexact64 = _Tuple4[_ToC128Max2D]
# A, B, C, D, dt
type _ToSSDisc = tuple[_ToFloat012D, _ToFloat012D, _ToFloat012D, _ToFloat012D, onp.ToFloat]

type _ToLTIFloat = _ToTFContFloat | _ToZPKContFloat | _ToSSContFloat
type _ToLTIInexact = _ToTFContInexact | _ToZPKContInexact | _ToSSContInexact
type _ToLTIInexact64 = _ToTFContInexact64 | _ToZPKContInexact64 | _ToSSContInexact64
type _ToDLTI = _ToTFDisc | _ToZPKDisc | _ToSSDisc

###

class LinearTimeInvariant(Generic[_ZerosT_co, _PolesT_co, _DTT_co]):
    inputs: Final[int]
    outputs: Final[int]

    @classmethod
    def __class_getitem__(cls, args: object | tuple[object, ...], /) -> types.GenericAlias: ...

    #
    def __new__(cls, /, *system: *tuple[()], dt: None = None) -> Self: ...

    #
    @type_check_only
    def to_tf(self, /) -> TransferFunction[_PolesT_co, _DTT_co]: ...
    @type_check_only
    def to_zpk(self, /) -> ZerosPolesGain[_ZerosT_co | Any, _PolesT_co | Any, _DTT_co]: ...
    @type_check_only
    def to_ss(self, /) -> StateSpace[_ZerosT_co | Any, _PolesT_co | Any, _DTT_co]: ...

    #
    @property
    def zeros(self, /) -> _Array12D[_ZerosT_co | Any]: ...
    @property
    def poles(self, /) -> onp.Array1D[_PolesT_co | Any]: ...
    @property
    def dt(self, /) -> _DTT_co: ...

class lti(LinearTimeInvariant[_ZerosT_co, _PolesT_co, None], Generic[_ZerosT_co, _PolesT_co]):
    @overload  # +float, +float
    def __new__(cls, num: _ToFloat012D, den: _ToFloat01D, /) -> TransferFunctionContinuous[np.float64 | Any]: ...
    @overload  # +complex, +complex
    def __new__(cls, num: _ToComplex012D, den: _ToComplex01D, /) -> TransferFunctionContinuous[np.complex128 | Any]: ...
    @overload  # ~float, ~float, +float
    def __new__(
        cls, zeros: onp.ToJustFloat1D, poles: onp.ToJustFloat1D, gain: _ToFloat01D, /
    ) -> ZerosPolesGainContinuous[np.float64 | Any]: ...
    @overload  # ~i64, ~i64, +float
    def __new__(
        cls, zeros: onp.ToJustInt64_1D, poles: onp.ToJustInt64_1D, gain: _ToFloat01D, /
    ) -> ZerosPolesGainContinuous[np.int64, np.int64]: ...
    @overload  # +complex, +complex, +float
    def __new__(cls, zeros: _ToComplex012D, poles: _ToComplex01D, gain: _ToFloat01D, /) -> ZerosPolesGainContinuous: ...
    @overload  # +float, +float, +float, +float
    def __new__(
        cls, A: _ToFloat012D, B: _ToFloat012D, C: _ToFloat012D, D: _ToFloat012D, /
    ) -> StateSpaceContinuous[np.float64 | Any]: ...
    @overload  # +complex, +complex, +complex, +complex
    def __new__(cls, A: _ToComplex012D, B: _ToComplex012D, C: _ToComplex012D, D: _ToComplex012D, /) -> StateSpaceContinuous: ...

    #
    @overload
    def __init__(self, num: _ToComplex012D, den: onp.ToComplex | onp.ToComplex1D, /) -> None: ...
    @overload
    def __init__(self, zeros: _ToComplex012D, poles: _ToComplex01D, gain: _ToFloat01D, /) -> None: ...
    @overload
    def __init__(self, A: _ToComplex012D, B: _ToComplex012D, C: _ToComplex012D, D: _ToComplex012D, /) -> None: ...

    #
    @overload
    def impulse(
        self: lti[np.float32 | np.float64 | npc.integer],
        /,
        X0: _ToFloat01D | None = None,
        T: onp.ToFloat1D | None = None,
        N: int | None = None,
    ) -> tuple[onp.Array1D[np.float64], onp.ArrayND[np.float64]]: ...
    @overload
    def impulse(
        self: lti[np.complex64 | np.complex128],
        /,
        X0: _ToComplex01D | None = None,
        T: onp.ToFloat1D | None = None,
        N: int | None = None,
    ) -> tuple[onp.Array1D[np.float64], onp.ArrayND[np.complex128]]: ...

    #
    @overload
    def step(
        self: lti[np.float32 | np.float64 | npc.integer],
        /,
        X0: _ToFloat01D | None = None,
        T: onp.ToFloat1D | None = None,
        N: int | None = None,
    ) -> tuple[onp.Array1D[np.float64], onp.ArrayND[np.float64]]: ...
    @overload
    def step(
        self: lti[np.complex64 | np.complex128],
        /,
        X0: _ToComplex01D | None = None,
        T: onp.ToFloat1D | None = None,
        N: int | None = None,
    ) -> tuple[onp.Array1D[np.float64], onp.ArrayND[np.complex128]]: ...

    #
    @overload
    def output(
        self: lti[np.float32 | np.float64 | npc.integer],
        /,
        U: _ToFloat012D | None,
        T: onp.ToFloat | onp.ToFloat1D,
        X0: _ToComplex01D | None = None,
    ) -> tuple[onp.Array1D[np.float64], onp.ArrayND[np.float64], onp.ArrayND[np.float64]]: ...
    @overload
    def output(
        self: lti[np.complex64 | np.complex128],
        /,
        U: _ToFloat012D | None,
        T: onp.ToFloat | onp.ToFloat1D,
        X0: _ToComplex01D | None = None,
    ) -> tuple[onp.Array1D[np.float64], onp.ArrayND[np.complex128], onp.ArrayND[np.complex128]]: ...

    #
    @overload
    def bode(
        self: lti[npc.inexact64 | npc.integer], /, w: onp.ToFloat1D | None = None, n: int = 100
    ) -> _Tuple3[onp.Array1D[np.float64]]: ...
    @overload
    def bode(self: lti[npc.inexact32], /, w: onp.ToFloat1D | None = None, n: int = 100) -> _Tuple3[onp.Array1D[np.float32]]: ...

    #
    @overload
    def freqresp(
        self: lti[npc.inexact64 | npc.integer], /, w: onp.ToFloat1D | None = None, n: int = 10_000
    ) -> tuple[onp.Array1D[np.float64], onp.Array1D[np.complex128]]: ...
    @overload
    def freqresp(
        self: lti[npc.inexact32], /, w: onp.ToFloat1D | None = None, n: int = 10_000
    ) -> tuple[onp.Array1D[np.float32], onp.Array1D[np.complex64]]: ...

    #
    def to_discrete[DTT: onp.ToComplex | None](
        self, /, dt: DTT, method: _DiscretizeMethod = "zoh", alpha: float | None = None
    ) -> dlti[_ZerosT_co, _PolesT_co, DTT]: ...

    #
    @override
    @type_check_only
    def to_tf(self, /) -> TransferFunctionContinuous[_PolesT_co]: ...
    @override
    @type_check_only
    def to_zpk(self, /) -> ZerosPolesGainContinuous[_ZerosT_co | Any, _PolesT_co | Any]: ...
    @override
    @type_check_only
    def to_ss(self, /) -> StateSpaceContinuous[_ZerosT_co | Any, _PolesT_co | Any]: ...

#
class dlti(LinearTimeInvariant[_ZerosT_co, _PolesT_co, _DTT_co], Generic[_ZerosT_co, _PolesT_co, _DTT_co]):
    @overload  # +float, +float
    def __new__(
        cls, num: _ToFloat012D, den: _ToFloat01D, /, *, dt: _DTT_co = ...
    ) -> TransferFunctionDiscrete[np.float64 | Any, _DTT_co]: ...
    @overload  # +complex, +complex
    def __new__(
        cls, num: _ToComplex012D, den: _ToComplex01D, /, *, dt: _DTT_co = ...
    ) -> TransferFunctionDiscrete[np.complex128 | Any, _DTT_co]: ...
    @overload  # ~float, ~float, +float
    def __new__(
        cls, zeros: onp.ToJustFloat1D, poles: onp.ToJustFloat1D, gain: _ToFloat01D, /, *, dt: _DTT_co = ...
    ) -> ZerosPolesGainDiscrete[np.float64 | Any, np.float64 | Any, _DTT_co]: ...
    @overload  # ~i64, ~i64, +float
    def __new__(
        cls, zeros: onp.ToJustInt64_1D, poles: onp.ToJustInt64_1D, gain: _ToFloat01D, /, *, dt: _DTT_co = ...
    ) -> ZerosPolesGainDiscrete[np.int64, np.int64, _DTT_co]: ...
    @overload  # +complex, +complex, +float
    def __new__(
        cls, zeros: _ToComplex012D, poles: _ToComplex01D, gain: _ToFloat01D, /, *, dt: _DTT_co = ...
    ) -> ZerosPolesGainDiscrete[Any, np.float64 | Any, _DTT_co]: ...
    @overload  # +float, +float, +float, +float
    def __new__(
        cls, A: _ToFloat012D, B: _ToFloat012D, C: _ToFloat012D, D: _ToFloat012D, /, *, dt: _DTT_co = ...
    ) -> StateSpaceDiscrete[np.float64 | Any, np.float64 | Any, _DTT_co]: ...
    @overload  # +complex, +complex, +complex, +complex
    def __new__(
        cls, A: _ToComplex012D, B: _ToComplex012D, C: _ToComplex012D, D: _ToComplex012D, /, *, dt: _DTT_co = ...
    ) -> StateSpaceDiscrete[Any, np.float64 | Any, _DTT_co]: ...

    #
    @overload
    def __init__(self, num: _ToComplex012D, den: onp.ToComplex | onp.ToComplex1D, /, *, dt: _DTT_co = ...) -> None: ...
    @overload
    def __init__(self, zeros: _ToComplex012D, poles: _ToComplex01D, gain: _ToFloat01D, /, *, dt: _DTT_co = ...) -> None: ...
    @overload
    def __init__(
        self, A: _ToComplex012D, B: _ToComplex012D, C: _ToComplex012D, D: _ToComplex012D, /, *, dt: _DTT_co = ...
    ) -> None: ...

    #
    def output(
        self, /, u: _ToFloat012D | None, t: onp.ToFloat1D | None, x0: _ToFloat01D | None = None
    ) -> tuple[_Float64_1D, _Float64_2D] | tuple[_Float64_1D, _Float64_2D, _Float64_2D]: ...
    def impulse(
        self, /, x0: _ToFloat01D | None = None, t: onp.ToFloat1D | None = None, n: int | None = None
    ) -> tuple[onp.Array1D[np.float64], tuple[onp.Array2D[np.float64], ...]]: ...
    #
    def step(
        self, /, x0: _ToFloat01D | None = None, t: onp.ToFloat1D | None = None, n: int | None = None
    ) -> tuple[onp.Array1D[np.float64], tuple[onp.Array2D[np.float64], ...]]: ...
    def bode(self, /, w: onp.ToFloat1D | None = None, n: int = 100) -> _Tuple3[onp.Array1D[np.float64]]: ...
    def freqresp(
        self, /, w: onp.ToFloat1D | None = None, n: int = 10_000, whole: onp.ToBool = False
    ) -> tuple[onp.Array1D[np.float64], onp.Array1D[np.complex128]]: ...

    #
    @override
    @type_check_only
    def to_tf(self, /) -> TransferFunctionDiscrete[_PolesT_co, _DTT_co]: ...
    @override
    @type_check_only
    def to_zpk(self, /) -> ZerosPolesGainDiscrete[_ZerosT_co | Any, _PolesT_co | Any, _DTT_co]: ...
    @override
    @type_check_only
    def to_ss(self, /) -> StateSpaceDiscrete[_ZerosT_co | Any, _PolesT_co | Any, _DTT_co]: ...

#
class TransferFunction(LinearTimeInvariant[_PolesT_co, _PolesT_co, _DTT_co], Generic[_PolesT_co, _DTT_co]):
    @overload  # lti
    def __new__[PolesT: _Float](
        cls, system: lti[PolesT, PolesT], /, *, dt: None = None
    ) -> TransferFunctionContinuous[PolesT]: ...
    @overload  # lti: ~integer
    def __new__(cls, system: lti[npc.integer, npc.integer], /, *, dt: None = None) -> TransferFunctionContinuous[np.float64]: ...
    @overload  # lti
    def __new__(cls, system: lti, /, *, dt: None = None) -> TransferFunctionContinuous[np.float64 | Any]: ...
    @overload
    def __new__(
        cls,
        num: onp.ToArray1D[float, npc.integer | npc.floating64] | onp.ToArray2D[float, npc.integer | npc.floating64],
        den: onp.ToFloat1D,
        /,
        *,
        dt: None = None,
    ) -> TransferFunctionContinuous[np.float64]: ...
    @overload
    def __new__(
        cls, num: onp.ToFloat1D | onp.ToFloat2D, den: onp.ToArray1D[float, npc.integer | npc.floating64], /, *, dt: None = None
    ) -> TransferFunctionContinuous[np.float64]: ...
    @overload
    def __new__(
        cls, num: onp.ToJustFloat32_1D | onp.ToJustFloat32_2D, den: onp.ToFloat32_1D, /, *, dt: None = None
    ) -> TransferFunctionContinuous[np.float32]: ...
    @overload
    def __new__(
        cls, num: onp.ToFloat32_1D | onp.ToFloat32_2D, den: onp.ToJustFloat32_1D, /, *, dt: None = None
    ) -> TransferFunctionContinuous[np.float32]: ...
    @overload
    def __new__(
        cls, num: _ToFloat012D, den: _ToFloat01D, /, *, dt: None = None
    ) -> TransferFunctionContinuous[np.float64 | Any]: ...
    @overload
    def __new__(
        cls, num: _ToComplex012D, den: _ToComplex01D, /, *, dt: None = None
    ) -> TransferFunctionContinuous[np.complex128 | Any]: ...
    @overload  # dlti
    def __new__[PolesT: _Float, DTT: onp.ToComplex | None](
        cls, system: dlti[PolesT, PolesT, DTT], /, *, dt: None = None
    ) -> TransferFunctionDiscrete[PolesT, DTT]: ...
    @overload  # dlti: ~integer
    def __new__[DTT: onp.ToComplex | None](
        cls, system: dlti[npc.integer, npc.integer, DTT], /, *, dt: None = None
    ) -> TransferFunctionDiscrete[np.float64, DTT]: ...
    @overload  # dlti
    def __new__[DTT: onp.ToComplex | None](
        cls, system: dlti[Any, Any, DTT], /, *, dt: None = None
    ) -> TransferFunctionDiscrete[np.float64 | Any, DTT]: ...
    @overload
    def __new__[DTT: onp.ToComplex](
        cls,
        num: onp.ToArray1D[float, npc.integer | npc.floating64] | onp.ToArray2D[float, npc.integer | npc.floating64],
        den: onp.ToFloat1D,
        /,
        *,
        dt: DTT,
    ) -> TransferFunctionDiscrete[np.float64, DTT]: ...
    @overload
    def __new__[DTT: onp.ToComplex](
        cls, num: onp.ToFloat1D | onp.ToFloat2D, den: onp.ToArray1D[float, npc.integer | npc.floating64], /, *, dt: DTT
    ) -> TransferFunctionDiscrete[np.float64, DTT]: ...
    @overload
    def __new__[DTT: onp.ToComplex](
        cls, num: onp.ToJustFloat32_1D | onp.ToJustFloat32_2D, den: onp.ToFloat32_1D, /, *, dt: DTT
    ) -> TransferFunctionDiscrete[np.float32, DTT]: ...
    @overload
    def __new__[DTT: onp.ToComplex](
        cls, num: onp.ToFloat32_1D | onp.ToFloat32_2D, den: onp.ToJustFloat32_1D, /, *, dt: DTT
    ) -> TransferFunctionDiscrete[np.float32, DTT]: ...
    @overload
    def __new__[DTT: onp.ToComplex](
        cls, num: _ToFloat012D, den: _ToFloat01D, /, *, dt: DTT
    ) -> TransferFunctionDiscrete[np.float64 | Any, DTT]: ...
    @overload
    def __new__[DTT: onp.ToComplex](
        cls, num: _ToComplex012D, den: _ToComplex01D, /, *, dt: DTT
    ) -> TransferFunctionDiscrete[np.complex128 | Any, DTT]: ...

    #
    @overload  # system: ~integer
    def __init__[DTT: onp.ToComplex | None](
        self: TransferFunction[np.float64, DTT], system: LinearTimeInvariant[npc.integer, npc.integer, DTT], /, *, dt: None = None
    ) -> None: ...
    @overload  # system
    def __init__(self, system: LinearTimeInvariant[_PolesT_co, _PolesT_co, _DTT_co], /, *, dt: None = None) -> None: ...
    @overload  # +complex, +complex
    def __init__(self, num: _ToComplex012D, den: _ToComplex01D, /, *, dt: _DTT_co = ...) -> None: ...

    #
    @property
    def num(self, /) -> _Array12D[_PolesT_co]: ...
    @num.setter
    def num(self, num: _ToComplex12D, /) -> None: ...

    #
    @property
    def den(self, /) -> onp.Array1D[_PolesT_co]: ...
    @den.setter
    def den(self, den: onp.ToComplex1D, /) -> None: ...

    #
    @override
    def to_tf(self, /) -> Self: ...
    @override
    def to_zpk(self, /) -> ZerosPolesGain[_PolesT_co | Any, _PolesT_co | Any, _DTT_co]: ...
    @override
    def to_ss(self, /) -> StateSpace[_PolesT_co, _PolesT_co, _DTT_co]: ...

@final
class TransferFunctionContinuous(TransferFunction[_PolesT_co, None], lti[_PolesT_co, _PolesT_co], Generic[_PolesT_co]):
    @override
    def to_tf(self, /) -> Self: ...
    @override
    def to_zpk(self, /) -> ZerosPolesGainContinuous[_PolesT_co | Any, _PolesT_co | Any]: ...
    @override
    def to_ss(self, /) -> StateSpaceContinuous[_PolesT_co, _PolesT_co]: ...
    @override
    def to_discrete[DTT: onp.ToComplex | None](
        self, /, dt: DTT, method: _DiscretizeMethod = "zoh", alpha: float | None = None
    ) -> TransferFunctionDiscrete[_PolesT_co, DTT]: ...

@final
class TransferFunctionDiscrete(
    TransferFunction[_PolesT_co, _DTT_co], dlti[_PolesT_co, _PolesT_co, _DTT_co], Generic[_PolesT_co, _DTT_co]
):
    @overload  # system: ~integer
    def __init__[DTT: onp.ToComplex | None](
        self: TransferFunctionDiscrete[np.float64, DTT],
        system: LinearTimeInvariant[npc.integer, npc.integer, DTT],
        /,
        *,
        dt: None = None,
    ) -> None: ...
    @overload  # system
    def __init__(self, system: LinearTimeInvariant[_PolesT_co, _PolesT_co, _DTT_co], /, *, dt: None = None) -> None: ...
    @overload  # +complex, +complex
    def __init__(self, numerator: _ToComplex012D, denominator: _ToComplex01D, /, *, dt: _DTT_co = ...) -> None: ...

    #
    @override
    def output(
        self, /, u: _ToFloat012D | None, t: onp.ToFloat1D | None, x0: _ToFloat01D | None = None
    ) -> tuple[_Float64_1D, _Float64_2D]: ...

    #
    @override
    def to_tf(self, /) -> Self: ...
    @override
    def to_zpk(self, /) -> ZerosPolesGainDiscrete[_PolesT_co | Any, _PolesT_co | Any, _DTT_co]: ...
    @override
    def to_ss(self, /) -> StateSpaceDiscrete[_PolesT_co, _PolesT_co, _DTT_co]: ...

#
class ZerosPolesGain(LinearTimeInvariant[_ZerosT_co, _PolesT_co, _DTT_co], Generic[_ZerosT_co, _PolesT_co, _DTT_co]):
    @overload  # lti
    def __new__(
        cls, system: lti[_ZerosT_co, _PolesT_co], /, *, dt: None = None
    ) -> ZerosPolesGainContinuous[_ZerosT_co | Any, _PolesT_co | Any]: ...
    @overload  # dlti
    def __new__(
        cls, system: dlti[_ZerosT_co, _PolesT_co, _DTT_co], /, *, dt: None = None
    ) -> ZerosPolesGainDiscrete[_ZerosT_co | Any, _PolesT_co | Any, _DTT_co]: ...
    @overload  # ~f64, ~f64, +float
    def __new__(
        cls,
        zeros: onp.ToJustFloat64_1D | onp.ToJustFloat64_2D,
        poles: onp.ToJustFloat64_1D,
        gain: _ToFloat01D,
        /,
        *,
        dt: None = None,
    ) -> ZerosPolesGainContinuous[np.float64, np.float64]: ...
    @overload  # ~f64, ~f64, +float
    def __new__[DTT: onp.ToComplex](
        cls, zeros: onp.ToJustFloat64_1D | onp.ToJustFloat64_2D, poles: onp.ToJustFloat64_1D, gain: _ToFloat01D, /, *, dt: DTT
    ) -> ZerosPolesGainDiscrete[np.float64, np.float64, DTT]: ...
    @overload  # ~i64, ~i64, +float
    def __new__(
        cls, zeros: onp.ToJustInt64_1D | onp.ToJustInt64_2D, poles: onp.ToJustInt64_1D, gain: _ToFloat01D, /, *, dt: None = None
    ) -> ZerosPolesGainContinuous[np.int64, np.int64]: ...
    @overload  # ~i64, ~i64, +float
    def __new__[DTT: onp.ToComplex](
        cls, zeros: onp.ToJustInt64_1D | onp.ToJustInt64_2D, poles: onp.ToJustInt64_1D, gain: _ToFloat01D, /, *, dt: DTT
    ) -> ZerosPolesGainDiscrete[np.int64, np.int64, DTT]: ...
    @overload  # ~float, ~float, +float
    def __new__(
        cls, zeros: onp.ToJustFloat1D | onp.ToJustFloat2D, poles: onp.ToJustFloat1D, gain: _ToFloat01D, /, *, dt: None = None
    ) -> ZerosPolesGainContinuous[np.float64 | Any, np.float64 | Any]: ...
    @overload  # ~float, ~float, +float
    def __new__[DTT: onp.ToComplex](
        cls, zeros: onp.ToJustFloat1D | onp.ToJustFloat2D, poles: onp.ToJustFloat1D, gain: _ToFloat01D, /, *, dt: DTT
    ) -> ZerosPolesGainDiscrete[np.float64 | Any, np.float64 | Any, DTT]: ...
    @overload  # ~c128, +f64, +float
    def __new__(
        cls,
        zeros: onp.ToJustComplex128_1D | onp.ToJustComplex128_2D,
        poles: onp.ToArray1D[float, npc.integer | npc.floating64],
        gain: _ToFloat01D,
        /,
        *,
        dt: None = None,
    ) -> ZerosPolesGainContinuous[np.complex128, np.float64]: ...
    @overload  # ~c128, +f64, +float
    def __new__[DTT: onp.ToComplex](
        cls,
        zeros: onp.ToJustComplex128_1D | onp.ToJustComplex128_2D,
        poles: onp.ToArray1D[float, npc.integer | npc.floating64],
        gain: _ToFloat01D,
        /,
        *,
        dt: DTT,
    ) -> ZerosPolesGainDiscrete[np.complex128, np.float64, DTT]: ...
    @overload  # +complex, +complex, +float
    def __new__(
        cls, zeros: _ToComplex012D, poles: _ToComplex01D, gain: _ToFloat01D, /, *, dt: None = None
    ) -> ZerosPolesGainContinuous[Any, np.float64 | Any]: ...
    @overload  # +complex, +complex, +float
    def __new__[DTT: onp.ToComplex](
        cls, zeros: _ToComplex012D, poles: _ToComplex01D, gain: _ToFloat01D, /, *, dt: DTT
    ) -> ZerosPolesGainDiscrete[Any, np.float64 | Any, DTT]: ...

    #
    @overload
    def __init__(self, system: LinearTimeInvariant[_ZerosT_co, _PolesT_co, _DTT_co], /, *, dt: None = None) -> None: ...
    @overload
    def __init__(self, zeros: _ToComplex012D, poles: _ToComplex01D, gain: _ToFloat01D, /, *, dt: _DTT_co = ...) -> None: ...

    #
    @property
    @override
    def zeros(self, /) -> _Array12D[_ZerosT_co]: ...
    @zeros.setter
    @override
    def zeros(self, zeros: _ToComplex12D, /) -> None: ...

    #
    @property
    @override
    def poles(self, /) -> onp.Array1D[_PolesT_co]: ...
    @poles.setter
    @override
    def poles(self, gain: onp.ToComplex1D, /) -> None: ...

    #
    @property
    def gain(self, /) -> float | Any: ...
    @gain.setter
    def gain(self, gain: _ToFloat01D, /) -> None: ...

    #
    @overload  # ~integer
    @override
    def to_tf(self: ZerosPolesGain[npc.integer, npc.integer, _DTT_co], /) -> TransferFunction[np.float64, _DTT_co]: ...
    @overload  # fallback
    def to_tf(self, /) -> TransferFunction[_PolesT_co, _DTT_co]: ...
    @override
    def to_zpk(self, /) -> Self: ...
    @overload  # ~complex zeros or poles
    @override
    def to_ss(
        self: ZerosPolesGain[_Complex, Any, _DTT_co] | ZerosPolesGain[Any, _Complex, _DTT_co], /
    ) -> StateSpace[np.float64 | Any, np.float64 | Any, _DTT_co]: ...
    @overload  # fallback
    def to_ss(self, /) -> StateSpace[np.float64, np.float64, _DTT_co]: ...

@final
class ZerosPolesGainContinuous(
    ZerosPolesGain[_ZerosT_co, _PolesT_co, None], lti[_ZerosT_co, _PolesT_co], Generic[_ZerosT_co, _PolesT_co]
):
    @overload  # ~integer
    @override
    def to_tf(self: ZerosPolesGainContinuous[npc.integer, npc.integer], /) -> TransferFunctionContinuous[np.float64]: ...
    @overload  # fallback
    def to_tf(self, /) -> TransferFunctionContinuous[_PolesT_co]: ...
    @override
    def to_zpk(self, /) -> Self: ...
    @overload  # ~complex zeros or poles
    @override
    def to_ss(
        self: ZerosPolesGainContinuous[_Complex, Any] | ZerosPolesGainContinuous[Any, _Complex], /
    ) -> StateSpaceContinuous[np.float64 | Any, np.float64 | Any]: ...
    @overload  # fallback
    def to_ss(self, /) -> StateSpaceContinuous[np.float64, np.float64]: ...
    # NOTE: real zeros and poles can become complex, depending on the values
    @overload  # +f64
    @override
    def to_discrete[DTT: onp.ToComplex | None](
        self: ZerosPolesGainContinuous[npc.integer | np.float64, npc.integer | np.float64],
        /,
        dt: DTT,
        method: _DiscretizeMethod = "zoh",
        alpha: float | None = None,
    ) -> ZerosPolesGainDiscrete[np.float64 | Any, np.float64 | Any, DTT]: ...
    @overload  # fallback
    def to_discrete[DTT: onp.ToComplex | None](
        self, /, dt: DTT, method: _DiscretizeMethod = "zoh", alpha: float | None = None
    ) -> ZerosPolesGainDiscrete[_ZerosT_co, _PolesT_co, DTT]: ...

@final
class ZerosPolesGainDiscrete(
    ZerosPolesGain[_ZerosT_co, _PolesT_co, _DTT_co],
    dlti[_ZerosT_co, _PolesT_co, _DTT_co],
    Generic[_ZerosT_co, _PolesT_co, _DTT_co],
):
    @overload  # system
    def __init__(self, system: ZerosPolesGain[_ZerosT_co, _PolesT_co, _DTT_co], /) -> None: ...
    @overload  # ~i64, ~i64, +float
    def __init__[DTT: onp.ToComplex | None](
        self: ZerosPolesGainDiscrete[np.int64, np.int64, DTT],
        zeros: onp.ToJustInt64_1D | onp.ToJustInt64_2D,
        poles: onp.ToJustInt64_1D,
        gain: _ToFloat01D,
        /,
        *,
        dt: DTT = ...,
    ) -> None: ...
    @overload  # ~f64, ~f64, +float
    def __init__[DTT: onp.ToComplex | None](
        self: ZerosPolesGainDiscrete[np.float64, np.float64, DTT],
        zeros: onp.ToJustFloat64_1D | onp.ToJustFloat64_2D,
        poles: onp.ToJustFloat64_1D,
        gain: _ToFloat01D,
        /,
        *,
        dt: DTT = ...,
    ) -> None: ...
    @overload  # ~float, ~float, +float
    def __init__[DTT: onp.ToComplex | None](
        self: ZerosPolesGainDiscrete[np.float64 | Any, np.float64 | Any, DTT],
        zeros: onp.ToJustFloat1D | onp.ToJustFloat2D,
        poles: onp.ToJustFloat1D,
        gain: _ToFloat01D,
        /,
        *,
        dt: DTT = ...,
    ) -> None: ...
    @overload  # ~c128, +f64, +float
    def __init__[DTT: onp.ToComplex | None](
        self: ZerosPolesGainDiscrete[np.complex128, np.float64, DTT],
        zeros: onp.ToJustComplex128_1D | onp.ToJustComplex128_2D,
        poles: onp.ToArray1D[float, npc.integer | npc.floating64],
        gain: _ToFloat01D,
        /,
        *,
        dt: DTT = ...,
    ) -> None: ...
    @overload  # +complex, +complex, +float
    def __init__[DTT: onp.ToComplex | None](
        self: ZerosPolesGainDiscrete[Any, np.float64 | Any, DTT],
        zeros: _ToComplex012D,
        poles: _ToComplex01D,
        gain: _ToFloat01D,
        /,
        *,
        dt: DTT = ...,
    ) -> None: ...

    #
    @override
    def output(
        self, /, u: _ToFloat012D | None, t: onp.ToFloat1D | None, x0: _ToFloat01D | None = None
    ) -> tuple[_Float64_1D, _Float64_2D]: ...

    #
    @overload  # ~integer
    @override
    def to_tf(
        self: ZerosPolesGainDiscrete[npc.integer, npc.integer, _DTT_co], /
    ) -> TransferFunctionDiscrete[np.float64, _DTT_co]: ...
    @overload  # fallback
    def to_tf(self, /) -> TransferFunctionDiscrete[_PolesT_co, _DTT_co]: ...
    @override
    def to_zpk(self, /) -> Self: ...
    @overload  # ~complex zeros or poles
    @override
    def to_ss(
        self: ZerosPolesGainDiscrete[_Complex, Any, _DTT_co] | ZerosPolesGainDiscrete[Any, _Complex, _DTT_co], /
    ) -> StateSpaceDiscrete[np.float64 | Any, np.float64 | Any, _DTT_co]: ...
    @overload  # fallback
    def to_ss(self, /) -> StateSpaceDiscrete[np.float64, np.float64, _DTT_co]: ...

class StateSpace(LinearTimeInvariant[_ZerosT_co, _PolesT_co, _DTT_co], Generic[_ZerosT_co, _PolesT_co, _DTT_co]):
    __array_priority__: ClassVar[float] = 100.0
    __array_ufunc__: ClassVar[None] = None

    @overload
    def __new__(
        cls, system: lti[_ZerosT_co, _PolesT_co], /, *, dt: None = None
    ) -> StateSpaceContinuous[_ZerosT_co, _PolesT_co]: ...
    @overload
    def __new__(
        cls, system: dlti[_ZerosT_co, _PolesT_co, _DTT_co], /, *, dt: None = None
    ) -> StateSpaceDiscrete[_ZerosT_co, _PolesT_co, _DTT_co]: ...
    @overload
    def __new__(
        cls,
        A: onp.ToArrayND[float, npc.integer | npc.floating64],
        B: _ToFloat012D,
        C: _ToFloat012D,
        D: _ToFloat012D,
        /,
        *,
        dt: None = None,
    ) -> StateSpaceContinuous[np.float64, np.float64]: ...
    @overload
    def __new__[DTT: onp.ToComplex](
        cls,
        A: onp.ToArrayND[float, npc.integer | npc.floating64],
        B: _ToFloat012D,
        C: _ToFloat012D,
        D: _ToFloat012D,
        /,
        *,
        dt: DTT,
    ) -> StateSpaceDiscrete[np.float64, np.float64, DTT]: ...
    @overload
    def __new__(
        cls, A: _ToFloat012D, B: _ToFloat012D, C: _ToFloat012D, D: _ToFloat012D, /, *, dt: None = None
    ) -> StateSpaceContinuous[np.float64 | Any, np.float64 | Any]: ...
    @overload
    def __new__[DTT: onp.ToComplex](
        cls, A: _ToFloat012D, B: _ToFloat012D, C: _ToFloat012D, D: _ToFloat012D, /, *, dt: DTT
    ) -> StateSpaceDiscrete[np.float64 | Any, np.float64 | Any, DTT]: ...
    @overload
    def __new__(
        cls, A: onp.ToJustComplex128_ND, B: _ToComplex012D, C: _ToComplex012D, D: _ToComplex012D, /, *, dt: None = None
    ) -> StateSpaceContinuous[np.complex128, np.float64]: ...
    @overload
    def __new__[DTT: onp.ToComplex](
        cls, A: onp.ToJustComplex128_ND, B: _ToComplex012D, C: _ToComplex012D, D: _ToComplex012D, /, *, dt: DTT
    ) -> StateSpaceDiscrete[np.complex128, np.float64, DTT]: ...
    @overload
    def __new__(
        cls, A: _ToComplex012D, B: _ToComplex012D, C: _ToComplex012D, D: _ToComplex012D, /, *, dt: None = None
    ) -> StateSpaceContinuous[Any, np.float64 | Any]: ...
    @overload
    def __new__[DTT: onp.ToComplex](
        cls, A: _ToComplex012D, B: _ToComplex012D, C: _ToComplex012D, D: _ToComplex012D, /, *, dt: DTT
    ) -> StateSpaceDiscrete[Any, np.float64 | Any, DTT]: ...

    #
    @overload
    def __init__(self, system: LinearTimeInvariant[_ZerosT_co, _PolesT_co, _DTT_co], /) -> None: ...
    @overload
    def __init__(
        self: StateSpace[np.float64, np.float64],
        A: onp.ToArrayND[float, npc.integer | npc.floating64],
        B: _ToFloat012D,
        C: _ToFloat012D,
        D: _ToFloat012D,
        /,
        *,
        dt: _DTT_co = ...,
    ) -> None: ...
    @overload
    def __init__(
        self: StateSpace[_Float, _Float],
        A: _ToFloat012D,
        B: _ToFloat012D,
        C: _ToFloat012D,
        D: _ToFloat012D,
        /,
        *,
        dt: _DTT_co = ...,
    ) -> None: ...
    @overload
    def __init__(
        self: StateSpace[np.complex128, np.float64],
        A: onp.ToJustComplex128_ND,
        B: _ToComplex012D,
        C: _ToComplex012D,
        D: _ToComplex012D,
        /,
        *,
        dt: _DTT_co = ...,
    ) -> None: ...
    @overload
    def __init__(
        self: StateSpace[Any, _Float],
        A: _ToComplex012D,
        B: _ToComplex012D,
        C: _ToComplex012D,
        D: _ToComplex012D,
        /,
        *,
        dt: _DTT_co = ...,
    ) -> None: ...

    #
    def __neg__(self, /) -> Self: ...

    #
    @overload
    def __add__(self, other: Self | _ToFloatMaxND, /) -> Self: ...
    @overload
    def __add__(self, other: _ToComplexMaxND | StateSpace[Any, Any, _DTT_co], /) -> Self | Any: ...

    #
    @overload
    def __sub__(self, other: Self | _ToFloatMaxND, /) -> Self: ...
    @overload
    def __sub__(self, other: _ToComplexMaxND | StateSpace[Any, Any, _DTT_co], /) -> Self | Any: ...

    #
    @overload
    def __mul__(self, other: Self | _ToFloatMaxND, /) -> Self: ...
    @overload
    def __mul__(self, other: _ToComplexMaxND | StateSpace[Any, Any, _DTT_co], /) -> Self | Any: ...

    #
    @overload
    def __truediv__(self, other: float | npc.integer | _Float | onp.Array0D[_Float | npc.integer], /) -> Self: ...
    @overload
    def __truediv__(self, other: _ToNumber, /) -> Self | Any: ...

    #
    @overload
    def __radd__(self, other: Self | _ToFloatMaxND, /) -> Self: ...
    @overload
    def __radd__(  # type: ignore[misc,unused-ignore]  # mypy false positive on `numpy<2.2`
        self, other: _ToComplexMaxND, /
    ) -> Self | Any: ...

    #
    @overload
    def __rsub__(self, other: Self | _ToFloatMaxND, /) -> Self: ...
    @overload
    def __rsub__(  # type: ignore[misc,unused-ignore]  # mypy false positive on `numpy<2.2`
        self, other: _ToComplexMaxND, /
    ) -> Self | Any: ...

    #
    @overload
    def __rmul__(self, other: Self | _ToFloatMaxND, /) -> Self: ...
    @overload
    def __rmul__(  # type: ignore[misc,unused-ignore]  # mypy false positive on `numpy<2.2`
        self, other: _ToComplexMaxND, /
    ) -> Self | Any: ...

    #
    @property
    def A(self, /) -> onp.Array2D[_ZerosT_co]: ...
    @A.setter
    def A(self, A: onp.ToComplex2D, /) -> None: ...

    #
    @property
    def B(self, /) -> onp.Array2D[_ZerosT_co]: ...
    @B.setter
    def B(self, B: onp.ToComplex2D, /) -> None: ...

    #
    @property
    def C(self, /) -> onp.Array2D[_ZerosT_co]: ...
    @C.setter
    def C(self, C: onp.ToComplex2D, /) -> None: ...

    #
    @property
    def D(self, /) -> onp.Array2D[_ZerosT_co]: ...
    @D.setter
    def D(self, D: onp.ToComplex2D, /) -> None: ...

    #
    @override
    def to_tf(self, /, *, input: onp.ToInt = 0) -> TransferFunction[_PolesT_co, _DTT_co]: ...
    @override
    def to_zpk(self, /, *, input: onp.ToInt = 0) -> ZerosPolesGain[_ZerosT_co | Any, _PolesT_co | Any, _DTT_co]: ...
    @override
    def to_ss(self, /) -> Self: ...

@final
class StateSpaceContinuous(
    StateSpace[_ZerosT_co, _PolesT_co, None], lti[_ZerosT_co, _PolesT_co], Generic[_ZerosT_co, _PolesT_co]
):
    @override
    def to_tf(self, /, *, input: onp.ToInt = 0) -> TransferFunctionContinuous[_PolesT_co]: ...
    @override
    def to_zpk(self, /, *, input: onp.ToInt = 0) -> ZerosPolesGainContinuous[_ZerosT_co | Any, _PolesT_co | Any]: ...
    @override
    def to_ss(self, /) -> Self: ...
    @override
    def to_discrete[DTT: onp.ToComplex | None](
        self, /, dt: DTT, method: _DiscretizeMethod = "zoh", alpha: float | None = None
    ) -> StateSpaceDiscrete[_ZerosT_co, _PolesT_co, DTT]: ...

@final
class StateSpaceDiscrete(
    StateSpace[_ZerosT_co, _PolesT_co, _DTT_co], dlti[_ZerosT_co, _PolesT_co, _DTT_co], Generic[_ZerosT_co, _PolesT_co, _DTT_co]
):
    @overload
    def __init__(self, system: LinearTimeInvariant[_ZerosT_co, _PolesT_co, _DTT_co], /) -> None: ...
    @overload
    def __init__[DTT: onp.ToComplex | None](
        self: StateSpaceDiscrete[np.float64, np.float64, DTT],
        A: onp.ToArrayND[float, npc.integer | npc.floating64],
        B: _ToFloat012D,
        C: _ToFloat012D,
        D: _ToFloat012D,
        /,
        *,
        dt: DTT = ...,
    ) -> None: ...
    @overload
    def __init__[DTT: onp.ToComplex | None](
        self: StateSpaceDiscrete[np.float64 | Any, np.float64 | Any, DTT],
        A: _ToFloat012D,
        B: _ToFloat012D,
        C: _ToFloat012D,
        D: _ToFloat012D,
        /,
        *,
        dt: DTT = ...,
    ) -> None: ...
    @overload
    def __init__[DTT: onp.ToComplex | None](
        self: StateSpaceDiscrete[np.complex128, np.float64, DTT],
        A: onp.ToJustComplex128_ND,
        B: _ToComplex012D,
        C: _ToComplex012D,
        D: _ToComplex012D,
        /,
        *,
        dt: DTT = ...,
    ) -> None: ...
    @overload
    def __init__[DTT: onp.ToComplex | None](
        self: StateSpaceDiscrete[Any, np.float64 | Any, DTT],
        A: _ToComplex012D,
        B: _ToComplex012D,
        C: _ToComplex012D,
        D: _ToComplex012D,
        /,
        *,
        dt: DTT = ...,
    ) -> None: ...

    #
    @override
    def output(
        self, /, u: _ToFloat012D | None, t: onp.ToFloat1D | None, x0: _ToFloat01D | None = None
    ) -> tuple[_Float64_1D, _Float64_2D, _Float64_2D]: ...

    #
    @override
    def to_tf(self, /, *, input: onp.ToInt = 0) -> TransferFunctionDiscrete[_PolesT_co, _DTT_co]: ...
    @override
    def to_zpk(self, /, *, input: onp.ToInt = 0) -> ZerosPolesGainDiscrete[_ZerosT_co | Any, _PolesT_co | Any, _DTT_co]: ...
    @override
    def to_ss(self, /) -> Self: ...

# NOTE: Only used as return type of `place_poles`.
@final
class Bunch(Generic[_RequestedPolesT_co]):
    gain_matrix: _Float64_2D
    computed_poles: onp.Array1D[np.complex128]
    requested_poles: onp.Array1D[_RequestedPolesT_co]
    X: onp.Array2D[np.float64 | np.complex128]  # float64 iff `B` is square and full-rank
    rtol: float
    nb_iter: float  # `nan` if `B` is square and full-rank, `int` otherwise

    def __init__(self, /) -> None: ...

#
@overload  # +f64
def place_poles(
    A: onp.ToFloat2D,
    B: onp.ToFloat2D,
    poles: onp.ToFloat64_1D,
    method: Literal["YT", "KNV0"] = "YT",
    rtol: float = 0.001,
    maxiter: int = 30,
) -> Bunch[np.float64]: ...
@overload  # +floating
def place_poles(
    A: onp.ToFloat2D,
    B: onp.ToFloat2D,
    poles: onp.ToFloat1D,
    method: Literal["YT", "KNV0"] = "YT",
    rtol: float = 0.001,
    maxiter: int = 30,
) -> Bunch[np.float64 | Any]: ...
@overload  # ~c128
def place_poles(
    A: onp.ToFloat2D,
    B: onp.ToFloat2D,
    poles: onp.ToJustComplex128_1D,
    method: Literal["YT", "KNV0"] = "YT",
    rtol: float = 0.001,
    maxiter: int = 30,
) -> Bunch[np.complex128]: ...
@overload  # ~complexfloating
def place_poles(
    A: onp.ToFloat2D,
    B: onp.ToFloat2D,
    poles: onp.ToJustComplex1D,
    method: Literal["YT", "KNV0"] = "YT",
    rtol: float = 0.001,
    maxiter: int = 30,
) -> Bunch[np.complex128 | Any]: ...
@overload  # +complexfloating
def place_poles(
    A: onp.ToFloat2D,
    B: onp.ToFloat2D,
    poles: onp.ToComplex1D,
    method: Literal["YT", "KNV0"] = "YT",
    rtol: float = 0.001,
    maxiter: int = 30,
) -> Bunch[Any]: ...

#

# keep in sync with impulse and step
@overload
def lsim[InexactT: npc.inexact32](
    system: _ToSSContInexact32[InexactT],
    U: _ToFloat012D | None,
    T: onp.ToFloat1D,
    X0: _ToComplex01D | None = None,
    interp: bool = True,
) -> tuple[onp.Array1D[np.float64], onp.ArrayND[InexactT | Any], onp.ArrayND[InexactT]]: ...
@overload
def lsim(
    system: lti[np.float32 | np.float64 | npc.integer] | _ToLTIFloat,
    U: _ToFloat012D | None,
    T: onp.ToFloat1D,
    X0: _ToFloat01D | None = None,
    interp: bool = True,
) -> tuple[onp.Array1D[np.float64], onp.ArrayND[np.float64], onp.ArrayND[np.float64]]: ...
@overload
def lsim(
    system: lti[np.complex64 | np.complex128],
    U: _ToFloat012D | None,
    T: onp.ToFloat1D,
    X0: _ToComplex01D | None = None,
    interp: bool = True,
) -> tuple[onp.Array1D[np.float64], onp.ArrayND[np.complex128], onp.ArrayND[np.complex128]]: ...
@overload
def lsim(
    system: _ToLTIInexact, U: _ToFloat012D | None, T: onp.ToFloat1D, X0: _ToComplex01D | None = None, interp: bool = True
) -> tuple[onp.Array1D[np.float64], onp.ArrayND[np.complex128 | Any], onp.ArrayND[np.complex128 | Any]]: ...

# keep in sync with lsim and step
@overload
def impulse[InexactT: npc.inexact32](
    system: _ToSSContInexact32[InexactT], X0: _ToComplex01D | None = None, T: onp.ToFloat1D | None = None, N: int | None = None
) -> tuple[onp.Array1D[Any], onp.ArrayND[InexactT]]: ...
@overload
def impulse(
    system: lti[np.float32 | np.float64 | npc.integer] | _ToLTIFloat,
    X0: _ToFloat01D | None = None,
    T: onp.ToFloat1D | None = None,
    N: int | None = None,
) -> tuple[onp.Array1D[np.float64], onp.ArrayND[np.float64]]: ...
@overload
def impulse(
    system: lti[np.complex64 | np.complex128],
    X0: _ToComplex01D | None = None,
    T: onp.ToFloat1D | None = None,
    N: int | None = None,
) -> tuple[onp.Array1D[np.float64], onp.ArrayND[np.complex128]]: ...
@overload
def impulse(
    system: _ToLTIInexact, X0: _ToComplex01D | None = None, T: onp.ToFloat1D | None = None, N: int | None = None
) -> tuple[onp.Array1D[np.float64], onp.ArrayND[np.complex128 | Any]]: ...

# keep in sync with lsim and impulse
@overload
def step[InexactT: npc.inexact32](
    system: _ToSSContInexact32[InexactT], X0: _ToComplex01D | None = None, T: onp.ToFloat1D | None = None, N: int | None = None
) -> tuple[onp.Array1D[Any], onp.ArrayND[InexactT]]: ...
@overload
def step(
    system: lti[np.float32 | np.float64 | npc.integer] | _ToLTIFloat,
    X0: _ToFloat01D | None = None,
    T: onp.ToFloat1D | None = None,
    N: int | None = None,
) -> tuple[onp.Array1D[np.float64], onp.ArrayND[np.float64]]: ...
@overload
def step(
    system: lti[np.complex64 | np.complex128],
    X0: _ToComplex01D | None = None,
    T: onp.ToFloat1D | None = None,
    N: int | None = None,
) -> tuple[onp.Array1D[np.float64], onp.ArrayND[np.complex128]]: ...
@overload
def step(
    system: _ToLTIInexact, X0: _ToComplex01D | None = None, T: onp.ToFloat1D | None = None, N: int | None = None
) -> tuple[onp.Array1D[np.float64], onp.ArrayND[np.complex128 | Any]]: ...

#
@overload
def bode(
    system: (
        lti[npc.inexact64 | npc.integer]
        | ZerosPolesGainContinuous[npc.inexact32]
        | StateSpaceContinuous[npc.inexact32]
        | _ToLTIInexact64
    ),
    w: onp.ToFloat1D | None = None,
    n: int = 100,
) -> tuple[onp.Array1D[np.float64 | Any], onp.Array1D[np.float64], onp.Array1D[np.float64]]: ...
@overload
def bode(system: lti | _ToLTIInexact, w: onp.ToFloat1D | None = None, n: int = 100) -> _Tuple3[_Float1D]: ...

#
@overload
def freqresp(
    system: (
        lti[npc.inexact64 | npc.integer]
        | ZerosPolesGainContinuous[npc.inexact32]
        | StateSpaceContinuous[npc.inexact32]
        | _ToLTIInexact64
    ),
    w: onp.ToFloat1D | None = None,
    n: int = 10_000,
) -> tuple[onp.Array1D[np.float64 | Any], onp.Array1D[np.complex128]]: ...
@overload
def freqresp(system: lti | _ToLTIInexact, w: onp.ToFloat1D | None = None, n: int = 10_000) -> tuple[_Float1D, _Complex1D]: ...

#

#
@overload
def dlsim(
    system: StateSpaceDiscrete | _ToSSDisc, u: _ToFloat012D | None, t: onp.ToFloat1D | None = None, x0: _ToFloat01D | None = None
) -> tuple[_Float64_1D, _Float64_2D, _Float64_2D]: ...
@overload
def dlsim(
    system: TransferFunctionDiscrete | ZerosPolesGainDiscrete | _ToTFDisc | _ToZPKDisc,
    u: _ToFloat012D | None,
    t: onp.ToFloat1D | None = None,
    x0: _ToFloat01D | None = None,
) -> tuple[_Float64_1D, _Float64_2D]: ...
@overload
def dlsim(
    system: dlti, u: _ToFloat012D | None, t: onp.ToFloat1D | None = None, x0: _ToFloat01D | None = None
) -> tuple[_Float64_1D, _Float64_2D, *tuple[Any, ...]]: ...

#
def dimpulse(
    system: dlti | _ToDLTI, x0: _ToFloat01D | None = None, t: onp.ToFloat1D | None = None, n: int | None = None
) -> tuple[onp.Array1D[np.float64], tuple[onp.Array2D[np.float64], ...]]: ...

#
def dstep(
    system: dlti | _ToDLTI, x0: _ToFloat01D | None = None, t: onp.ToFloat1D | None = None, n: int | None = None
) -> tuple[onp.Array1D[np.float64], tuple[onp.Array2D[np.float64], ...]]: ...

#
def dbode(
    system: dlti | _ToTFDiscInexact | _ToDLTI, w: onp.ToFloat1D | None = None, n: int = 100
) -> _Tuple3[onp.Array1D[np.float64 | Any]]: ...

#
def dfreqresp(
    system: dlti | _ToTFDiscInexact | _ToDLTI, w: onp.ToFloat1D | None = None, n: int = 10_000, whole: onp.ToBool = False
) -> tuple[onp.Array1D[np.float64 | Any], onp.Array1D[np.complex128 | Any]]: ...
