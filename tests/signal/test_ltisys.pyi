# type-tests for `signal/_ltisys.pyi`

from typing import Any, assert_type

import numpy as np
import optype.numpy as onp
from optype.test import assert_subtype

from scipy.signal import (
    StateSpace,
    TransferFunction,
    ZerosPolesGain,
    bode,
    dbode,
    dfreqresp,
    dimpulse,
    dlsim,
    dlti,
    dstep,
    freqresp,
    impulse,
    lsim,
    lti,
    place_poles,
    step,
)
from scipy.signal._ltisys import (
    Bunch,
    StateSpaceContinuous,
    StateSpaceDiscrete,
    TransferFunctionContinuous,
    TransferFunctionDiscrete,
    ZerosPolesGainContinuous,
    ZerosPolesGainDiscrete,
)

###

type _F32_64 = np.float32 | np.float64

type _VecF32 = onp.Array1D[np.float32]
type _VecF32_64 = onp.Array1D[_F32_64]
type _VecF64 = onp.Array1D[np.float64]
type _VecF64ish = onp.Array1D[np.float64 | Any]
type _MatF64 = onp.Array2D[np.float64]
type _ArrF64 = onp.ArrayND[np.float64]
type _VecC64 = onp.Array1D[np.complex64]
type _VecC64_128 = onp.Array1D[np.complex64 | np.complex128]
type _VecC128 = onp.Array1D[np.complex128]
type _VecC128ish = onp.Array1D[np.complex128 | Any]
type _ArrC128 = onp.ArrayND[np.complex128]
type _ArrC128ish = onp.ArrayND[np.complex128 | Any]

###

_f64: np.float64
_f64_0d: onp.Array0D[np.float64]
_f32_1d: _VecF32
_f32_2d: onp.Array2D[np.float32]
_f64_1d: _VecF64
_f64_2d: onp.Array2D[np.float64]
_c64_1d: _VecC64
_c64_2d: onp.Array2D[np.complex64]
_c128: np.complex128
_c128_1d: _VecC128
_c128_2d: onp.Array2D[np.complex128]
_f64_c128_2d: onp.Array2D[np.float64 | np.complex128]
_u8_1d: onp.Array1D[np.uint8]
_i64_1d: onp.Array1D[np.int64]
_f80_1d: onp.Array1D[np.longdouble]

_lti_f32: lti[np.float32, np.float32]
_lti_f64: lti[np.float64, np.float64]
_lti_c64: lti[np.complex64, np.float32]
_lti_c128: lti[np.complex128, np.float64]
_lti_f32_f64: lti[_F32_64, _F32_64]
_dlti_f32: dlti[np.float32, np.float32, float]
_dlti_f64: dlti[np.float64, np.float64, float]
_ss_cont_f32: StateSpaceContinuous[np.float32, np.float32]
_ss_cont_f64: StateSpaceContinuous[np.float64, np.float64]
_ss_cont_c64: StateSpaceContinuous[np.complex64, np.float32]
_ss_cont_c128: StateSpaceContinuous[np.complex128, np.float64]
_ss_disc_f32: StateSpaceDiscrete[np.float32, np.float32, float]
_ss_disc_f64: StateSpaceDiscrete[np.float64, np.float64, float]
_tf_cont_f32: TransferFunctionContinuous[np.float32]
_tf_cont_f64: TransferFunctionContinuous[np.float64]
_tf_disc_f32: TransferFunctionDiscrete[np.float32, float]
_tf_disc_f64: TransferFunctionDiscrete[np.float64, float]
_zpk_cont_i64: ZerosPolesGainContinuous[np.int64, np.int64]
_zpk_cont_f32: ZerosPolesGainContinuous[np.float32, np.float32]
_zpk_cont_f64: ZerosPolesGainContinuous[np.float64, np.float64]
_zpk_cont_c128: ZerosPolesGainContinuous[np.complex128, np.float64]
_zpk_disc_i64: ZerosPolesGainDiscrete[np.int64, np.int64, float]
_zpk_disc_f32: ZerosPolesGainDiscrete[np.float32, np.float32, float]
_zpk_disc_f64: ZerosPolesGainDiscrete[np.float64, np.float64, float]
_zpk_disc_c128: ZerosPolesGainDiscrete[np.complex128, np.float64, float]

_to_tf_cont_f32: tuple[onp.ArrayND[np.float32], _VecF32]
_to_tf_cont_f64: tuple[_ArrF64, _VecF64]
_to_tf_cont_c64: tuple[onp.ArrayND[np.complex64], _VecC64]
_to_tf_cont_c128: tuple[_ArrC128, _VecC128]
_to_tf_disc_f32: tuple[onp.ArrayND[np.float32], _VecF32, float]
_to_tf_disc_f64: tuple[_ArrF64, _VecF64, float]
_to_tf_disc_c128: tuple[_ArrC128, _VecC128, float]

_to_zpk_cont_f32: tuple[_VecF32, _VecF32, float]
_to_zpk_cont_f64: tuple[_VecF64, _VecF64, float]
_to_zpk_cont_c64: tuple[_VecC64, _VecC64, float]
_to_zpk_cont_c128: tuple[_VecC128, _VecC128, float]
_to_zpk_disc_f32: tuple[_VecF32, _VecF32, float, float]
_to_zpk_disc_f64: tuple[_VecF64, _VecF64, float, float]
_to_zpk_disc_c128: tuple[_VecC128, _VecC128, float, float]

_to_ss_cont_f32: tuple[onp.Array2D[np.float32], onp.Array2D[np.float32], onp.Array2D[np.float32], onp.Array2D[np.float32]]
_to_ss_cont_f64: tuple[onp.Array2D[np.float64], onp.Array2D[np.float64], onp.Array2D[np.float64], onp.Array2D[np.float64]]
_to_ss_cont_c64: tuple[onp.Array2D[np.complex64], onp.Array2D[np.complex64], onp.Array2D[np.complex64], onp.Array2D[np.complex64]]
_to_ss_cont_c128: tuple[
    onp.Array2D[np.complex128], onp.Array2D[np.complex128], onp.Array2D[np.complex128], onp.Array2D[np.complex128]
]
_to_ss_disc_f32: tuple[onp.Array2D[np.float32], onp.Array2D[np.float32], onp.Array2D[np.float32], onp.Array2D[np.float32], float]
_to_ss_disc_f64: tuple[onp.Array2D[np.float64], onp.Array2D[np.float64], onp.Array2D[np.float64], onp.Array2D[np.float64], float]
_to_ss_disc_c128: tuple[
    onp.Array2D[np.complex128], onp.Array2D[np.float64], onp.Array2D[np.float64], onp.Array2D[np.float64], float
]

###

# mypy (still) doesn't support `__new__` methods that return a different type

# TransferFunction
assert_type(TransferFunction(_tf_cont_f32), TransferFunctionContinuous[np.float32])  # type: ignore[assert-type]
assert_type(TransferFunction(_tf_disc_f32), TransferFunctionDiscrete[np.float32, float])  # type: ignore[assert-type]
assert_type(TransferFunction(_zpk_cont_i64), TransferFunctionContinuous[np.float64])  # type: ignore[assert-type]
assert_type(TransferFunction(_zpk_disc_i64), TransferFunctionDiscrete[np.float64, float])  # type: ignore[assert-type]
assert_type(TransferFunction(dlti(_c128_1d, _f64_1d, 5, dt=0.1)), TransferFunctionDiscrete[np.float64 | Any, float])  # type: ignore[assert-type]
assert_type(TransferFunction(_f32_1d, _f32_1d), TransferFunctionContinuous[np.float32])  # type: ignore[assert-type]
assert_type(TransferFunction(_f32_1d, _f64_1d), TransferFunctionContinuous[np.float64])  # type: ignore[assert-type]
assert_type(TransferFunction(_f64_1d, _f32_1d), TransferFunctionContinuous[np.float64 | Any])  # type: ignore[assert-type]
assert_type(TransferFunction(_f64_1d, _f64_1d), TransferFunctionContinuous[np.float64])  # type: ignore[assert-type]
assert_type(TransferFunction([1.0], [1, 2]), TransferFunctionContinuous[np.float64])  # type: ignore[assert-type]
assert_type(TransferFunction(_f32_1d, _f32_1d, dt=0.1), TransferFunctionDiscrete[np.float32, float])  # type: ignore[assert-type]
assert_type(TransferFunction(_f32_1d, _f64_1d, dt=0.1), TransferFunctionDiscrete[np.float64, float])  # type: ignore[assert-type]
assert_type(TransferFunction(_f64_1d, _f32_1d, dt=0.1), TransferFunctionDiscrete[np.float64 | Any, float])  # type: ignore[assert-type]
assert_type(TransferFunction(_f64_1d, _f64_1d, dt=0.1), TransferFunctionDiscrete[np.float64, float])  # type: ignore[assert-type]
assert_type(TransferFunction(_f64, _f64), TransferFunctionContinuous[np.float64 | Any])  # type: ignore[assert-type]
assert_type(TransferFunction(_f64, _f64_1d, dt=0.1), TransferFunctionDiscrete[np.float64 | Any, float])  # type: ignore[assert-type]
assert_type(TransferFunction(_c128_1d, _f64_1d), TransferFunctionContinuous[np.complex128 | Any])  # type: ignore[assert-type]
assert_type(TransferFunction(_c128_1d, _f64_1d, dt=0.1), TransferFunctionDiscrete[np.complex128 | Any, float])  # type: ignore[assert-type]
TransferFunction(_c128_1d, _f64_1d).num = [2j]
TransferFunction(_c128_1d, _f64_1d).den = [1j, 1]
assert_type(_tf_cont_f64.to_zpk(), ZerosPolesGainContinuous[np.float64 | Any, np.float64 | Any])
assert_type(_tf_cont_f64.to_ss(), StateSpaceContinuous[np.float64, np.float64])
assert_type(_tf_disc_f64.to_zpk(), ZerosPolesGainDiscrete[np.float64 | Any, np.float64 | Any, float])
assert_type(_tf_disc_f64.to_ss(), StateSpaceDiscrete[np.float64, np.float64, float])
TransferFunction(_f64_1d, _f64_1d).num = _c128_1d
TransferFunction(_f64_1d, _f64_1d).den = _c128_1d

# ZerosPolesGain
assert_type(ZerosPolesGain(_zpk_cont_f32), ZerosPolesGainContinuous[np.float32 | Any, np.float32 | Any])  # type: ignore[assert-type]
assert_type(ZerosPolesGain(_zpk_disc_f32), ZerosPolesGainDiscrete[np.float32 | Any, np.float32 | Any, float])  # type: ignore[assert-type]
assert_type(ZerosPolesGain(_tf_cont_f64), ZerosPolesGainContinuous[np.float64 | Any, np.float64 | Any])  # type: ignore[assert-type]
assert_type(ZerosPolesGain(_i64_1d, _i64_1d, 5), ZerosPolesGainContinuous[np.int64, np.int64])  # type: ignore[assert-type]
assert_type(ZerosPolesGain([], _f64_1d, 5), ZerosPolesGainContinuous[np.float64, np.float64])  # type: ignore[assert-type]
assert_type(ZerosPolesGain([], _i64_1d, [5]), ZerosPolesGainContinuous[np.int64, np.int64])  # type: ignore[assert-type]
assert_type(ZerosPolesGain(_u8_1d, _u8_1d, 5), ZerosPolesGainContinuous[Any, np.float64 | Any])  # type: ignore[assert-type]
assert_type(ZerosPolesGain(_f64_1d, _f64_1d, 5), ZerosPolesGainContinuous[np.float64, np.float64])  # type: ignore[assert-type]
assert_type(ZerosPolesGain(_f32_1d, _f32_1d, 5), ZerosPolesGainContinuous[np.float64 | Any, np.float64 | Any])  # type: ignore[assert-type]
assert_type(ZerosPolesGain(_c128_1d, _f64_1d, 5), ZerosPolesGainContinuous[np.complex128, np.float64])  # type: ignore[assert-type]
assert_type(ZerosPolesGain(_c128_1d, _i64_1d, 5), ZerosPolesGainContinuous[Any, np.float64 | Any])  # type: ignore[assert-type]
assert_type(ZerosPolesGain(_i64_1d, _i64_1d, 5, dt=0.1), ZerosPolesGainDiscrete[np.int64, np.int64, float])  # type: ignore[assert-type]
assert_type(ZerosPolesGain([], _i64_1d, [5], dt=0.1), ZerosPolesGainDiscrete[np.int64, np.int64, float])  # type: ignore[assert-type]
assert_type(ZerosPolesGain(_u8_1d, _u8_1d, 5, dt=0.1), ZerosPolesGainDiscrete[Any, np.float64 | Any, float])  # type: ignore[assert-type]
assert_type(ZerosPolesGain(_f64_1d, _f64_1d, 5, dt=0.1), ZerosPolesGainDiscrete[np.float64, np.float64, float])  # type: ignore[assert-type]
assert_type(ZerosPolesGain(_f32_1d, _f32_1d, 5, dt=0.1), ZerosPolesGainDiscrete[np.float64 | Any, np.float64 | Any, float])  # type: ignore[assert-type]
assert_type(ZerosPolesGain(_c128_1d, _f64_1d, 5, dt=0.1), ZerosPolesGainDiscrete[np.complex128, np.float64, float])  # type: ignore[assert-type]
assert_type(ZerosPolesGain(_c128_1d, _i64_1d, 5, dt=0.1), ZerosPolesGainDiscrete[Any, np.float64 | Any, float])  # type: ignore[assert-type]
assert_type(_zpk_cont_i64.to_tf(), TransferFunctionContinuous[np.float64])
assert_type(_zpk_cont_i64.to_ss(), StateSpaceContinuous[np.float64, np.float64])
assert_type(_zpk_disc_i64.to_tf(), TransferFunctionDiscrete[np.float64, float])
assert_type(_zpk_disc_i64.to_ss(), StateSpaceDiscrete[np.float64, np.float64, float])
assert_type(_zpk_cont_f32.to_ss(), StateSpaceContinuous[np.float64, np.float64])
assert_type(_zpk_cont_f64.to_ss(), StateSpaceContinuous[np.float64, np.float64])
assert_type(_zpk_cont_c128.to_ss(), StateSpaceContinuous[np.float64 | Any, np.float64 | Any])
assert_type(_zpk_disc_c128.to_ss(), StateSpaceDiscrete[np.float64 | Any, np.float64 | Any, float])
assert_type(ZerosPolesGain(_f64_1d, _c128_1d, 5).to_ss(), StateSpaceContinuous[np.float64 | Any, np.float64 | Any])  # type: ignore[assert-type]
assert_type(_zpk_cont_i64.to_discrete(0.1), ZerosPolesGainDiscrete[np.float64 | Any, np.float64 | Any, float])
assert_type(_zpk_cont_f64.to_discrete(0.1), ZerosPolesGainDiscrete[np.float64 | Any, np.float64 | Any, float])
assert_type(_zpk_cont_i64.impulse(), tuple[_VecF64, _ArrF64])
assert_type(_zpk_cont_i64.bode(), tuple[_VecF64, _VecF64, _VecF64])
assert_type(_zpk_cont_i64.freqresp(), tuple[_VecF64, _VecC128])
assert_type(ZerosPolesGain(_f64_1d, _c128_1d, 5), ZerosPolesGainContinuous[Any, np.float64 | Any])  # type: ignore[assert-type]
assert_type(ZerosPolesGain(_f64_1d, _c128_1d, 5, dt=0.1), ZerosPolesGainDiscrete[Any, np.float64 | Any, float])  # type: ignore[assert-type]
assert_type(ZerosPolesGain(1, 2, 3), ZerosPolesGainContinuous[Any, np.float64 | Any])  # type: ignore[assert-type]
assert_type(ZerosPolesGain(1, 2, 3, dt=0.1), ZerosPolesGainDiscrete[Any, np.float64 | Any, float])  # type: ignore[assert-type]

# StateSpace
assert_type(StateSpace(_tf_cont_f32), StateSpaceContinuous[np.float32, np.float32])  # type: ignore[assert-type]
assert_type(StateSpace(_tf_disc_f32), StateSpaceDiscrete[np.float32, np.float32, float])  # type: ignore[assert-type]
assert_type(StateSpace(_f64_2d, _f64_2d, _f64_2d, _f64_2d), StateSpaceContinuous[np.float64, np.float64])  # type: ignore[assert-type]
assert_type(StateSpace(1, 1, 1, 1), StateSpaceContinuous[np.float64 | Any, np.float64 | Any])  # type: ignore[assert-type]
assert_type(StateSpace(_c128_2d, _c128_2d, _c128_2d, _c128_2d), StateSpaceContinuous[np.complex128, np.float64])  # type: ignore[assert-type]
assert_type(StateSpace(_f64_2d, _f64_2d, _f64_2d, _f64_2d, dt=0.1), StateSpaceDiscrete[np.float64, np.float64, float])  # type: ignore[assert-type]
assert_type(StateSpace(1, 1, 1, 1, dt=0.1), StateSpaceDiscrete[np.float64 | Any, np.float64 | Any, float])  # type: ignore[assert-type]
assert_type(StateSpace(_c128_2d, _c128_2d, _c128_2d, _c128_2d, dt=0.1), StateSpaceDiscrete[np.complex128, np.float64, float])  # type: ignore[assert-type]
assert_type(StateSpace(_c64_2d, _c64_2d, _c64_2d, _c64_2d), StateSpaceContinuous[Any, np.float64 | Any])  # type: ignore[assert-type]
assert_type(StateSpace(_c64_2d, _c64_2d, _c64_2d, _c64_2d, dt=0.1), StateSpaceDiscrete[Any, np.float64 | Any, float])  # type: ignore[assert-type]
assert_type(_ss_cont_f32.A, onp.Array2D[np.float32])
assert_type(_ss_cont_f64.A, onp.Array2D[np.float64])
assert_type(_ss_cont_c64.A, onp.Array2D[np.complex64])
assert_type(_ss_cont_c128.A, onp.Array2D[np.complex128])
assert_type(_ss_cont_f64.to_tf(), TransferFunctionContinuous[np.float64])
assert_type(_ss_cont_f64.to_zpk(), ZerosPolesGainContinuous[np.float64 | Any, np.float64 | Any])
assert_type(_ss_cont_f64.to_zpk().poles, _VecF64ish)
assert_type(_ss_disc_f64.to_tf(), TransferFunctionDiscrete[np.float64, float])
assert_type(_zpk_cont_f64.to_tf(), TransferFunctionContinuous[np.float64])
assert_type(_ss_disc_f64.to_zpk(), ZerosPolesGainDiscrete[np.float64 | Any, np.float64 | Any, float])
assert_type(_ss_cont_f64 * 2, StateSpaceContinuous[np.float64, np.float64])
assert_type(2 - _ss_cont_f64, StateSpaceContinuous[np.float64, np.float64])
assert_type(_ss_cont_f64 * 1j, StateSpaceContinuous[np.float64, np.float64] | Any)
assert_type(1j - _ss_cont_f64, StateSpaceContinuous[np.float64, np.float64] | Any)
assert_type(_ss_cont_f64 * _f64_2d, StateSpaceContinuous[np.float64, np.float64])
assert_type(_ss_cont_f64 * _c128_2d, StateSpaceContinuous[np.float64, np.float64] | Any)
assert_type(_ss_cont_f64 - _c128, StateSpaceContinuous[np.float64, np.float64] | Any)
assert_type(_ss_cont_f64 * _f64_c128_2d, StateSpaceContinuous[np.float64, np.float64] | Any)
assert_type(_f64_c128_2d * _ss_cont_f64, StateSpaceContinuous[np.float64, np.float64] | Any)
assert_type(_ss_cont_f64 + _ss_cont_c128, StateSpaceContinuous[np.float64, np.float64] | Any)
assert_type(_ss_cont_f64 / _f64_0d, StateSpaceContinuous[np.float64, np.float64])
assert_type(_ss_cont_f64 / 2, StateSpaceContinuous[np.float64, np.float64])
assert_type(_ss_cont_f64 / 1j, StateSpaceContinuous[np.float64, np.float64] | Any)
assert_type(_ss_cont_f64 / _c128, StateSpaceContinuous[np.float64, np.float64] | Any)

# lti
assert_type(lti(_f64, _f64_1d), TransferFunctionContinuous[np.float64 | Any])  # type: ignore[assert-type]
assert_type(lti(_c128_1d, _f64_1d), TransferFunctionContinuous[np.complex128 | Any])  # type: ignore[assert-type]
assert_subtype[tuple[_VecF64, _ArrC128]](lti(_c128_1d, _f64_1d).step())
assert_type(lti(_i64_1d, _i64_1d, 5), ZerosPolesGainContinuous[np.int64, np.int64])  # type: ignore[assert-type]
assert_type(lti(_f64_1d, _f64_1d, 5), ZerosPolesGainContinuous[np.float64 | Any, np.float64 | Any])  # type: ignore[assert-type]
assert_type(lti(_c128_1d, _f64_1d, 5), ZerosPolesGainContinuous[Any, np.float64 | Any])  # type: ignore[assert-type]
assert_type(lti(_f64_2d, _f64_2d, _f64_2d, _f64_2d), StateSpaceContinuous[np.float64 | Any, np.float64 | Any])  # type: ignore[assert-type]
assert_type(lti(_c128_2d, _c128_2d, _c128_2d, _c128_2d), StateSpaceContinuous[Any, np.float64 | Any])  # type: ignore[assert-type]
assert_type(lti(_f64_1d, _c128_1d, 5), ZerosPolesGainContinuous[Any, np.float64 | Any])  # type: ignore[assert-type]
assert_type(lti(1, 2, 3), ZerosPolesGainContinuous[Any, np.float64 | Any])  # type: ignore[assert-type]
assert_type(_lti_f64.to_ss(), StateSpaceContinuous[np.float64 | Any, np.float64 | Any])

# dlti
assert_type(dlti(_f64, _f64_1d), TransferFunctionDiscrete[np.float64 | Any, Any])  # type: ignore[assert-type]
assert_type(dlti(_f64_1d, _f64_1d, dt=0.1), TransferFunctionDiscrete[np.float64 | Any, float])  # type: ignore[assert-type]
assert_type(dlti(_c128_1d, _f64_1d, dt=0.1), TransferFunctionDiscrete[np.complex128 | Any, float])  # type: ignore[assert-type]
assert_type(dlti(_i64_1d, _i64_1d, 5, dt=0.1), ZerosPolesGainDiscrete[np.int64, np.int64, float])  # type: ignore[assert-type]
assert_subtype[ZerosPolesGainDiscrete[np.float64 | Any, np.float64 | Any, float]](dlti(_f64_1d, _f64_1d, 5, dt=0.1))  # type: ignore[arg-type]
assert_subtype[dlti[Any, np.float64 | Any, float]](dlti(_c128_1d, _f64_1d, 5, dt=0.1))
assert_subtype[StateSpaceDiscrete[np.float64 | Any, np.float64 | Any, float]](dlti(_f64_2d, _f64_2d, _f64_2d, _f64_2d, dt=0.1))  # type: ignore[arg-type]
assert_subtype[StateSpaceDiscrete[Any, np.float64 | Any, float]](dlti(_c128_2d, _c128_2d, _c128_2d, _c128_2d, dt=0.1))  # type: ignore[arg-type]
assert_subtype[dlti[Any, np.float64 | Any, float]](dlti(_f64_1d, _c128_1d, 5, dt=0.1))
assert_subtype[dlti[Any, np.float64 | Any, float]](dlti(1, 2, 3, dt=0.1))
assert_type(_dlti_f64.to_ss(), StateSpaceDiscrete[np.float64 | Any, np.float64 | Any, float])

###
# zeros / poles

assert_type(_tf_cont_f64.zeros, onp.ArrayND[np.float64 | Any, tuple[int] | tuple[int, int]])
assert_type(_tf_cont_f64.poles, onp.Array1D[np.float64 | Any])
assert_type(_ss_cont_f32.zeros, onp.ArrayND[np.float32 | Any, tuple[int] | tuple[int, int]])
assert_type(_ss_cont_f32.poles, onp.Array1D[np.float32 | Any])

###
# lsim (same as impulse and step)

# i64
assert_type(lsim(_zpk_cont_i64, None, _f64_1d), tuple[_VecF64, _ArrF64, _ArrF64])
# f32
assert_type(lsim(_lti_f32, None, _f64_1d), tuple[_VecF64, _ArrF64, _ArrF64])
assert_type(lsim(_to_tf_cont_f32, None, _f64_1d), tuple[_VecF64, _ArrF64, _ArrF64])
assert_type(lsim(_to_zpk_cont_f32, None, _f64_1d), tuple[_VecF64, _ArrF64, _ArrF64])
assert_type(lsim(_to_ss_cont_f32, None, _f64_1d), tuple[_VecF64, onp.ArrayND[np.float32 | Any], onp.ArrayND[np.float32]])
# c64
assert_type(lsim(_lti_c64, None, _f64_1d), tuple[_VecF64, _ArrC128, _ArrC128])
assert_type(lsim(_to_tf_cont_c64, None, _f64_1d), tuple[_VecF64, _ArrC128ish, _ArrC128ish])
assert_type(lsim(_to_zpk_cont_c64, None, _f64_1d), tuple[_VecF64, _ArrC128ish, _ArrC128ish])
assert_type(lsim(_to_ss_cont_c64, None, _f64_1d), tuple[_VecF64, onp.ArrayND[np.complex64 | Any], onp.ArrayND[np.complex64]])
# f64
assert_type(lsim(_lti_f64, None, _f64_1d), tuple[_VecF64, _ArrF64, _ArrF64])
assert_type(lsim(_to_tf_cont_f64, None, _f64_1d), tuple[_VecF64, _ArrF64, _ArrF64])
assert_type(lsim(_to_zpk_cont_f64, None, _f64_1d), tuple[_VecF64, _ArrF64, _ArrF64])
assert_type(lsim(_to_ss_cont_f64, None, _f64_1d), tuple[_VecF64, _ArrF64, _ArrF64])
# c128
assert_type(lsim(_lti_c128, None, _f64_1d), tuple[_VecF64, _ArrC128, _ArrC128])
assert_type(lsim(_to_tf_cont_c128, None, _f64_1d), tuple[_VecF64, _ArrC128ish, _ArrC128ish])
assert_type(lsim((_f64_1d, _c128_1d), None, _f64_1d), tuple[_VecF64, _ArrC128ish, _ArrC128ish])
assert_type(lsim(_to_zpk_cont_c128, None, _f64_1d), tuple[_VecF64, _ArrC128ish, _ArrC128ish])
assert_type(lsim((_f64_1d, _f64_1d, 1j), None, _f64_1d), tuple[_VecF64, _ArrC128ish, _ArrC128ish])
assert_type(lsim(_to_ss_cont_c128, None, _f64_1d), tuple[_VecF64, _ArrC128ish, _ArrC128ish])

# lti.output method
assert_type(_lti_f32.output(None, _f64_1d), tuple[_VecF64, _ArrF64, _ArrF64])
assert_type(_lti_c64.output(None, _f64_1d), tuple[_VecF64, _ArrC128, _ArrC128])
assert_type(_lti_f64.output(None, _f64_1d), tuple[_VecF64, _ArrF64, _ArrF64])
assert_type(_lti_c128.output(None, _f64_1d), tuple[_VecF64, _ArrC128, _ArrC128])

###
# impulse (same as lsim and step)

# f32
assert_type(impulse(_lti_f32), tuple[_VecF64, _ArrF64])
assert_type(impulse(_to_tf_cont_f32), tuple[_VecF64, _ArrF64])
assert_type(impulse(_to_zpk_cont_f32), tuple[_VecF64, _ArrF64])
assert_type(impulse(_to_ss_cont_f32), tuple[onp.Array1D[Any], onp.ArrayND[np.float32]])
# c64
assert_type(impulse(_lti_c64), tuple[_VecF64, _ArrC128])
assert_type(impulse(_to_tf_cont_c64), tuple[_VecF64, _ArrC128ish])
assert_type(impulse(_to_zpk_cont_c64), tuple[_VecF64, _ArrC128ish])
assert_type(impulse(_to_ss_cont_c64), tuple[onp.Array1D[Any], onp.ArrayND[np.complex64]])
# f64
assert_type(impulse(_lti_f64), tuple[_VecF64, _ArrF64])
assert_type(impulse(_lti_f64, 3.0), tuple[_VecF64, _ArrF64])
assert_type(impulse(_to_tf_cont_f64), tuple[_VecF64, _ArrF64])
assert_type(impulse(_to_zpk_cont_f64), tuple[_VecF64, _ArrF64])
assert_type(impulse(_to_ss_cont_f64), tuple[_VecF64, _ArrF64])
# c128
assert_type(impulse(_lti_c128), tuple[_VecF64, _ArrC128])
assert_type(impulse(_to_tf_cont_c128), tuple[_VecF64, _ArrC128ish])
assert_type(impulse((_f64_1d, _c128_1d)), tuple[_VecF64, _ArrC128ish])
assert_type(impulse(_to_zpk_cont_c128), tuple[_VecF64, _ArrC128ish])
assert_type(impulse((_f64_1d, _f64_1d, 1j)), tuple[_VecF64, _ArrC128ish])
assert_type(impulse(_to_ss_cont_c128), tuple[_VecF64, _ArrC128ish])

# lti.impulse method
assert_type(_lti_f32.impulse(), tuple[_VecF64, _ArrF64])
assert_type(_lti_c64.impulse(), tuple[_VecF64, _ArrC128])
assert_type(_lti_f64.impulse(), tuple[_VecF64, _ArrF64])
assert_type(_lti_c128.impulse(), tuple[_VecF64, _ArrC128])

###
# step (same as lsim and impulse)

# f32
assert_type(step(_lti_f32), tuple[_VecF64, _ArrF64])
assert_type(step(_to_tf_cont_f32), tuple[_VecF64, _ArrF64])
assert_type(step(_to_zpk_cont_f32), tuple[_VecF64, _ArrF64])
assert_type(step(_to_ss_cont_f32), tuple[onp.Array1D[Any], onp.ArrayND[np.float32]])
assert_type(step((_f32_2d, _f32_2d, _f32_2d, 0.0)), tuple[onp.Array1D[Any], onp.ArrayND[np.float32]])
# c64
assert_type(step(_lti_c64), tuple[_VecF64, _ArrC128])
assert_type(step(_to_tf_cont_c64), tuple[_VecF64, _ArrC128ish])
assert_type(step(_to_zpk_cont_c64), tuple[_VecF64, _ArrC128ish])
assert_type(step(_to_ss_cont_c64), tuple[onp.Array1D[Any], onp.ArrayND[np.complex64]])
# f64
assert_type(step(_lti_f64), tuple[_VecF64, _ArrF64])
assert_type(step(_lti_f64, 3.0), tuple[_VecF64, _ArrF64])
assert_type(step((1.0, _f64_1d)), tuple[_VecF64, _ArrF64])
assert_type(step((_f64_2d, _f64_2d, _f64_2d, 0.0)), tuple[_VecF64, _ArrF64])
assert_type(step(_to_tf_cont_f64), tuple[_VecF64, _ArrF64])
assert_type(step(_to_zpk_cont_f64), tuple[_VecF64, _ArrF64])
assert_type(step(_to_ss_cont_f64), tuple[_VecF64, _ArrF64])
# c128
assert_type(step(_lti_c128), tuple[_VecF64, _ArrC128])
assert_type(step(_to_tf_cont_c128), tuple[_VecF64, _ArrC128ish])
assert_type(step((_f64_1d, _c128_1d)), tuple[_VecF64, _ArrC128ish])
assert_type(step(_to_zpk_cont_c128), tuple[_VecF64, _ArrC128ish])
assert_type(step((_f64_1d, _f64_1d, 1j)), tuple[_VecF64, _ArrC128ish])
assert_type(step(_to_ss_cont_c128), tuple[_VecF64, _ArrC128ish])

# lti.step method
assert_type(_lti_f32.step(), tuple[_VecF64, _ArrF64])
assert_type(_lti_c64.step(), tuple[_VecF64, _ArrC128])
assert_type(_lti_f64.step(), tuple[_VecF64, _ArrF64])
assert_type(_lti_f64.step(3.0), tuple[_VecF64, _ArrF64])
assert_type(_lti_c128.step(), tuple[_VecF64, _ArrC128])

###
# bode

# what's going on with mypy here...?

# f32
assert_type(bode(_lti_f32), tuple[_VecF32_64, _VecF32_64, _VecF32_64])
assert_type(bode(_to_tf_cont_f32), tuple[_VecF64ish, _VecF64, _VecF64])
assert_type(bode(_to_zpk_cont_f32), tuple[_VecF64ish, _VecF64, _VecF64])
assert_type(bode(_to_ss_cont_f32), tuple[_VecF64ish, _VecF64, _VecF64])
assert_type(bode(_zpk_cont_f32), tuple[_VecF64ish, _VecF64, _VecF64])
assert_type(bode(_tf_cont_f32), tuple[_VecF32_64, _VecF32_64, _VecF32_64])
# c64
assert_type(bode(_lti_c64), tuple[_VecF32_64, _VecF32_64, _VecF32_64])
assert_type(bode(_to_tf_cont_c64), tuple[_VecF64ish, _VecF64, _VecF64])
assert_type(bode(_to_zpk_cont_c64), tuple[_VecF64ish, _VecF64, _VecF64])
assert_type(bode(_to_ss_cont_c64), tuple[_VecF64ish, _VecF64, _VecF64])
# f64
assert_type(bode(_lti_f64), tuple[_VecF64ish, _VecF64, _VecF64])
assert_type(bode(_to_tf_cont_f64), tuple[_VecF64ish, _VecF64, _VecF64])
assert_type(bode(_to_zpk_cont_f64), tuple[_VecF64ish, _VecF64, _VecF64])
assert_type(bode(_to_ss_cont_f64), tuple[_VecF64ish, _VecF64, _VecF64])
assert_type(bode(_tf_cont_f64), tuple[_VecF64ish, _VecF64, _VecF64])
# c128
assert_type(bode(_lti_c128), tuple[_VecF64ish, _VecF64, _VecF64])
assert_type(bode(_to_tf_cont_c128), tuple[_VecF64ish, _VecF64, _VecF64])
assert_type(bode(_to_zpk_cont_c128), tuple[_VecF64ish, _VecF64, _VecF64])
assert_type(bode(_to_ss_cont_c128), tuple[_VecF64ish, _VecF64, _VecF64])

# lti.bode method
assert_type(_lti_f32.bode(), tuple[_VecF32, _VecF32, _VecF32])
assert_type(_lti_c64.bode(), tuple[_VecF32, _VecF32, _VecF32])
assert_type(_lti_f64.bode(), tuple[_VecF64, _VecF64, _VecF64])
assert_type(_lti_c128.bode(), tuple[_VecF64, _VecF64, _VecF64])

###
# freqresp

# f32
assert_type(freqresp(_lti_f32), tuple[_VecF32_64, _VecC64_128])
assert_type(freqresp(_to_tf_cont_f32), tuple[_VecF64ish, _VecC128])
assert_type(freqresp(_to_zpk_cont_f32), tuple[_VecF64ish, _VecC128])
assert_type(freqresp(_to_ss_cont_f32), tuple[_VecF64ish, _VecC128])
assert_type(freqresp(_zpk_cont_f32), tuple[_VecF64ish, _VecC128])
assert_type(freqresp(_tf_cont_f32), tuple[_VecF32_64, _VecC64_128])
# c64
assert_type(freqresp(_lti_c64), tuple[_VecF32_64, _VecC64_128])
assert_type(freqresp(_to_tf_cont_c64), tuple[_VecF64ish, _VecC128])
assert_type(freqresp(_to_zpk_cont_c64), tuple[_VecF64ish, _VecC128])
assert_type(freqresp(_to_ss_cont_c64), tuple[_VecF64ish, _VecC128])
# f64
assert_type(freqresp(_lti_f64), tuple[_VecF64ish, _VecC128])
assert_type(freqresp(_to_tf_cont_f64), tuple[_VecF64ish, _VecC128])
assert_type(freqresp(_to_zpk_cont_f64), tuple[_VecF64ish, _VecC128])
assert_type(freqresp(([], _f64_1d, [5])), tuple[_VecF64ish, _VecC128])
assert_type(freqresp(_to_ss_cont_f64), tuple[_VecF64ish, _VecC128])
assert_type(freqresp(_tf_cont_f64), tuple[_VecF64ish, _VecC128])
# c128
assert_type(freqresp(_lti_c128), tuple[_VecF64ish, _VecC128])
assert_type(freqresp(_to_tf_cont_c128), tuple[_VecF64ish, _VecC128])
assert_type(freqresp(_to_zpk_cont_c128), tuple[_VecF64ish, _VecC128])
assert_type(freqresp(_to_ss_cont_c128), tuple[_VecF64ish, _VecC128])
# f32 | f64
assert_type(freqresp(_lti_f32_f64), tuple[onp.Array1D[_F32_64], onp.Array1D[np.complex64 | np.complex128]])

# lti.freqresp method
assert_type(_lti_f32.freqresp(), tuple[_VecF32, _VecC64])
assert_type(_lti_c64.freqresp(), tuple[_VecF32, _VecC64])
assert_type(_lti_f64.freqresp(), tuple[_VecF64, _VecC128])
assert_type(_lti_c128.freqresp(), tuple[_VecF64, _VecC128])

###
# place_poles

_place_poles_result = place_poles(_f64_2d, _f64_2d, _f64_1d)
assert_type(_place_poles_result, Bunch[np.float64])
assert_type(_place_poles_result.gain_matrix, _MatF64)
assert_type(_place_poles_result.computed_poles, _VecC128)
assert_type(_place_poles_result.requested_poles, _VecF64)
assert_type(_place_poles_result.X, onp.Array2D[np.float64 | np.complex128])
assert_type(_place_poles_result.rtol, float)
assert_type(_place_poles_result.nb_iter, float)
assert_type(2 + _ss_cont_f64, StateSpaceContinuous[np.float64, np.float64])
assert_type(1j + _ss_cont_f64, StateSpaceContinuous[np.float64, np.float64] | Any)
assert_type(_ss_cont_f64 + 2, StateSpaceContinuous[np.float64, np.float64])
assert_type(_ss_cont_f64 - 2, StateSpaceContinuous[np.float64, np.float64])
assert_type(2 * _ss_cont_f64, StateSpaceContinuous[np.float64, np.float64])

assert_type(place_poles(_f64_2d, _f64_2d, _i64_1d), Bunch[np.float64])
assert_type(place_poles(_f64_2d, _f64_2d, _f32_1d), Bunch[np.float64])
# on `numpy<2.2` this selects the `+f64` overload instead, returning `Bunch[np.float64]`
assert_subtype[Bunch[np.float64 | Any]](place_poles(_f64_2d, _f64_2d, _f80_1d))
assert_type(place_poles(_f64_2d, _f64_2d, _c128_1d), Bunch[np.complex128])
assert_type(place_poles(_f64_2d, _f64_2d, _c128_1d).requested_poles, _VecC128)
assert_type(place_poles(_f64_2d, _f64_2d, _c64_1d), Bunch[np.complex128 | Any])

###
# dlsim

# f32
assert_type(dlsim(_tf_disc_f32, None, _f64_1d), tuple[_VecF64, _MatF64])
assert_type(dlsim(_zpk_disc_f32, None, _f64_1d), tuple[_VecF64, _MatF64])
assert_type(dlsim(_ss_disc_f32, None, _f64_1d), tuple[_VecF64, _MatF64, _MatF64])
assert_type(dlsim(_to_tf_disc_f32, None, _f64_1d), tuple[_VecF64, _MatF64])
assert_type(dlsim(_to_zpk_disc_f32, None, _f64_1d), tuple[_VecF64, _MatF64])
assert_type(dlsim(_to_ss_disc_f32, None, _f64_1d), tuple[_VecF64, _MatF64, _MatF64])
# f64
assert_type(dlsim(_tf_disc_f64, None, _f64_1d), tuple[_VecF64, _MatF64])
assert_type(dlsim(_zpk_disc_f64, None, _f64_1d), tuple[_VecF64, _MatF64])
assert_type(dlsim(_ss_disc_f64, None, _f64_1d), tuple[_VecF64, _MatF64, _MatF64])
assert_type(dlsim(_to_tf_disc_f64, None, _f64_1d), tuple[_VecF64, _MatF64])
assert_type(dlsim(_to_zpk_disc_f64, None, _f64_1d), tuple[_VecF64, _MatF64])
assert_type(dlsim(_to_ss_disc_f64, None, _f64_1d), tuple[_VecF64, _MatF64, _MatF64])
# c128
assert_type(dlsim(_to_zpk_disc_c128, None, _f64_1d), tuple[_VecF64, _MatF64])
# dlti
assert_type(dlsim(_dlti_f64, None, _f64_1d), tuple[_VecF64, _MatF64, *tuple[Any, ...]])

# dlti.output method
assert_type(_tf_disc_f32.output(None, _f64_1d), tuple[_VecF64, _MatF64])
assert_type(_zpk_disc_f32.output(None, _f64_1d), tuple[_VecF64, _MatF64])
assert_type(_ss_disc_f32.output(None, _f64_1d), tuple[_VecF64, _MatF64, _MatF64])
assert_type(_tf_disc_f64.output(None, _f64_1d), tuple[_VecF64, _MatF64])
assert_type(_tf_disc_f64.output(_f64_1d, None), tuple[_VecF64, _MatF64])
assert_type(_zpk_disc_f64.output(None, _f64_1d), tuple[_VecF64, _MatF64])
assert_type(_zpk_disc_f64.output(_f64_1d, None), tuple[_VecF64, _MatF64])
assert_type(_ss_disc_f64.output(None, _f64_1d), tuple[_VecF64, _MatF64, _MatF64])
assert_type(_ss_disc_f64.output(_f64_1d, None), tuple[_VecF64, _MatF64, _MatF64])

###
# dimpulse

# f32
assert_type(dimpulse(_dlti_f32), tuple[_VecF64, tuple[_MatF64, ...]])
assert_type(dimpulse(_to_tf_disc_f32), tuple[_VecF64, tuple[_MatF64, ...]])
assert_type(dimpulse(_to_zpk_disc_f32), tuple[_VecF64, tuple[_MatF64, ...]])
assert_type(dimpulse(_to_ss_disc_f32), tuple[_VecF64, tuple[_MatF64, ...]])
# f64
assert_type(dimpulse(_dlti_f64), tuple[_VecF64, tuple[_MatF64, ...]])
assert_type(dimpulse(_to_tf_disc_f64), tuple[_VecF64, tuple[_MatF64, ...]])
assert_type(dimpulse(_to_zpk_disc_f64), tuple[_VecF64, tuple[_MatF64, ...]])
assert_type(dimpulse(_to_ss_disc_f64), tuple[_VecF64, tuple[_MatF64, ...]])

# dlti.impulse method
assert_type(_dlti_f32.impulse(), tuple[_VecF64, tuple[_MatF64, ...]])
assert_type(_dlti_f64.impulse(), tuple[_VecF64, tuple[_MatF64, ...]])

###
# dstep

# f32
assert_type(dstep(_dlti_f32), tuple[_VecF64, tuple[_MatF64, ...]])
assert_type(dstep(_to_tf_disc_f32), tuple[_VecF64, tuple[_MatF64, ...]])
assert_type(dstep(_to_zpk_disc_f32), tuple[_VecF64, tuple[_MatF64, ...]])
assert_type(dstep(_to_ss_disc_f32), tuple[_VecF64, tuple[_MatF64, ...]])
# f64
assert_type(dstep(_dlti_f64), tuple[_VecF64, tuple[_MatF64, ...]])
assert_type(dstep(_dlti_f64, 3.0), tuple[_VecF64, tuple[_MatF64, ...]])
assert_type(dstep((_f64_2d, _f64_2d, _f64_2d, 0.0, 0.1)), tuple[_VecF64, tuple[_MatF64, ...]])
assert_type(dstep(_to_tf_disc_f64), tuple[_VecF64, tuple[_MatF64, ...]])
assert_type(dstep(_to_zpk_disc_f64), tuple[_VecF64, tuple[_MatF64, ...]])
assert_type(dstep(_to_ss_disc_f64), tuple[_VecF64, tuple[_MatF64, ...]])
# c128
assert_type(dstep(_to_zpk_disc_c128), tuple[_VecF64, tuple[_MatF64, ...]])

# dlti.step method
assert_type(_dlti_f32.step(), tuple[_VecF64, tuple[_MatF64, ...]])
assert_type(_dlti_f64.step(), tuple[_VecF64, tuple[_MatF64, ...]])

###
# dbode

# f32
assert_type(dbode(_dlti_f32), tuple[_VecF64ish, _VecF64ish, _VecF64ish])
assert_type(dbode(_to_tf_disc_f32), tuple[_VecF64ish, _VecF64ish, _VecF64ish])
assert_type(dbode(_to_zpk_disc_f32), tuple[_VecF64ish, _VecF64ish, _VecF64ish])
assert_type(dbode(_to_ss_disc_f32), tuple[_VecF64ish, _VecF64ish, _VecF64ish])
# f64
assert_type(dbode(_dlti_f64), tuple[_VecF64ish, _VecF64ish, _VecF64ish])
assert_type(dbode(_to_tf_disc_f64), tuple[_VecF64ish, _VecF64ish, _VecF64ish])
assert_type(dbode(_to_zpk_disc_f64), tuple[_VecF64ish, _VecF64ish, _VecF64ish])
assert_type(dbode(_to_ss_disc_f64), tuple[_VecF64ish, _VecF64ish, _VecF64ish])
# c128
assert_type(dbode(_to_tf_disc_c128), tuple[_VecF64ish, _VecF64ish, _VecF64ish])
assert_type(dbode(_to_ss_disc_c128), tuple[_VecF64ish, _VecF64ish, _VecF64ish])

# dlti.bode method
assert_type(_dlti_f32.bode(), tuple[_VecF64, _VecF64, _VecF64])
assert_type(_dlti_f64.bode(), tuple[_VecF64, _VecF64, _VecF64])

###
# dfreqresp

# f32
assert_type(dfreqresp(_dlti_f32), tuple[_VecF64ish, _VecC128ish])
assert_type(dfreqresp(_to_tf_disc_f32), tuple[_VecF64ish, _VecC128ish])
assert_type(dfreqresp(_to_zpk_disc_f32), tuple[_VecF64ish, _VecC128ish])
assert_type(dfreqresp(_to_ss_disc_f32), tuple[_VecF64ish, _VecC128ish])
# f64
assert_type(dfreqresp(_dlti_f64), tuple[_VecF64ish, _VecC128ish])
assert_type(dfreqresp(_to_tf_disc_f64), tuple[_VecF64ish, _VecC128ish])
assert_type(dfreqresp(_to_zpk_disc_f64), tuple[_VecF64ish, _VecC128ish])
assert_type(dfreqresp((_f64_1d, _f64_1d, [5], 0.1)), tuple[_VecF64ish, _VecC128ish])
assert_type(dfreqresp(_to_ss_disc_f64), tuple[_VecF64ish, _VecC128ish])
# c128
assert_type(dfreqresp(_to_tf_disc_c128), tuple[_VecF64ish, _VecC128ish])
assert_type(dfreqresp(_to_ss_disc_c128), tuple[_VecF64ish, _VecC128ish])

# dlti.freqresp method
assert_type(_dlti_f32.freqresp(), tuple[_VecF64, _VecC128])
assert_type(_dlti_f64.freqresp(), tuple[_VecF64, _VecC128])
