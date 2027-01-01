# type-tests for `stats/_stats_py.pyi`
# (functions not already covered by other test files)

from typing import Any, assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
from array_api_strict._array_object import Array
from optype.test import assert_subtype

from scipy.stats import (
    alexandergovern,
    brunnermunzel,
    chisquare,
    combine_pvalues,
    cumfreq,
    describe,
    energy_distance,
    expectile,
    f_oneway,
    fisher_exact,
    friedmanchisquare,
    gmean,
    gstd,
    gzscore,
    hmean,
    iqr,
    jarque_bera,
    kruskal,
    ks_1samp,
    ks_2samp,
    kstest,
    kurtosistest,
    median_abs_deviation,
    norm,
    normaltest,
    obrientransform,
    percentileofscore,
    pmean,
    pointbiserialr,
    power_divergence,
    quantile_test,
    ranksums,
    relfreq,
    scoreatpercentile,
    siegelslopes,
    sigmaclip,
    skewtest,
    theilslopes,
    tiecorrect,  # pyrefly:ignore[deprecated]
    tmax,
    tmean,
    tmin,
    trim1,
    trim_mean,
    trimboth,
    tsem,
    tstd,
    ttest_ind_from_stats,
    tvar,
    wasserstein_distance,
    wasserstein_distance_nd,
    weightedtau,
    zmap,
    zscore,
)
from scipy.stats._stats_mstats_common import SiegelslopesResult, TheilslopesResult
from scipy.stats._stats_py import (
    AlexanderGovernResult,
    BrunnerMunzelResult,
    CumfreqResult,
    DescribeResult,
    F_onewayResult,
    FriedmanchisquareResult,
    KruskalResult,
    KstestResult,
    KurtosistestResult,
    NormaltestResult,
    Power_divergenceResult,
    QuantileTestResult,
    RanksumsResult,
    RelfreqResult,
    SigmaclipResult,
    SignificanceResult,
    SkewtestResult,
    Ttest_indResult,
    _CorrelationResult,
)

###

_bool_0d: np.bool
_bool_1d: onp.Array1D[np.bool]
_bool_2d: onp.Array2D[np.bool]
_bool_3d: onp.Array3D[np.bool]
_bool_nd: onp.ArrayND[np.bool]

_i16_1d: onp.Array1D[np.int16]
_i16_2d: onp.Array2D[np.int16]
_i16_3d: onp.Array3D[np.int16]
_i16_nd: onp.ArrayND[np.int16]

_i64_0d: np.int64
_i64_1d: onp.Array1D[np.int64]
_i64_2d: onp.Array2D[np.int64]
_i64_3d: onp.Array3D[np.int64]
_i64_nd: onp.ArrayND[np.int64]

_f16_0d: np.float16
_f16_1d: onp.Array1D[np.float16]
_f16_2d: onp.Array2D[np.float16]
_f16_nd: onp.ArrayND[np.float16]

_f32_0d: np.float32
_f32_1d: onp.Array1D[np.float32]
_f32_2d: onp.Array2D[np.float32]
_f32_3d: onp.Array3D[np.float32]
_f32_nd: onp.ArrayND[np.float32]

_f64_0d: np.float64
_f64_1d: onp.Array1D[np.float64]
_f64_2d: onp.Array2D[np.float64]
_f64_3d: onp.Array3D[np.float64]
_f64_nd: onp.ArrayND[np.float64]

_c64_1d: onp.Array1D[np.complex64]
_c64_2d: onp.Array2D[np.complex64]
_c64_nd: onp.ArrayND[np.complex64]

_c128_1d: onp.Array1D[np.complex128]
_c128_2d: onp.Array2D[np.complex128]
_c128_nd: onp.ArrayND[np.complex128]

_py_i_tuple: tuple[int, ...]
_py_i_1d: list[int]
_py_f_1d: list[float]
_py_c_1d: list[complex]

_py_i_2d: list[list[int]]
_py_f_2d: list[list[float]]
_py_c_2d: list[list[complex]]
_py_c_3d: list[list[list[complex]]]

_py_f_3d: list[list[list[float]]]

def _center_f32(x: onp.ArrayND[np.float32], axis: int) -> np.float32: ...
def _weigher_0d(r: int) -> onp.Array0D[np.float64]: ...

###

# NOTE: the pyrefly ignores are needed because of https://github.com/facebook/pyrefly/issues/4910

# gmean

assert_type(gmean(_py_i_1d), np.float64)
assert_type(gmean(_py_f_1d), np.float64)
assert_type(gmean(_py_c_1d), np.complex128)
assert_type(gmean(_i16_1d), np.float64)
assert_type(gmean(_f32_1d), np.float32)
assert_type(gmean(_f64_1d), np.float64)
assert_type(gmean(_c64_1d), np.complex64)
assert_type(gmean(_c128_1d), np.complex128)
assert_type(gmean(_py_i_2d), onp.Array1D[np.float64])
assert_type(gmean(_py_f_2d), onp.Array1D[np.float64])
assert_type(gmean(_py_c_2d), onp.Array1D[np.complex128])
assert_type(gmean(_bool_2d), onp.Array1D[np.float64])
assert_type(gmean(_f32_2d), onp.Array1D[np.float32])
assert_type(gmean(_f64_2d), onp.Array1D[np.float64])
assert_type(gmean(_c64_2d), onp.Array1D[np.complex64])
assert_type(gmean(_c128_2d), onp.Array1D[np.complex128])
assert_type(gmean(_i16_nd), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(gmean(_f32_nd), np.float32 | Any)  # pyrefly:ignore[assert-type]
assert_type(gmean(_f64_nd), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(gmean(_c64_nd), np.complex64 | Any)  # pyrefly:ignore[assert-type]
assert_type(gmean(_c128_nd), np.complex128 | Any)  # pyrefly:ignore[assert-type]
assert_type(gmean(_f64_3d, axis=(1, 2)), onp.ArrayND[np.float64] | Any)

assert_type(gmean(_py_i_1d, keepdims=True), onp.ArrayND[np.float64])
assert_type(gmean(_py_f_1d, keepdims=True), onp.ArrayND[np.float64])
assert_type(gmean(_py_c_1d, keepdims=True), onp.ArrayND[np.complex128])
assert_type(gmean(_i64_1d, keepdims=True), onp.Array1D[np.float64])
assert_type(gmean(_f32_1d, keepdims=True), onp.Array1D[np.float32])
assert_type(gmean(_f64_1d, keepdims=True), onp.Array1D[np.float64])
assert_type(gmean(_c64_1d, keepdims=True), onp.Array1D[np.complex64])
assert_type(gmean(_c128_1d, keepdims=True), onp.Array1D[np.complex128])
assert_type(gmean(_py_i_2d, keepdims=True), onp.ArrayND[np.float64])
assert_type(gmean(_py_f_2d, keepdims=True), onp.ArrayND[np.float64])
assert_type(gmean(_py_c_2d, keepdims=True), onp.ArrayND[np.complex128])
assert_type(gmean(_i64_2d, keepdims=True), onp.Array2D[np.float64])
assert_type(gmean(_f32_2d, keepdims=True), onp.Array2D[np.float32])
assert_type(gmean(_f64_2d, keepdims=True), onp.Array2D[np.float64])
assert_type(gmean(_c64_2d, keepdims=True), onp.Array2D[np.complex64])
assert_type(gmean(_c128_2d, keepdims=True), onp.Array2D[np.complex128])
assert_type(gmean(_bool_nd, keepdims=True), onp.ArrayND[np.float64])
assert_type(gmean(_f32_nd, keepdims=True), onp.ArrayND[np.float32])
assert_type(gmean(_f64_nd, axis=(1, 2), keepdims=True), onp.ArrayND[np.float64])
assert_type(gmean(_c64_nd, keepdims=True), onp.ArrayND[np.complex64])
assert_type(gmean(_c128_nd, keepdims=True), onp.ArrayND[np.complex128])

assert_type(gmean(_py_i_1d, axis=None), np.float64)
assert_type(gmean(_py_f_1d, axis=None), np.float64)
assert_type(gmean(_py_c_1d, axis=None), np.complex128)
assert_type(gmean(_i64_1d, axis=None), np.float64)
assert_type(gmean(_f32_1d, axis=None), np.float32)
assert_type(gmean(_f64_1d, axis=None), np.float64)
assert_type(gmean(_c64_1d, axis=None), np.complex64)
assert_type(gmean(_c128_1d, axis=None), np.complex128)
assert_type(gmean(_py_i_2d, axis=None), np.float64)
assert_type(gmean(_py_f_2d, axis=None), np.float64)
assert_type(gmean(_py_c_2d, axis=None), np.complex128)
assert_type(gmean(_i64_2d, axis=None), np.float64)
assert_type(gmean(_f32_2d, axis=None), np.float32)
assert_type(gmean(_f64_2d, axis=None), np.float64)
assert_type(gmean(_c64_2d, axis=None), np.complex64)
assert_type(gmean(_c128_2d, axis=None), np.complex128)
assert_type(gmean(_i16_nd, axis=None), np.float64)
assert_type(gmean(_f32_nd, axis=None), np.float32)
assert_type(gmean(_f64_nd, axis=None), np.float64)
assert_type(gmean(_c64_nd, axis=None), np.complex64)
assert_type(gmean(_c128_nd, axis=None), np.complex128)

assert_type(gmean(_py_f_1d, dtype=np.float16), np.float16)
assert_type(gmean(_f64_1d, dtype=np.float16), np.float16)
assert_type(gmean(_py_f_2d, dtype=np.float16), onp.Array1D[np.float16])
assert_type(gmean(_f64_2d, dtype=np.float16), onp.Array1D[np.float16])
assert_type(gmean(_f64_nd, dtype=np.float16), np.float16 | Any)  # pyrefly:ignore[assert-type]
assert_type(gmean(_f64_3d, axis=(1, 2), dtype=np.float16), onp.ArrayND[np.float16] | Any)

assert_type(gmean(_py_f_1d, dtype=np.float16, axis=None), np.float16)
assert_type(gmean(_f64_1d, dtype=np.float16, axis=None), np.float16)
assert_type(gmean(_py_f_2d, dtype=np.float16, axis=None), np.float16)
assert_type(gmean(_f64_2d, dtype=np.float16, axis=None), np.float16)
assert_type(gmean(_f64_nd, dtype=np.float16, axis=None), np.float16)

assert_type(gmean(_py_f_1d, dtype=np.float16, keepdims=True), onp.ArrayND[np.float16])
assert_type(gmean(_f64_1d, dtype=np.float16, keepdims=True), onp.ArrayND[np.float16])
assert_type(gmean(_py_f_2d, dtype=np.float16, keepdims=True), onp.ArrayND[np.float16])
assert_type(gmean(_f64_2d, dtype=np.float16, keepdims=True), onp.ArrayND[np.float16])
assert_type(gmean(_f64_nd, dtype=np.float16, axis=(1, 2), keepdims=True), onp.ArrayND[np.float16])
assert_type(gmean(_f64_3d, axis=(1, 2), dtype=float), Any)

assert_type(gmean(_py_f_2d, axis=(0, 1)), onp.ArrayND[np.float64] | Any)

assert_type(gmean([_f32_0d, _f32_0d]), np.float32)
assert_type(gmean([_f64_1d, _f64_1d]), onp.Array1D[np.float64])
assert_type(gmean([_f64_2d, _f64_2d]), onp.ArrayND[np.float64] | Any)
assert_type(gmean([_f32_1d, _f32_1d], axis=None), np.float32)
assert_type(gmean(xp.ones(3)), Array)
assert_type(gmean(_py_f_3d), onp.ArrayND[np.float64])
assert_type(gmean(_py_c_3d), onp.ArrayND[np.complex128])
assert_type(gmean(_i64_3d), onp.ArrayND[np.float64] | Any)

# hmean (same as above)

assert_type(hmean(_py_i_1d), np.float64)
assert_type(hmean(_py_f_1d), np.float64)
assert_type(hmean(_py_c_1d), np.complex128)
assert_type(hmean(_i16_1d), np.float64)
assert_type(hmean(_f32_1d), np.float32)
assert_type(hmean(_f64_1d), np.float64)
assert_type(hmean(_c64_1d), np.complex64)
assert_type(hmean(_c128_1d), np.complex128)
assert_type(hmean(_py_i_2d), onp.Array1D[np.float64])
assert_type(hmean(_py_f_2d), onp.Array1D[np.float64])
assert_type(hmean(_py_c_2d), onp.Array1D[np.complex128])
assert_type(hmean(_bool_2d), onp.Array1D[np.float64])
assert_type(hmean(_f32_2d), onp.Array1D[np.float32])
assert_type(hmean(_f64_2d), onp.Array1D[np.float64])
assert_type(hmean(_c64_2d), onp.Array1D[np.complex64])
assert_type(hmean(_c128_2d), onp.Array1D[np.complex128])
assert_type(hmean(_i16_nd), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(hmean(_f32_nd), np.float32 | Any)  # pyrefly:ignore[assert-type]
assert_type(hmean(_f64_nd), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(hmean(_c64_nd), np.complex64 | Any)  # pyrefly:ignore[assert-type]
assert_type(hmean(_c128_nd), np.complex128 | Any)  # pyrefly:ignore[assert-type]
assert_type(hmean(_f64_3d, axis=(1, 2)), onp.ArrayND[np.float64] | Any)

assert_type(hmean(_py_i_1d, keepdims=True), onp.ArrayND[np.float64])
assert_type(hmean(_py_f_1d, keepdims=True), onp.ArrayND[np.float64])
assert_type(hmean(_py_c_1d, keepdims=True), onp.ArrayND[np.complex128])
assert_type(hmean(_i64_1d, keepdims=True), onp.Array1D[np.float64])
assert_type(hmean(_f32_1d, keepdims=True), onp.Array1D[np.float32])
assert_type(hmean(_f64_1d, keepdims=True), onp.Array1D[np.float64])
assert_type(hmean(_c64_1d, keepdims=True), onp.Array1D[np.complex64])
assert_type(hmean(_c128_1d, keepdims=True), onp.Array1D[np.complex128])
assert_type(hmean(_py_i_2d, keepdims=True), onp.ArrayND[np.float64])
assert_type(hmean(_py_f_2d, keepdims=True), onp.ArrayND[np.float64])
assert_type(hmean(_py_c_2d, keepdims=True), onp.ArrayND[np.complex128])
assert_type(hmean(_i64_2d, keepdims=True), onp.Array2D[np.float64])
assert_type(hmean(_f32_2d, keepdims=True), onp.Array2D[np.float32])
assert_type(hmean(_f64_2d, keepdims=True), onp.Array2D[np.float64])
assert_type(hmean(_c64_2d, keepdims=True), onp.Array2D[np.complex64])
assert_type(hmean(_c128_2d, keepdims=True), onp.Array2D[np.complex128])
assert_type(hmean(_bool_nd, keepdims=True), onp.ArrayND[np.float64])
assert_type(hmean(_f32_nd, keepdims=True), onp.ArrayND[np.float32])
assert_type(hmean(_f64_nd, axis=(1, 2), keepdims=True), onp.ArrayND[np.float64])
assert_type(hmean(_c64_nd, keepdims=True), onp.ArrayND[np.complex64])
assert_type(hmean(_c128_nd, keepdims=True), onp.ArrayND[np.complex128])

assert_type(hmean(_py_i_1d, axis=None), np.float64)
assert_type(hmean(_py_f_1d, axis=None), np.float64)
assert_type(hmean(_py_c_1d, axis=None), np.complex128)
assert_type(hmean(_i64_1d, axis=None), np.float64)
assert_type(hmean(_f32_1d, axis=None), np.float32)
assert_type(hmean(_f64_1d, axis=None), np.float64)
assert_type(hmean(_c64_1d, axis=None), np.complex64)
assert_type(hmean(_c128_1d, axis=None), np.complex128)
assert_type(hmean(_py_i_2d, axis=None), np.float64)
assert_type(hmean(_py_f_2d, axis=None), np.float64)
assert_type(hmean(_py_c_2d, axis=None), np.complex128)
assert_type(hmean(_i64_2d, axis=None), np.float64)
assert_type(hmean(_f32_2d, axis=None), np.float32)
assert_type(hmean(_f64_2d, axis=None), np.float64)
assert_type(hmean(_c64_2d, axis=None), np.complex64)
assert_type(hmean(_c128_2d, axis=None), np.complex128)
assert_type(hmean(_i16_nd, axis=None), np.float64)
assert_type(hmean(_f32_nd, axis=None), np.float32)
assert_type(hmean(_f64_nd, axis=None), np.float64)
assert_type(hmean(_c64_nd, axis=None), np.complex64)
assert_type(hmean(_c128_nd, axis=None), np.complex128)

assert_type(hmean(_py_f_1d, dtype=np.float16), np.float16)
assert_type(hmean(_f64_1d, dtype=np.float16), np.float16)
assert_type(hmean(_py_f_2d, dtype=np.float16), onp.Array1D[np.float16])
assert_type(hmean(_f64_2d, dtype=np.float16), onp.Array1D[np.float16])
assert_type(hmean(_f64_nd, dtype=np.float16), np.float16 | Any)  # pyrefly:ignore[assert-type]
assert_type(hmean(_f64_3d, axis=(1, 2), dtype=np.float16), onp.ArrayND[np.float16] | Any)

assert_type(hmean(_py_f_1d, dtype=np.float16, axis=None), np.float16)
assert_type(hmean(_f64_1d, dtype=np.float16, axis=None), np.float16)
assert_type(hmean(_py_f_2d, dtype=np.float16, axis=None), np.float16)
assert_type(hmean(_f64_2d, dtype=np.float16, axis=None), np.float16)
assert_type(hmean(_f64_nd, dtype=np.float16, axis=None), np.float16)

assert_type(hmean(_py_f_1d, dtype=np.float16, keepdims=True), onp.ArrayND[np.float16])
assert_type(hmean(_f64_1d, dtype=np.float16, keepdims=True), onp.ArrayND[np.float16])
assert_type(hmean(_py_f_2d, dtype=np.float16, keepdims=True), onp.ArrayND[np.float16])
assert_type(hmean(_f64_2d, dtype=np.float16, keepdims=True), onp.ArrayND[np.float16])
assert_type(hmean(_f64_nd, dtype=np.float16, axis=(1, 2), keepdims=True), onp.ArrayND[np.float16])
assert_type(hmean(_f64_3d, axis=(1, 2), dtype=float), Any)

assert_type(hmean(_py_f_2d, axis=(0, 1)), onp.ArrayND[np.float64] | Any)

assert_type(hmean([_f32_0d, _f32_0d]), np.float32)
assert_type(hmean([_f64_1d, _f64_1d]), onp.Array1D[np.float64])
assert_type(hmean([_f64_2d, _f64_2d]), onp.ArrayND[np.float64] | Any)
assert_type(hmean([_f32_1d, _f32_1d], axis=None), np.float32)
assert_type(hmean(xp.ones(3)), Array)
assert_type(hmean(_py_f_3d), onp.ArrayND[np.float64])
assert_type(hmean(_py_c_3d), onp.ArrayND[np.complex128])
assert_type(hmean(_i64_3d), onp.ArrayND[np.float64] | Any)

# pmean (same as above)

assert_type(pmean(_py_i_1d, 2), np.float64)
assert_type(pmean(_py_f_1d, 2), np.float64)
assert_type(pmean(_py_c_1d, 2), np.complex128)
assert_type(pmean(_i16_1d, 2), np.float64)
assert_type(pmean(_f32_1d, 2), np.float32)
assert_type(pmean(_f64_1d, 2), np.float64)
assert_type(pmean(_c64_1d, 2), np.complex64)
assert_type(pmean(_c128_1d, 2), np.complex128)
assert_type(pmean(_py_i_2d, 2), onp.Array1D[np.float64])
assert_type(pmean(_py_f_2d, 2), onp.Array1D[np.float64])
assert_type(pmean(_py_c_2d, 2), onp.Array1D[np.complex128])
assert_type(pmean(_bool_2d, 2), onp.Array1D[np.float64])
assert_type(pmean(_f32_2d, 2), onp.Array1D[np.float32])
assert_type(pmean(_f64_2d, 2), onp.Array1D[np.float64])
assert_type(pmean(_c64_2d, 2), onp.Array1D[np.complex64])
assert_type(pmean(_c128_2d, 2), onp.Array1D[np.complex128])
assert_type(pmean(_i16_nd, 2), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(pmean(_f32_nd, 2), np.float32 | Any)  # pyrefly:ignore[assert-type]
assert_type(pmean(_f64_nd, 2), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(pmean(_c64_nd, 2), np.complex64 | Any)  # pyrefly:ignore[assert-type]
assert_type(pmean(_c128_nd, 2), np.complex128 | Any)  # pyrefly:ignore[assert-type]
assert_type(pmean(_f64_3d, 2, axis=(1, 2)), onp.ArrayND[np.float64] | Any)

assert_type(pmean(_py_i_1d, 2, keepdims=True), onp.ArrayND[np.float64])
assert_type(pmean(_py_f_1d, 2, keepdims=True), onp.ArrayND[np.float64])
assert_type(pmean(_py_c_1d, 2, keepdims=True), onp.ArrayND[np.complex128])
assert_type(pmean(_i64_1d, 2, keepdims=True), onp.Array1D[np.float64])
assert_type(pmean(_f32_1d, 2, keepdims=True), onp.Array1D[np.float32])
assert_type(pmean(_f64_1d, 2, keepdims=True), onp.Array1D[np.float64])
assert_type(pmean(_c64_1d, 2, keepdims=True), onp.Array1D[np.complex64])
assert_type(pmean(_c128_1d, 2, keepdims=True), onp.Array1D[np.complex128])
assert_type(pmean(_py_i_2d, 2, keepdims=True), onp.ArrayND[np.float64])
assert_type(pmean(_py_f_2d, 2, keepdims=True), onp.ArrayND[np.float64])
assert_type(pmean(_py_c_2d, 2, keepdims=True), onp.ArrayND[np.complex128])
assert_type(pmean(_i64_2d, 2, keepdims=True), onp.Array2D[np.float64])
assert_type(pmean(_f32_2d, 2, keepdims=True), onp.Array2D[np.float32])
assert_type(pmean(_f64_2d, 2, keepdims=True), onp.Array2D[np.float64])
assert_type(pmean(_c64_2d, 2, keepdims=True), onp.Array2D[np.complex64])
assert_type(pmean(_c128_2d, 2, keepdims=True), onp.Array2D[np.complex128])
assert_type(pmean(_bool_nd, 2, keepdims=True), onp.ArrayND[np.float64])
assert_type(pmean(_f32_nd, 2, keepdims=True), onp.ArrayND[np.float32])
assert_type(pmean(_f64_nd, 2, axis=(1, 2), keepdims=True), onp.ArrayND[np.float64])
assert_type(pmean(_c64_nd, 2, keepdims=True), onp.ArrayND[np.complex64])
assert_type(pmean(_c128_nd, 2, keepdims=True), onp.ArrayND[np.complex128])

assert_type(pmean(_py_i_1d, 2, axis=None), np.float64)
assert_type(pmean(_py_f_1d, 2, axis=None), np.float64)
assert_type(pmean(_py_c_1d, 2, axis=None), np.complex128)
assert_type(pmean(_i64_1d, 2, axis=None), np.float64)
assert_type(pmean(_f32_1d, 2, axis=None), np.float32)
assert_type(pmean(_f64_1d, 2, axis=None), np.float64)
assert_type(pmean(_c64_1d, 2, axis=None), np.complex64)
assert_type(pmean(_c128_1d, 2, axis=None), np.complex128)
assert_type(pmean(_py_i_2d, 2, axis=None), np.float64)
assert_type(pmean(_py_f_2d, 2, axis=None), np.float64)
assert_type(pmean(_py_c_2d, 2, axis=None), np.complex128)
assert_type(pmean(_i64_2d, 2, axis=None), np.float64)
assert_type(pmean(_f32_2d, 2, axis=None), np.float32)
assert_type(pmean(_f64_2d, 2, axis=None), np.float64)
assert_type(pmean(_c64_2d, 2, axis=None), np.complex64)
assert_type(pmean(_c128_2d, 2, axis=None), np.complex128)
assert_type(pmean(_i16_nd, 2, axis=None), np.float64)
assert_type(pmean(_f32_nd, 2, axis=None), np.float32)
assert_type(pmean(_f64_nd, 2, axis=None), np.float64)
assert_type(pmean(_c64_nd, 2, axis=None), np.complex64)
assert_type(pmean(_c128_nd, 2, axis=None), np.complex128)

assert_type(pmean(_py_f_1d, 2, dtype=np.float16), np.float16)
assert_type(pmean(_f64_1d, 2, dtype=np.float16), np.float16)
assert_type(pmean(_py_f_2d, 2, dtype=np.float16), onp.Array1D[np.float16])
assert_type(pmean(_f64_2d, 2, dtype=np.float16), onp.Array1D[np.float16])
assert_type(pmean(_f64_nd, 2, dtype=np.float16), np.float16 | Any)  # pyrefly:ignore[assert-type]
assert_type(pmean(_f64_3d, 2, axis=(1, 2), dtype=np.float16), onp.ArrayND[np.float16] | Any)

assert_type(pmean(_py_f_1d, 2, dtype=np.float16, axis=None), np.float16)
assert_type(pmean(_f64_1d, 2, dtype=np.float16, axis=None), np.float16)
assert_type(pmean(_py_f_2d, 2, dtype=np.float16, axis=None), np.float16)
assert_type(pmean(_f64_2d, 2, dtype=np.float16, axis=None), np.float16)
assert_type(pmean(_f64_nd, 2, dtype=np.float16, axis=None), np.float16)

assert_type(pmean(_py_f_1d, 2, dtype=np.float16, keepdims=True), onp.ArrayND[np.float16])
assert_type(pmean(_f64_1d, 2, dtype=np.float16, keepdims=True), onp.ArrayND[np.float16])
assert_type(pmean(_py_f_2d, 2, dtype=np.float16, keepdims=True), onp.ArrayND[np.float16])
assert_type(pmean(_f64_2d, 2, dtype=np.float16, keepdims=True), onp.ArrayND[np.float16])
assert_type(pmean(_f64_nd, 2, dtype=np.float16, axis=(1, 2), keepdims=True), onp.ArrayND[np.float16])
assert_type(pmean(_f64_3d, 2, axis=(1, 2), dtype=float), Any)

assert_type(pmean(_py_f_2d, 2, axis=(0, 1)), onp.ArrayND[np.float64] | Any)

assert_type(pmean([_f32_0d, _f32_0d], 2), np.float32)
assert_type(pmean([_f64_1d, _f64_1d], 2), onp.Array1D[np.float64])
assert_type(pmean([_f64_2d, _f64_2d], 2), onp.ArrayND[np.float64] | Any)
assert_type(pmean([_f32_1d, _f32_1d], 2, axis=None), np.float32)
assert_type(pmean(xp.ones(3), 2), Array)
assert_type(pmean(_py_f_3d, 2), onp.ArrayND[np.float64])
assert_type(pmean(_py_c_3d, 2), onp.ArrayND[np.complex128])
assert_type(pmean(_i64_3d, 2), onp.ArrayND[np.float64] | Any)

# tmean

assert_type(tmean(_py_i_1d), np.float64)
assert_type(tmean(_py_f_1d), np.float64)
assert_type(tmean(_py_c_1d), np.complex128)
assert_type(tmean(_i64_1d), np.float64)
assert_type(tmean(_f32_1d), np.float32)
assert_type(tmean(_f64_1d), np.float64)
assert_type(tmean(_c64_1d), np.complex64)
assert_type(tmean(_c128_1d), np.complex128)
assert_type(tmean(_py_i_2d), np.float64)
assert_type(tmean(_py_f_2d), np.float64)
assert_type(tmean(_py_c_2d), np.complex128)
assert_type(tmean(_i64_2d), np.float64)
assert_type(tmean(_f32_2d), np.float32)
assert_type(tmean(_f64_2d), np.float64)
assert_type(tmean(_c64_2d), np.complex64)
assert_type(tmean(_c128_2d), np.complex128)
assert_type(tmean(_i64_nd), np.float64)
assert_type(tmean(_f32_nd), np.float32)
assert_type(tmean(_f64_nd), np.float64)
assert_type(tmean(_c64_nd), np.complex64)
assert_type(tmean(_c128_nd), np.complex128)

assert_type(tmean(_py_i_1d, axis=0), np.float64)
assert_type(tmean(_py_f_1d, axis=0), np.float64)
assert_type(tmean(_py_c_1d, axis=0), np.complex128)
assert_type(tmean(_i64_1d, axis=0), np.float64)
assert_type(tmean(_f32_1d, axis=0), np.float32)
assert_type(tmean(_f64_1d, axis=0), np.float64)
assert_type(tmean(_c64_1d, axis=0), np.complex64)
assert_type(tmean(_c128_1d, axis=0), np.complex128)
assert_type(tmean(_py_i_2d, axis=0), onp.Array1D[np.float64])
assert_type(tmean(_py_f_2d, axis=0), onp.Array1D[np.float64])
assert_type(tmean(_py_c_2d, axis=0), onp.Array1D[np.complex128])
assert_type(tmean(_i64_2d, axis=0), onp.Array1D[np.float64])
assert_type(tmean(_f32_2d, axis=0), onp.Array1D[np.float32])
assert_type(tmean(_f64_2d, axis=0), onp.Array1D[np.float64])
assert_type(tmean(_c64_2d, axis=0), onp.Array1D[np.complex64])
assert_type(tmean(_c128_2d, axis=0), onp.Array1D[np.complex128])
assert_type(tmean(_i64_nd, axis=0), onp.ArrayND[np.float64] | Any)  # pyrefly:ignore[assert-type]
assert_type(tmean(_f32_nd, axis=0), onp.ArrayND[np.float32] | Any)  # pyrefly:ignore[assert-type]
assert_type(tmean(_f64_nd, axis=0), onp.ArrayND[np.float64] | Any)  # pyrefly:ignore[assert-type]
assert_type(tmean(_c64_nd, axis=0), onp.ArrayND[np.complex64] | Any)  # pyrefly:ignore[assert-type]
assert_type(tmean(_c128_nd, axis=0), onp.ArrayND[np.complex128] | Any)  # pyrefly:ignore[assert-type]

assert_type(tmean(_py_i_1d, keepdims=True), onp.ArrayND[np.float64])
assert_type(tmean(_py_f_1d, keepdims=True), onp.ArrayND[np.float64])
assert_type(tmean(_py_c_1d, keepdims=True), onp.ArrayND[np.complex128])
assert_type(tmean(_i64_1d, keepdims=True), onp.Array1D[np.float64])
assert_type(tmean(_f32_1d, keepdims=True), onp.Array1D[np.float32])
assert_type(tmean(_f64_1d, keepdims=True), onp.Array1D[np.float64])
assert_type(tmean(_c64_1d, keepdims=True), onp.Array1D[np.complex64])
assert_type(tmean(_c128_1d, keepdims=True), onp.Array1D[np.complex128])
assert_type(tmean(_py_i_2d, keepdims=True), onp.ArrayND[np.float64])
assert_type(tmean(_py_f_2d, keepdims=True), onp.ArrayND[np.float64])
assert_type(tmean(_py_c_2d, keepdims=True), onp.ArrayND[np.complex128])
assert_type(tmean(_i64_2d, keepdims=True), onp.Array2D[np.float64])
assert_type(tmean(_f32_2d, keepdims=True), onp.Array2D[np.float32])
assert_type(tmean(_f64_2d, keepdims=True), onp.Array2D[np.float64])
assert_type(tmean(_c64_2d, keepdims=True), onp.Array2D[np.complex64])
assert_type(tmean(_c128_2d, keepdims=True), onp.Array2D[np.complex128])
assert_type(tmean(_i64_nd, keepdims=True), onp.ArrayND[np.float64])
assert_type(tmean(_f32_nd, keepdims=True), onp.ArrayND[np.float32])
assert_type(tmean(_f64_nd, axis=(1, 2), keepdims=True), onp.ArrayND[np.float64])
assert_type(tmean(_c64_nd, keepdims=True), onp.ArrayND[np.complex64])
assert_type(tmean(_c128_nd, keepdims=True), onp.ArrayND[np.complex128])

assert_type(tmean(_f32_3d, axis=0), onp.ArrayND[np.float32] | Any)
assert_type(tmean(_i16_3d, axis=0), onp.ArrayND[np.float64] | Any)
assert_type(tmean(_py_f_3d, axis=0), onp.ArrayND[np.float64] | Any)
assert_type(tmean(_py_f_2d, axis=(0, 1)), onp.ArrayND[np.float64] | Any)

assert_type(tmean(_i64_1d, (3, None)), np.float64)
assert_type(tmean(_c128_1d, (None, 17)), np.complex128)

assert_type(tmean([_f32_1d, _f32_1d], axis=None), np.float32)
assert_type(tmean([_f64_2d, _f64_2d], axis=0), onp.ArrayND[np.float64] | Any)
assert_type(tmean(_f64_1d, [0, 10]), np.float64)
assert_type(tmean(xp.ones(3)), Array)

# tvar

assert_type(tvar(_py_i_1d), np.float64)
assert_type(tvar(_py_f_1d), np.float64)
assert_type(tvar(_py_c_1d), np.complex128)
assert_type(tvar(_i64_1d), np.float64)
assert_type(tvar(_f32_1d), np.float32)
assert_type(tvar(_f64_1d), np.float64)
assert_type(tvar(_c64_1d), np.complex64)
assert_type(tvar(_c128_1d), np.complex128)
assert_type(tvar(_py_i_2d), onp.Array1D[np.float64])
assert_type(tvar(_py_f_2d), onp.Array1D[np.float64])
assert_type(tvar(_py_c_2d), onp.Array1D[np.complex128])
assert_type(tvar(_i64_2d), onp.Array1D[np.float64])
assert_type(tvar(_f32_2d), onp.Array1D[np.float32])
assert_type(tvar(_f64_2d), onp.Array1D[np.float64])
assert_type(tvar(_c64_2d), onp.Array1D[np.complex64])
assert_type(tvar(_c128_2d), onp.Array1D[np.complex128])
assert_type(tvar(_i64_nd), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(tvar(_f32_nd), np.float32 | Any)  # pyrefly:ignore[assert-type]
assert_type(tvar(_f64_nd), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(tvar(_c64_nd), np.complex64 | Any)  # pyrefly:ignore[assert-type]
assert_type(tvar(_c128_nd), np.complex128 | Any)  # pyrefly:ignore[assert-type]

assert_type(tvar(_py_i_1d, keepdims=True), onp.ArrayND[np.float64])
assert_type(tvar(_py_f_1d, keepdims=True), onp.ArrayND[np.float64])
assert_type(tvar(_py_c_1d, keepdims=True), onp.ArrayND[np.complex128])
assert_type(tvar(_i64_1d, keepdims=True), onp.Array1D[np.float64])
assert_type(tvar(_f32_1d, keepdims=True), onp.Array1D[np.float32])
assert_type(tvar(_f64_1d, keepdims=True), onp.Array1D[np.float64])
assert_type(tvar(_c64_1d, keepdims=True), onp.Array1D[np.complex64])
assert_type(tvar(_c128_1d, keepdims=True), onp.Array1D[np.complex128])
assert_type(tvar(_py_i_2d, keepdims=True), onp.ArrayND[np.float64])
assert_type(tvar(_py_f_2d, keepdims=True), onp.ArrayND[np.float64])
assert_type(tvar(_py_c_2d, keepdims=True), onp.ArrayND[np.complex128])
assert_type(tvar(_i64_2d, keepdims=True), onp.Array2D[np.float64])
assert_type(tvar(_f32_2d, keepdims=True), onp.Array2D[np.float32])
assert_type(tvar(_f64_2d, keepdims=True), onp.Array2D[np.float64])
assert_type(tvar(_c64_2d, keepdims=True), onp.Array2D[np.complex64])
assert_type(tvar(_c128_2d, keepdims=True), onp.Array2D[np.complex128])
assert_type(tvar(_i64_nd, keepdims=True), onp.ArrayND[np.float64])
assert_type(tvar(_f32_nd, keepdims=True), onp.ArrayND[np.float32])
assert_type(tvar(_f64_nd, axis=(1, 2), keepdims=True), onp.ArrayND[np.float64])
assert_type(tvar(_c64_nd, keepdims=True), onp.ArrayND[np.complex64])
assert_type(tvar(_c128_nd, keepdims=True), onp.ArrayND[np.complex128])
assert_type(tvar(_f64_2d, axis=None, keepdims=True), onp.Array2D[np.float64])

assert_type(tvar(_py_i_1d, axis=None), np.float64)
assert_type(tvar(_py_f_1d, axis=None), np.float64)
assert_type(tvar(_py_c_1d, axis=None), np.complex128)
assert_type(tvar(_i64_1d, axis=None), np.float64)
assert_type(tvar(_f32_1d, axis=None), np.float32)
assert_type(tvar(_f64_1d, axis=None), np.float64)
assert_type(tvar(_c64_1d, axis=None), np.complex64)
assert_type(tvar(_c128_1d, axis=None), np.complex128)
assert_type(tvar(_py_i_2d, axis=None), np.float64)
assert_type(tvar(_py_f_2d, axis=None), np.float64)
assert_type(tvar(_py_c_2d, axis=None), np.complex128)
assert_type(tvar(_i64_2d, axis=None), np.float64)
assert_type(tvar(_f32_2d, axis=None), np.float32)
assert_type(tvar(_f64_2d, axis=None), np.float64)
assert_type(tvar(_c64_2d, axis=None), np.complex64)
assert_type(tvar(_c128_2d, axis=None), np.complex128)
assert_type(tvar(_i64_nd, axis=None), np.float64)
assert_type(tvar(_f32_nd, axis=None), np.float32)
assert_type(tvar(_f64_nd, axis=None), np.float64)
assert_type(tvar(_c64_nd, axis=None), np.complex64)
assert_type(tvar(_c128_nd, axis=None), np.complex128)

assert_type(tvar(_f32_3d), onp.ArrayND[np.float32] | Any)
assert_type(tvar(_i16_3d), onp.ArrayND[np.float64] | Any)
assert_type(tvar(_py_f_3d), onp.ArrayND[np.float64] | Any)

assert_type(tvar(_i64_1d, (3, None)), np.float64)
assert_type(tvar(_c128_1d, (None, 17)), np.complex128)

assert_type(tvar([_f32_1d, _f32_1d], axis=None), np.float32)
assert_type(tvar([_f64_2d, _f64_2d]), onp.ArrayND[np.float64] | Any)
assert_type(tvar(xp.ones(3)), Array)

# tstd (same as above)

assert_type(tstd(_py_i_1d), np.float64)
assert_type(tstd(_py_f_1d), np.float64)
assert_type(tstd(_py_c_1d), np.complex128)
assert_type(tstd(_i64_1d), np.float64)
assert_type(tstd(_f32_1d), np.float32)
assert_type(tstd(_f64_1d), np.float64)
assert_type(tstd(_c64_1d), np.complex64)
assert_type(tstd(_c128_1d), np.complex128)
assert_type(tstd(_py_i_2d), onp.Array1D[np.float64])
assert_type(tstd(_py_f_2d), onp.Array1D[np.float64])
assert_type(tstd(_py_c_2d), onp.Array1D[np.complex128])
assert_type(tstd(_i64_2d), onp.Array1D[np.float64])
assert_type(tstd(_f32_2d), onp.Array1D[np.float32])
assert_type(tstd(_f64_2d), onp.Array1D[np.float64])
assert_type(tstd(_c64_2d), onp.Array1D[np.complex64])
assert_type(tstd(_c128_2d), onp.Array1D[np.complex128])
assert_type(tstd(_i64_nd), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(tstd(_f32_nd), np.float32 | Any)  # pyrefly:ignore[assert-type]
assert_type(tstd(_f64_nd), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(tstd(_c64_nd), np.complex64 | Any)  # pyrefly:ignore[assert-type]
assert_type(tstd(_c128_nd), np.complex128 | Any)  # pyrefly:ignore[assert-type]

assert_type(tstd(_py_i_1d, keepdims=True), onp.ArrayND[np.float64])
assert_type(tstd(_py_f_1d, keepdims=True), onp.ArrayND[np.float64])
assert_type(tstd(_py_c_1d, keepdims=True), onp.ArrayND[np.complex128])
assert_type(tstd(_i64_1d, keepdims=True), onp.Array1D[np.float64])
assert_type(tstd(_f32_1d, keepdims=True), onp.Array1D[np.float32])
assert_type(tstd(_f64_1d, keepdims=True), onp.Array1D[np.float64])
assert_type(tstd(_c64_1d, keepdims=True), onp.Array1D[np.complex64])
assert_type(tstd(_c128_1d, keepdims=True), onp.Array1D[np.complex128])
assert_type(tstd(_py_i_2d, keepdims=True), onp.ArrayND[np.float64])
assert_type(tstd(_py_f_2d, keepdims=True), onp.ArrayND[np.float64])
assert_type(tstd(_py_c_2d, keepdims=True), onp.ArrayND[np.complex128])
assert_type(tstd(_i64_2d, keepdims=True), onp.Array2D[np.float64])
assert_type(tstd(_f32_2d, keepdims=True), onp.Array2D[np.float32])
assert_type(tstd(_f64_2d, keepdims=True), onp.Array2D[np.float64])
assert_type(tstd(_c64_2d, keepdims=True), onp.Array2D[np.complex64])
assert_type(tstd(_c128_2d, keepdims=True), onp.Array2D[np.complex128])
assert_type(tstd(_i64_nd, keepdims=True), onp.ArrayND[np.float64])
assert_type(tstd(_f32_nd, keepdims=True), onp.ArrayND[np.float32])
assert_type(tstd(_f64_nd, keepdims=True), onp.ArrayND[np.float64])
assert_type(tstd(_c64_nd, keepdims=True), onp.ArrayND[np.complex64])
assert_type(tstd(_c128_nd, keepdims=True), onp.ArrayND[np.complex128])
assert_type(tstd(_f64_2d, axis=None, keepdims=True), onp.Array2D[np.float64])

assert_type(tstd(_py_i_1d, axis=None), np.float64)
assert_type(tstd(_py_f_1d, axis=None), np.float64)
assert_type(tstd(_py_c_1d, axis=None), np.complex128)
assert_type(tstd(_i64_1d, axis=None), np.float64)
assert_type(tstd(_f32_1d, axis=None), np.float32)
assert_type(tstd(_f64_1d, axis=None), np.float64)
assert_type(tstd(_c64_1d, axis=None), np.complex64)
assert_type(tstd(_c128_1d, axis=None), np.complex128)
assert_type(tstd(_py_i_2d, axis=None), np.float64)
assert_type(tstd(_py_f_2d, axis=None), np.float64)
assert_type(tstd(_py_c_2d, axis=None), np.complex128)
assert_type(tstd(_i64_2d, axis=None), np.float64)
assert_type(tstd(_f32_2d, axis=None), np.float32)
assert_type(tstd(_f64_2d, axis=None), np.float64)
assert_type(tstd(_c64_2d, axis=None), np.complex64)
assert_type(tstd(_c128_2d, axis=None), np.complex128)
assert_type(tstd(_i64_nd, axis=None), np.float64)
assert_type(tstd(_f32_nd, axis=None), np.float32)
assert_type(tstd(_f64_nd, axis=None), np.float64)
assert_type(tstd(_c64_nd, axis=None), np.complex64)
assert_type(tstd(_c128_nd, axis=None), np.complex128)
assert_type(tstd(xp.ones(3)), Array)

# tsem (same as above)

assert_type(tsem(_py_i_1d), np.float64)
assert_type(tsem(_py_f_1d), np.float64)
assert_type(tsem(_py_c_1d), np.complex128)
assert_type(tsem(_i64_1d), np.float64)
assert_type(tsem(_f32_1d), np.float32)
assert_type(tsem(_f64_1d), np.float64)
assert_type(tsem(_c64_1d), np.complex64)
assert_type(tsem(_c128_1d), np.complex128)
assert_type(tsem(_py_i_2d), onp.Array1D[np.float64])
assert_type(tsem(_py_f_2d), onp.Array1D[np.float64])
assert_type(tsem(_py_c_2d), onp.Array1D[np.complex128])
assert_type(tsem(_i64_2d), onp.Array1D[np.float64])
assert_type(tsem(_f32_2d), onp.Array1D[np.float32])
assert_type(tsem(_f64_2d), onp.Array1D[np.float64])
assert_type(tsem(_c64_2d), onp.Array1D[np.complex64])
assert_type(tsem(_c128_2d), onp.Array1D[np.complex128])
assert_type(tsem(_i64_nd), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(tsem(_f32_nd), np.float32 | Any)  # pyrefly:ignore[assert-type]
assert_type(tsem(_f64_nd), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(tsem(_c64_nd), np.complex64 | Any)  # pyrefly:ignore[assert-type]
assert_type(tsem(_c128_nd), np.complex128 | Any)  # pyrefly:ignore[assert-type]

assert_type(tsem(_py_i_1d, keepdims=True), onp.ArrayND[np.float64])
assert_type(tsem(_py_f_1d, keepdims=True), onp.ArrayND[np.float64])
assert_type(tsem(_py_c_1d, keepdims=True), onp.ArrayND[np.complex128])
assert_type(tsem(_i64_1d, keepdims=True), onp.Array1D[np.float64])
assert_type(tsem(_f32_1d, keepdims=True), onp.Array1D[np.float32])
assert_type(tsem(_f64_1d, keepdims=True), onp.Array1D[np.float64])
assert_type(tsem(_c64_1d, keepdims=True), onp.Array1D[np.complex64])
assert_type(tsem(_c128_1d, keepdims=True), onp.Array1D[np.complex128])
assert_type(tsem(_py_i_2d, keepdims=True), onp.ArrayND[np.float64])
assert_type(tsem(_py_f_2d, keepdims=True), onp.ArrayND[np.float64])
assert_type(tsem(_py_c_2d, keepdims=True), onp.ArrayND[np.complex128])
assert_type(tsem(_i64_2d, keepdims=True), onp.Array2D[np.float64])
assert_type(tsem(_f32_2d, keepdims=True), onp.Array2D[np.float32])
assert_type(tsem(_f64_2d, keepdims=True), onp.Array2D[np.float64])
assert_type(tsem(_c64_2d, keepdims=True), onp.Array2D[np.complex64])
assert_type(tsem(_c128_2d, keepdims=True), onp.Array2D[np.complex128])
assert_type(tsem(_i64_nd, keepdims=True), onp.ArrayND[np.float64])
assert_type(tsem(_f32_nd, keepdims=True), onp.ArrayND[np.float32])
assert_type(tsem(_f64_nd, keepdims=True), onp.ArrayND[np.float64])
assert_type(tsem(_c64_nd, keepdims=True), onp.ArrayND[np.complex64])
assert_type(tsem(_c128_nd, keepdims=True), onp.ArrayND[np.complex128])
assert_type(tsem(_f64_2d, axis=None, keepdims=True), onp.Array2D[np.float64])

assert_type(tsem(_py_i_1d, axis=None), np.float64)
assert_type(tsem(_py_f_1d, axis=None), np.float64)
assert_type(tsem(_py_c_1d, axis=None), np.complex128)
assert_type(tsem(_i64_1d, axis=None), np.float64)
assert_type(tsem(_f32_1d, axis=None), np.float32)
assert_type(tsem(_f64_1d, axis=None), np.float64)
assert_type(tsem(_c64_1d, axis=None), np.complex64)
assert_type(tsem(_c128_1d, axis=None), np.complex128)
assert_type(tsem(_py_i_2d, axis=None), np.float64)
assert_type(tsem(_py_f_2d, axis=None), np.float64)
assert_type(tsem(_py_c_2d, axis=None), np.complex128)
assert_type(tsem(_i64_2d, axis=None), np.float64)
assert_type(tsem(_f32_2d, axis=None), np.float32)
assert_type(tsem(_f64_2d, axis=None), np.float64)
assert_type(tsem(_c64_2d, axis=None), np.complex64)
assert_type(tsem(_c128_2d, axis=None), np.complex128)
assert_type(tsem(_i64_nd, axis=None), np.float64)
assert_type(tsem(_f32_nd, axis=None), np.float32)
assert_type(tsem(_f64_nd, axis=None), np.float64)
assert_type(tsem(_c64_nd, axis=None), np.complex64)
assert_type(tsem(_c128_nd, axis=None), np.complex128)

assert_type(tsem(_c128_nd, [0, 10], axis=None), np.complex128)
assert_type(tsem(xp.ones(3)), Array)

# tmin (same as above)

assert_type(tmin(1), np.int_)
assert_type(tmin(1.5), np.float64)
assert_type(tmin(1j), np.complex128)
assert_type(tmin(_i64_0d), np.int64)
assert_type(tmin(_f32_0d), np.float32)
assert_type(tmin(_py_i_1d), np.int_)
assert_type(tmin(_py_f_1d), np.float64)
assert_type(tmin(_py_c_1d), np.complex128)
assert_type(tmin(_i64_1d), np.int64)
assert_type(tmin(_f32_1d), np.float32)
assert_type(tmin(_f64_1d), np.float64)
assert_type(tmin(_c64_1d), np.complex64)
assert_type(tmin(_c128_1d), np.complex128)
assert_type(tmin(_py_i_2d), onp.Array1D[np.int_])
assert_type(tmin(_py_f_2d), onp.Array1D[np.float64])
assert_type(tmin(_py_c_2d), onp.Array1D[np.complex128])
assert_type(tmin(_i64_2d), onp.Array1D[np.int64])
assert_type(tmin(_f32_2d), onp.Array1D[np.float32])
assert_type(tmin(_f64_2d), onp.Array1D[np.float64])
assert_type(tmin(_c64_2d), onp.Array1D[np.complex64])
assert_type(tmin(_c128_2d), onp.Array1D[np.complex128])
assert_type(tmin(_i64_nd), np.int64 | Any)  # pyrefly:ignore[assert-type]
assert_type(tmin(_f32_nd), np.float32 | Any)  # pyrefly:ignore[assert-type]
assert_type(tmin(_f64_nd), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(tmin(_c64_nd), np.complex64 | Any)  # pyrefly:ignore[assert-type]
assert_type(tmin(_c128_nd), np.complex128 | Any)  # pyrefly:ignore[assert-type]

assert_type(tmin(_py_i_1d, keepdims=True), onp.ArrayND[np.int_])
assert_type(tmin(_py_f_1d, keepdims=True), onp.ArrayND[np.float64])
assert_type(tmin(_py_c_1d, keepdims=True), onp.ArrayND[np.complex128])
assert_type(tmin(_i64_1d, keepdims=True), onp.Array1D[np.int64])
assert_type(tmin(_f32_1d, keepdims=True), onp.Array1D[np.float32])
assert_type(tmin(_f64_1d, keepdims=True), onp.Array1D[np.float64])
assert_type(tmin(_c64_1d, keepdims=True), onp.Array1D[np.complex64])
assert_type(tmin(_c128_1d, keepdims=True), onp.Array1D[np.complex128])
assert_type(tmin(_py_i_2d, keepdims=True), onp.ArrayND[np.int_])
assert_type(tmin(_py_f_2d, keepdims=True), onp.ArrayND[np.float64])
assert_type(tmin(_py_c_2d, keepdims=True), onp.ArrayND[np.complex128])
assert_type(tmin(_i64_2d, keepdims=True), onp.Array2D[np.int64])
assert_type(tmin(_f32_2d, keepdims=True), onp.Array2D[np.float32])
assert_type(tmin(_f64_2d, keepdims=True), onp.Array2D[np.float64])
assert_type(tmin(_c64_2d, keepdims=True), onp.Array2D[np.complex64])
assert_type(tmin(_c128_2d, keepdims=True), onp.Array2D[np.complex128])
assert_type(tmin(_i64_nd, keepdims=True), onp.ArrayND[np.int64])
assert_type(tmin(_f32_nd, keepdims=True), onp.ArrayND[np.float32])
assert_type(tmin(_f64_nd, axis=(1, 2), keepdims=True), onp.ArrayND[np.float64])
assert_type(tmin(_c64_nd, keepdims=True), onp.ArrayND[np.complex64])
assert_type(tmin(_c128_nd, keepdims=True), onp.ArrayND[np.complex128])
assert_type(tmin(_f64_2d, axis=None, keepdims=True), onp.Array2D[np.float64])

assert_type(tmin(_py_i_1d, axis=None), np.int_)
assert_type(tmin(_py_f_1d, axis=None), np.float64)
assert_type(tmin(_py_c_1d, axis=None), np.complex128)
assert_type(tmin(_i64_1d, axis=None), np.int64)
assert_type(tmin(_f32_1d, axis=None), np.float32)
assert_type(tmin(_f64_1d, axis=None), np.float64)
assert_type(tmin(_c64_1d, axis=None), np.complex64)
assert_type(tmin(_c128_1d, axis=None), np.complex128)
assert_type(tmin(_py_i_2d, axis=None), np.int_)
assert_type(tmin(_py_f_2d, axis=None), np.float64)
assert_type(tmin(_py_c_2d, axis=None), np.complex128)
assert_type(tmin(_i64_2d, axis=None), np.int64)
assert_type(tmin(_f32_2d, axis=None), np.float32)
assert_type(tmin(_f64_2d, axis=None), np.float64)
assert_type(tmin(_c64_2d, axis=None), np.complex64)
assert_type(tmin(_c128_2d, axis=None), np.complex128)
assert_type(tmin(_i64_nd, axis=None), np.int64)
assert_type(tmin(_f32_nd, axis=None), np.float32)
assert_type(tmin(_f64_nd, axis=None), np.float64)
assert_type(tmin(_c64_nd, axis=None), np.complex64)
assert_type(tmin(_c128_nd, axis=None), np.complex128)

assert_type(tmin(_f64_3d), onp.ArrayND[np.float64] | Any)
assert_type(tmin(_py_f_3d), onp.ArrayND[np.float64 | Any] | Any)

assert_type(tmin(_py_i_tuple), np.int_)
assert_type(tmin([_py_i_tuple, _py_i_tuple]), onp.Array1D[np.int_])
assert_type(tmin([_py_i_tuple, _py_i_tuple], axis=None), np.int_)

assert_type(tmin([1, 2.5]), np.float64)
assert_type(tmin((_f64_0d, 2.5)), np.float64)
assert_type(tmin([1, 2.5], axis=None), np.float64)
assert_type(tmin([[1, 2.5], [3, 4.5]]), onp.Array1D[np.float64])

assert_type(tmin([_f32_1d, _f32_1d], axis=None), np.float32)
assert_type(tmin([_f64_2d, _f64_2d]), onp.ArrayND[np.float64] | Any)
assert_type(tmin(xp.ones(3)), Array)

# tmax (same as above)

assert_type(tmax(1), np.int_)
assert_type(tmax(1.5), np.float64)
assert_type(tmax(1j), np.complex128)
assert_type(tmax(_i64_0d), np.int64)
assert_type(tmax(_f32_0d), np.float32)
assert_type(tmax(_py_i_1d), np.int_)
assert_type(tmax(_py_f_1d), np.float64)
assert_type(tmax(_py_c_1d), np.complex128)
assert_type(tmax(_i64_1d), np.int64)
assert_type(tmax(_f32_1d), np.float32)
assert_type(tmax(_f64_1d), np.float64)
assert_type(tmax(_c64_1d), np.complex64)
assert_type(tmax(_c128_1d), np.complex128)
assert_type(tmax(_py_i_2d), onp.Array1D[np.int_])
assert_type(tmax(_py_f_2d), onp.Array1D[np.float64])
assert_type(tmax(_py_c_2d), onp.Array1D[np.complex128])
assert_type(tmax(_i64_2d), onp.Array1D[np.int64])
assert_type(tmax(_f32_2d), onp.Array1D[np.float32])
assert_type(tmax(_f64_2d), onp.Array1D[np.float64])
assert_type(tmax(_c64_2d), onp.Array1D[np.complex64])
assert_type(tmax(_c128_2d), onp.Array1D[np.complex128])
assert_type(tmax(_i64_nd), np.int64 | Any)  # pyrefly:ignore[assert-type]
assert_type(tmax(_f32_nd), np.float32 | Any)  # pyrefly:ignore[assert-type]
assert_type(tmax(_f64_nd), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(tmax(_c64_nd), np.complex64 | Any)  # pyrefly:ignore[assert-type]
assert_type(tmax(_c128_nd), np.complex128 | Any)  # pyrefly:ignore[assert-type]

assert_type(tmax(_py_i_1d, keepdims=True), onp.ArrayND[np.int_])
assert_type(tmax(_py_f_1d, keepdims=True), onp.ArrayND[np.float64])
assert_type(tmax(_py_c_1d, keepdims=True), onp.ArrayND[np.complex128])
assert_type(tmax(_i64_1d, keepdims=True), onp.Array1D[np.int64])
assert_type(tmax(_f32_1d, keepdims=True), onp.Array1D[np.float32])
assert_type(tmax(_f64_1d, keepdims=True), onp.Array1D[np.float64])
assert_type(tmax(_c64_1d, keepdims=True), onp.Array1D[np.complex64])
assert_type(tmax(_c128_1d, keepdims=True), onp.Array1D[np.complex128])
assert_type(tmax(_py_i_2d, keepdims=True), onp.ArrayND[np.int_])
assert_type(tmax(_py_f_2d, keepdims=True), onp.ArrayND[np.float64])
assert_type(tmax(_py_c_2d, keepdims=True), onp.ArrayND[np.complex128])
assert_type(tmax(_i64_2d, keepdims=True), onp.Array2D[np.int64])
assert_type(tmax(_f32_2d, keepdims=True), onp.Array2D[np.float32])
assert_type(tmax(_f64_2d, keepdims=True), onp.Array2D[np.float64])
assert_type(tmax(_c64_2d, keepdims=True), onp.Array2D[np.complex64])
assert_type(tmax(_c128_2d, keepdims=True), onp.Array2D[np.complex128])
assert_type(tmax(_i64_nd, keepdims=True), onp.ArrayND[np.int64])
assert_type(tmax(_f32_nd, keepdims=True), onp.ArrayND[np.float32])
assert_type(tmax(_f64_nd, axis=(1, 2), keepdims=True), onp.ArrayND[np.float64])
assert_type(tmax(_c64_nd, keepdims=True), onp.ArrayND[np.complex64])
assert_type(tmax(_c128_nd, keepdims=True), onp.ArrayND[np.complex128])
assert_type(tmax(_f64_2d, axis=None, keepdims=True), onp.Array2D[np.float64])

assert_type(tmax(_py_i_1d, axis=None), np.int_)
assert_type(tmax(_py_f_1d, axis=None), np.float64)
assert_type(tmax(_py_c_1d, axis=None), np.complex128)
assert_type(tmax(_i64_1d, axis=None), np.int64)
assert_type(tmax(_f32_1d, axis=None), np.float32)
assert_type(tmax(_f64_1d, axis=None), np.float64)
assert_type(tmax(_c64_1d, axis=None), np.complex64)
assert_type(tmax(_c128_1d, axis=None), np.complex128)
assert_type(tmax(_py_i_2d, axis=None), np.int_)
assert_type(tmax(_py_f_2d, axis=None), np.float64)
assert_type(tmax(_py_c_2d, axis=None), np.complex128)
assert_type(tmax(_i64_2d, axis=None), np.int64)
assert_type(tmax(_f32_2d, axis=None), np.float32)
assert_type(tmax(_f64_2d, axis=None), np.float64)
assert_type(tmax(_c64_2d, axis=None), np.complex64)
assert_type(tmax(_c128_2d, axis=None), np.complex128)
assert_type(tmax(_i64_nd, axis=None), np.int64)
assert_type(tmax(_f32_nd, axis=None), np.float32)
assert_type(tmax(_f64_nd, axis=None), np.float64)
assert_type(tmax(_c64_nd, axis=None), np.complex64)
assert_type(tmax(_c128_nd, axis=None), np.complex128)

assert_type(tmax(_f64_3d), onp.ArrayND[np.float64] | Any)
assert_type(tmax(_py_f_3d), onp.ArrayND[np.float64 | Any] | Any)

assert_type(tmax(_py_i_tuple), np.int_)
assert_type(tmax([_py_i_tuple, _py_i_tuple]), onp.Array1D[np.int_])
assert_type(tmax([_py_i_tuple, _py_i_tuple], axis=None), np.int_)

assert_type(tmax([1, 2.5]), np.float64)
assert_type(tmax((_f64_0d, 2.5)), np.float64)
assert_type(tmax([1, 2.5], axis=None), np.float64)
assert_type(tmax([[1, 2.5], [3, 4.5]]), onp.Array1D[np.float64])

assert_type(tmax([_f32_1d, _f32_1d], axis=None), np.float32)
assert_type(tmax([_f64_2d, _f64_2d]), onp.ArrayND[np.float64] | Any)
assert_type(tmax(xp.ones(3)), Array)

# gstd

assert_type(gstd(_f64_1d), np.float64)
assert_type(gstd(_f32_nd, axis=None), np.float32)
assert_type(gstd(_f64_nd, axis=(1, 2), keepdims=True), onp.ArrayND[np.float64])
assert_type(gstd(_f64_nd), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(gstd(_f64_3d, axis=(1, 2)), onp.ArrayND[np.float64] | Any)
assert_type(gstd(_py_f_1d), np.float64)
assert_type(gstd(_f32_2d), onp.Array1D[np.float32])
assert_type(gstd(_py_f_2d), onp.Array1D[np.float64])
assert_type(gstd(xp.ones(3)), Array)
assert_type(gstd(_i64_2d, axis=None), np.float64)

# describe

assert_type(describe(1.5), DescribeResult[Any, Any])
assert_type(describe(_py_i_1d), DescribeResult[np.int_, np.float64])
assert_type(describe(_py_f_1d), DescribeResult[np.float64, np.float64])
assert_type(describe(_i64_1d), DescribeResult[np.int64, np.float64])
assert_type(describe(_f32_1d), DescribeResult[np.float32, np.float32])
assert_type(describe(_f64_1d), DescribeResult[np.float64, np.float64])
assert_type(describe(_f64_2d), DescribeResult[onp.Array1D[np.float64], onp.Array1D[np.float64]])
assert_type(describe(_i64_nd), DescribeResult[np.int64 | Any, np.float64 | Any])  # pyrefly:ignore[assert-type]
assert_type(describe(_f64_nd), DescribeResult[np.float64 | Any, np.float64 | Any])  # pyrefly:ignore[assert-type]

assert_type(describe(_py_i_1d, axis=None), DescribeResult[np.int_, np.float64])
assert_type(describe(_py_f_1d, axis=None), DescribeResult[np.float64, np.float64])
assert_type(describe(_i64_1d, axis=None), DescribeResult[np.int64, np.float64])
assert_type(describe(_f32_1d, axis=None), DescribeResult[np.float32, np.float32])
assert_type(describe(_f64_1d, axis=None), DescribeResult[np.float64, np.float64])
assert_type(describe(_f64_2d, axis=None), DescribeResult[np.float64, np.float64])

assert_type(describe(_f64_2d, nan_policy="omit").nobs, np.int64 | Any)
assert_type(describe(xp.ones(3)), DescribeResult[Array, Array])
assert_type(describe(_py_i_2d), DescribeResult[onp.Array1D[np.int_], onp.Array1D[np.float64]])
assert_type(describe(_py_i_2d, axis=None), DescribeResult[np.int_, np.float64])
assert_type(describe(_py_f_2d), DescribeResult[onp.Array1D[np.float64], onp.Array1D[np.float64]])
assert_type(describe(_py_f_2d, axis=None), DescribeResult[np.float64, np.float64])
assert_type(describe(_i64_2d), DescribeResult[onp.Array1D[np.int64], onp.Array1D[np.float64]])

# skewtest

assert_type(skewtest(_py_f_1d), SkewtestResult[np.float64])
assert_type(skewtest(_i64_1d), SkewtestResult[np.float64])
assert_type(skewtest(_f32_1d), SkewtestResult[np.float32])
assert_type(skewtest(_f64_1d), SkewtestResult[np.float64])
assert_type(skewtest(_py_f_2d), SkewtestResult[onp.Array1D[np.float64]])
assert_type(skewtest(_i64_2d), SkewtestResult[onp.Array1D[np.float64]])
assert_type(skewtest(_f32_2d), SkewtestResult[onp.Array1D[np.float32]])
assert_type(skewtest(_f64_2d), SkewtestResult[onp.Array1D[np.float64]])
assert_type(skewtest(_i64_nd), SkewtestResult[np.float64 | Any])  # pyrefly:ignore[assert-type]
assert_type(skewtest(_f32_nd), SkewtestResult[np.float32 | Any])  # pyrefly:ignore[assert-type]
assert_type(skewtest(_f64_nd), SkewtestResult[np.float64 | Any])  # pyrefly:ignore[assert-type]
assert_type(skewtest(_f64_3d, axis=(1, 2)), SkewtestResult[onp.ArrayND[np.float64] | Any])

assert_type(skewtest(_py_f_1d, axis=None), SkewtestResult[np.float64])
assert_type(skewtest(_i64_1d, axis=None), SkewtestResult[np.float64])
assert_type(skewtest(_f32_1d, axis=None), SkewtestResult[np.float32])
assert_type(skewtest(_f64_1d, axis=None), SkewtestResult[np.float64])
assert_type(skewtest(_py_f_2d, axis=None), SkewtestResult[np.float64])
assert_type(skewtest(_i64_2d, axis=None), SkewtestResult[np.float64])
assert_type(skewtest(_f32_2d, axis=None), SkewtestResult[np.float32])
assert_type(skewtest(_f64_2d, axis=None), SkewtestResult[np.float64])
assert_type(skewtest(_i64_nd, axis=None), SkewtestResult[np.float64])
assert_type(skewtest(_f32_nd, axis=None), SkewtestResult[np.float32])
assert_type(skewtest(_f64_nd, axis=None), SkewtestResult[np.float64])

assert_type(skewtest(_py_f_1d, keepdims=True), SkewtestResult[onp.ArrayND[np.float64]])
assert_type(skewtest(_i64_1d, keepdims=True), SkewtestResult[onp.Array1D[np.float64]])
assert_type(skewtest(_f32_1d, keepdims=True), SkewtestResult[onp.Array1D[np.float32]])
assert_type(skewtest(_f64_1d, keepdims=True), SkewtestResult[onp.Array1D[np.float64]])
assert_type(skewtest(_i64_2d, keepdims=True), SkewtestResult[onp.Array2D[np.float64]])
assert_type(skewtest(_f32_2d, keepdims=True), SkewtestResult[onp.Array2D[np.float32]])
assert_type(skewtest(_f64_2d, keepdims=True), SkewtestResult[onp.Array2D[np.float64]])
assert_type(skewtest(_i64_nd, keepdims=True), SkewtestResult[onp.ArrayND[np.float64]])
assert_type(skewtest(_f32_nd, keepdims=True), SkewtestResult[onp.ArrayND[np.float32]])
assert_type(skewtest(_f64_nd, axis=(1, 2), keepdims=True), SkewtestResult[onp.ArrayND[np.float64]])
assert_type(skewtest(xp.arange(8.0)), SkewtestResult[Array])
assert_type(skewtest(_f32_3d), SkewtestResult[onp.ArrayND[np.float32] | Any])
assert_type(skewtest(_f16_1d), SkewtestResult[onp.ArrayND[np.float64 | Any] | Any])
assert_type(skewtest(_f16_2d, keepdims=True), SkewtestResult[onp.Array2D[np.float64 | Any]])
assert_type(skewtest(_f16_nd, axis=None), SkewtestResult[np.float64 | Any])

# kurtosistest

assert_type(kurtosistest(_py_f_1d), KurtosistestResult[np.float64])
assert_type(kurtosistest(_i64_1d), KurtosistestResult[np.float64])
assert_type(kurtosistest(_f32_1d), KurtosistestResult[np.float32])
assert_type(kurtosistest(_f64_1d), KurtosistestResult[np.float64])
assert_type(kurtosistest(_py_f_2d), KurtosistestResult[onp.Array1D[np.float64]])
assert_type(kurtosistest(_i64_2d), KurtosistestResult[onp.Array1D[np.float64]])
assert_type(kurtosistest(_f32_2d), KurtosistestResult[onp.Array1D[np.float32]])
assert_type(kurtosistest(_f64_2d), KurtosistestResult[onp.Array1D[np.float64]])
assert_type(kurtosistest(_i64_nd), KurtosistestResult[np.float64 | Any])  # pyrefly:ignore[assert-type]
assert_type(kurtosistest(_f32_nd), KurtosistestResult[np.float32 | Any])  # pyrefly:ignore[assert-type]
assert_type(kurtosistest(_f64_nd), KurtosistestResult[np.float64 | Any])  # pyrefly:ignore[assert-type]
assert_type(kurtosistest(_f64_3d, axis=(1, 2)), KurtosistestResult[onp.ArrayND[np.float64] | Any])

assert_type(kurtosistest(_py_f_1d, axis=None), KurtosistestResult[np.float64])
assert_type(kurtosistest(_i64_1d, axis=None), KurtosistestResult[np.float64])
assert_type(kurtosistest(_f32_1d, axis=None), KurtosistestResult[np.float32])
assert_type(kurtosistest(_f64_1d, axis=None), KurtosistestResult[np.float64])
assert_type(kurtosistest(_py_f_2d, axis=None), KurtosistestResult[np.float64])
assert_type(kurtosistest(_i64_2d, axis=None), KurtosistestResult[np.float64])
assert_type(kurtosistest(_f32_2d, axis=None), KurtosistestResult[np.float32])
assert_type(kurtosistest(_f64_2d, axis=None), KurtosistestResult[np.float64])
assert_type(kurtosistest(_i64_nd, axis=None), KurtosistestResult[np.float64])
assert_type(kurtosistest(_f32_nd, axis=None), KurtosistestResult[np.float32])
assert_type(kurtosistest(_f64_nd, axis=None), KurtosistestResult[np.float64])

assert_type(kurtosistest(_py_f_1d, keepdims=True), KurtosistestResult[onp.ArrayND[np.float64]])
assert_type(kurtosistest(_i64_1d, keepdims=True), KurtosistestResult[onp.Array1D[np.float64]])
assert_type(kurtosistest(_f32_1d, keepdims=True), KurtosistestResult[onp.Array1D[np.float32]])
assert_type(kurtosistest(_f64_1d, keepdims=True), KurtosistestResult[onp.Array1D[np.float64]])
assert_type(kurtosistest(_i64_2d, keepdims=True), KurtosistestResult[onp.Array2D[np.float64]])
assert_type(kurtosistest(_f32_2d, keepdims=True), KurtosistestResult[onp.Array2D[np.float32]])
assert_type(kurtosistest(_f64_2d, keepdims=True), KurtosistestResult[onp.Array2D[np.float64]])
assert_type(kurtosistest(_i64_nd, keepdims=True), KurtosistestResult[onp.ArrayND[np.float64]])
assert_type(kurtosistest(_f32_nd, keepdims=True), KurtosistestResult[onp.ArrayND[np.float32]])
assert_type(kurtosistest(_f64_nd, axis=(1, 2), keepdims=True), KurtosistestResult[onp.ArrayND[np.float64]])
assert_type(kurtosistest(xp.arange(8.0)), KurtosistestResult[Array])
assert_type(kurtosistest(_f32_3d), KurtosistestResult[onp.ArrayND[np.float32] | Any])
assert_type(kurtosistest(_f16_2d), KurtosistestResult[onp.ArrayND[np.float64 | Any] | Any])
assert_type(kurtosistest(_f16_nd, keepdims=True), KurtosistestResult[onp.ArrayND[np.float64 | Any]])
assert_type(kurtosistest(_f16_2d, axis=None), KurtosistestResult[np.float64 | Any])

# normaltest

assert_type(normaltest(_py_f_1d), NormaltestResult[np.float64])
assert_type(normaltest(_i64_1d), NormaltestResult[np.float64])
assert_type(normaltest(_f32_1d), NormaltestResult[np.float32])
assert_type(normaltest(_f64_1d), NormaltestResult[np.float64])
assert_type(normaltest(_py_f_2d), NormaltestResult[onp.Array1D[np.float64]])
assert_type(normaltest(_i64_2d), NormaltestResult[onp.Array1D[np.float64]])
assert_type(normaltest(_f32_2d), NormaltestResult[onp.Array1D[np.float32]])
assert_type(normaltest(_f64_2d), NormaltestResult[onp.Array1D[np.float64]])
assert_type(normaltest(_i64_nd), NormaltestResult[np.float64 | Any])  # pyrefly:ignore[assert-type]
assert_type(normaltest(_f32_nd), NormaltestResult[np.float32 | Any])  # pyrefly:ignore[assert-type]
assert_type(normaltest(_f64_nd), NormaltestResult[np.float64 | Any])  # pyrefly:ignore[assert-type]
assert_type(normaltest(_f64_3d, axis=(1, 2)), NormaltestResult[onp.ArrayND[np.float64] | Any])

assert_type(normaltest(_py_f_1d, axis=None), NormaltestResult[np.float64])
assert_type(normaltest(_i64_1d, axis=None), NormaltestResult[np.float64])
assert_type(normaltest(_f32_1d, axis=None), NormaltestResult[np.float32])
assert_type(normaltest(_f64_1d, axis=None), NormaltestResult[np.float64])
assert_type(normaltest(_py_f_2d, axis=None), NormaltestResult[np.float64])
assert_type(normaltest(_i64_2d, axis=None), NormaltestResult[np.float64])
assert_type(normaltest(_f32_2d, axis=None), NormaltestResult[np.float32])
assert_type(normaltest(_f64_2d, axis=None), NormaltestResult[np.float64])
assert_type(normaltest(_i64_nd, axis=None), NormaltestResult[np.float64])
assert_type(normaltest(_f32_nd, axis=None), NormaltestResult[np.float32])
assert_type(normaltest(_f64_nd, axis=None), NormaltestResult[np.float64])

assert_type(normaltest(_py_f_1d, keepdims=True), NormaltestResult[onp.ArrayND[np.float64]])
assert_type(normaltest(_i64_1d, keepdims=True), NormaltestResult[onp.Array1D[np.float64]])
assert_type(normaltest(_f32_1d, keepdims=True), NormaltestResult[onp.Array1D[np.float32]])
assert_type(normaltest(_f64_1d, keepdims=True), NormaltestResult[onp.Array1D[np.float64]])
assert_type(normaltest(_i64_2d, keepdims=True), NormaltestResult[onp.Array2D[np.float64]])
assert_type(normaltest(_f32_2d, keepdims=True), NormaltestResult[onp.Array2D[np.float32]])
assert_type(normaltest(_f64_2d, keepdims=True), NormaltestResult[onp.Array2D[np.float64]])
assert_type(normaltest(_i64_nd, keepdims=True), NormaltestResult[onp.ArrayND[np.float64]])
assert_type(normaltest(_f32_nd, keepdims=True), NormaltestResult[onp.ArrayND[np.float32]])
assert_type(normaltest(_f64_nd, axis=(1, 2), keepdims=True), NormaltestResult[onp.ArrayND[np.float64]])
assert_type(normaltest(xp.arange(8.0)), NormaltestResult[Array])
assert_type(normaltest(_f32_3d), NormaltestResult[onp.ArrayND[np.float32] | Any])
assert_type(normaltest(_f16_2d), NormaltestResult[onp.ArrayND[np.float64 | Any] | Any])
assert_type(normaltest(_f16_1d, keepdims=True), NormaltestResult[onp.Array1D[np.float64 | Any]])
assert_type(normaltest(_f16_1d, axis=None), NormaltestResult[np.float64 | Any])

# jarque_bera

assert_type(jarque_bera(_py_f_1d), SignificanceResult[np.float64])
assert_type(jarque_bera(_i64_1d), SignificanceResult[np.float64])
assert_type(jarque_bera(_f32_1d), SignificanceResult[np.float32])
assert_type(jarque_bera(_f64_1d), SignificanceResult[np.float64])
assert_type(jarque_bera(_f64_2d), SignificanceResult[np.float64])

assert_type(jarque_bera(_py_f_1d, axis=1), SignificanceResult[onp.ArrayND[np.float64]])
assert_type(jarque_bera(_i64_1d, axis=1), SignificanceResult[onp.ArrayND[np.float64]])
assert_type(jarque_bera(_f32_3d, axis=(0, 1)), SignificanceResult[onp.ArrayND[np.float32]])
assert_type(jarque_bera(_f64_1d, axis=1), SignificanceResult[onp.ArrayND[np.float64]])
assert_type(jarque_bera(_f64_3d, axis=(0, 1)), SignificanceResult[onp.ArrayND[np.float64]])
assert_type(jarque_bera(_f16_nd, axis=(0, 1)), SignificanceResult[onp.ArrayND[np.float64 | Any]])

assert_type(jarque_bera(_py_f_1d, keepdims=True), SignificanceResult[onp.ArrayND[np.float64]])
assert_type(jarque_bera(_i64_1d, keepdims=True), SignificanceResult[onp.Array1D[np.float64]])
assert_type(jarque_bera(_f32_1d, keepdims=True), SignificanceResult[onp.Array1D[np.float32]])
assert_type(jarque_bera(_f64_1d, keepdims=True), SignificanceResult[onp.Array1D[np.float64]])
assert_type(jarque_bera(_f64_2d, axis=(0, 1), keepdims=True), SignificanceResult[onp.Array2D[np.float64]])
assert_type(jarque_bera(xp.arange(8.0)), SignificanceResult[Array])
assert_type(jarque_bera(_f16_1d, keepdims=True), SignificanceResult[onp.Array1D[np.float64 | Any]])

# scoreatpercentile

assert_type(scoreatpercentile(_f64_1d, 50), np.float64)
assert_type(scoreatpercentile(_f64_1d, _py_f_1d), onp.Array1D[np.float64])
assert_type(scoreatpercentile(_f64_1d, _f64_1d), onp.Array1D[np.float64])
assert_type(scoreatpercentile(_f64_1d, _f64_2d), onp.Array2D[np.float64])
assert_type(scoreatpercentile(_f64_1d, _f64_nd), onp.ArrayND[np.float64])
assert_type(scoreatpercentile(_py_f_2d, 50), np.float64)
assert_type(scoreatpercentile(_f64_2d, 50, axis=0), onp.ArrayND[np.float64])
assert_type(scoreatpercentile(_f64_1d, _py_f_1d, axis=0), onp.ArrayND[np.float64] | Any)
assert_type(scoreatpercentile(_py_i_2d, _py_i_2d), onp.ArrayND[np.float64])
assert_subtype[onp.ArrayND[np.float64] | Any](scoreatpercentile(_f64_nd, 50, axis=0))

# percentileofscore

assert_type(percentileofscore(_f64_1d, 0.5), np.float64)
assert_type(percentileofscore(_f64_1d, _py_f_1d), onp.Array1D[np.float64])
assert_type(percentileofscore(_f64_1d, _f64_1d), onp.Array1D[np.float64])
assert_type(percentileofscore(_f64_1d, _f64_2d), onp.Array2D[np.float64])
assert_type(percentileofscore(_f64_1d, _f64_nd), onp.ArrayND[np.float64])
assert_type(percentileofscore(_i64_1d, _i64_2d), onp.ArrayND[np.float64])

# cumfreq, relfreq

assert_type(cumfreq(_f64_1d), CumfreqResult)
assert_type(relfreq(_f64_1d), RelfreqResult)
assert_type(cumfreq(_f64_1d, _i64_0d), CumfreqResult)
assert_type(relfreq(_f64_1d, _i64_0d), RelfreqResult)
assert_type(cumfreq(_f64_1d, defaultreallimits=[0.0, 1.5]), CumfreqResult)
assert_type(relfreq(_f64_1d, defaultreallimits=[0.0, 1.5]), RelfreqResult)
assert_type(cumfreq(_f64_1d).lowerlimit, np.float64 | Any)
assert_type(relfreq(_f64_1d).lowerlimit, np.float64 | Any)

# obrientransform

assert_type(obrientransform(), tuple[()])
assert_type(obrientransform(_f64_1d), tuple[onp.ArrayND[np.float64]])
assert_type(obrientransform(_f64_1d, _f64_1d), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]])
assert_type(
    obrientransform(_f64_1d, _f64_1d, _f64_1d), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64], onp.ArrayND[np.float64]]
)
assert_type(
    obrientransform(_f64_1d, _f64_1d, _f64_1d, _f64_1d),
    tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64], onp.ArrayND[np.float64], onp.ArrayND[np.float64]],
)
assert_type(obrientransform(_f64_1d, _f64_1d, _f64_1d, _f64_1d, _f64_1d), tuple[onp.ArrayND[np.float64], ...])
assert_type(obrientransform(xp.arange(3.0), xp.arange(4.0)), tuple[Array, ...])

# sigmaclip

assert_type(sigmaclip(_i16_1d), SigmaclipResult[np.int16, np.float64])
assert_type(sigmaclip(_f32_1d), SigmaclipResult[np.float32, np.float32])
assert_type(sigmaclip(_f64_1d), SigmaclipResult[np.float64, np.float64])
assert_type(sigmaclip(_py_i_1d), SigmaclipResult[np.int_, np.float64])
assert_type(sigmaclip(_py_f_1d), SigmaclipResult[np.float64, np.float64])
assert_type(sigmaclip(_f32_1d, _f64_0d, 3.0), SigmaclipResult[np.float32, np.float64 | Any])
assert_type(sigmaclip(_f64_1d, _f32_0d, 3.0), SigmaclipResult[np.float64, np.float64 | Any])

# trimboth

assert_type(trimboth(_i16_1d, 0.1), onp.ArrayND[np.int16])
assert_type(trimboth(_f64_1d, 0.1), onp.ArrayND[np.float64])
assert_type(trimboth(_py_i_1d, 0.1), onp.ArrayND[np.int_])
assert_type(trimboth(_py_f_1d, 0.1), onp.ArrayND[np.float64])
assert_type(trimboth(_f64_1d, _f32_0d), onp.ArrayND[np.float64])

# trim1

assert_type(trim1(_f32_2d, 0.1, axis=None), onp.ArrayND[np.float32])
assert_type(trim1(_py_i_2d, 0.1), onp.ArrayND[np.int_])
assert_type(trim1(_py_f_2d, 0.1, "left"), onp.ArrayND[np.float64])
assert_type(trim1(_f64_1d, _f32_0d), onp.ArrayND[np.float64])

# trim_mean

assert_type(trim_mean(_f64_1d, 0.1), np.float64)
assert_type(trim_mean(_f32_nd, 0.1, axis=None), np.float32)
assert_type(trim_mean(_f64_nd, 0.1, axis=(1, 2), keepdims=True), onp.ArrayND[np.float64])
assert_type(trim_mean(_f32_nd, 0.1, axis=None, keepdims=True), onp.ArrayND[np.float32])
assert_type(trim_mean(_f32_2d, 0.1, axis=1, keepdims=True), onp.Array2D[np.float32])
assert_type(trim_mean(_i64_nd, 0.1, axis=None, keepdims=True), onp.ArrayND[np.float64])
assert_type(trim_mean(_f64_nd, 0.1), np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(trim_mean(_f64_3d, 0.1, axis=(1, 2)), onp.ArrayND[np.float64] | Any)
assert_type(trim_mean(_py_f_1d, 0.1), np.float64)
assert_type(trim_mean(_f32_2d, 0.1), onp.Array1D[np.float32])
assert_type(trim_mean(_py_f_2d, 0.1), onp.Array1D[np.float64])
assert_type(trim_mean(_f64_1d, _f32_0d), np.float64)
assert_type(trim_mean(xp.ones(3), 0.1), Array)
assert_type(trim_mean(_i64_2d, 0.1, axis=None), np.float64)

# f_oneway

assert_type(f_oneway(_f64_1d, _f64_1d), F_onewayResult[np.float64])
assert_type(f_oneway(_f32_1d, _f32_1d), F_onewayResult[np.float32])
assert_type(f_oneway(_f32_2d, _f32_2d), F_onewayResult[onp.Array1D[np.float32]])
assert_type(f_oneway(_f64_1d, _f64_2d), F_onewayResult[onp.Array1D[np.float64]])
assert_type(f_oneway(_f64_1d, _f64_3d), F_onewayResult[onp.Array2D[np.float64]])
assert_type(f_oneway(_f64_1d, _f64_nd), F_onewayResult[np.float64 | Any])  # pyrefly:ignore[assert-type]

assert_type(f_oneway(_f64_2d, _f64_1d), F_onewayResult[onp.Array1D[np.float64]])
assert_type(f_oneway(_f64_2d, _f64_2d), F_onewayResult[onp.Array1D[np.float64]])
assert_type(f_oneway(_f64_2d, _f64_3d), F_onewayResult[onp.Array2D[np.float64]])
assert_type(f_oneway(_f64_2d, _f64_nd), F_onewayResult[onp.ArrayND[np.float64]])  # pyrefly:ignore[assert-type]

assert_type(f_oneway(_f64_3d, _f64_1d), F_onewayResult[onp.Array2D[np.float64]])
assert_type(f_oneway(_f64_3d, _f64_2d), F_onewayResult[onp.Array2D[np.float64]])
assert_type(f_oneway(_f64_3d, _f64_3d), F_onewayResult[onp.Array2D[np.float64]])
assert_type(f_oneway(_f64_3d, _f64_nd), F_onewayResult[onp.ArrayND[np.float64]])  # pyrefly:ignore[assert-type]

assert_type(f_oneway(_f64_nd, _f64_1d), F_onewayResult[np.float64 | Any])  # pyrefly:ignore[assert-type]
assert_type(f_oneway(_f64_nd, _f64_2d), F_onewayResult[onp.ArrayND[np.float64]])  # pyrefly:ignore[assert-type]
assert_type(f_oneway(_f64_nd, _f64_3d), F_onewayResult[onp.ArrayND[np.float64]])  # pyrefly:ignore[assert-type]
assert_type(f_oneway(_f64_nd, _f64_nd), F_onewayResult[np.float64 | Any])  # pyrefly:ignore[assert-type]
assert_type(f_oneway(_f64_3d, _f64_3d, axis=(1, 2)), F_onewayResult[onp.ArrayND[np.float64] | Any])
assert_type(f_oneway(_f64_3d, _f64_3d, axis=(1, 2), keepdims=True), F_onewayResult[onp.ArrayND[np.float64]])
assert_type(f_oneway(xp.arange(8.0), xp.arange(8.0)), F_onewayResult[Array])
assert_type(f_oneway(_f32_3d, _f32_3d), F_onewayResult[onp.Array2D[np.float32]])
assert_type(f_oneway(_f32_3d, _f32_1d), F_onewayResult[onp.ArrayND[np.float32] | Any])
assert_type(f_oneway(_f64_3d, _f32_3d), F_onewayResult[np.float64 | Any])
assert_type(f_oneway(_f32_nd, _f32_nd), F_onewayResult[np.float32 | Any])  # pyrefly:ignore[assert-type]
assert_type(f_oneway(_f64_nd, _f64_nd, axis=None), F_onewayResult[np.float64])
assert_type(f_oneway(_f32_nd, _f32_nd, axis=None), F_onewayResult[np.float32])

# alexandergovern

assert_type(alexandergovern(_py_i_1d, _py_f_1d), AlexanderGovernResult[np.float64])
assert_type(alexandergovern(_i64_1d, _f64_1d, _i16_1d), AlexanderGovernResult[np.float64])
assert_type(alexandergovern(_f64_1d, _f64_1d), AlexanderGovernResult[np.float64])
assert_type(alexandergovern(_f64_1d, _f64_1d, _f64_1d, _f64_1d), AlexanderGovernResult[np.float64])
assert_type(alexandergovern(_f32_1d, _f32_1d), AlexanderGovernResult[np.float32])
assert_type(alexandergovern(_f16_1d, _f16_1d), AlexanderGovernResult[np.float64 | Any])
assert_type(alexandergovern(_f32_1d, _f64_1d), AlexanderGovernResult[np.float64 | Any])

assert_type(alexandergovern(_f64_2d, _f64_2d), AlexanderGovernResult[onp.Array1D[np.float64]])
assert_type(alexandergovern(_f64_2d, _f64_2d, axis=1), AlexanderGovernResult[onp.Array1D[np.float64]])
assert_type(alexandergovern(_f32_2d, _f32_2d), AlexanderGovernResult[onp.Array1D[np.float32]])
assert_type(alexandergovern(_f16_2d, _f16_2d), AlexanderGovernResult[onp.Array1D[np.float64 | Any]])

assert_type(alexandergovern(_f64_1d, _f64_1d, axis=None), AlexanderGovernResult[np.float64])
assert_type(alexandergovern(_f64_2d, _f64_2d, axis=None), AlexanderGovernResult[np.float64])
assert_type(alexandergovern(_f32_2d, _f32_2d, axis=None), AlexanderGovernResult[np.float32])

assert_type(alexandergovern(_i64_nd, _f64_nd), AlexanderGovernResult[np.float64 | Any])  # pyrefly:ignore[assert-type]
assert_type(alexandergovern(_f64_nd, _f64_nd), AlexanderGovernResult[np.float64 | Any])  # pyrefly:ignore[assert-type]
assert_type(alexandergovern(_f32_nd, _f32_nd), AlexanderGovernResult[np.float32 | Any])  # pyrefly:ignore[assert-type]
assert_type(alexandergovern(_f16_nd, _f16_nd), AlexanderGovernResult[np.float64 | Any])  # pyrefly:ignore[assert-type]

assert_type(alexandergovern(_f64_nd, _f64_nd, keepdims=True), AlexanderGovernResult[onp.ArrayND[np.float64]])
assert_type(alexandergovern(_f32_nd, _f32_nd, keepdims=True), AlexanderGovernResult[onp.ArrayND[np.float32]])
assert_type(alexandergovern(_f64_3d, _f64_3d, axis=(0, 1), keepdims=True), AlexanderGovernResult[onp.ArrayND[np.float64]])
assert_type(alexandergovern(xp.arange(8.0), xp.arange(8.0)), AlexanderGovernResult[Array])

# pointbiserialr

assert_type(pointbiserialr(_py_i_1d, _py_i_1d), _CorrelationResult[np.float64])
assert_type(pointbiserialr(_py_i_1d, _py_f_1d), _CorrelationResult[np.float64])
assert_type(pointbiserialr(_bool_1d, _bool_1d), _CorrelationResult[np.float64])
assert_type(pointbiserialr(_bool_1d, _i64_1d), _CorrelationResult[np.float64])
assert_type(pointbiserialr(_bool_1d, _f64_1d), _CorrelationResult[np.float64])
assert_type(pointbiserialr(_bool_1d, _f32_1d), _CorrelationResult[np.float32])
assert_type(pointbiserialr(_bool_1d, _f16_1d), _CorrelationResult[np.float64 | Any])
assert_type(pointbiserialr(_i16_1d, _i64_1d), _CorrelationResult[np.float64])
assert_type(pointbiserialr(_i16_1d, _f64_1d), _CorrelationResult[np.float64])
assert_type(pointbiserialr(_i16_1d, _f32_1d), _CorrelationResult[np.float64 | Any])
assert_type(pointbiserialr(_f64_1d, _f64_1d), _CorrelationResult[np.float64 | Any])

assert_type(pointbiserialr(_py_i_2d, _f64_2d), _CorrelationResult[onp.Array1D[np.float64]])
assert_type(pointbiserialr(_bool_2d, _f64_2d), _CorrelationResult[onp.Array1D[np.float64]])
assert_type(pointbiserialr(_bool_2d, _f64_2d, axis=1), _CorrelationResult[onp.Array1D[np.float64]])
assert_type(pointbiserialr(_bool_2d, _f32_2d), _CorrelationResult[onp.Array1D[np.float32]])
assert_type(pointbiserialr(_bool_2d, _f16_2d), _CorrelationResult[onp.Array1D[np.float64 | Any]])
assert_type(pointbiserialr(_i16_2d, _f32_2d), _CorrelationResult[onp.Array1D[np.float64 | Any]])
assert_type(pointbiserialr(_f64_2d, _f64_2d), _CorrelationResult[onp.Array1D[np.float64 | Any]])

assert_type(pointbiserialr(_bool_3d, _f64_3d), _CorrelationResult[onp.Array2D[np.float64]])
assert_type(pointbiserialr(_bool_3d, _f32_3d), _CorrelationResult[onp.Array2D[np.float32]])
assert_type(pointbiserialr(_i16_3d, _f32_3d), _CorrelationResult[onp.Array2D[np.float64 | Any]])
assert_type(pointbiserialr(_f64_3d, _f64_3d), _CorrelationResult[onp.Array2D[np.float64 | Any]])

assert_type(pointbiserialr(_bool_1d, _f64_1d, axis=None), _CorrelationResult[np.float64])
assert_type(pointbiserialr(_bool_2d, _f64_2d, axis=None), _CorrelationResult[np.float64])
assert_type(pointbiserialr(_bool_2d, _f32_2d, axis=None), _CorrelationResult[np.float32])
assert_type(pointbiserialr(_i16_2d, _f32_2d, axis=None), _CorrelationResult[np.float64 | Any])

assert_type(pointbiserialr(_bool_nd, _f64_nd), _CorrelationResult[np.float64 | Any])  # pyrefly:ignore[assert-type]
assert_type(pointbiserialr(_bool_nd, _f64_1d), _CorrelationResult[np.float64 | Any])
assert_type(pointbiserialr(_bool_1d, _f64_nd), _CorrelationResult[np.float64 | Any])
assert_type(pointbiserialr(_bool_nd, _i64_nd, keepdims=True), _CorrelationResult[onp.ArrayND[np.float64]])
assert_type(pointbiserialr(_bool_nd, _f64_nd, axis=(1, 2), keepdims=True), _CorrelationResult[onp.ArrayND[np.float64]])
assert_type(pointbiserialr(_bool_nd, _f32_nd, keepdims=True), _CorrelationResult[onp.ArrayND[np.float32]])
assert_type(pointbiserialr(_i16_nd, _f32_nd, keepdims=True), _CorrelationResult[onp.ArrayND[np.float64 | Any]])
assert_type(pointbiserialr(_f64_nd, _f64_nd, keepdims=True), _CorrelationResult[onp.ArrayND[np.float64 | Any]])
assert_type(pointbiserialr(_bool_3d, _f64_3d, axis=(1, 2)), _CorrelationResult[np.float64 | Any])
assert_type(pointbiserialr(_bool_1d, _f64_1d).correlation, np.float64)
assert_type(pointbiserialr(xp.arange(8.0), xp.arange(8.0)), _CorrelationResult[Array])

# weightedtau

assert_type(weightedtau(_f64_1d, _f64_1d, axis=None), _CorrelationResult[np.float64])
assert_type(weightedtau(_f64_1d, _f64_1d), _CorrelationResult[np.float64])
assert_type(weightedtau(_f64_1d, _f64_1d, rank=None), _CorrelationResult[np.float64])
assert_type(weightedtau(_f64_1d, _f64_1d, rank=False), _CorrelationResult[np.float64])
assert_type(weightedtau(_f64_1d, _f64_1d, rank=[0, 1, 2]), _CorrelationResult[np.float64])
assert_type(weightedtau(_f64_1d, _f64_1d, rank=_f64_1d), _CorrelationResult[np.float64])
assert_type(weightedtau(_f64_2d, _f64_2d, axis=0), _CorrelationResult[onp.Array1D[np.float64]])
assert_type(weightedtau(_f64_3d, _f64_3d, axis=0), _CorrelationResult[onp.Array2D[np.float64]])
assert_type(weightedtau(_f64_nd, _f64_nd, axis=0), _CorrelationResult[np.float64 | Any])  # pyrefly:ignore[assert-type]
assert_type(weightedtau(_f64_nd, _f64_nd, axis=(1, 2), keepdims=True), _CorrelationResult[onp.ArrayND[np.float64]])
assert_type(weightedtau(_f64_3d, _f64_3d, axis=(1, 2)), _CorrelationResult[np.float64 | Any])
assert_type(weightedtau(_f64_1d, _f64_1d).correlation, np.float64)
assert_type(weightedtau(_f64_1d, _f64_1d, weigher=_weigher_0d), _CorrelationResult[np.float64])

# ttest_ind_from_stats

assert_type(ttest_ind_from_stats(0.0, 1.0, 10, 0.0, 1.0, 10), Ttest_indResult[np.float64])
assert_type(ttest_ind_from_stats(0, 1, 10, 0, 1, 10), Ttest_indResult[np.float64])
assert_type(ttest_ind_from_stats(_f64_0d, 1.0, _i64_0d, 0.0, 1.0, 10), Ttest_indResult[np.float64])
assert_type(ttest_ind_from_stats(0.0, 1.0, 10.0, 0.0, 1.0, _f64_0d), Ttest_indResult[np.float64])
assert_type(ttest_ind_from_stats(0.0, 1.0, 10, 0.0, 1.0, 10, equal_var=_bool_0d), Ttest_indResult[np.float64])
assert_type(ttest_ind_from_stats(_f16_0d, 1.0, 10, 0.0, 1.0, 10), Ttest_indResult[np.float64 | Any])
assert_type(ttest_ind_from_stats(_f32_0d, 1.0, 10, 0.0, 1.0, 10), Ttest_indResult[np.float32])
assert_type(ttest_ind_from_stats(_f32_0d, _f64_0d, 10, _f32_0d, _f32_0d, 10), Ttest_indResult[np.float64 | Any])
assert_type(ttest_ind_from_stats(_f32_0d, 1.0, _f64_0d, 0.0, 1.0, _f64_0d), Ttest_indResult[np.float64 | Any])

assert_type(ttest_ind_from_stats(_f64_1d, _f64_1d, 10, _f64_1d, _f64_1d, 10), Ttest_indResult[onp.ArrayND[np.float64]])
assert_type(ttest_ind_from_stats(_f64_1d, _f64_1d, _f64_1d, _f64_1d, _f64_1d, _f64_1d), Ttest_indResult[onp.ArrayND[np.float64]])
assert_type(ttest_ind_from_stats(_i64_1d, 1.0, _i64_1d, 0.0, 1.0, 10), Ttest_indResult[onp.ArrayND[np.float64]])
assert_type(ttest_ind_from_stats(_f16_1d, 1.0, 10, _f16_1d, 1.0, 10), Ttest_indResult[onp.ArrayND[np.float64 | Any]])
assert_type(ttest_ind_from_stats(_f32_1d, 1.0, 10, _f32_1d, 1.0, 10), Ttest_indResult[onp.ArrayND[np.float32]])
assert_type(ttest_ind_from_stats(_f32_1d, _f64_0d, 10, _f32_1d, 1.0, 10), Ttest_indResult[onp.ArrayND[np.float64 | Any]])
assert_type(ttest_ind_from_stats(_f32_1d, 1.0, _i64_1d, 0.0, 1.0, 10), Ttest_indResult[onp.ArrayND[np.float64 | Any]])
assert_type(ttest_ind_from_stats(_f32_1d, 1.0, _f64_1d, 0.0, 1.0, _f64_1d), Ttest_indResult[onp.ArrayND[np.float64 | Any]])
assert_type(ttest_ind_from_stats(xp.ones(3), 1, 9, 2, 1, 9), Ttest_indResult[Array])
assert_type(ttest_ind_from_stats(1.0, _f32_0d, 10, 1.0, 1.0, 10), Ttest_indResult[np.float32])
assert_type(ttest_ind_from_stats(1.0, _f32_1d, 10, 1.0, 1.0, 10), Ttest_indResult[onp.ArrayND[np.float32]])

# power_divergence

assert_type(power_divergence(_f64_1d), Power_divergenceResult[np.float64])
assert_type(power_divergence(_f32_1d), Power_divergenceResult[np.float32])
assert_type(power_divergence(_f64_1d, ddof=_i64_0d), Power_divergenceResult[np.float64])
assert_type(power_divergence(_f32_1d, ddof=_i64_0d), Power_divergenceResult[np.float64 | Any])
assert_type(power_divergence(_f64_1d, 2.5), Power_divergenceResult[np.float64])
assert_type(power_divergence(_f32_1d, 2.5), Power_divergenceResult[np.float32])
assert_type(power_divergence(_f64_nd), Power_divergenceResult[np.float64 | Any])
assert_type(power_divergence(_f32_nd), Power_divergenceResult[np.float32 | Any])  # pyrefly:ignore[assert-type]
assert_type(power_divergence(_f64_nd, axis=None), Power_divergenceResult[np.float64])
assert_type(power_divergence(_f64_nd, 2.5, axis=None), Power_divergenceResult[np.float64])
assert_type(power_divergence(_f64_nd, axis=(1, 2), keepdims=True), Power_divergenceResult[onp.ArrayND[np.float64]])
assert_type(power_divergence(_f64_3d, axis=(1, 2)), Power_divergenceResult[np.float64 | Any])
assert_type(power_divergence(_f64_1d, None, _py_i_1d), Power_divergenceResult[onp.ArrayND[np.float64] | Any])
assert_type(power_divergence(_f64_1d, ddof=_py_i_1d), Power_divergenceResult[onp.ArrayND[np.float64] | Any])
assert_type(power_divergence(xp.ones(3)), Power_divergenceResult[Array])

# chisquare

assert_type(chisquare(_f64_1d), Power_divergenceResult[np.float64])
assert_type(chisquare(_f32_1d), Power_divergenceResult[np.float32])
assert_type(chisquare(_f64_1d, _f64_1d), Power_divergenceResult[np.float64])
assert_type(chisquare(_f64_1d, 2.5), Power_divergenceResult[np.float64])
assert_type(chisquare(_f32_1d, 2.5), Power_divergenceResult[np.float32])
assert_type(chisquare(_f64_1d, ddof=1), Power_divergenceResult[np.float64])
assert_type(chisquare(_f64_1d, ddof=_i64_0d), Power_divergenceResult[np.float64])
assert_type(chisquare(_f32_1d, ddof=_i64_0d), Power_divergenceResult[np.float64 | Any])
assert_type(chisquare(_f64_1d, axis=None), Power_divergenceResult[np.float64])
assert_type(chisquare(_f64_1d, axis=1), Power_divergenceResult[np.float64])

assert_type(chisquare(_f64_2d, _f64_2d, 0, None), Power_divergenceResult[np.float64])

assert_type(chisquare(_f64_2d, axis=None), Power_divergenceResult[np.float64])
assert_type(chisquare(_f64_2d, f_exp=_f64_2d, ddof=1, axis=None), Power_divergenceResult[np.float64])

assert_type(chisquare(_f64_2d, axis=(0, 1), keepdims=True), Power_divergenceResult[onp.ArrayND[np.float64]])
assert_type(chisquare(_f64_2d, axis=1, keepdims=True), Power_divergenceResult[onp.ArrayND[np.float64]])
assert_type(chisquare(_f64_2d, axis=None, keepdims=True), Power_divergenceResult[onp.ArrayND[np.float64]])

assert_type(chisquare(_f64_2d), Power_divergenceResult[np.float64 | Any])
assert_type(chisquare(_f64_2d, axis=0), Power_divergenceResult[np.float64 | Any])
assert_type(chisquare(_f64_2d, axis=1), Power_divergenceResult[np.float64 | Any])
assert_type(chisquare(_f64_2d, keepdims=False), Power_divergenceResult[np.float64 | Any])
assert_type(chisquare(_f64_nd), Power_divergenceResult[np.float64 | Any])
assert_type(chisquare(_f32_nd), Power_divergenceResult[np.float32 | Any])  # pyrefly:ignore[assert-type]
assert_type(chisquare(_f64_3d, axis=(1, 2)), Power_divergenceResult[np.float64 | Any])

assert_type(chisquare(_f64_1d, None, _py_i_1d), Power_divergenceResult[onp.ArrayND[np.float64] | Any])
assert_type(chisquare(_f64_1d, ddof=_py_i_1d), Power_divergenceResult[onp.ArrayND[np.float64] | Any])
assert_type(chisquare(xp.ones(3)), Power_divergenceResult[Array])

# ks_1samp

def _f_id[T](x: T) -> T: ...
def _f_args(x: onp.ArrayND[np.float64], loc: float, scale: float) -> onp.Array1D[np.float64]: ...
def _f_f32(x: onp.ArrayND[np.float32]) -> onp.ArrayND[np.float32]: ...

assert_type(ks_1samp(_f64_1d, _f_id), KstestResult[np.float64, np.int8])
assert_type(ks_1samp(_f64_1d, _f_args, args=(0.0, 1.0)), KstestResult[np.float64, np.int8])
assert_type(ks_1samp(_f64_1d, _f_args, args=_py_f_1d), KstestResult[np.float64, np.int8])
assert_type(ks_1samp(_f64_1d, lambda x: x), KstestResult[np.float64, np.int8])
assert_type(ks_1samp(_f64_1d, norm.cdf), KstestResult[np.float64, np.int8])
assert_type(ks_1samp(_py_f_1d, norm.cdf), KstestResult[np.float64, np.int8])
assert_type(ks_1samp(_i64_2d, norm.cdf), KstestResult[onp.Array1D[np.float64], onp.Array1D[np.int8]])
assert_type(ks_1samp(_f64_3d, norm.cdf), KstestResult[onp.Array2D[np.float64], onp.Array2D[np.int8]])
assert_type(ks_1samp(_f64_nd, norm.cdf), KstestResult[np.float64 | Any, np.int8 | Any])  # pyrefly:ignore[assert-type]
assert_type(ks_1samp(_f64_3d, norm.cdf, axis=(1, 2)), KstestResult[np.float64 | Any, np.int8 | Any])
assert_type(ks_1samp(_f64_2d, norm.cdf, axis=None), KstestResult[np.float64, np.int8])
assert_type(ks_1samp(_f64_2d, norm.cdf, axis=(0, 1), keepdims=True), KstestResult[onp.ArrayND[np.float64], onp.ArrayND[np.int8]])

assert_type(ks_1samp(_f32_1d, norm.cdf), KstestResult[np.float64 | Any, np.int8])
assert_type(ks_1samp(_f32_2d, norm.cdf), KstestResult[onp.Array1D[np.float64 | Any], onp.Array1D[np.int8]])
assert_type(ks_1samp(_f32_nd, norm.cdf, axis=None), KstestResult[np.float64 | Any, np.int8])
assert_type(ks_1samp(xp.ones(3), xp.abs), KstestResult[Array, Array])
assert_type(ks_1samp(_f32_3d, norm.cdf), KstestResult[onp.Array2D[np.float64 | Any], onp.Array2D[np.int8]])
assert_type(ks_1samp(_f32_2d, norm.cdf, axis=None), KstestResult[np.float64 | Any, np.int8])
assert_type(ks_1samp(_f32_1d, norm.cdf, keepdims=True), KstestResult[onp.ArrayND[np.float64 | Any], onp.ArrayND[np.int8]])
assert_type(ks_1samp(_f32_1d, _f_f32), KstestResult[np.float64 | Any, np.int8])
assert_type(ks_1samp(_f64_1d, norm.cdf, mode="exact"), KstestResult[np.float64 | Any, np.int8 | Any])

# ks_2samp

assert_type(ks_2samp(_f64_1d, _f64_1d), KstestResult[np.float64, np.int8])
assert_type(ks_2samp(_f32_1d, _f32_1d), KstestResult[np.float32, np.int8])
assert_type(ks_2samp(_f64_1d, _f64_2d), KstestResult[onp.Array1D[np.float64], onp.Array1D[np.int8]])
assert_type(ks_2samp(_f64_1d, _f64_3d), KstestResult[onp.Array2D[np.float64], onp.Array2D[np.int8]])
assert_type(ks_2samp(_f64_1d, _f64_nd), KstestResult[np.float64 | Any, np.int8 | Any])  # pyrefly:ignore[assert-type]

assert_type(ks_2samp(_f64_2d, _f64_1d), KstestResult[onp.Array1D[np.float64], onp.Array1D[np.int8]])
assert_type(ks_2samp(_f64_2d, _f64_2d), KstestResult[onp.Array1D[np.float64], onp.Array1D[np.int8]])
assert_type(ks_2samp(_f64_2d, _f64_3d), KstestResult[onp.Array2D[np.float64], onp.Array2D[np.int8]])
assert_type(ks_2samp(_f64_2d, _f64_nd), KstestResult[onp.ArrayND[np.float64], onp.ArrayND[np.int8]])  # pyrefly:ignore[assert-type]

assert_type(ks_2samp(_f64_3d, _f64_1d), KstestResult[onp.Array2D[np.float64], onp.Array2D[np.int8]])
assert_type(ks_2samp(_f64_3d, _f64_2d), KstestResult[onp.Array2D[np.float64], onp.Array2D[np.int8]])
assert_type(ks_2samp(_f64_3d, _f64_3d), KstestResult[onp.Array2D[np.float64], onp.Array2D[np.int8]])
assert_type(ks_2samp(_f64_3d, _f64_nd), KstestResult[onp.ArrayND[np.float64], onp.ArrayND[np.int8]])  # pyrefly:ignore[assert-type]

assert_type(ks_2samp(_f64_nd, _f64_1d), KstestResult[np.float64 | Any, np.int8 | Any])  # pyrefly:ignore[assert-type]
assert_type(ks_2samp(_f64_nd, _f64_2d), KstestResult[onp.ArrayND[np.float64], onp.ArrayND[np.int8]])  # pyrefly:ignore[assert-type]
assert_type(ks_2samp(_f64_nd, _f64_3d), KstestResult[onp.ArrayND[np.float64], onp.ArrayND[np.int8]])  # pyrefly:ignore[assert-type]
assert_type(ks_2samp(_f64_nd, _f64_nd), KstestResult[np.float64 | Any, np.int8 | Any])  # pyrefly:ignore[assert-type]
assert_type(ks_2samp(_f64_3d, _f64_3d, axis=(1, 2)), KstestResult[np.float64 | Any, np.int8 | Any])

assert_type(ks_2samp(_i64_1d, _i64_1d).statistic_location, np.float64 | Any)
assert_type(ks_2samp(xp.ones(3), xp.ones(3)), KstestResult[Array, Array])
assert_type(ks_2samp(_f32_2d, _f32_2d), KstestResult[onp.Array1D[np.float32], onp.Array1D[np.int8]])
assert_type(ks_2samp(_f32_3d, _f32_3d), KstestResult[onp.Array2D[np.float32], onp.Array2D[np.int8]])
assert_type(ks_2samp(_f32_2d, _f32_3d), KstestResult[np.float32 | Any, np.int8 | Any])
assert_type(ks_2samp(_i64_2d, _i64_2d, axis=None), KstestResult[np.float64, np.int8])
assert_type(ks_2samp(_f32_nd, _f32_nd), KstestResult[np.float32 | Any, np.int8 | Any])  # pyrefly:ignore[assert-type]
assert_type(ks_2samp(_f32_2d, _f32_2d, axis=None), KstestResult[np.float32, np.int8])
assert_type(ks_2samp(_f64_1d, _f64_1d, mode="asymp"), KstestResult[np.float64 | Any, np.int8 | Any])

# kstest

assert_type(kstest(_f64_1d, "norm"), KstestResult[np.float64, np.int8])
assert_type(kstest(_f64_1d, norm.cdf), KstestResult[np.float64, np.int8])
assert_type(kstest(_f64_1d, _f_id), KstestResult[np.float64, np.int8])
assert_type(kstest(_f64_1d, _f_args, args=(0.0, 1.0)), KstestResult[np.float64, np.int8])
assert_type(kstest(_f64_1d, _f_args, args=_py_f_1d), KstestResult[np.float64, np.int8])
assert_type(kstest(_f64_1d, lambda x: x), KstestResult[np.float64, np.int8])
assert_type(kstest(_py_f_1d, "norm"), KstestResult[np.float64, np.int8])
assert_type(kstest(_i64_2d, "norm"), KstestResult[onp.Array1D[np.float64], onp.Array1D[np.int8]])
assert_type(kstest(_f64_3d, "norm"), KstestResult[onp.Array2D[np.float64], onp.Array2D[np.int8]])
assert_type(kstest(_f64_nd, "norm"), KstestResult[np.float64 | Any, np.int8 | Any])  # pyrefly:ignore[assert-type]
assert_type(kstest(_f64_3d, "norm", axis=(1, 2)), KstestResult[np.float64 | Any, np.int8 | Any])
assert_type(kstest(_f64_2d, "norm", axis=None), KstestResult[np.float64, np.int8])
assert_type(kstest(_f64_2d, "norm", keepdims=True), KstestResult[onp.ArrayND[np.float64], onp.ArrayND[np.int8]])
assert_type(kstest("norm", "norm", N=100), KstestResult[np.float64, np.int8])
assert_type(kstest(norm.rvs, "norm", N=100), KstestResult[np.float64, np.int8])

assert_type(kstest(_f32_1d, "norm"), KstestResult[np.float64 | Any, np.int8])
assert_type(kstest(_f32_2d, "norm"), KstestResult[onp.Array1D[np.float64 | Any], onp.Array1D[np.int8]])
assert_type(kstest(_f32_nd, "norm", axis=None), KstestResult[np.float64 | Any, np.int8])

assert_type(kstest(_f64_1d, _f64_1d), KstestResult[np.float64, np.int8])
assert_type(kstest(_f64_1d, _f64_2d), KstestResult[onp.Array1D[np.float64], onp.Array1D[np.int8]])
assert_type(kstest(_f64_2d, _f64_3d), KstestResult[onp.Array2D[np.float64], onp.Array2D[np.int8]])
assert_type(kstest(_f64_nd, _f64_nd), KstestResult[np.float64 | Any, np.int8 | Any])  # pyrefly:ignore[assert-type]
assert_type(kstest(_f64_3d, _f64_3d, axis=(1, 2)), KstestResult[np.float64 | Any, np.int8 | Any])
assert_type(kstest(_f64_2d, _f64_2d, axis=None), KstestResult[np.float64, np.int8])
assert_type(kstest(_f64_1d, _f64_1d, keepdims=True), KstestResult[onp.ArrayND[np.float64], onp.ArrayND[np.int8]])

assert_type(kstest(_f32_1d, _f32_1d), KstestResult[np.float32, np.int8])
assert_type(kstest(_f32_2d, _f32_2d), KstestResult[onp.Array1D[np.float32], onp.Array1D[np.int8]])
assert_type(kstest(_f32_nd, _f32_nd, axis=None), KstestResult[np.float32, np.int8])
assert_type(kstest(_f32_nd, _f32_nd, axis=(1, 2), keepdims=True), KstestResult[onp.ArrayND[np.float32], onp.ArrayND[np.int8]])
assert_type(kstest(_f32_1d, _f64_1d), KstestResult[np.float64 | Any, np.int8])
assert_type(kstest(_i64_1d, _f32_1d), KstestResult[np.float64 | Any, np.int8])
assert_type(kstest(_f16_1d, _f32_1d), KstestResult[np.float64 | Any, np.int8])
assert_type(kstest(_f16_2d, _f32_2d, axis=None), KstestResult[np.float64 | Any, np.int8])
assert_type(kstest(xp.ones(3), xp.ones(3)), KstestResult[Array, Array])
assert_type(kstest(_f32_3d, "norm"), KstestResult[onp.Array2D[np.float64 | Any], onp.Array2D[np.int8]])
assert_type(kstest(_f32_2d, "norm", axis=None), KstestResult[np.float64 | Any, np.int8])
assert_type(kstest(_f32_1d, "norm", keepdims=True), KstestResult[onp.ArrayND[np.float64 | Any], onp.ArrayND[np.int8]])
assert_type(kstest(_i64_2d, _i64_2d), KstestResult[onp.Array1D[np.float64], onp.Array1D[np.int8]])
assert_type(kstest(_f32_2d, _f64_2d), KstestResult[onp.Array1D[np.float64 | Any], onp.Array1D[np.int8]])
assert_type(kstest(_f32_1d, _f64_2d), KstestResult[onp.Array1D[np.float64 | Any], onp.Array1D[np.int8]])
assert_type(kstest(_f64_3d, _f64_3d), KstestResult[onp.Array2D[np.float64], onp.Array2D[np.int8]])
assert_type(kstest(_f32_3d, _f32_3d), KstestResult[onp.Array2D[np.float32], onp.Array2D[np.int8]])
assert_type(kstest(_f32_3d, _f64_3d), KstestResult[onp.Array2D[np.float64 | Any], onp.Array2D[np.int8]])
assert_type(kstest(_f32_1d, _f32_3d), KstestResult[onp.Array2D[np.float64 | Any], onp.Array2D[np.int8]])
assert_type(kstest(_f64_3d, _f32_3d, keepdims=True), KstestResult[onp.ArrayND[np.float64 | Any], onp.ArrayND[np.int8]])
assert_type(kstest(_i64_1d, _i64_nd), KstestResult[np.float64 | Any, np.int8 | Any])  # pyrefly:ignore[assert-type]
assert_type(kstest(_f32_1d, _f_f32), KstestResult[np.float64 | Any, np.int8])

# tiecorrect

assert_type(tiecorrect(_f64_1d), float)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

# ranksums

assert_type(ranksums(_f64_1d, _f64_1d), RanksumsResult[np.float64])
assert_type(ranksums(_f64_1d, _f64_2d), RanksumsResult[onp.Array1D[np.float64]])
assert_type(ranksums(_f64_1d, _f64_3d), RanksumsResult[onp.Array2D[np.float64]])
assert_type(ranksums(_f64_1d, _f64_nd), RanksumsResult[np.float64 | Any])  # pyrefly:ignore[assert-type]

assert_type(ranksums(_f64_2d, _f64_1d), RanksumsResult[onp.Array1D[np.float64]])
assert_type(ranksums(_i64_2d, _f64_2d), RanksumsResult[onp.Array1D[np.float64]])
assert_type(ranksums(_f32_2d, _f64_3d), RanksumsResult[onp.Array2D[np.float64]])
assert_type(ranksums(_f64_2d, _f64_nd), RanksumsResult[onp.ArrayND[np.float64]])  # pyrefly:ignore[assert-type]

assert_type(ranksums(_f64_3d, _f64_1d), RanksumsResult[onp.Array2D[np.float64]])
assert_type(ranksums(_f64_3d, _f64_3d), RanksumsResult[onp.Array2D[np.float64]])
assert_type(ranksums(_f64_nd, _f64_2d), RanksumsResult[onp.ArrayND[np.float64]])  # pyrefly:ignore[assert-type]
assert_type(ranksums(_f64_nd, _f64_nd), RanksumsResult[np.float64 | Any])  # pyrefly:ignore[assert-type]
assert_type(ranksums(_f64_3d, _f64_3d, axis=(1, 2)), RanksumsResult[np.float64 | Any])

assert_type(ranksums(_py_i_1d, _py_f_1d), RanksumsResult[np.float64])
assert_type(ranksums(_f32_nd, _f32_nd, axis=None), RanksumsResult[np.float64])
assert_type(ranksums(_f32_nd, _f32_nd, axis=(1, 2), keepdims=True), RanksumsResult[onp.ArrayND[np.float64]])

# kruskal

assert_type(kruskal(_f64_1d, _f64_1d), KruskalResult[np.float64])
assert_type(kruskal(_f32_1d, _f32_1d), KruskalResult[np.float32])
assert_type(kruskal(_f64_1d, _f64_2d), KruskalResult[onp.Array1D[np.float64]])
assert_type(kruskal(_f64_1d, _f64_3d), KruskalResult[onp.Array2D[np.float64]])
assert_type(kruskal(_f64_1d, _f64_nd), KruskalResult[np.float64 | Any])  # pyrefly:ignore[assert-type]

assert_type(kruskal(_f64_2d, _f64_1d), KruskalResult[onp.Array1D[np.float64]])
assert_type(kruskal(_f64_2d, _f64_2d), KruskalResult[onp.Array1D[np.float64]])
assert_type(kruskal(_f64_2d, _f64_3d), KruskalResult[onp.Array2D[np.float64]])
assert_type(kruskal(_f64_2d, _f64_nd), KruskalResult[onp.ArrayND[np.float64]])  # pyrefly:ignore[assert-type]

assert_type(kruskal(_f64_3d, _f64_1d), KruskalResult[onp.Array2D[np.float64]])
assert_type(kruskal(_f64_3d, _f64_2d), KruskalResult[onp.Array2D[np.float64]])
assert_type(kruskal(_f64_3d, _f64_3d), KruskalResult[onp.Array2D[np.float64]])
assert_type(kruskal(_f64_3d, _f64_nd), KruskalResult[onp.ArrayND[np.float64]])  # pyrefly:ignore[assert-type]

assert_type(kruskal(_f64_nd, _f64_1d), KruskalResult[np.float64 | Any])  # pyrefly:ignore[assert-type]
assert_type(kruskal(_f64_nd, _f64_2d), KruskalResult[onp.ArrayND[np.float64]])  # pyrefly:ignore[assert-type]
assert_type(kruskal(_f64_nd, _f64_3d), KruskalResult[onp.ArrayND[np.float64]])  # pyrefly:ignore[assert-type]
assert_type(kruskal(_f64_nd, _f64_nd), KruskalResult[np.float64 | Any])  # pyrefly:ignore[assert-type]
assert_type(kruskal(_f64_3d, _f64_3d, axis=(1, 2)), KruskalResult[onp.ArrayND[np.float64] | Any])
assert_type(kruskal(_f64_3d, _f64_3d, axis=(1, 2), keepdims=True), KruskalResult[onp.ArrayND[np.float64]])
assert_type(kruskal(xp.arange(8.0), xp.arange(8.0)), KruskalResult[Array])
assert_type(kruskal(_f32_2d, _f32_2d), KruskalResult[onp.Array1D[np.float32]])
assert_type(kruskal(_f32_3d, _f32_3d), KruskalResult[onp.Array2D[np.float32]])
assert_type(kruskal(_f32_3d, _f32_2d), KruskalResult[onp.ArrayND[np.float32] | Any])
assert_type(kruskal(_f64_3d, _f32_3d), KruskalResult[np.float64 | Any])
assert_type(kruskal(_f32_nd, _f32_nd), KruskalResult[np.float32 | Any])  # pyrefly:ignore[assert-type]
assert_type(kruskal(_f64_2d, _f64_2d, axis=None), KruskalResult[np.float64])
assert_type(kruskal(_f32_3d, _f32_3d, axis=None), KruskalResult[np.float32])

# friedmanchisquare

assert_type(friedmanchisquare(_py_i_1d, _py_f_1d, _py_i_1d), FriedmanchisquareResult[np.float64])
assert_type(friedmanchisquare(_i64_1d, _f64_1d, _i16_1d), FriedmanchisquareResult[np.float64])
assert_type(friedmanchisquare(_f64_1d, _f64_1d, _f64_1d), FriedmanchisquareResult[np.float64])
assert_type(friedmanchisquare(_f64_1d, _f64_1d, _f64_1d, _f64_1d, _f64_1d), FriedmanchisquareResult[np.float64])
assert_type(friedmanchisquare(_f32_1d, _f32_1d, _f32_1d), FriedmanchisquareResult[np.float32])
assert_type(friedmanchisquare(_f16_1d, _f16_1d, _f16_1d), FriedmanchisquareResult[np.float64 | Any])
assert_type(friedmanchisquare(_f32_1d, _f64_1d, _f32_1d), FriedmanchisquareResult[np.float64 | Any])

assert_type(friedmanchisquare(_f64_2d, _f64_2d, _f64_2d), FriedmanchisquareResult[onp.Array1D[np.float64]])
assert_type(friedmanchisquare(_f64_2d, _f64_2d, _f64_2d, axis=1), FriedmanchisquareResult[onp.Array1D[np.float64]])
assert_type(friedmanchisquare(_f32_2d, _f32_2d, _f32_2d), FriedmanchisquareResult[onp.Array1D[np.float32]])
assert_type(friedmanchisquare(_f16_2d, _f16_2d, _f16_2d), FriedmanchisquareResult[onp.Array1D[np.float64 | Any]])

assert_type(friedmanchisquare(_f64_3d, _f64_3d, _f64_3d), FriedmanchisquareResult[onp.Array2D[np.float64]])
assert_type(friedmanchisquare(_f32_3d, _f32_3d, _f32_3d), FriedmanchisquareResult[onp.Array2D[np.float32]])

assert_type(friedmanchisquare(_f64_1d, _f64_1d, _f64_1d, axis=None), FriedmanchisquareResult[np.float64])
assert_type(friedmanchisquare(_f64_2d, _f64_2d, _f64_2d, axis=None), FriedmanchisquareResult[np.float64])
assert_type(friedmanchisquare(_f32_2d, _f32_2d, _f32_2d, axis=None), FriedmanchisquareResult[np.float32])
assert_type(friedmanchisquare(_f64_3d, _f64_3d, _f64_3d, axis=(0, 1)), FriedmanchisquareResult[np.float64 | Any])

assert_type(friedmanchisquare(_i64_nd, _f64_nd, _f64_nd), FriedmanchisquareResult[np.float64 | Any])  # pyrefly:ignore[assert-type]
assert_type(friedmanchisquare(_f64_nd, _f64_nd, _f64_nd), FriedmanchisquareResult[np.float64 | Any])  # pyrefly:ignore[assert-type]
assert_type(friedmanchisquare(_f32_nd, _f32_nd, _f32_nd), FriedmanchisquareResult[np.float32 | Any])  # pyrefly:ignore[assert-type]
assert_type(friedmanchisquare(_f16_nd, _f16_nd, _f16_nd), FriedmanchisquareResult[np.float64 | Any])  # pyrefly:ignore[assert-type]

assert_type(friedmanchisquare(_f64_nd, _f64_nd, _f64_nd, keepdims=True), FriedmanchisquareResult[onp.ArrayND[np.float64]])
assert_type(friedmanchisquare(_f32_nd, _f32_nd, _f32_nd, keepdims=True), FriedmanchisquareResult[onp.ArrayND[np.float32]])
assert_type(
    friedmanchisquare(_f64_3d, _f64_3d, _f64_3d, axis=(0, 1), keepdims=True), FriedmanchisquareResult[onp.ArrayND[np.float64]]
)
assert_type(friedmanchisquare(xp.arange(8.0), xp.arange(8.0), xp.arange(8.0)), FriedmanchisquareResult[Array])
assert_type(friedmanchisquare(_f64_3d, _f32_3d, _f32_3d), FriedmanchisquareResult[onp.Array2D[np.float64 | Any]])
assert_type(friedmanchisquare(_f32_1d, _f32_3d, _f32_3d), FriedmanchisquareResult[np.float32 | Any])

# brunnermunzel

assert_type(brunnermunzel(_f64_1d, _f64_1d), BrunnerMunzelResult[np.float64])
assert_type(brunnermunzel(_f32_1d, _f32_1d), BrunnerMunzelResult[np.float32])
assert_type(brunnermunzel(_f64_1d, _f64_2d), BrunnerMunzelResult[onp.Array1D[np.float64]])
assert_type(brunnermunzel(_f64_1d, _f64_3d), BrunnerMunzelResult[onp.Array2D[np.float64]])
assert_type(brunnermunzel(_f64_1d, _f64_nd), BrunnerMunzelResult[np.float64 | Any])  # pyrefly:ignore[assert-type]

assert_type(brunnermunzel(_f64_2d, _f64_1d), BrunnerMunzelResult[onp.Array1D[np.float64]])
assert_type(brunnermunzel(_f64_2d, _f64_2d), BrunnerMunzelResult[onp.Array1D[np.float64]])
assert_type(brunnermunzel(_f64_2d, _f64_3d), BrunnerMunzelResult[onp.Array2D[np.float64]])
assert_type(brunnermunzel(_f64_2d, _f64_nd), BrunnerMunzelResult[onp.ArrayND[np.float64]])  # pyrefly:ignore[assert-type]

assert_type(brunnermunzel(_f64_3d, _f64_1d), BrunnerMunzelResult[onp.Array2D[np.float64]])
assert_type(brunnermunzel(_f64_3d, _f64_2d), BrunnerMunzelResult[onp.Array2D[np.float64]])
assert_type(brunnermunzel(_f64_3d, _f64_3d), BrunnerMunzelResult[onp.Array2D[np.float64]])
assert_type(brunnermunzel(_f64_3d, _f64_nd), BrunnerMunzelResult[onp.ArrayND[np.float64]])  # pyrefly:ignore[assert-type]

assert_type(brunnermunzel(_f64_nd, _f64_1d), BrunnerMunzelResult[np.float64 | Any])  # pyrefly:ignore[assert-type]
assert_type(brunnermunzel(_f64_nd, _f64_2d), BrunnerMunzelResult[onp.ArrayND[np.float64]])  # pyrefly:ignore[assert-type]
assert_type(brunnermunzel(_f64_nd, _f64_3d), BrunnerMunzelResult[onp.ArrayND[np.float64]])  # pyrefly:ignore[assert-type]
assert_type(brunnermunzel(_f64_nd, _f64_nd), BrunnerMunzelResult[np.float64 | Any])  # pyrefly:ignore[assert-type]
assert_type(brunnermunzel(_f64_3d, _f64_3d, axis=(1, 2)), BrunnerMunzelResult[onp.ArrayND[np.float64] | Any])
assert_type(brunnermunzel(_f64_3d, _f64_3d, axis=(1, 2), keepdims=True), BrunnerMunzelResult[onp.ArrayND[np.float64]])
assert_type(brunnermunzel(xp.arange(8.0), xp.arange(8.0)), BrunnerMunzelResult[Array])
assert_type(brunnermunzel(_f32_2d, _f32_2d), BrunnerMunzelResult[onp.Array1D[np.float32]])
assert_type(brunnermunzel(_f32_3d, _f32_3d), BrunnerMunzelResult[onp.Array2D[np.float32]])
assert_type(brunnermunzel(_f32_3d, _f32_2d), BrunnerMunzelResult[onp.ArrayND[np.float32] | Any])
assert_type(brunnermunzel(_f32_2d, _f64_2d), BrunnerMunzelResult[np.float64 | Any])
assert_type(brunnermunzel(_f32_nd, _f32_nd), BrunnerMunzelResult[np.float32 | Any])  # pyrefly:ignore[assert-type]
assert_type(brunnermunzel(_i64_nd, _i64_nd, axis=None), BrunnerMunzelResult[np.float64])
assert_type(brunnermunzel(_f32_nd, _f32_nd, axis=None), BrunnerMunzelResult[np.float32])

# combine_pvalues

assert_type(combine_pvalues(_py_f_1d), SignificanceResult[np.float64])
assert_type(combine_pvalues(_f32_1d), SignificanceResult[np.float32])
assert_type(combine_pvalues(_f64_1d), SignificanceResult[np.float64])
assert_type(combine_pvalues(_py_f_2d), SignificanceResult[onp.Array1D[np.float64]])
assert_type(combine_pvalues(_f32_2d), SignificanceResult[onp.Array1D[np.float32]])
assert_type(combine_pvalues(_f64_2d), SignificanceResult[onp.Array1D[np.float64]])
assert_type(combine_pvalues(_f64_2d, axis=(0, 1)), SignificanceResult[onp.ArrayND[np.float64] | Any])
# pyright 1.1.412 regression workaround on numpy<2.1
assert_subtype[SignificanceResult[np.float64 | Any]](combine_pvalues(_f64_nd))
assert_type(combine_pvalues(_i64_1d), SignificanceResult[np.float64 | Any])
assert_type(combine_pvalues([_f64_1d, _f64_1d], axis=1), SignificanceResult[np.float64 | Any])

assert_type(combine_pvalues(_py_f_1d, axis=None), SignificanceResult[np.float64])
assert_type(combine_pvalues(_f32_1d, axis=None), SignificanceResult[np.float32])
assert_type(combine_pvalues(_f64_1d, axis=None), SignificanceResult[np.float64])
assert_type(combine_pvalues(_py_f_2d, axis=None), SignificanceResult[np.float64])
assert_type(combine_pvalues(_f32_2d, axis=None), SignificanceResult[np.float32])
assert_type(combine_pvalues(_f64_2d, axis=None), SignificanceResult[np.float64])

assert_type(combine_pvalues(_py_f_1d, keepdims=True), SignificanceResult[onp.ArrayND[np.float64]])
assert_type(combine_pvalues(_f32_1d, keepdims=True), SignificanceResult[onp.Array1D[np.float32]])
assert_type(combine_pvalues(_f64_1d, keepdims=True), SignificanceResult[onp.Array1D[np.float64]])
assert_type(combine_pvalues(_py_f_2d, keepdims=True), SignificanceResult[onp.ArrayND[np.float64]])
assert_type(combine_pvalues(_f32_2d, keepdims=True), SignificanceResult[onp.Array2D[np.float32]])
assert_type(combine_pvalues(_f64_2d, axis=(0, 1), keepdims=True), SignificanceResult[onp.Array2D[np.float64]])
assert_type(combine_pvalues(xp.ones(3)), SignificanceResult[Array])

# fisher_exact

assert_type(fisher_exact(_f64_2d), SignificanceResult[float])
assert_type(fisher_exact(_i64_2d), SignificanceResult[float])
assert_type(fisher_exact(_bool_2d), SignificanceResult[float])
assert_type(fisher_exact(_py_i_2d), SignificanceResult[float])
assert_type(fisher_exact([[8, 2], [1, 5]]), SignificanceResult[float])

# quantile_test

assert_type(quantile_test(_f32_1d), QuantileTestResult[np.float32])
assert_type(quantile_test(_f64_1d), QuantileTestResult[np.float64])
assert_type(quantile_test(_i64_1d), QuantileTestResult[np.float64])
assert_type(quantile_test(_py_f_1d), QuantileTestResult[np.float64])
assert_type(quantile_test(_f64_2d), QuantileTestResult[onp.ArrayND[np.float64 | Any] | Any])
assert_type(quantile_test(_f32_2d, axis=None), QuantileTestResult[np.float32])
assert_type(quantile_test(_f64_2d, axis=None), QuantileTestResult[np.float64])
assert_type(quantile_test(_f64_1d, keepdims=True), QuantileTestResult[onp.ArrayND[np.float64 | Any] | Any])
assert_type(quantile_test(_f64_1d, q=_f64_1d, p=_f64_1d), QuantileTestResult[onp.ArrayND[np.float64 | Any] | Any])
assert_type(quantile_test(xp.arange(8.0)), QuantileTestResult[Array])
assert_type(quantile_test(_i64_2d, axis=None), QuantileTestResult[np.float64])

# wasserstein_distance, wasserstein_distance_nd, energy_distance

assert_type(wasserstein_distance(_f64_1d, _f64_1d), np.float64)
assert_type(wasserstein_distance(_py_f_1d, _py_f_1d), np.float64)
assert_type(wasserstein_distance_nd(_f64_1d, _f64_1d), np.float64)
assert_type(wasserstein_distance_nd(_f64_2d, _f64_2d), float | np.float64)
assert_type(energy_distance(_f64_1d, _f64_1d), np.float64)
assert_type(energy_distance(_py_f_1d, _py_f_1d), np.float64)

# expectile

assert_type(expectile(_f64_1d), np.float64)
assert_type(expectile(_f64_1d, _f32_0d), np.float64)
assert_type(expectile(_f64_2d), onp.Array1D[np.float64])
assert_type(expectile(_f64_3d), onp.ArrayND[np.float64] | Any)
assert_type(expectile(_f64_nd), Any)
assert_type(expectile(_f64_3d, axis=None), np.float64)
assert_type(expectile(_f64_nd, axis=None), np.float64)
assert_type(expectile(_f64_1d, axis=0), np.float64)
assert_type(expectile(_f64_2d, axis=1), onp.Array1D[np.float64])
assert_type(expectile(_f64_3d, axis=(0, 1)), onp.ArrayND[np.float64] | Any)
assert_type(expectile(_f64_1d, keepdims=True), onp.Array1D[np.float64])
assert_type(expectile(_f64_2d, keepdims=True), onp.Array2D[np.float64])
assert_type(expectile(_f64_3d, axis=(1, 2), keepdims=True), onp.Array3D[np.float64])
assert_type(expectile(_py_f_2d, keepdims=True), onp.ArrayND[np.float64])
assert_type(expectile(xp.ones(3)), Array)

# iqr

assert_type(iqr(1.5), np.float64)
assert_type(iqr(_f32_0d), np.float32)
assert_type(iqr(_py_i_1d), np.float64)
assert_type(iqr(_py_f_1d), np.float64)
assert_type(iqr(_i64_1d), np.float64)
assert_type(iqr(_f32_1d), np.float32)
assert_type(iqr(_f64_1d), np.float64)
assert_type(iqr(_py_i_2d), np.float64)
assert_type(iqr(_py_f_2d), np.float64)
assert_type(iqr(_i64_2d), np.float64)
assert_type(iqr(_f32_2d), np.float32)
assert_type(iqr(_f64_2d), np.float64)
assert_type(iqr(_i64_nd), np.float64)
assert_type(iqr(_f32_nd), np.float32)
assert_type(iqr(_f64_nd), np.float64)

assert_type(iqr(_py_i_1d, keepdims=True), onp.ArrayND[np.float64])
assert_type(iqr(_py_f_1d, keepdims=True), onp.ArrayND[np.float64])
assert_type(iqr(_i64_1d, keepdims=True), onp.ArrayND[np.float64])
assert_type(iqr(_f32_1d, keepdims=True), onp.ArrayND[np.float32])
assert_type(iqr(_f64_1d, keepdims=True), onp.ArrayND[np.float64])
assert_type(iqr(_py_i_2d, keepdims=True), onp.ArrayND[np.float64])
assert_type(iqr(_py_f_2d, keepdims=True), onp.ArrayND[np.float64])
assert_type(iqr(_i64_2d, keepdims=True), onp.ArrayND[np.float64])
assert_type(iqr(_f32_2d, keepdims=True), onp.ArrayND[np.float32])
assert_type(iqr(_f64_2d, keepdims=True), onp.ArrayND[np.float64])
assert_type(iqr(_i64_nd, keepdims=True), onp.ArrayND[np.float64])
assert_type(iqr(_f32_nd, keepdims=True), onp.ArrayND[np.float32])
assert_type(iqr(_f64_nd, keepdims=True), onp.ArrayND[np.float64])

assert_type(iqr(_py_i_1d, axis=1), onp.ArrayND[np.float64])
assert_type(iqr(_py_f_1d, axis=1), onp.ArrayND[np.float64])
assert_type(iqr(_i64_1d, axis=1), onp.ArrayND[np.float64])
assert_type(iqr(_f32_1d, axis=1), onp.ArrayND[np.float32])
assert_type(iqr(_f64_1d, axis=1), onp.ArrayND[np.float64])
assert_type(iqr(_py_i_2d, axis=1), onp.ArrayND[np.float64])
assert_type(iqr(_py_f_2d, axis=1), onp.ArrayND[np.float64])
assert_type(iqr(_i64_2d, axis=1), onp.ArrayND[np.float64])
assert_type(iqr(_f32_2d, axis=1), onp.ArrayND[np.float32])
assert_type(iqr(_f64_2d, axis=1), onp.ArrayND[np.float64])
assert_type(iqr(_i64_nd, axis=1), onp.ArrayND[np.float64])
assert_type(iqr(_f32_nd, axis=1), onp.ArrayND[np.float32])
assert_type(iqr(_f64_nd, axis=1), onp.ArrayND[np.float64])

assert_type(iqr(_f64_nd, rng=[10, 90]), np.float64)
assert_type(iqr(xp.ones(3)), Array)

# median_abs_deviation

assert_type(median_abs_deviation(_py_f_1d), np.float64)
assert_type(median_abs_deviation(_i16_1d), np.float64)
assert_type(median_abs_deviation(_f32_1d), np.float32)
assert_type(median_abs_deviation(_f32_nd, axis=None), np.float32)
assert_type(median_abs_deviation(_f32_nd, keepdims=True), onp.ArrayND[np.float32])
assert_type(median_abs_deviation(_f32_nd, axis=None, keepdims=True), onp.ArrayND[np.float32])
assert_type(median_abs_deviation(_f64_1d), np.float64)
assert_type(median_abs_deviation(_f64_nd, axis=None), np.float64)
assert_type(median_abs_deviation(_f64_nd, axis=(1, 2), keepdims=True), onp.ArrayND[np.float64])
assert_type(median_abs_deviation(_f64_nd, axis=None, keepdims=True), onp.ArrayND[np.float64])
assert_type(median_abs_deviation(_f64_1d, center=np.mean), np.float64)
assert_type(median_abs_deviation(_f32_1d, center=_center_f32), np.float32)
assert_type(median_abs_deviation(_i16_nd), onp.ArrayND[np.float64] | Any)  # pyrefly:ignore[assert-type]
assert_type(median_abs_deviation(_f64_nd), onp.ArrayND[np.float64] | Any)  # pyrefly:ignore[assert-type]
assert_type(median_abs_deviation(_f64_3d, axis=(1, 2)), onp.ArrayND[np.float64] | Any)

assert_type(median_abs_deviation(_f64_1d, scale=_f32_0d), np.float64)
assert_type(median_abs_deviation(_i64_2d, scale=_f64_1d), onp.ArrayND[np.float64] | Any)
assert_type(median_abs_deviation(_f64_2d, scale=_py_f_1d), onp.ArrayND[np.float64] | Any)
assert_type(median_abs_deviation(_f64_2d, scale=_f64_1d, keepdims=True), onp.ArrayND[np.float64])
assert_type(median_abs_deviation(xp.ones(3)), Array)
assert_type(median_abs_deviation(_i64_1d, axis=None), np.float64)
assert_type(median_abs_deviation(_i64_1d, keepdims=True), onp.ArrayND[np.float64])

# zscore

assert_type(zscore(_py_i_1d), onp.Array1D[np.float64])
assert_type(zscore(_py_f_1d), onp.Array1D[np.float64])
assert_type(zscore(_bool_1d), onp.Array1D[np.float64])
assert_type(zscore(_i16_1d), onp.Array1D[np.float64])
assert_type(zscore(_f32_1d), onp.Array1D[np.float32])
assert_type(zscore(_f64_1d), onp.Array1D[np.float64])
assert_type(zscore(_c64_1d), onp.Array1D[np.complex64])
assert_type(zscore(_c128_1d), onp.Array1D[np.complex128])

assert_type(zscore(_py_i_2d), onp.Array2D[np.float64])
assert_type(zscore(_py_f_2d), onp.Array2D[np.float64])
assert_type(zscore(_bool_2d), onp.Array2D[np.float64])
assert_type(zscore(_i16_2d), onp.Array2D[np.float64])
assert_type(zscore(_f32_2d), onp.Array2D[np.float32])
assert_type(zscore(_f64_2d), onp.Array2D[np.float64])
assert_type(zscore(_c64_2d), onp.Array2D[np.complex64])
assert_type(zscore(_c128_2d), onp.Array2D[np.complex128])

assert_type(zscore(_py_i_1d, axis=None), onp.Array1D[np.float64])
assert_type(zscore(_py_f_1d, axis=None), onp.Array1D[np.float64])
assert_type(zscore(_bool_1d, axis=None), onp.Array1D[np.float64])
assert_type(zscore(_i16_1d, axis=None), onp.Array1D[np.float64])
assert_type(zscore(_f32_1d, axis=None), onp.Array1D[np.float32])
assert_type(zscore(_f64_1d, axis=None), onp.Array1D[np.float64])
assert_type(zscore(_c64_1d, axis=None), onp.Array1D[np.complex64])
assert_type(zscore(_c128_1d, axis=None), onp.Array1D[np.complex128])

assert_type(zscore(_py_i_2d, axis=None), onp.Array2D[np.float64])
assert_type(zscore(_py_f_2d, axis=None), onp.Array2D[np.float64])
assert_type(zscore(_bool_2d, axis=None), onp.Array2D[np.float64])
assert_type(zscore(_i16_2d, axis=None), onp.Array2D[np.float64])
assert_type(zscore(_f32_2d, axis=None), onp.Array2D[np.float32])
assert_type(zscore(_f64_2d, axis=None), onp.Array2D[np.float64])
assert_type(zscore(_c64_2d, axis=None), onp.Array2D[np.complex64])
assert_type(zscore(_c128_2d, axis=None), onp.Array2D[np.complex128])
assert_type(zscore(xp.ones(3)), Array)
assert_type(zscore(_py_f_3d), onp.Array3D[np.float64])
assert_type(zscore(_py_c_1d), onp.Array1D[np.complex128])
assert_type(zscore(_py_c_2d), onp.Array2D[np.complex128])
assert_type(zscore(_py_c_3d), onp.Array3D[np.complex128])

# gzscore

assert_type(gzscore(_py_i_1d), onp.Array1D[np.float64])
assert_type(gzscore(_py_f_1d), onp.Array1D[np.float64])
assert_type(gzscore(_bool_1d), onp.Array1D[np.float64])
assert_type(gzscore(_i16_1d), onp.Array1D[np.float64])
assert_type(gzscore(_f32_1d), onp.Array1D[np.float32])
assert_type(gzscore(_f64_1d), onp.Array1D[np.float64])
assert_type(gzscore(_c64_1d), onp.Array1D[np.complex64])
assert_type(gzscore(_c128_1d), onp.Array1D[np.complex128])

assert_type(gzscore(_py_i_2d), onp.Array2D[np.float64])
assert_type(gzscore(_py_f_2d), onp.Array2D[np.float64])
assert_type(gzscore(_bool_2d), onp.Array2D[np.float64])
assert_type(gzscore(_i16_2d), onp.Array2D[np.float64])
assert_type(gzscore(_f32_2d), onp.Array2D[np.float32])
assert_type(gzscore(_f64_2d), onp.Array2D[np.float64])
assert_type(gzscore(_c64_2d), onp.Array2D[np.complex64])
assert_type(gzscore(_c128_2d), onp.Array2D[np.complex128])

assert_type(gzscore(_py_i_1d, axis=None), onp.Array1D[np.float64])
assert_type(gzscore(_py_f_1d, axis=None), onp.Array1D[np.float64])
assert_type(gzscore(_bool_1d, axis=None), onp.Array1D[np.float64])
assert_type(gzscore(_i16_1d, axis=None), onp.Array1D[np.float64])
assert_type(gzscore(_f32_1d, axis=None), onp.Array1D[np.float32])
assert_type(gzscore(_f64_1d, axis=None), onp.Array1D[np.float64])
assert_type(gzscore(_c64_1d, axis=None), onp.Array1D[np.complex64])
assert_type(gzscore(_c128_1d, axis=None), onp.Array1D[np.complex128])

assert_type(gzscore(_py_i_2d, axis=None), onp.Array2D[np.float64])
assert_type(gzscore(_py_f_2d, axis=None), onp.Array2D[np.float64])
assert_type(gzscore(_bool_2d, axis=None), onp.Array2D[np.float64])
assert_type(gzscore(_i16_2d, axis=None), onp.Array2D[np.float64])
assert_type(gzscore(_f32_2d, axis=None), onp.Array2D[np.float32])
assert_type(gzscore(_f64_2d, axis=None), onp.Array2D[np.float64])
assert_type(gzscore(_c64_2d, axis=None), onp.Array2D[np.complex64])
assert_type(gzscore(_c128_2d, axis=None), onp.Array2D[np.complex128])
assert_type(gzscore(xp.ones(3)), Array)
assert_type(gzscore(_py_f_3d), onp.Array3D[np.float64])
assert_type(gzscore(_py_c_1d), onp.Array1D[np.complex128])
assert_type(gzscore(_py_c_2d), onp.Array2D[np.complex128])
assert_type(gzscore(_py_c_3d), onp.Array3D[np.complex128])

# zmap

assert_type(zmap(_py_i_1d, _py_i_1d), onp.Array1D[np.float64])
assert_type(zmap(_py_f_1d, _py_f_1d), onp.Array1D[np.float64])
assert_type(zmap(_bool_1d, _bool_1d), onp.Array1D[np.float64])
assert_type(zmap(_i16_1d, _i16_1d), onp.Array1D[np.float64])
assert_type(zmap(_f32_1d, _f32_1d), onp.Array1D[np.float32])
assert_type(zmap(_f64_1d, _f64_1d), onp.Array1D[np.float64])
assert_type(zmap(_c64_1d, _c64_1d), onp.Array1D[np.complex64])
assert_type(zmap(_c128_1d, _c128_1d), onp.Array1D[np.complex128])

assert_type(zmap(_py_i_2d, _py_i_2d), onp.Array2D[np.float64])
assert_type(zmap(_py_f_2d, _py_f_2d), onp.Array2D[np.float64])
assert_type(zmap(_bool_2d, _bool_2d), onp.Array2D[np.float64])
assert_type(zmap(_i16_2d, _i16_2d), onp.Array2D[np.float64])
assert_type(zmap(_f32_2d, _f32_2d), onp.Array2D[np.float32])
assert_type(zmap(_f64_2d, _f64_2d), onp.Array2D[np.float64])
assert_type(zmap(_c64_2d, _c64_2d), onp.Array2D[np.complex64])
assert_type(zmap(_c128_2d, _c128_2d), onp.Array2D[np.complex128])

assert_type(zmap(_py_i_1d, _py_i_1d, axis=None), onp.Array1D[np.float64])
assert_type(zmap(_py_f_1d, _py_f_1d, axis=None), onp.Array1D[np.float64])
assert_type(zmap(_bool_1d, _bool_1d, axis=None), onp.Array1D[np.float64])
assert_type(zmap(_i16_1d, _i16_1d, axis=None), onp.Array1D[np.float64])
assert_type(zmap(_f32_1d, _f32_1d, axis=None), onp.Array1D[np.float32])
assert_type(zmap(_f64_1d, _f64_1d, axis=None), onp.Array1D[np.float64])
assert_type(zmap(_c64_1d, _c64_1d, axis=None), onp.Array1D[np.complex64])
assert_type(zmap(_c128_1d, _c128_1d, axis=None), onp.Array1D[np.complex128])

assert_type(zmap(_py_i_2d, _py_i_2d, axis=None), onp.Array2D[np.float64])
assert_type(zmap(_py_f_2d, _py_f_2d, axis=None), onp.Array2D[np.float64])
assert_type(zmap(_bool_2d, _bool_2d, axis=None), onp.Array2D[np.float64])
assert_type(zmap(_i16_2d, _i16_2d, axis=None), onp.Array2D[np.float64])
assert_type(zmap(_f32_2d, _f32_2d, axis=None), onp.Array2D[np.float32])
assert_type(zmap(_f64_2d, _f64_2d, axis=None), onp.Array2D[np.float64])
assert_type(zmap(_c64_2d, _c64_2d, axis=None), onp.Array2D[np.complex64])
assert_type(zmap(_c128_2d, _c128_2d, axis=None), onp.Array2D[np.complex128])

assert_type(zmap(_f32_1d, _f64_1d), onp.Array1D[np.float64])
assert_type(zmap(_f32_2d, _f32_1d), onp.Array2D[np.float32])
assert_type(zmap(_f32_nd, _f64_nd), onp.ArrayND[Any])
assert_type(zmap(_f32_nd, _c128_nd), onp.ArrayND[Any])
assert_type(zmap(_c64_nd, _c128_nd), onp.ArrayND[Any])
assert_type(zmap(_f32_1d, _c64_1d), onp.ArrayND[np.complex128 | Any])
assert_type(zmap(_c64_1d, _f64_1d), onp.ArrayND[np.complex128 | Any])
assert_type(zmap(_f32_0d, _f32_1d), onp.ArrayND[np.float64 | Any, tuple[int] | tuple[Any, ...]])
assert_type(zmap(1j, _c128_1d), onp.ArrayND[np.complex128 | Any])
assert_type(zmap(xp.ones(3), xp.ones(3)), Array)
assert_type(zmap(_f32_2d, _f64_2d), onp.Array2D[np.float64])
assert_type(zmap(_py_c_1d, _py_c_1d), onp.Array1D[np.complex128])
assert_type(zmap(_f64_1d, _c128_1d), onp.Array1D[np.complex128])
assert_type(zmap(_py_c_2d, _py_c_2d), onp.Array2D[np.complex128])
assert_type(zmap(_c128_1d, _c128_2d), onp.Array2D[np.complex128])

# siegelslopes

assert_type(siegelslopes(_f64_1d), SiegelslopesResult[np.float64])
assert_type(siegelslopes(_f64_nd, axis=None), SiegelslopesResult[np.float64])
assert_type(siegelslopes(_f64_2d, axis=0), SiegelslopesResult[onp.Array1D[np.float64]])
assert_type(siegelslopes(_f64_nd, keepdims=True), SiegelslopesResult[onp.ArrayND[np.float64]])
assert_type(siegelslopes(xp.arange(8.0)), SiegelslopesResult[Array])

# theilslopes

assert_type(theilslopes(_f64_1d), TheilslopesResult[np.float64])
assert_type(theilslopes(_f64_nd, axis=None), TheilslopesResult[np.float64])
assert_type(theilslopes(_f64_2d, axis=0), TheilslopesResult[onp.Array1D[np.float64]])
assert_type(theilslopes(_f64_nd, keepdims=True), TheilslopesResult[onp.ArrayND[np.float64]])
assert_type(theilslopes(xp.arange(8.0)), TheilslopesResult[Array])
