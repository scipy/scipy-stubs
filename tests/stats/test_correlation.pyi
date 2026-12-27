# type-tests for `stats/_correlation.pyi`

from typing import Any, assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
from array_api_strict._array_object import Array

from scipy.stats import chatterjeexi, siegelslopes, spearmanrho, theilslopes
from scipy.stats._stats_py import SignificanceResult

###

_f32_1d: onp.Array1D[np.float32]
_f32_2d: onp.Array2D[np.float32]
_f32_3d: onp.Array3D[np.float32]
_f32_nd: onp.ArrayND[np.float32]
_f64_1d: onp.Array1D[np.float64]
_f64_2d: onp.Array2D[np.float64]
_f64_3d: onp.Array3D[np.float64]
_f64_nd: onp.ArrayND[np.float64]

###

# chatterjeexi
assert_type(chatterjeexi(_f64_1d, _f64_1d).statistic, np.float64)
assert_type(chatterjeexi(_f32_1d, _f32_1d).statistic, np.float32)
assert_type(chatterjeexi(_f64_2d, _f64_2d).statistic, onp.Array1D[np.float64])
assert_type(chatterjeexi(_f32_2d, _f32_2d).statistic, onp.Array1D[np.float32])
assert_type(chatterjeexi(_f64_2d, _f64_2d, axis=(0, 1), keepdims=True).statistic, onp.ArrayND[np.float64])
assert_type(chatterjeexi(_f32_2d, _f32_2d, axis=(0, 1), keepdims=True).statistic, onp.ArrayND[np.float32])
assert_type(chatterjeexi(_f32_1d, _f64_1d).statistic, np.float64 | Any)
assert_type(chatterjeexi(_f64_nd, _f64_nd).statistic, np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(chatterjeexi(_f64_1d, _f64_nd).statistic, np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(chatterjeexi(_f32_nd, _f32_nd).statistic, np.float32 | Any)  # pyrefly:ignore[assert-type]
assert_type(chatterjeexi(_f32_1d, _f32_nd).statistic, np.float32 | Any)  # pyrefly:ignore[assert-type]
assert_type(chatterjeexi(_f64_2d, _f64_2d, axis=(0, 1)).statistic, np.float64 | Any)
assert_type(chatterjeexi(_f64_1d, _f64_1d, axis=None).statistic, np.float64)
assert_type(chatterjeexi(_f64_2d, _f64_2d, axis=None).statistic, np.float64 | Any)
assert_type(chatterjeexi(xp.arange(8.0), xp.arange(8.0)), SignificanceResult[Array])
assert_type(chatterjeexi(_f64_2d, _f64_1d).statistic, onp.Array1D[np.float64])

# spearmanrho
assert_type(spearmanrho(_f64_1d, _f64_1d).statistic, np.float64)
assert_type(spearmanrho(_f32_1d, _f32_1d).statistic, np.float32)
assert_type(spearmanrho(_f64_2d, _f64_2d).statistic, onp.Array1D[np.float64])
assert_type(spearmanrho(_f32_2d, _f32_2d).statistic, onp.Array1D[np.float32])
assert_type(spearmanrho(_f64_2d, _f64_2d, axis=(0, 1), keepdims=True).statistic, onp.ArrayND[np.float64])
assert_type(spearmanrho(_f32_2d, _f32_2d, axis=(0, 1), keepdims=True).statistic, onp.ArrayND[np.float32])
assert_type(spearmanrho(_f32_1d, _f64_1d).statistic, np.float64 | Any)
assert_type(spearmanrho(_f64_nd, _f64_nd).statistic, np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(spearmanrho(_f64_1d, _f64_nd).statistic, np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(spearmanrho(_f32_nd, _f32_nd).statistic, np.float32 | Any)  # pyrefly:ignore[assert-type]
assert_type(spearmanrho(_f32_1d, _f32_nd).statistic, np.float32 | Any)  # pyrefly:ignore[assert-type]
assert_type(spearmanrho(_f64_2d, _f64_2d, axis=(0, 1)).statistic, np.float64 | Any)
assert_type(spearmanrho(_f64_1d, _f64_1d, axis=None).statistic, np.float64)
assert_type(spearmanrho(_f64_2d, _f64_2d, axis=None).statistic, np.float64 | Any)
assert_type(spearmanrho(xp.arange(8.0), xp.arange(8.0)), SignificanceResult[Array])
assert_type(spearmanrho(_f64_2d, _f64_1d).statistic, onp.Array1D[np.float64])

# theilslopes
assert_type(theilslopes(_f64_1d).slope, np.float64)
assert_type(theilslopes(_f32_1d).slope, np.float32)
assert_type(theilslopes(_f32_1d, _f32_1d).slope, np.float32)
assert_type(theilslopes(_f64_1d, method="joint").slope, np.float64)
assert_type(theilslopes(_f32_2d, axis=0).slope, onp.Array1D[np.float32])
assert_type(theilslopes(_f32_2d, axis=(0, 1), keepdims=True).slope, onp.ArrayND[np.float32])
assert_type(theilslopes(_f32_1d, _f64_1d).slope, np.float64 | Any)
assert_type(theilslopes(_f64_nd, axis=0).slope, np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(theilslopes(_f64_nd, _f64_2d, axis=0).slope, onp.Array1D[np.float64])  # pyrefly:ignore[assert-type]
assert_type(theilslopes(_f64_2d, axis=(0, 1)).slope, np.float64 | Any)
assert_type(theilslopes(_f64_1d, axis=0).slope, np.float64)
assert_type(theilslopes(_f64_3d, axis=0).slope, onp.Array2D[np.float64])
assert_type(theilslopes(_f32_3d, axis=0).slope, onp.Array2D[np.float32])

# siegelslopes
assert_type(siegelslopes(_f64_1d).slope, np.float64)
assert_type(siegelslopes(_f32_1d).slope, np.float32)
assert_type(siegelslopes(_f32_1d, _f32_1d).slope, np.float32)
assert_type(siegelslopes(_f32_2d, axis=0).slope, onp.Array1D[np.float32])
assert_type(siegelslopes(_f32_2d, axis=(0, 1), keepdims=True).slope, onp.ArrayND[np.float32])
assert_type(siegelslopes(_f32_1d, _f64_1d).slope, np.float64 | Any)
assert_type(siegelslopes(_f64_nd, axis=0).slope, np.float64 | Any)  # pyrefly:ignore[assert-type]
assert_type(siegelslopes(_f64_nd, _f64_2d, axis=0).slope, onp.Array1D[np.float64])  # pyrefly:ignore[assert-type]
assert_type(siegelslopes(_f64_2d, axis=(0, 1)).slope, np.float64 | Any)
assert_type(siegelslopes(_f64_1d, axis=0).slope, np.float64)
assert_type(siegelslopes(_f64_3d, axis=0).slope, onp.Array2D[np.float64])
assert_type(siegelslopes(_f32_3d, axis=0).slope, onp.Array2D[np.float32])
