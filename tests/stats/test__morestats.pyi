# type-tests for `stats/_morestats.pyi`

from typing import Any, assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
from array_api_strict._array_object import Array
from matplotlib.axes import Axes
from optype.test import assert_subtype

from scipy.stats import (
    MonteCarloMethod,
    anderson,
    anderson_ksamp,
    ansari,
    bartlett,
    bayes_mvs,
    false_discovery_control,
    fligner,
    kstat,
    kstatvar,
    levene,
    median_test,
    mood,
    mvsdist,
    ppcc_max,
    ppcc_plot,
    probplot,
    shapiro,
    wilcoxon,
)
from scipy.stats._distn_infrastructure import rv_continuous_frozen
from scipy.stats._morestats import (
    AnsariResult,
    BartlettResult,
    FlignerResult,
    LeveneResult,
    Mean,
    MedianTestResult,
    ShapiroResult,
    Std_dev,
    Variance,
    WilcoxonResult,
)
from scipy.stats._stats_py import SignificanceResult

###

_i64_0d: np.int64
_f16_1d: onp.Array1D[np.float16]

_f32_1d: onp.Array1D[np.float32]
_f32_2d: onp.Array2D[np.float32]
_f32_nd: onp.ArrayND[np.float32]

_f64_1d: onp.Array1D[np.float64]
_f64_2d: onp.Array2D[np.float64]
_f64_nd: onp.ArrayND[np.float64]

_py_f: float
_py_i_1d: list[int]
_py_f_1d: list[float]
_py_f_2d: list[list[float]]

_ax: Axes
_mc_method: MonteCarloMethod

class _CustomDist:
    def ppf(self, q: onp.ArrayND[np.float64], c: float) -> onp.ArrayND[np.float64]: ...

class _CustomPlot:
    def plot(self, *args: object) -> None: ...
    def text(self, x: float, y: float, s: str) -> None: ...

_custom_dist: _CustomDist
_custom_plot: _CustomPlot

###
# bayes_mvs

assert_type(bayes_mvs(_py_f_1d), tuple[Mean, Variance, Std_dev])
assert_type(bayes_mvs(_f64_1d), tuple[Mean, Variance, Std_dev])
assert_type(bayes_mvs(_f64_1d)[0].statistic, np.float64)
assert_type(bayes_mvs(_f64_1d)[0].minmax, tuple[np.float64, np.float64])

###
# mvsdist

assert_subtype[rv_continuous_frozen](mvsdist(_f64_1d)[0])
assert_subtype[rv_continuous_frozen](mvsdist(_f64_1d)[1])
assert_subtype[rv_continuous_frozen](mvsdist(_f64_1d)[2])

###
# kstat

assert_type(kstat(_f64_nd), np.float64)
assert_type(kstat(_f64_nd, axis=None), np.float64)
assert_type(kstat(_f64_nd, axis=(1, 2)), onp.ArrayND[np.float64] | Any)
assert_type(kstat(_f64_nd, axis=(1, 2), keepdims=True), onp.ArrayND[np.float64])

###
# kstatvar

assert_type(kstatvar(_f64_nd), np.float64)
assert_type(kstatvar(_f64_nd, axis=None), np.float64)
assert_type(kstatvar(_f64_nd, axis=(1, 2)), onp.ArrayND[np.float64] | Any)
assert_type(kstatvar(_f64_nd, axis=(1, 2), keepdims=True), onp.ArrayND[np.float64])

###
# probplot

type _tuple3[T] = tuple[T, T, T]  # ruff: ignore[snake-case-type-alias]

assert_type(probplot(_py_i_1d), tuple[tuple[onp.Array1D[np.float64], onp.ArrayND[np.float64 | Any]], _tuple3[np.float64]])
assert_type(probplot(_f32_1d), tuple[tuple[onp.Array1D[np.float64], onp.ArrayND[np.float32]], _tuple3[np.float64]])
assert_type(probplot(_f64_1d), tuple[tuple[onp.Array1D[np.float64], onp.ArrayND[np.float64]], _tuple3[np.float64]])
assert_type(probplot(_py_i_1d, fit=False), tuple[onp.Array1D[np.float64], onp.ArrayND[np.float64 | Any]])
assert_type(probplot(_f32_1d, fit=False), tuple[onp.Array1D[np.float64], onp.ArrayND[np.float32]])
assert_type(probplot(_f64_1d, sparams=None, fit=False), tuple[onp.Array1D[np.float64], onp.ArrayND[np.float64]])
assert_type(probplot(_f64_1d, plot=_ax), tuple[tuple[onp.Array1D[np.float64], onp.ArrayND[np.float64]], _tuple3[np.float64]])
assert_type(probplot(_f64_1d, dist="landau"), tuple[tuple[onp.Array1D[np.float64], onp.ArrayND[np.float64]], _tuple3[np.float64]])
assert_type(
    probplot(_f64_1d, _py_f, _custom_dist, plot=_custom_plot),
    tuple[tuple[onp.Array1D[np.float64], onp.ArrayND[np.float64]], _tuple3[np.float64]],
)
assert_type(probplot(_py_i_1d, _py_f), tuple[tuple[onp.Array1D[np.float64], onp.ArrayND[np.float64 | Any]], _tuple3[np.float64]])
assert_type(probplot(_f32_1d, _py_f), tuple[tuple[onp.Array1D[np.float64], onp.ArrayND[np.float32]], _tuple3[np.float64]])
assert_type(probplot(_f64_1d, _py_f), tuple[tuple[onp.Array1D[np.float64], onp.ArrayND[np.float64]], _tuple3[np.float64]])
assert_type(probplot(_py_i_1d, _py_f_1d, fit=False), tuple[onp.Array1D[np.float64], onp.ArrayND[np.float64 | Any]])
assert_type(probplot(_f32_1d, _py_f_1d, fit=False), tuple[onp.Array1D[np.float64], onp.ArrayND[np.float32]])
assert_type(probplot(_f64_1d, _py_f_1d, fit=False), tuple[onp.Array1D[np.float64], onp.ArrayND[np.float64]])
assert_type(
    probplot(_py_f_1d), tuple[tuple[onp.Array1D[np.float64], onp.ArrayND[np.float64]], tuple[np.float64, np.float64, np.float64]]
)
assert_type(probplot(_py_f_1d, fit=False), tuple[onp.Array1D[np.float64], onp.ArrayND[np.float64]])
assert_type(
    probplot(_py_f_1d, 2.0, "gamma"),
    tuple[tuple[onp.Array1D[np.float64], onp.ArrayND[np.float64]], tuple[np.float64, np.float64, np.float64]],
)
assert_type(probplot(_py_f_1d, 2.0, "gamma", fit=False), tuple[onp.Array1D[np.float64], onp.ArrayND[np.float64]])

###
# ppcc_max

assert_type(ppcc_max(_f64_1d), np.float64)
assert_type(ppcc_max(_f64_2d), np.float64)
assert_type(ppcc_max(_f64_1d, dist="dweibull"), np.float64)

###
# ppcc_plot

assert_type(ppcc_plot(_f64_1d, 0.0, 2.0), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]])
assert_type(ppcc_plot(_f64_1d, 0.0, 2.0, plot=_ax), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]])
assert_type(ppcc_plot(_f64_1d, 0.0, 2.0, N=_i64_0d), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]])
assert_type(ppcc_plot(_f64_1d, 1.0, 2.0, "dweibull"), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]])
assert_type(ppcc_plot(_f64_1d, 1.0, 2.0, _custom_dist, _custom_plot), tuple[onp.ArrayND[np.float64], onp.ArrayND[np.float64]])

###
# anderson

assert_type(anderson(_f64_nd), SignificanceResult[np.float64 | Any])  # pyrefly:ignore[assert-type]
assert_type(anderson(_f64_1d), SignificanceResult[np.float64])
assert_type(anderson(_f32_1d), SignificanceResult[np.float32])
assert_type(anderson(_f32_1d, "logistic"), SignificanceResult[np.float64])
assert_type(anderson(_f32_1d, method=_mc_method), SignificanceResult[np.float64 | Any])
assert_type(anderson(_f64_2d, axis=None), SignificanceResult[np.float64])
assert_type(anderson(_f64_2d), SignificanceResult[onp.ArrayND[np.float64] | Any])
assert_type(anderson(xp.arange(8.0)), SignificanceResult[Array])

###
# anderson_ksamp

assert_type(anderson_ksamp([_f64_nd, _f64_nd]), SignificanceResult[np.float64 | Any])  # pyrefly:ignore[assert-type]
assert_type(anderson_ksamp([_f64_1d, _f64_1d]), SignificanceResult[np.float64])
assert_type(anderson_ksamp([_f32_1d, _f32_1d]), SignificanceResult[np.float32])
assert_type(anderson_ksamp([_f64_2d, _f64_2d], axis=None), SignificanceResult[np.float64])
assert_type(anderson_ksamp([_f64_2d, _f64_2d]), SignificanceResult[onp.ArrayND[np.float64] | Any])
assert_type(anderson_ksamp([xp.arange(8.0), xp.arange(8.0)]), SignificanceResult[Array])

###
# shapiro

assert_type(shapiro(_f64_nd), ShapiroResult[np.float64])
assert_type(shapiro(_f64_nd, axis=None), ShapiroResult[np.float64])
assert_type(shapiro(_f64_nd, axis=(1, 2)), ShapiroResult[onp.ArrayND[np.float64] | Any])
assert_type(shapiro(_f64_nd, axis=(1, 2), keepdims=True), ShapiroResult[onp.ArrayND[np.float64]])

###
# ansari

assert_type(ansari(_f64_nd, _f64_nd, axis=None), AnsariResult[np.float64])
assert_type(ansari(_f64_nd, _f64_nd, axis=(1, 2), keepdims=True), AnsariResult[onp.ArrayND[np.float64]])
assert_type(ansari(_f64_2d, _f64_2d, axis=(0, 1)), AnsariResult[onp.ArrayND[np.float64] | Any])
assert_type(ansari(_py_f_1d, _py_f_1d), AnsariResult[np.float64])
assert_type(ansari(_f32_1d, _f32_1d), AnsariResult[np.float32])
assert_type(ansari(_f64_nd, _f64_nd), AnsariResult[np.float64 | Any])  # pyrefly:ignore[assert-type]
assert_type(ansari(_f64_1d, _f64_nd), AnsariResult[np.float64 | Any])  # pyrefly:ignore[assert-type]
assert_type(ansari(_f32_nd, _f32_nd), AnsariResult[np.float32 | Any])  # pyrefly:ignore[assert-type]
assert_type(ansari(_f32_1d, _f32_nd), AnsariResult[np.float32 | Any])  # pyrefly:ignore[assert-type]

###
# bartlett

assert_type(bartlett(_f64_nd, _f64_nd, axis=None), BartlettResult[np.float64])
assert_type(bartlett(_f64_nd, _f64_nd, axis=(1, 2), keepdims=True), BartlettResult[onp.ArrayND[np.float64]])
assert_type(bartlett(_f64_2d, _f64_2d, axis=(0, 1)), BartlettResult[onp.ArrayND[np.float64] | Any])
assert_type(bartlett(_py_f_1d, _py_f_1d), BartlettResult[np.float64])
assert_type(bartlett(_f32_1d, _f32_1d), BartlettResult[np.float32])
assert_type(bartlett(_f64_nd, _f64_nd), BartlettResult[np.float64 | Any])  # pyrefly:ignore[assert-type]
assert_type(bartlett(_f64_1d, _f64_nd), BartlettResult[np.float64 | Any])  # pyrefly:ignore[assert-type]
assert_type(bartlett(_f32_nd, _f32_nd), BartlettResult[np.float32 | Any])  # pyrefly:ignore[assert-type]
assert_type(bartlett(_f32_1d, _f32_nd), BartlettResult[np.float32 | Any])  # pyrefly:ignore[assert-type]

###
# levene

assert_type(levene(_f64_2d, _f64_2d, axis=(0, 1)), LeveneResult[onp.ArrayND[np.float64] | Any])
assert_type(levene(_f64_nd, _f64_nd, axis=None), LeveneResult[np.float64])
assert_type(levene(_f64_nd, _f64_nd, axis=(1, 2), keepdims=True), LeveneResult[onp.ArrayND[np.float64]])
assert_type(levene(_py_f_1d, _py_f_1d), LeveneResult[np.float64])
assert_type(levene(_f32_1d, _f32_1d), LeveneResult[np.float32])
assert_type(levene(_f64_nd, _f64_nd), LeveneResult[np.float64 | Any])  # pyrefly:ignore[assert-type]
assert_type(levene(_f64_1d, _f64_nd), LeveneResult[np.float64 | Any])  # pyrefly:ignore[assert-type]
assert_type(levene(_f32_nd, _f32_nd), LeveneResult[np.float32 | Any])  # pyrefly:ignore[assert-type]
assert_type(levene(_f32_1d, _f32_nd), LeveneResult[np.float32 | Any])  # pyrefly:ignore[assert-type]
assert_type(levene(*_py_f_2d), LeveneResult[np.float64])

###
# fligner

assert_type(fligner(_f64_nd, _f64_nd, axis=None), FlignerResult[np.float64])
assert_type(fligner(_f64_nd, _f64_nd, axis=(1, 2), keepdims=True), FlignerResult[onp.ArrayND[np.float64]])
assert_type(fligner(_f64_2d, _f64_2d, axis=(0, 1)), FlignerResult[onp.ArrayND[np.float64] | Any])
assert_type(fligner(_py_f_1d, _py_f_1d), FlignerResult[np.float64])
assert_type(fligner(_f32_1d, _f32_1d), FlignerResult[np.float32])
assert_type(fligner(_f64_nd, _f64_nd), FlignerResult[np.float64 | Any])  # pyrefly:ignore[assert-type]
assert_type(fligner(_f64_1d, _f64_nd), FlignerResult[np.float64 | Any])  # pyrefly:ignore[assert-type]
assert_type(fligner(_f32_nd, _f32_nd), FlignerResult[np.float32 | Any])  # pyrefly:ignore[assert-type]
assert_type(fligner(_f32_1d, _f32_nd), FlignerResult[np.float32 | Any])  # pyrefly:ignore[assert-type]

###
# mood

assert_type(mood(_f64_nd, _f64_nd, None), SignificanceResult[np.float64])
assert_type(mood(_f64_nd, _f64_nd, axis=(1, 2), keepdims=True), SignificanceResult[onp.ArrayND[np.float64]])
assert_type(mood(_f64_2d, _f64_2d, axis=(0, 1)), SignificanceResult[onp.ArrayND[np.float64] | Any])
assert_type(mood(_py_f_1d, _py_f_1d), SignificanceResult[np.float64])
assert_type(mood(_f32_1d, _f32_1d), SignificanceResult[np.float32])
assert_type(mood(_f64_nd, _f64_nd), SignificanceResult[np.float64 | Any])  # pyrefly:ignore[assert-type]
assert_type(mood(_f64_1d, _f64_nd), SignificanceResult[np.float64 | Any])  # pyrefly:ignore[assert-type]
assert_type(mood(_f32_nd, _f32_nd), SignificanceResult[np.float32 | Any])  # pyrefly:ignore[assert-type]
assert_type(mood(_f32_1d, _f32_nd), SignificanceResult[np.float32 | Any])  # pyrefly:ignore[assert-type]

###
# wilcoxon

assert_type(wilcoxon(_f64_nd, axis=None), WilcoxonResult[np.float64])
assert_type(wilcoxon(_f64_nd, axis=(1, 2), keepdims=True), WilcoxonResult[onp.ArrayND[np.float64]])
assert_type(wilcoxon(_f64_1d), WilcoxonResult[np.float64])
assert_type(wilcoxon(_f64_1d, _f64_1d), WilcoxonResult[np.float64])
assert_type(wilcoxon(_f64_2d), WilcoxonResult[onp.Array1D[np.float64]])
assert_type(wilcoxon(_f64_2d, _f64_2d), WilcoxonResult[onp.Array1D[np.float64]])
assert_type(wilcoxon(_f64_nd, _f64_nd), WilcoxonResult[np.float64 | Any])  # pyrefly:ignore[assert-type]
assert_type(wilcoxon(_f32_nd), WilcoxonResult[np.float32 | Any])  # pyrefly:ignore[assert-type]
assert_type(wilcoxon(_f64_2d, _f64_2d, axis=(0, 1)), WilcoxonResult[onp.ArrayND[np.float64] | Any])
assert_type(wilcoxon(_f64_1d)[0], np.float64)

###
# median_test

assert_type(median_test(_f64_1d, _f64_1d), MedianTestResult[np.float64])
assert_type(median_test(_f64_1d, _f64_1d, _f64_1d), MedianTestResult[np.float64])
assert_type(median_test(_f64_1d, _f64_1d)[3], onp.Array2D[np.int_])
assert_type(median_test(_f32_1d, _f32_1d), MedianTestResult[np.float32])
assert_type(median_test(_f64_nd, _f64_nd), MedianTestResult[np.float64 | Any, np.float64 | Any, onp.ArrayND[np.int_] | Any])  # pyrefly:ignore[assert-type]
assert_type(median_test(_f64_1d, _f64_nd), MedianTestResult[np.float64 | Any, np.float64 | Any, onp.ArrayND[np.int_] | Any])  # pyrefly:ignore[assert-type]
assert_type(
    median_test(_f64_2d, _f64_2d),
    MedianTestResult[onp.ArrayND[np.float64] | Any, onp.ArrayND[np.float64] | Any, onp.ArrayND[np.int_] | Any],
)

assert_type(shapiro(_f32_1d).statistic, np.float32)
assert_type(shapiro(_f32_1d, keepdims=True).statistic, onp.ArrayND[np.float32])
assert_type(shapiro(xp.arange(8.0)), ShapiroResult[Array])
assert_type(shapiro(_py_i_1d), ShapiroResult[np.float64])
assert_type(shapiro(_py_i_1d, keepdims=True), ShapiroResult[onp.ArrayND[np.float64]])
assert_type(ansari(_f32_1d, _f32_1d, axis=None).statistic, np.float32)
assert_type(ansari(xp.arange(8.0), xp.arange(8.0)), AnsariResult[Array])
assert_type(ansari(_f32_nd, _f32_nd, keepdims=True), AnsariResult[onp.ArrayND[np.float32]])
assert_type(bartlett(_f32_1d, _f32_1d, axis=None).statistic, np.float32)
assert_type(bartlett(xp.arange(8.0), xp.arange(8.0)), BartlettResult[Array])
assert_type(bartlett(_f32_1d, _f32_1d, keepdims=True), BartlettResult[onp.ArrayND[np.float32]])
assert_type(levene(_f32_1d, _f32_1d, axis=None).statistic, np.float32)
assert_type(levene(xp.arange(8.0), xp.arange(8.0)), LeveneResult[Array])
assert_type(levene(_f32_nd, _f32_nd, keepdims=True), LeveneResult[onp.ArrayND[np.float32]])
assert_type(fligner(_f32_1d, _f32_1d, axis=None).statistic, np.float32)
assert_type(fligner(xp.arange(8.0), xp.arange(8.0)), FlignerResult[Array])
assert_type(fligner(_f32_nd, _f32_nd, keepdims=True), FlignerResult[onp.ArrayND[np.float32]])
assert_type(mood(_f32_1d, _f32_1d, None).statistic, np.float32)
assert_type(mood(xp.arange(8.0), xp.arange(8.0)), SignificanceResult[Array])
assert_type(mood(_f32_1d, _f32_1d, keepdims=True), SignificanceResult[onp.ArrayND[np.float32]])
assert_type(wilcoxon(_f32_1d).statistic, np.float32)
assert_type(wilcoxon(xp.arange(8.0)), WilcoxonResult[Array])
assert_type(wilcoxon(_f32_2d), WilcoxonResult[onp.Array1D[np.float32]])
assert_type(wilcoxon(_f32_1d, axis=None), WilcoxonResult[np.float32])
assert_type(wilcoxon(_f64_1d, mode="approx"), WilcoxonResult[np.float64 | Any])
assert_type(kstat(_f32_1d), np.float32)
assert_type(kstat(xp.ones(3)), Array)
assert_type(kstat(_py_i_1d), np.float64)
assert_type(kstat(_py_i_1d, keepdims=True), onp.ArrayND[np.float64])
assert_type(kstatvar(_f32_1d), np.float32)
assert_type(kstatvar(xp.ones(3)), Array)
assert_type(kstatvar(_py_i_1d), np.float64)
assert_type(kstatvar(_py_i_1d, keepdims=True), onp.ArrayND[np.float64])
assert_type(false_discovery_control(_f32_1d), onp.Array1D[np.float32])
assert_type(median_test(_f32_1d, _f32_1d).median, np.float32)
assert_type(median_test(xp.arange(8.0), xp.arange(8.0)), MedianTestResult[Array, Array, Array])

###
# false_discovery_control

assert_type(false_discovery_control(_f64_1d), onp.Array1D[np.float64])
assert_type(false_discovery_control(_f64_2d, axis=None), onp.ArrayND[np.float64])
assert_type(false_discovery_control(_f32_1d, axis=None), onp.ArrayND[np.float32])
assert_type(false_discovery_control(_f64_nd), onp.ArrayND[np.float64])
assert_type(false_discovery_control(0.05), np.float64)
assert_type(false_discovery_control(xp.ones(3)), Array)
assert_type(false_discovery_control(_py_f_1d), onp.ArrayND[np.float64])
assert_type(false_discovery_control(_f16_1d), onp.ArrayND[np.float64 | Any, tuple[int] | tuple[Any, ...]])
