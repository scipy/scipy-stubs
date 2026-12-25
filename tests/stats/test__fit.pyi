# type-tests for `stats/_fit.pyi`

from typing import Any, assert_type

import numpy as np
import optype.numpy as onp

from scipy.optimize import differential_evolution
from scipy.stats import fit, goodness_of_fit
from scipy.stats._distn_infrastructure import rv_continuous, rv_continuous_frozen, rv_discrete
from scipy.stats._fit import FitResult, GoodnessOfFitResult, _FitParams, _PXF1n, _PXF2n

###

_f64_1d: onp.Array1D[np.float64]
_f64_2d: onp.Array2D[np.float64]
_py_f_2d: list[list[float]]
_bounds_map: dict[str, onp.Array1D[np.float64]]

_rv_c: rv_continuous
_rv_d: rv_discrete

def _gof_stat(dist: rv_continuous_frozen, data: onp.ArrayND[np.float64], axis: int) -> onp.ArrayND[np.float64]: ...

###
# fit

_fit_c = fit(_rv_c, _f64_1d)
assert_type(_fit_c, FitResult[_PXF2n])
assert_type(_fit_c.success, bool | None)
assert_type(_fit_c.message, str | None)
assert_type(_fit_c.discrete, bool)
assert_type(_fit_c.params, _FitParams)
assert_type(_fit_c.params[0], np.float64)
assert_type(_fit_c.params.loc, np.float64)
assert_type(_fit_c.params.scale, np.float64)
assert_type(_fit_c.pxf(0.5, 0.0, 1.0), np.float64)
assert_type(_fit_c.pxf(_f64_1d, 0.0, 1.0), onp.ArrayND[np.float64])
assert_type(_fit_c.nllf(), np.float64)
assert_type(_fit_c.nllf(_fit_c.params), np.float64)

_fit_d = fit(_rv_d, _f64_1d)
assert_type(_fit_d, FitResult[_PXF1n])
assert_type(_fit_d.pxf(1, 0.5), np.float64)
assert_type(_fit_d.pxf(_f64_1d, 0.5), onp.ArrayND[np.float64])

assert_type(fit(_rv_c, _f64_1d, method="mse"), FitResult[_PXF2n])
assert_type(fit(_rv_c, _f64_1d, optimizer=None), FitResult[_PXF2n])
assert_type(fit(_rv_d, _f64_1d, optimizer=None), FitResult[_PXF1n])
assert_type(fit(_rv_c, _f64_1d, optimizer=lambda f, **_: differential_evolution(f, _f64_2d)), FitResult[_PXF2n])  # pyright: ignore[reportUnknownArgumentType, reportUnknownLambdaType]  # pyrefly: ignore[implicit-any-lambda]
assert_type(fit(_rv_c, _f64_1d, _f64_2d), FitResult[_PXF2n])
assert_type(fit(_rv_c, _f64_1d, _py_f_2d), FitResult[_PXF2n])
assert_type(fit(_rv_c, _f64_1d, _bounds_map), FitResult[_PXF2n])

###
# goodness_of_fit

_gof = goodness_of_fit(_rv_c, _f64_1d)
assert_type(_gof, GoodnessOfFitResult)
assert_type(_gof.fit_result, FitResult[_PXF2n])
assert_type(_gof.statistic, np.float64 | Any)
assert_type(_gof.pvalue, np.float64)
assert_type(_gof.null_distribution, onp.Array1D[np.float64])

assert_type(goodness_of_fit(_rv_c, _f64_1d, statistic="ks", n_mc_samples=100), GoodnessOfFitResult)
assert_type(goodness_of_fit(_rv_c, _f64_1d, statistic=_gof_stat), GoodnessOfFitResult)
