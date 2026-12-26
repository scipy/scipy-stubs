from collections.abc import Sequence
from typing import Any, assert_type

import numpy as np
import optype.numpy as onp
from optype.test import assert_subtype

from scipy.optimize import OptimizeResult, linprog, linprog_verbose_callback
from scipy.optimize._typing import Bound, MethodLinprog
from scipy.sparse import csr_array

_c: list[float]

_bound: Bound
_bounds: Sequence[Bound]
_py_i_1d: list[int]
_f64_1d: onp.Array1D[np.float64]
_f64_2d: onp.Array2D[np.float64]
_f64_csr: csr_array[np.float64]
_method: MethodLinprog
_options: dict[str, bool]

###

_res = linprog(_c, bounds=_bounds)
assert_type(_res.fun, float | None)
assert_type(_res.x, np.ndarray[tuple[int], np.dtype[np.float64]] | None)
assert_type(_res.success, bool)
assert_type(_res.message, str)
assert_type(_res.lower.residual, onp.Array1D[np.float64] | Any)
assert_type(_res.ineqlin.marginals, onp.Array1D[np.float64] | Any)

assert_subtype[OptimizeResult[np.float64]](linprog(_c, bounds=None))
assert_subtype[OptimizeResult[np.float64]](linprog(_c, bounds=_bound))
assert_subtype[OptimizeResult[np.float64]](linprog(_c, bounds=_bounds))
assert_subtype[OptimizeResult[np.float64]](linprog(_c, bounds=_f64_1d))
assert_subtype[OptimizeResult[np.float64]](linprog(_c, A_ub=_f64_csr, b_ub=_f64_1d, bounds=_f64_2d))
assert_subtype[OptimizeResult[np.float64]](linprog(_c, A_eq=_f64_csr, b_eq=_f64_1d, bounds=_f64_2d, method="highs-ds"))
assert_subtype[OptimizeResult[np.float64]](linprog(_c, A_ub=_f64_csr, b_ub=_f64_1d, bounds=_f64_2d, method="highs-ipm"))
assert_subtype[OptimizeResult[np.float64]](linprog(_c, A_eq=_f64_csr, b_eq=_f64_1d, bounds=_f64_2d, method="interior-point"))  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_subtype[OptimizeResult[np.float64]](linprog(_c, bounds=_f64_2d, method="revised simplex"))  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_subtype[OptimizeResult[np.float64]](linprog(_c, bounds=_f64_2d, method="simplex"))  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_subtype[OptimizeResult[np.float64]](linprog(_c, A_ub=_f64_csr, b_ub=_f64_1d, bounds=_f64_2d, method=_method))
assert_subtype[OptimizeResult[np.float64]](linprog(_c, method="highs", options={"mip_rel_gap": 1e-3}))
assert_subtype[OptimizeResult[np.float64]](linprog(_c, integrality=_py_i_1d))
assert_subtype[OptimizeResult[np.float64]](linprog(1.0, A_ub=[[1.0]], b_ub=1.0, A_eq=[[1.0]], b_eq=1.0))
assert_subtype[OptimizeResult[np.float64]](linprog(_c, options=_options))
assert_subtype[OptimizeResult[np.float64]](linprog(_c, method=_method, options=_options))

###
# linprog_verbose_callback

assert_type(linprog_verbose_callback(_res), None)
