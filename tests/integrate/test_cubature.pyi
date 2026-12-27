from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal, assert_type

import array_api_strict as xp
import numpy as np
import numpy.typing as npt
import optype.numpy as onp
from array_api_strict._array_object import Array

from scipy.integrate import cubature

###

def _f(x: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]: ...
def _f_0nd(x: float | npt.NDArray[np.float64]) -> float | npt.NDArray[np.float64]: ...

_ex: ThreadPoolExecutor

_r = cubature(_f, [0], [1])
assert_type(_r.estimate, onp.ArrayND[np.float64] | Any)
assert_type(_r.error, onp.ArrayND[np.float64] | Any)
assert_type(_r.status, Literal["converged", "not_converged"])
assert_type(_r.regions[0].estimate, onp.ArrayND[np.float64] | Any)
assert_type(_r.regions[0].error, onp.ArrayND[np.float64] | Any)
assert_type(_r.regions[0].a, onp.Array1D[np.float64])
assert_type(_r.regions[0].b, onp.Array1D[np.float64])
assert_type(_r.subdivisions, int)
assert_type(_r.atol, float)
assert_type(_r.rtol, float)

assert_type(cubature(_f, [0], [1], workers=_ex.map).estimate, onp.ArrayND[np.float64] | Any)
assert_type(cubature(lambda x: x, [0], [1]).estimate, onp.ArrayND[np.float64] | Any)
assert_type(cubature(_f, [0], [1], max_subdivisions=None).subdivisions, int)
assert_type(cubature(_f_0nd, [0], [1]).estimate, onp.ArrayND[np.float64] | Any)
assert_type(cubature(lambda x: xp.sum(x, axis=-1), xp.zeros(2), xp.ones(2)).estimate, Array)
