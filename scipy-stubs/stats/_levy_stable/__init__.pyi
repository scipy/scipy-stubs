from collections.abc import Callable
from typing import Any, Final, Generic, Literal, Self, overload, override
from typing_extensions import TypeVar

import numpy as np
import optype.numpy as onp

from scipy.stats._distn_infrastructure import rv_continuous_frozen
from scipy.stats.distributions import rv_continuous

__all__ = ["levy_stable", "levy_stable_gen", "pdf_from_cf_with_fft"]

Cotes: Final[onp.Array2D[np.float64]] = ...
Cotes_table: Final[onp.Array1D[np.object_]] = ...
levy_stable: Final[levy_stable_gen] = ...

type _ToFloatOrND = onp.ToFloat | onp.ToFloatND
type _Parameterization = Literal["S0", "S1"]

_DistT_co = TypeVar("_DistT_co", bound=levy_stable_gen, default=levy_stable_gen, covariant=True)
_FloatNDT_co = TypeVar(
    "_FloatNDT_co", bound=float | np.float64 | onp.ArrayND[np.float64], default=np.float64 | Any, covariant=True
)

class levy_stable_gen(rv_continuous):
    parameterization: _Parameterization
    pdf_default_method: Literal["piecewise", "best", "zolotarev", "dni", "quadrature", "fft-simpson"]
    cdf_default_method: Literal["piecewise", "fft-simpson"]
    quad_eps: float
    piecewise_x_tol_near_zeta: float
    piecewise_alpha_tol_near_one: float
    pdf_fft_min_points_threshold: float | None
    pdf_fft_grid_spacing: float
    pdf_fft_n_points_two_power: float | None
    pdf_fft_interpolation_level: int
    pdf_fft_interpolation_degree: int

    # NOTE: `__call__` and `freeze` always use `Self` here, so that the attributes above can be set through `.dist`.
    @override
    @overload
    def __call__(
        self, /, *args: onp.ToFloat, loc: onp.ToFloat = 0, scale: onp.ToFloat = 1, **kwds: onp.ToFloat
    ) -> levy_stable_frozen[Self, np.float64]: ...
    @overload
    def __call__(
        self, /, *args: _ToFloatOrND, loc: _ToFloatOrND = 0, scale: _ToFloatOrND = 1, **kwds: _ToFloatOrND
    ) -> levy_stable_frozen[Self, onp.ArrayND[np.float64] | Any]: ...

    #
    @override
    @overload
    def freeze(
        self, /, *args: onp.ToFloat, loc: onp.ToFloat = 0, scale: onp.ToFloat = 1, **kwds: onp.ToFloat
    ) -> rv_continuous_frozen[Self, np.float64]: ...
    @overload
    def freeze(
        self, /, *args: _ToFloatOrND, loc: _ToFloatOrND = 0, scale: _ToFloatOrND = 1, **kwds: _ToFloatOrND
    ) -> rv_continuous_frozen[Self, onp.ArrayND[np.float64] | Any]: ...

# undocumented
class levy_stable_frozen(rv_continuous_frozen[_DistT_co, _FloatNDT_co], Generic[_DistT_co, _FloatNDT_co]):
    @property
    def parameterization(self, /) -> _Parameterization: ...
    @parameterization.setter
    def parameterization(self, value: _Parameterization, /) -> None: ...

def pdf_from_cf_with_fft(
    cf: Callable[[float], complex], h: float = 0.01, q: int = 9, level: int = 3
) -> tuple[onp.Array1D[np.float64], onp.Array1D[np.float64]]: ...
