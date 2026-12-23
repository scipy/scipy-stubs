from typing import Any, Final, Never, overload, type_check_only

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc

__all__ = ["multigammaln", "poisson_binom_cdf"]

# workaround for https://github.com/microsoft/pyright/issues/10232
type _JustAnyShape = tuple[Never, Never, Never]

###

@overload
def multigammaln(a: onp.ToFloat, d: onp.ToInt) -> np.float64: ...
@overload
def multigammaln(a: onp.ToFloatND, d: onp.ToInt) -> onp.ArrayND[np.float64]: ...

#
@type_check_only
class _PoissonBinomCDF:
    @overload  # k 0d, p ?d  (workaround)
    def __call__(
        self,
        k: onp.ToInt,
        p: onp.ArrayND[np.float64 | np.float32 | np.float16 | npc.integer | np.bool, _JustAnyShape],
        /,
        out: onp.ArrayND[npc.floating] | None = None,
        *,
        axis: int = -1,
    ) -> Any: ...
    @overload  # k 0d, p 1d +f64
    def __call__(  # type: ignore[overload-overlap]  # mypy false positive (NBit subtyping)
        self,
        k: onp.ToInt,
        p: onp.ToArrayStrict1D[float, np.float64 | npc.integer64 | npc.integer32],
        /,
        out: onp.ArrayND[npc.floating] | None = None,
        *,
        axis: int = -1,
    ) -> np.float64: ...
    @overload  # k 0d, p 1d ~f32
    def __call__(
        self,
        k: onp.ToInt,
        p: onp.ToArrayStrict1D[np.float32, np.float32 | np.float16 | npc.integer16 | npc.integer8 | np.bool],
        /,
        out: onp.ArrayND[npc.floating] | None = None,
        *,
        axis: int = -1,
    ) -> np.float32: ...
    @overload  # k Nd, p Nd +f64
    def __call__(  # type: ignore[overload-overlap]  # mypy false positive (NBit subtyping)
        self,
        k: onp.ToIntND,
        p: onp.ToArrayND[float, np.float64 | npc.integer64 | npc.integer32],
        /,
        out: onp.ArrayND[npc.floating] | None = None,
        *,
        axis: int = -1,
    ) -> onp.ArrayND[np.float64]: ...
    @overload  # k Nd, p Nd ~f32
    def __call__(
        self,
        k: onp.ToIntND,
        p: onp.ToArrayND[np.float32, np.float32 | np.float16 | npc.integer16 | npc.integer8 | np.bool],
        /,
        out: onp.ArrayND[npc.floating] | None = None,
        *,
        axis: int = -1,
    ) -> onp.ArrayND[np.float32]: ...
    @overload  # k 0d, p 2d|3d
    def __call__(
        self,
        k: onp.ToInt,
        p: onp.ToFloat64Strict2D | onp.ToFloat64Strict3D,
        /,
        out: onp.ArrayND[npc.floating] | None = None,
        *,
        axis: int = -1,
    ) -> onp.ArrayND[np.float64 | Any]: ...

poisson_binom_cdf: Final[_PoissonBinomCDF] = ...
