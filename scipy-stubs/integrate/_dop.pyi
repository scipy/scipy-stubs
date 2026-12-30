from collections.abc import Callable
from typing import Concatenate, Final, Literal, Protocol, final, type_check_only

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc

from scipy._typing import Float1D

###

type _VecI32 = onp.Array1D[np.int32]

# (x, y) -> f
type _FnCallback = Callable[Concatenate[float, Float1D, ...], onp.ArrayND[npc.floating]]
# (nr, xold, x, y, con, icomp[, nd]) -> irtn
type _FnSolOut = Callable[Concatenate[int, float, float, Float1D, Float1D, _VecI32, ...], int]

@type_check_only
@final
class _fortran_dop(Protocol):
    def __call__(
        self,
        /,
        fcn: _FnCallback,
        x: float,
        y: Float1D,
        xend: float,
        rtol: Float1D,
        atol: Float1D,
        solout: _FnSolOut,
        iout: int,
        work: Float1D,
        iwork: _VecI32,
        fcn_extra_args: tuple[object, ...] = (),
        overwrite_y: bool | Literal[0, 1] = 0,
        solout_extra_args: tuple[object, ...] = (),
    ) -> tuple[float, Float1D, _VecI32, int]: ...  # (x, y, iwork, idid)

###

__version__: Final[str] = ...

dopri853: _fortran_dop = ...
dopri5: _fortran_dop = ...
