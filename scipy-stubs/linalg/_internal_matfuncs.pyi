# scipy/linalg/_matfuncsmodule.c

from typing import Literal

import optype.numpy as onp
import optype.numpy.compat as npc

###

type _Inexact = npc.inexact64 | npc.inexact32

###

class error(Exception): ...

#
def recursive_schur_sqrtm[InexactT: _Inexact, ShapeT: onp.AtLeast2D](
    A: onp.ArrayND[InexactT, ShapeT], /
) -> tuple[onp.ArrayND[InexactT, ShapeT], Literal[0, 1], Literal[0, 1], int]: ...

#
def matrix_exponential[InexactT: _Inexact, ShapeT: onp.AtLeast2D](
    A: onp.ArrayND[InexactT, ShapeT], /
) -> tuple[onp.ArrayND[InexactT, ShapeT], int]: ...
