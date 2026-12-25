from typing import Final

import optype.numpy as onp
import optype.numpy.compat as npc

###

__pythran__: Final[tuple[str, str]] = ...

def _funm_loops[InexactT: npc.inexact64 | npc.inexact32](
    F: onp.Array2D[InexactT], T: onp.Array2D[InexactT], n: int, minden: InexactT
) -> tuple[onp.Array2D[InexactT], InexactT]: ...
