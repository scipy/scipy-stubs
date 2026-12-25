from typing import Final

import numpy as np
import optype.numpy as onp

from scipy.sparse import csc_array, csc_matrix, csr_array, csr_matrix
from scipy.sparse._base import _spbase

###

DTYPE: Final[type[np.float64]] = ...
ITYPE: Final[type[np.int32]] = ...

def reverse_cuthill_mckee(
    graph: csr_array | csr_matrix | csc_array | csc_matrix, symmetric_mode: bool = False
) -> onp.Array1D[np.int32]: ...
def structural_rank(graph: _spbase) -> np.intp: ...
