from typing import Any, overload

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc

from scipy._typing import IntLike
from scipy.sparse import bsr_array, bsr_matrix, csc_array, csc_matrix, csr_array, csr_matrix
from scipy.sparse._base import _spbase

__all__ = ["clarkson_woodruff_transform"]

###

###

@overload
def clarkson_woodruff_transform[SparseT: bsr_array | bsr_matrix | csc_array | csc_matrix | csr_array | csr_matrix](
    input_matrix: SparseT, sketch_size: IntLike, rng: onp.random.ToRNG | None = None, *, seed: onp.random.ToRNG | None = None
) -> SparseT: ...
@overload
def clarkson_woodruff_transform[ScalarT: npc.number | np.bool](
    input_matrix: _spbase[ScalarT],
    sketch_size: IntLike,
    rng: onp.random.ToRNG | None = None,
    *,
    seed: onp.random.ToRNG | None = None,
) -> csc_array[ScalarT] | Any: ...
@overload
def clarkson_woodruff_transform[ScalarT: npc.number | np.bool](
    input_matrix: onp.CanArrayND[ScalarT],
    sketch_size: IntLike,
    rng: onp.random.ToRNG | None = None,
    *,
    seed: onp.random.ToRNG | None = None,
) -> onp.ArrayND[ScalarT]: ...
