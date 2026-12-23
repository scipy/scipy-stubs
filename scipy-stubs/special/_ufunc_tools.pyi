from collections.abc import Callable, Iterable

import numpy as np
import optype.numpy as onp

def _parse_core_dims(signature: str) -> tuple[tuple[tuple[str, ...], ...], tuple[tuple[str, ...], ...]]: ...
def _with_cache_optimization(
    *,
    name: str,
    arg_names: Iterable[str],
    docstring: str,
    ufunc: np.ufunc,
    cache_arg_indices: Iterable[int],
    module: str = "scipy.special",
) -> Callable[..., onp.Array]: ...
