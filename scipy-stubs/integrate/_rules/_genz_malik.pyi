from collections.abc import Generator, Iterable

import numpy as np

from ._base import NestedFixedRule

###

class GenzMalikCubature(NestedFixedRule[np.float64]):  # undocumented
    ndim: int
    degree: int
    lower_degree: int
    def __init__(self, /, ndim: int, degree: int = 7, lower_degree: int = 5) -> None: ...

def _distinct_permutations[T](iterable: Iterable[T]) -> Generator[tuple[T, ...]]: ...  # undocumented
