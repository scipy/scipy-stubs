import numpy as np
import optype.numpy as onp

__all__ = ["nnls"]

def nnls(
    A: onp.ToFloat2D, b: onp.ToFloat1D | onp.ToFloat2D, *, maxiter: onp.ToJustInt | None = None
) -> tuple[onp.Array1D[np.float64], float]: ...
