# scipy/signal/_peak_finding_utils.pyx

import numpy as np
import optype.numpy as onp

from scipy._typing import Float1D

__all__ = ["_local_maxima_1d", "_peak_prominences", "_peak_widths", "_select_by_peak_distance"]

###

type _Array_b_1d = onp.Array1D[np.bool]
type _Array_n_1d = onp.Array1D[np.intp]

###

class PeakPropertyWarning(RuntimeWarning): ...  # undocumented

def _local_maxima_1d(x: Float1D) -> tuple[_Array_n_1d, _Array_n_1d, _Array_n_1d]: ...
def _select_by_peak_distance(peaks: _Array_n_1d, priority: Float1D, distance: np.float64) -> _Array_b_1d: ...
def _peak_prominences(x: Float1D, peaks: _Array_n_1d, wlen: np.intp) -> tuple[Float1D, _Array_n_1d, _Array_n_1d]: ...
def _peak_widths(
    x: Float1D,
    peaks: _Array_n_1d,
    rel_height: np.float64,
    prominences: Float1D,
    left_bases: _Array_n_1d,
    right_bases: _Array_n_1d,
) -> tuple[Float1D, Float1D, Float1D, Float1D]: ...
