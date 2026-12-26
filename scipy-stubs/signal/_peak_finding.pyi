from collections.abc import Callable, Sequence
from typing import Any, Concatenate, Literal, overload, type_check_only
from typing_extensions import TypedDict

import numpy as np
import optype.numpy as onp
import optype.numpy.compat as npc

from scipy._typing import XPArray

__all__ = ["argrelextrema", "argrelmax", "argrelmin", "find_peaks", "find_peaks_cwt", "peak_prominences", "peak_widths"]

###

type _Mode = Literal["clip", "wrap"]
type _PeakProminences = tuple[onp.Array1D[np.float64], onp.Array1D[np.intp], onp.Array1D[np.intp]]
type _PeakCondition = (
    onp.ToFloat | onp.ToFloatND | Sequence[onp.ToFloat | onp.ArrayND[npc.floating | npc.integer | np.bool] | None]
)
type _PeakConditionXP = onp.ToFloat | XPArray | Sequence[onp.ToFloat | XPArray | None]
type _FnWavelet = (
    Callable[Concatenate[int, float, ...], onp.ToComplex1D]
    | Callable[Concatenate[np.intp, np.float64, ...], onp.ToComplex1D]
)  # fmt: skip

###

@overload  # array API
def argrelmin[ArrayT: XPArray](data: ArrayT, axis: int = 0, order: int = 1, mode: _Mode = "clip") -> tuple[ArrayT, ...]: ...
@overload
def argrelmin(data: onp.ToComplexND, axis: int = 0, order: int = 1, mode: _Mode = "clip") -> tuple[onp.Array1D[np.intp], ...]: ...
@overload  # array API
def argrelmax[ArrayT: XPArray](data: ArrayT, axis: int = 0, order: int = 1, mode: _Mode = "clip") -> tuple[ArrayT, ...]: ...
@overload
def argrelmax(data: onp.ToComplexND, axis: int = 0, order: int = 1, mode: _Mode = "clip") -> tuple[onp.Array1D[np.intp], ...]: ...
@overload  # array API
def argrelextrema[ArrayT: XPArray](
    data: ArrayT, comparator: Callable[[Any, Any], XPArray], axis: int = 0, order: int = 1, mode: _Mode = "clip"
) -> tuple[ArrayT, ...]: ...
@overload
def argrelextrema(
    data: onp.ToComplexND,
    comparator: Callable[[onp.ArrayND[Any], onp.ArrayND[Any]], onp.ToBoolND],
    axis: int = 0,
    order: int = 1,
    mode: _Mode = "clip",
) -> tuple[onp.Array1D[np.intp], ...]: ...

#
@overload  # array API
def peak_prominences[ArrayT: XPArray](
    x: ArrayT, peaks: XPArray, wlen: onp.ToFloat | None = None
) -> tuple[ArrayT, ArrayT, ArrayT]: ...
@overload
def peak_prominences(x: onp.ToArray1D, peaks: onp.ToInt1D, wlen: onp.ToFloat | None = None) -> _PeakProminences: ...
@overload  # array API
def peak_widths[ArrayT: XPArray](
    x: ArrayT,
    peaks: XPArray,
    rel_height: onp.ToFloat = 0.5,
    prominence_data: tuple[XPArray, XPArray, XPArray] | None = None,
    wlen: onp.ToFloat | None = None,
) -> tuple[ArrayT, ArrayT, ArrayT, ArrayT]: ...
@overload
def peak_widths(
    x: onp.ToArray1D,
    peaks: onp.ToInt1D,
    rel_height: onp.ToFloat = 0.5,
    prominence_data: _PeakProminences | None = None,
    wlen: onp.ToFloat | None = None,
) -> tuple[
    onp.Array1D[np.float64],  # widths
    onp.Array1D[np.float64],  # width_heights
    onp.Array1D[np.float64],  # left_ips
    onp.Array1D[np.float64],  # right_ips
]: ...

#
@overload  # array API
def find_peaks_cwt[ArrayT: XPArray](
    vector: ArrayT,
    widths: float | XPArray,
    wavelet: _FnWavelet | None = None,
    max_distances: XPArray | None = None,
    gap_thresh: float | None = None,
    min_length: int | None = None,
    min_snr: float = 1,
    noise_perc: float = 10,
    window_size: int | None = None,
) -> ArrayT: ...
@overload
def find_peaks_cwt(
    vector: onp.Array1D[npc.floating | npc.integer | np.bool_] | Sequence[float],
    widths: float | onp.ToFloat1D,
    wavelet: _FnWavelet | None = None,
    max_distances: onp.Array1D[npc.floating | npc.integer] | None = None,
    gap_thresh: float | None = None,
    min_length: int | None = None,
    min_snr: float = 1,
    noise_perc: float = 10,
    window_size: int | None = None,
) -> onp.Array1D[np.intp]: ...

# We need these 2^3*3=24 (combinations of) TypedDicts for each combination of 5 optional find_peaks parameters, because `width`
# also returns the properties of `prominence`
# https://github.com/scipy/scipy-stubs/issues/944#issuecomment-3413406314

# a closed TypedDict cannot be extended, so these are open

@type_check_only
class _PeakBase_h(TypedDict):
    peak_heights: onp.Array1D[np.float64]

@type_check_only
class _PeakBase_t(TypedDict):
    left_thresholds: onp.Array1D[np.float64]
    right_thresholds: onp.Array1D[np.float64]

@type_check_only
class _PeakBase_p(TypedDict):
    prominences: onp.Array1D[np.float64]
    left_bases: onp.Array1D[np.intp]
    right_bases: onp.Array1D[np.intp]

@type_check_only
class _PeakBase_pw(_PeakBase_p):
    widths: onp.Array1D[np.float64]
    width_heights: onp.Array1D[np.float64]
    left_ips: onp.Array1D[np.float64]
    right_ips: onp.Array1D[np.float64]

@type_check_only
class _PeakBase_s(TypedDict):
    plateau_sizes: onp.Array1D[np.intp]
    left_edges: onp.Array1D[np.intp]
    right_edges: onp.Array1D[np.intp]

# 0

@type_check_only  # {}
class _PeakProperties_0(TypedDict, closed=True): ...

# 1

@type_check_only  # {height}
class _PeakProperties_h(_PeakBase_h, closed=True): ...

@type_check_only  # {threshold}
class _PeakProperties_t(_PeakBase_t, closed=True): ...

@type_check_only  # {prominence}
class _PeakProperties_p(_PeakBase_p, closed=True): ...

@type_check_only  # {plateau_size}
class _PeakProperties_s(_PeakBase_s, closed=True): ...

# 2

@type_check_only  # {height, threshold}
class _PeakProperties_ht(_PeakBase_h, _PeakBase_t, closed=True): ...

@type_check_only  # {height, prominence}
class _PeakProperties_hp(_PeakBase_h, _PeakBase_p, closed=True): ...

@type_check_only  # {height, plateau_size}
class _PeakProperties_hs(_PeakBase_h, _PeakBase_s, closed=True): ...

@type_check_only  # {threshold, prominence}
class _PeakProperties_tp(_PeakBase_t, _PeakBase_p, closed=True): ...

@type_check_only  # {threshold, plateau_size}
class _PeakProperties_ts(_PeakBase_t, _PeakBase_s, closed=True): ...

@type_check_only  # {prominence, width}
class _PeakProperties_pw(_PeakBase_pw, closed=True): ...

@type_check_only  # {prominence, plateau_size}
class _PeakProperties_ps(_PeakBase_p, _PeakBase_s, closed=True): ...

# 3

@type_check_only  # {height, threshold, prominence}
class _PeakProperties_htp(_PeakBase_h, _PeakBase_t, _PeakBase_p, closed=True): ...

@type_check_only  # {height, threshold, plateau_size}
class _PeakProperties_hts(_PeakBase_h, _PeakBase_t, _PeakBase_s, closed=True): ...

@type_check_only  # {height, prominence, width}
class _PeakProperties_hpw(_PeakBase_h, _PeakBase_pw, closed=True): ...

@type_check_only  # {height, prominence, plateau_size}
class _PeakProperties_hps(_PeakBase_h, _PeakBase_p, _PeakBase_s, closed=True): ...

@type_check_only  # {threshold, prominence, width}
class _PeakProperties_tpw(_PeakBase_t, _PeakBase_pw, closed=True): ...

@type_check_only  # {threshold, prominence, plateau_size}
class _PeakProperties_tps(_PeakBase_t, _PeakBase_p, _PeakBase_s, closed=True): ...

@type_check_only  # {prominence, width, plateau_size}
class _PeakProperties_pws(_PeakBase_pw, _PeakBase_s, closed=True): ...

# 4

@type_check_only  # {height, threshold, prominence, width}
class _PeakProperties_htpw(_PeakBase_h, _PeakBase_t, _PeakBase_pw, closed=True): ...

@type_check_only  # {height, threshold, prominence, plateau_size}
class _PeakProperties_htps(_PeakBase_h, _PeakBase_t, _PeakBase_p, _PeakBase_s, closed=True): ...

@type_check_only  # {height, prominence, width, plateau_size}
class _PeakProperties_hpws(_PeakBase_h, _PeakBase_pw, _PeakBase_s, closed=True): ...

@type_check_only  # {threshold, prominence, width, plateau_size}
class _PeakProperties_tpws(_PeakBase_t, _PeakBase_pw, _PeakBase_s, closed=True): ...

# 5

@type_check_only  # {height, threshold, prominence, width, plateau_size}
class _PeakProperties_htpws(_PeakBase_h, _PeakBase_t, _PeakBase_pw, _PeakBase_s, closed=True): ...

# 0
@overload  # array API
def find_peaks[ArrayT: XPArray](
    x: ArrayT,
    height: _PeakConditionXP | None = None,
    threshold: _PeakConditionXP | None = None,
    distance: onp.ToFloat | None = None,
    prominence: _PeakConditionXP | None = None,
    width: _PeakConditionXP | None = None,
    wlen: onp.ToFloat | None = None,
    rel_height: onp.ToFloat = 0.5,
    plateau_size: _PeakConditionXP | None = None,
) -> tuple[ArrayT, dict[str, ArrayT]]: ...
@overload  # {}
def find_peaks(
    x: onp.ToFloat1D,
    height: None = None,
    threshold: None = None,
    distance: onp.ToFloat | None = None,
    prominence: None = None,
    width: None = None,
    wlen: onp.ToFloat | None = None,
    rel_height: onp.ToFloat = 0.5,
    plateau_size: None = None,
) -> tuple[onp.Array1D[np.intp], _PeakProperties_0]: ...

# 1
@overload  # {height}
def find_peaks(
    x: onp.ToFloat1D,
    height: _PeakCondition,
    threshold: None = None,
    distance: onp.ToFloat | None = None,
    prominence: None = None,
    width: None = None,
    wlen: onp.ToFloat | None = None,
    rel_height: onp.ToFloat = 0.5,
    plateau_size: None = None,
) -> tuple[onp.Array1D[np.intp], _PeakProperties_h]: ...
@overload  # {threshold}
def find_peaks(
    x: onp.ToFloat1D,
    height: None = None,
    *,
    threshold: _PeakCondition,
    distance: onp.ToFloat | None = None,
    prominence: None = None,
    width: None = None,
    wlen: onp.ToFloat | None = None,
    rel_height: onp.ToFloat = 0.5,
    plateau_size: None = None,
) -> tuple[onp.Array1D[np.intp], _PeakProperties_t]: ...
@overload  # {prominence}
def find_peaks(
    x: onp.ToFloat1D,
    height: None = None,
    threshold: None = None,
    distance: onp.ToFloat | None = None,
    *,
    prominence: _PeakCondition,
    width: None = None,
    wlen: onp.ToFloat | None = None,
    rel_height: onp.ToFloat = 0.5,
    plateau_size: None = None,
) -> tuple[onp.Array1D[np.intp], _PeakProperties_p]: ...
@overload  # {plateau_size}
def find_peaks(
    x: onp.ToFloat1D,
    height: None = None,
    threshold: None = None,
    distance: onp.ToFloat | None = None,
    prominence: None = None,
    width: None = None,
    wlen: onp.ToFloat | None = None,
    rel_height: onp.ToFloat = 0.5,
    *,
    plateau_size: _PeakCondition,
) -> tuple[onp.Array1D[np.intp], _PeakProperties_s]: ...

# 2
@overload  # {height, threshold}
def find_peaks(
    x: onp.ToFloat1D,
    height: _PeakCondition,
    *,
    threshold: _PeakCondition,
    distance: onp.ToFloat | None = None,
    prominence: None = None,
    width: None = None,
    wlen: onp.ToFloat | None = None,
    rel_height: onp.ToFloat = 0.5,
    plateau_size: None = None,
) -> tuple[onp.Array1D[np.intp], _PeakProperties_ht]: ...
@overload  # {height, prominence}
def find_peaks(
    x: onp.ToFloat1D,
    height: _PeakCondition,
    threshold: None = None,
    distance: onp.ToFloat | None = None,
    *,
    prominence: _PeakCondition,
    width: None = None,
    wlen: onp.ToFloat | None = None,
    rel_height: onp.ToFloat = 0.5,
    plateau_size: None = None,
) -> tuple[onp.Array1D[np.intp], _PeakProperties_hp]: ...
@overload  # {height, plateau_size}
def find_peaks(
    x: onp.ToFloat1D,
    height: _PeakCondition,
    threshold: None = None,
    distance: onp.ToFloat | None = None,
    prominence: None = None,
    width: None = None,
    wlen: onp.ToFloat | None = None,
    rel_height: onp.ToFloat = 0.5,
    *,
    plateau_size: _PeakCondition,
) -> tuple[onp.Array1D[np.intp], _PeakProperties_hs]: ...
@overload  # {threshold, prominence}
def find_peaks(
    x: onp.ToFloat1D,
    height: None = None,
    *,
    threshold: _PeakCondition,
    distance: onp.ToFloat | None = None,
    prominence: _PeakCondition,
    width: None = None,
    wlen: onp.ToFloat | None = None,
    rel_height: onp.ToFloat = 0.5,
    plateau_size: None = None,
) -> tuple[onp.Array1D[np.intp], _PeakProperties_tp]: ...
@overload  # {threshold, plateau_size}
def find_peaks(
    x: onp.ToFloat1D,
    height: None = None,
    *,
    threshold: _PeakCondition,
    distance: onp.ToFloat | None = None,
    prominence: None = None,
    width: None = None,
    wlen: onp.ToFloat | None = None,
    rel_height: onp.ToFloat = 0.5,
    plateau_size: _PeakCondition,
) -> tuple[onp.Array1D[np.intp], _PeakProperties_ts]: ...
@overload  # {[prominence], width}
def find_peaks(
    x: onp.ToFloat1D,
    height: None = None,
    threshold: None = None,
    distance: onp.ToFloat | None = None,
    prominence: _PeakCondition | None = None,
    *,
    width: _PeakCondition,
    wlen: onp.ToFloat | None = None,
    rel_height: onp.ToFloat = 0.5,
    plateau_size: None = None,
) -> tuple[onp.Array1D[np.intp], _PeakProperties_pw]: ...
@overload  # {prominence, plateau_size}
def find_peaks(
    x: onp.ToFloat1D,
    height: None = None,
    threshold: None = None,
    distance: onp.ToFloat | None = None,
    *,
    prominence: _PeakCondition,
    width: None = None,
    wlen: onp.ToFloat | None = None,
    rel_height: onp.ToFloat = 0.5,
    plateau_size: _PeakCondition,
) -> tuple[onp.Array1D[np.intp], _PeakProperties_ps]: ...

# 3
@overload  # {height, threshold, prominence}
def find_peaks(
    x: onp.ToFloat1D,
    height: _PeakCondition,
    *,
    threshold: _PeakCondition,
    distance: onp.ToFloat | None = None,
    prominence: _PeakCondition,
    width: None = None,
    wlen: onp.ToFloat | None = None,
    rel_height: onp.ToFloat = 0.5,
    plateau_size: None = None,
) -> tuple[onp.Array1D[np.intp], _PeakProperties_htp]: ...
@overload  # {height, threshold, plateau_size}
def find_peaks(
    x: onp.ToFloat1D,
    height: _PeakCondition,
    *,
    threshold: _PeakCondition,
    distance: onp.ToFloat | None = None,
    prominence: None = None,
    width: None = None,
    wlen: onp.ToFloat | None = None,
    rel_height: onp.ToFloat = 0.5,
    plateau_size: _PeakCondition,
) -> tuple[onp.Array1D[np.intp], _PeakProperties_hts]: ...
@overload  # {height, [prominence], width}
def find_peaks(
    x: onp.ToFloat1D,
    height: _PeakCondition,
    threshold: None = None,
    distance: onp.ToFloat | None = None,
    prominence: _PeakCondition | None = None,
    *,
    width: _PeakCondition,
    wlen: onp.ToFloat | None = None,
    rel_height: onp.ToFloat = 0.5,
    plateau_size: None = None,
) -> tuple[onp.Array1D[np.intp], _PeakProperties_hpw]: ...
@overload  # {height, prominence, plateau_size}
def find_peaks(
    x: onp.ToFloat1D,
    height: _PeakCondition,
    threshold: None = None,
    distance: onp.ToFloat | None = None,
    *,
    prominence: _PeakCondition,
    width: None = None,
    wlen: onp.ToFloat | None = None,
    rel_height: onp.ToFloat = 0.5,
    plateau_size: _PeakCondition,
) -> tuple[onp.Array1D[np.intp], _PeakProperties_hps]: ...
@overload  # {threshold, [prominence], width}
def find_peaks(
    x: onp.ToFloat1D,
    height: None = None,
    *,
    threshold: _PeakCondition,
    distance: onp.ToFloat | None = None,
    prominence: _PeakCondition | None = None,
    width: _PeakCondition,
    wlen: onp.ToFloat | None = None,
    rel_height: onp.ToFloat = 0.5,
    plateau_size: None = None,
) -> tuple[onp.Array1D[np.intp], _PeakProperties_tpw]: ...
@overload  # {threshold, prominence, plateau_size}
def find_peaks(
    x: onp.ToFloat1D,
    height: None = None,
    *,
    threshold: _PeakCondition,
    distance: onp.ToFloat | None = None,
    prominence: _PeakCondition,
    width: None = None,
    wlen: onp.ToFloat | None = None,
    rel_height: onp.ToFloat = 0.5,
    plateau_size: _PeakCondition,
) -> tuple[onp.Array1D[np.intp], _PeakProperties_tps]: ...
@overload  # {[prominence], width, plateau_size}
def find_peaks(
    x: onp.ToFloat1D,
    height: None = None,
    threshold: None = None,
    distance: onp.ToFloat | None = None,
    prominence: _PeakCondition | None = None,
    *,
    width: _PeakCondition,
    wlen: onp.ToFloat | None = None,
    rel_height: onp.ToFloat = 0.5,
    plateau_size: _PeakCondition,
) -> tuple[onp.Array1D[np.intp], _PeakProperties_pws]: ...

# 4
@overload  # {height, threshold, [prominence], width}
def find_peaks(
    x: onp.ToFloat1D,
    height: _PeakCondition,
    *,
    threshold: _PeakCondition,
    distance: onp.ToFloat | None = None,
    prominence: _PeakCondition | None = None,
    width: _PeakCondition,
    wlen: onp.ToFloat | None = None,
    rel_height: onp.ToFloat = 0.5,
    plateau_size: None = None,
) -> tuple[onp.Array1D[np.intp], _PeakProperties_htpw]: ...
@overload  # {height, threshold, prominence, plateau_size}
def find_peaks(
    x: onp.ToFloat1D,
    height: _PeakCondition,
    *,
    threshold: _PeakCondition,
    distance: onp.ToFloat | None = None,
    prominence: _PeakCondition,
    width: None = None,
    wlen: onp.ToFloat | None = None,
    rel_height: onp.ToFloat = 0.5,
    plateau_size: _PeakCondition,
) -> tuple[onp.Array1D[np.intp], _PeakProperties_htps]: ...
@overload  # {height, [prominence], width, plateau_size}
def find_peaks(
    x: onp.ToFloat1D,
    height: _PeakCondition,
    threshold: None = None,
    distance: onp.ToFloat | None = None,
    prominence: _PeakCondition | None = None,
    *,
    width: _PeakCondition,
    wlen: onp.ToFloat | None = None,
    rel_height: onp.ToFloat = 0.5,
    plateau_size: _PeakCondition,
) -> tuple[onp.Array1D[np.intp], _PeakProperties_hpws]: ...
@overload  # {threshold, [prominence], width, plateau_size}
def find_peaks(
    x: onp.ToFloat1D,
    height: None = None,
    *,
    threshold: _PeakCondition,
    distance: onp.ToFloat | None = None,
    prominence: _PeakCondition | None = None,
    width: _PeakCondition,
    wlen: onp.ToFloat | None = None,
    rel_height: onp.ToFloat = 0.5,
    plateau_size: _PeakCondition,
) -> tuple[onp.Array1D[np.intp], _PeakProperties_tpws]: ...

# 5
@overload  # {height, threshold, [prominence], width, plateau_size}
def find_peaks(
    x: onp.ToFloat1D,
    height: _PeakCondition,
    threshold: _PeakCondition,
    distance: onp.ToFloat | None = None,
    prominence: _PeakCondition | None = None,
    *,
    width: _PeakCondition,
    wlen: onp.ToFloat | None = None,
    rel_height: onp.ToFloat = 0.5,
    plateau_size: _PeakCondition,
) -> tuple[onp.Array1D[np.intp], _PeakProperties_htpws]: ...
