from typing import Any
from typing_extensions import deprecated

import numpy as np
import numpy.typing as npt
import optype.numpy as onp

from ._mstats_basic import *
from ._mstats_extras import *
from ._stats_py import Power_divergenceResult
from ._typing import NanPolicy

__all__ = [
    "argstoarray",
    "brunnermunzel",
    "chisquare",
    "compare_medians_ms",
    "count_tied_groups",
    "describe",
    "f_oneway",
    "find_repeats",
    "friedmanchisquare",
    "gmean",
    "hdmedian",
    "hdquantiles",
    "hdquantiles_sd",
    "hmean",
    "idealfourths",
    "kendalltau",
    "kendalltau_seasonal",
    "kruskal",
    "kruskalwallis",
    "ks_1samp",
    "ks_2samp",
    "ks_twosamp",
    "kstest",
    "kurtosis",
    "kurtosistest",
    "linregress",
    "mannwhitneyu",
    "median_cihs",
    "meppf",
    "mjci",
    "mode",
    "moment",
    "mquantiles",
    "mquantiles_cimj",
    "msign",
    "normaltest",
    "obrientransform",
    "pearsonr",
    "plotting_positions",
    "pointbiserialr",
    "rankdata",
    "rsh",
    "scoreatpercentile",
    "sem",
    "sen_seasonal_slopes",
    "siegelslopes",
    "skew",
    "skewtest",
    "spearmanr",
    "theilslopes",
    "tmax",
    "tmean",
    "tmin",
    "trim",
    "trima",
    "trimboth",
    "trimmed_mean",
    "trimmed_mean_ci",
    "trimmed_std",
    "trimmed_stde",
    "trimmed_var",
    "trimr",
    "trimtail",
    "tsem",
    "ttest_1samp",
    "ttest_ind",
    "ttest_onesamp",
    "ttest_rel",
    "tvar",
    "variation",
    "winsorize",
    "zmap",
    "zscore",
]

#
@deprecated("Will be removed in SciPy 2.4.0. Use `scipy.stats.chisquare` instead.")
def chisquare(
    f_obs: onp.ToFloatND,
    f_exp: onp.ToFloatND | None = None,
    ddof: int | onp.ToIntND = 0,
    axis: int | tuple[int, ...] | None = 0,
    *,
    sum_check: bool = True,
    keepdims: bool = False,
    nan_policy: NanPolicy = "propagate",
) -> Power_divergenceResult[np.float64 | Any]: ...

#
@deprecated("Will be removed in SciPy 2.4.0. Use `scipy.stats.gmean` instead.")
def gmean(
    a: onp.ToComplex | onp.ToComplexND,
    axis: int | tuple[int, ...] | None = 0,
    dtype: npt.DTypeLike | None = None,
    weights: onp.ToFloatND | None = None,
    *,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool = False,
) -> np.float64 | Any: ...

#
@deprecated("Will be removed in SciPy 2.4.0. Use `scipy.stats.hmean` instead.")
def hmean(
    a: onp.ToComplex | onp.ToComplexND,
    axis: int | tuple[int, ...] | None = 0,
    dtype: npt.DTypeLike | None = None,
    *,
    weights: onp.ToFloatND | None = None,
    nan_policy: NanPolicy = "propagate",
    keepdims: bool = False,
) -> np.float64 | Any: ...

#
@deprecated("Will be removed in SciPy 2.4.0. Use `scipy.stats.zmap` instead.")
def zmap(
    scores: onp.ToComplexND, compare: onp.ToComplexND, axis: int | None = 0, ddof: int = 0, nan_policy: NanPolicy = "propagate"
) -> onp.ArrayND[np.float64 | Any]: ...

#
@deprecated("Will be removed in SciPy 2.4.0. Use `scipy.stats.zscore` instead.")
def zscore(
    a: onp.ToComplexND, axis: int | None = 0, ddof: int = 0, nan_policy: NanPolicy = "propagate"
) -> onp.ArrayND[np.float64 | Any]: ...
