# type-tests for `stats/_new_distributions.pyi`

from typing import Any, assert_type

import numpy as np
import optype.numpy as onp

from scipy.stats import Binomial, Logistic, Normal, Uniform, VonMises, order_statistic
from scipy.stats._univariate_distribution._distributions import StandardNormal

###

_any: Any
_i64: np.int64
_py_f: float
_f32: np.float32
_f64: np.float64
_f64_1d: onp.Array1D[np.float64]
_f64_2d: onp.Array2D[np.float64]
_f64_3d: onp.Array3D[np.float64]
_f64_4d: onp.Array4D[np.float64]
_f64_nd: onp.ArrayND[np.float64]

###
# Normal

_norm: Normal
_norm_0d_f32: Normal[tuple[()], np.float32]
_norm_1d_f32: Normal[tuple[int], np.float32]

assert_type(_norm_0d_f32.mu, np.float32)
assert_type(_norm_0d_f32.sigma, np.float32)
assert_type(_norm_1d_f32.mu, onp.Array1D[np.float32])
assert_type(_norm_1d_f32.sigma, onp.Array1D[np.float32])
assert_type(_norm.mu, Any)

assert_type(Normal(), StandardNormal)  # type:ignore[assert-type]
assert_type(Normal(mu=2.0), Normal[tuple[()], np.float64])
assert_type(Normal(sigma=2.0), Normal[tuple[()], np.float64])
assert_type(Normal(mu=_f32), Normal[tuple[()], np.float32])
assert_type(Normal(sigma=_f32), Normal[tuple[()], np.float32])
assert_type(Normal(mu=_py_f), Normal[tuple[()], np.float64])
assert_type(Normal(mu=_any).mean(), Any)  # pyright: ignore[reportUnknownMemberType]
assert_type(Normal(mu=0.0, sigma=1.0), Normal[tuple[()], np.float64])
assert_type(Normal(mu=_i64, sigma=_i64), Normal[tuple[()], np.float64])
assert_type(Normal(mu=_f32, sigma=_f32), Normal[tuple[()], np.float32])
assert_type(Normal(mu=_f32, sigma=_f64), Normal[tuple[()], np.float64 | Any])
assert_type(Normal(mu=_f64, sigma=_f32), Normal[tuple[()], np.float64 | Any])
assert_type(Normal(mu=_f32, sigma=_i64), Normal[tuple[()], np.float64 | Any])
assert_type(Normal(mu=_i64, sigma=_f32), Normal[tuple[()], np.float64 | Any])
assert_type(Normal(mu=0.0, sigma=[1.0]), Normal[tuple[int], np.float64 | Any])
assert_type(Normal(mu=0.0, sigma=[[1.0]]), Normal[tuple[int, int], np.float64 | Any])
assert_type(Normal(mu=0.0, sigma=[[[1.0]]]), Normal[tuple[int, int, int], np.float64 | Any])
assert_type(Normal(mu=[0.0], sigma=1.0), Normal[tuple[int], np.float64 | Any])
assert_type(Normal(mu=[0.0], sigma=[1.0]), Normal[tuple[int], np.float64 | Any])
assert_type(Normal(mu=[0.0], sigma=[[1.0]]), Normal[tuple[int, int], np.float64 | Any])
assert_type(Normal(mu=[0.0], sigma=[[[1.0]]]), Normal[tuple[int, int, int], np.float64 | Any])
assert_type(Normal(mu=[[0.0]], sigma=1.0), Normal[tuple[int, int], np.float64 | Any])
assert_type(Normal(mu=[[0.0]], sigma=[1.0]), Normal[tuple[int, int], np.float64 | Any])
assert_type(Normal(mu=[[0.0]], sigma=[[1.0]]), Normal[tuple[int, int], np.float64 | Any])
assert_type(Normal(mu=[[0.0]], sigma=[[[1.0]]]), Normal[tuple[int, int, int], np.float64 | Any])
assert_type(Normal(mu=[[[0.0]]], sigma=1.0), Normal[tuple[int, int, int], np.float64 | Any])
assert_type(Normal(mu=[[[0.0]]], sigma=[1.0]), Normal[tuple[int, int, int], np.float64 | Any])
assert_type(Normal(mu=[[[0.0]]], sigma=[[1.0]]), Normal[tuple[int, int, int], np.float64 | Any])
assert_type(Normal(mu=[[[0.0]]], sigma=[[[1.0]]]), Normal[tuple[int, int, int], np.float64 | Any])
assert_type(Normal(mu=_f64_1d, sigma=_f64_1d), Normal[tuple[int], np.float64])
assert_type(Normal(mu=_f64_1d, sigma=_f64_2d), Normal[tuple[int, int], np.float64 | Any])
assert_type(Normal(mu=_f64_2d, sigma=_f64_1d), Normal[tuple[int, int], np.float64 | Any])
assert_type(Normal(mu=_f64_4d, sigma=1.0), Normal[onp.AtLeast1D[Any], np.float64 | Any])
assert_type(Normal(mu=0.0, sigma=_f64_4d), Normal[onp.AtLeast1D[Any], np.float64 | Any])
assert_type(Normal(mu=_f64_nd, sigma=1.0), Normal[onp.AtLeast1D[Any], np.float64 | Any])
assert_type(Normal(mu=0.0, sigma=_f64_nd), Normal[onp.AtLeast1D[Any], np.float64 | Any])
assert_type(Normal(mu=0.0, sigma=1.0, dtype=np.float64), Normal[tuple[()], np.float64])
assert_type(Normal(mu=0.0, sigma=1.0, dtype=np.float32), Normal[tuple[()], np.float64 | Any])
assert_type(Normal(mu=0.0, sigma=1.0, tol=None), Normal[tuple[()], np.float64])
assert_type(Normal(mu=0.0, sigma=1.0, tol=_f32), Normal[tuple[()], np.float64])

assert_type(_norm.tol, float | Any)
assert_type(_norm.pdf(0.5), Any)
assert_type(Normal(mu=[[0.0]]).pdf(0.5), onp.Array2D[np.float64])
assert_type(_norm.cdf(0.5), Any)

###
# Logistic

assert_type(Logistic(), Logistic)
assert_type(Logistic(tol=1e-9), Logistic)

###
# Uniform

_unif_0d_f32: Uniform[tuple[()], np.float32]
_unif_1d_f32: Uniform[tuple[int], np.float32]

assert_type(_unif_0d_f32.a, np.float32)
assert_type(_unif_0d_f32.b, np.float32)
assert_type(_unif_0d_f32.ab, np.float32)
assert_type(_unif_1d_f32.a, onp.Array1D[np.float32])
assert_type(_unif_1d_f32.b, onp.Array1D[np.float32])
assert_type(_unif_1d_f32.ab, onp.Array1D[np.float32])

assert_type(Uniform(a=0.0, b=1.0), Uniform[tuple[()], np.float64])
assert_type(Uniform(a=_i64, b=_i64), Uniform[tuple[()], np.float64])
assert_type(Uniform(a=_f32, b=_f32), Uniform[tuple[()], np.float32])
assert_type(Uniform(a=_f32, b=_f64), Uniform[tuple[()], np.float64 | Any])
assert_type(Uniform(a=_f32, b=_i64), Uniform[tuple[()], np.float64 | Any])
assert_type(Uniform(a=_i64, b=_f32), Uniform[tuple[()], np.float64 | Any])
assert_type(Uniform(a=0.0, b=[1.0]), Uniform[tuple[int], np.float64 | Any])
assert_type(Uniform(a=0.0, b=[[1.0]]), Uniform[tuple[int, int], np.float64 | Any])
assert_type(Uniform(a=0.0, b=[[[1.0]]]), Uniform[tuple[int, int, int], np.float64 | Any])
assert_type(Uniform(a=[0.0], b=1.0), Uniform[tuple[int], np.float64 | Any])
assert_type(Uniform(a=[0.0], b=[1.0]), Uniform[tuple[int], np.float64 | Any])
assert_type(Uniform(a=[0.0], b=[[1.0]]), Uniform[tuple[int, int], np.float64 | Any])
assert_type(Uniform(a=[0.0], b=[[[1.0]]]), Uniform[tuple[int, int, int], np.float64 | Any])
assert_type(Uniform(a=[[0.0]], b=1.0), Uniform[tuple[int, int], np.float64 | Any])
assert_type(Uniform(a=[[0.0]], b=[1.0]), Uniform[tuple[int, int], np.float64 | Any])
assert_type(Uniform(a=[[0.0]], b=[[1.0]]), Uniform[tuple[int, int], np.float64 | Any])
assert_type(Uniform(a=[[0.0]], b=[[[1.0]]]), Uniform[tuple[int, int, int], np.float64 | Any])
assert_type(Uniform(a=[[[0.0]]], b=1.0), Uniform[tuple[int, int, int], np.float64 | Any])
assert_type(Uniform(a=[[[0.0]]], b=[1.0]), Uniform[tuple[int, int, int], np.float64 | Any])
assert_type(Uniform(a=[[[0.0]]], b=[[1.0]]), Uniform[tuple[int, int, int], np.float64 | Any])
assert_type(Uniform(a=[[[0.0]]], b=[[[1.0]]]), Uniform[tuple[int, int, int], np.float64 | Any])
assert_type(Uniform(a=_f64_4d, b=1.0), Uniform[onp.AtLeast1D[Any], np.float64 | Any])
assert_type(Uniform(a=0.0, b=_f64_4d), Uniform[onp.AtLeast1D[Any], np.float64 | Any])
assert_type(Uniform(a=_f64_nd, b=1.0), Uniform[onp.AtLeast1D[Any], np.float64 | Any])
assert_type(Uniform(a=0.0, b=_f64_nd), Uniform[onp.AtLeast1D[Any], np.float64 | Any])
assert_type(Uniform(a=0.0, b=1.0, dtype=np.float64, device="cpu"), Uniform[tuple[()], np.float64])

###
# Binomial

_binom_0d: Binomial[tuple[()]]
_binom_1d: Binomial[tuple[int]]

assert_type(_binom_0d.n, np.float64)
assert_type(_binom_0d.p, np.float64)
assert_type(_binom_1d.n, onp.Array1D[np.float64])
assert_type(_binom_1d.p, onp.Array1D[np.float64])

assert_type(Binomial(n=9.0, p=0.5), Binomial[tuple[()]])
assert_type(Binomial(n=9, p=[0.5]), Binomial[tuple[int]])
assert_type(Binomial(n=9, p=[[0.5]]), Binomial[tuple[int, int]])
assert_type(Binomial(n=9, p=[[[0.5]]]), Binomial[tuple[int, int, int]])
assert_type(Binomial(n=_f64_1d, p=0.5), Binomial[tuple[int]])
assert_type(Binomial(n=[9], p=[0.5]), Binomial[tuple[int]])
assert_type(Binomial(n=[9], p=[[0.5]]), Binomial[tuple[int, int]])
assert_type(Binomial(n=[9], p=[[[0.5]]]), Binomial[tuple[int, int, int]])
assert_type(Binomial(n=_f64_2d, p=0.5), Binomial[tuple[int, int]])
assert_type(Binomial(n=[[9]], p=[0.5]), Binomial[tuple[int, int]])
assert_type(Binomial(n=[[9]], p=[[0.5]]), Binomial[tuple[int, int]])
assert_type(Binomial(n=[[9]], p=[[[0.5]]]), Binomial[tuple[int, int, int]])
assert_type(Binomial(n=_f64_3d, p=0.5), Binomial[tuple[int, int, int]])
assert_type(Binomial(n=[[[9]]], p=[0.5]), Binomial[tuple[int, int, int]])
assert_type(Binomial(n=[[[9]]], p=[[0.5]]), Binomial[tuple[int, int, int]])
assert_type(Binomial(n=[[[9]]], p=[[[0.5]]]), Binomial[tuple[int, int, int]])
assert_type(Binomial(n=_f64_nd, p=0.5), Binomial[onp.AtLeast1D[Any]])
assert_type(Binomial(n=9, p=_f64_nd), Binomial[onp.AtLeast1D[Any]])
assert_type(Binomial(n=9, p=0.5, dtype=np.float64, xp=np), Binomial[tuple[()]])

###
# VonMises

_vonmises_0d_f32: VonMises[tuple[()], np.float32]
_vonmises_0d_f64: VonMises[tuple[()], np.float64]
_vonmises_1d_f64: VonMises[tuple[int], np.float64]

assert_type(_vonmises_0d_f32.mu, np.float32)
assert_type(_vonmises_0d_f32.kappa, np.float32)
assert_type(_vonmises_1d_f64.mu, onp.Array1D[np.float64])
assert_type(_vonmises_1d_f64.kappa, onp.Array1D[np.float64])

assert_type(VonMises(mu=0.0, kappa=1), VonMises[tuple[()], np.float64])
assert_type(VonMises(mu=_f32, kappa=1), VonMises[tuple[()], np.float32])
assert_type(VonMises(mu=0, kappa=_f32), VonMises[tuple[()], np.float32])
assert_type(VonMises(mu=_i64, kappa=_f32), VonMises[tuple[()], np.float64 | Any])
assert_type(VonMises(mu=_f32, kappa=_f32), VonMises[tuple[()], np.float32])
assert_type(VonMises(mu=_f32, kappa=_f64), VonMises[tuple[()], np.float64 | Any])
assert_type(VonMises(mu=_f64_1d, kappa=1.0), VonMises[tuple[int], np.float64 | Any])
assert_type(VonMises(mu=0.0, kappa=_f64_1d), VonMises[tuple[int], np.float64 | Any])
assert_type(VonMises(mu=_f64_2d, kappa=1.0), VonMises[tuple[int, int], np.float64 | Any])
assert_type(VonMises(mu=0.0, kappa=_f64_2d), VonMises[tuple[int, int], np.float64 | Any])
assert_type(VonMises(mu=_f64_3d, kappa=1.0), VonMises[tuple[int, int, int], np.float64 | Any])
assert_type(VonMises(mu=0.0, kappa=_f64_3d), VonMises[tuple[int, int, int], np.float64 | Any])
assert_type(VonMises(mu=_f64_4d, kappa=1.0), VonMises[onp.AtLeast1D[Any], np.float64 | Any])
assert_type(VonMises(mu=0.0, kappa=_f64_4d), VonMises[onp.AtLeast1D[Any], np.float64 | Any])
assert_type(VonMises(mu=_f64_nd, kappa=1.0), VonMises[onp.AtLeast1D[Any], np.float64 | Any])
assert_type(VonMises(mu=0.0, kappa=_f64_nd), VonMises[onp.AtLeast1D[Any], np.float64 | Any])
assert_type(VonMises(mu=0.0, kappa=1.0, dtype=np.float32), VonMises[tuple[()], np.float64 | Any])

assert_type(_vonmises_0d_f64.pdf(0.5), np.float64)
assert_type(_vonmises_0d_f64.cdf(_f64_1d), onp.Array1D[np.float64])
assert_type(_vonmises_1d_f64.pdf(0.5), onp.Array1D[np.float64])
assert_type(_vonmises_0d_f32.mean(), np.float32)
assert_type(_vonmises_1d_f64.mean(), onp.Array1D[np.float64])
assert_type(_vonmises_0d_f64.median(method="optimization"), np.float64)
assert_type(_vonmises_0d_f64.sample(), np.float64)
assert_type(_vonmises_0d_f64.sample(3), onp.Array1D[np.float64])
assert_type(_vonmises_0d_f64.moment(2, "central"), np.complex128 | Any)
assert_type(_vonmises_1d_f64.moment(), onp.Array1D[np.complex128 | Any])
assert_type(_vonmises_0d_f64.moment(0, method="general"), np.complex128 | Any)
assert_type(_vonmises_1d_f64.moment(0, method="general"), onp.Array1D[np.complex128 | Any])
assert_type(_vonmises_0d_f64.skewness(method="quadrature"), np.float64)
assert_type(_vonmises_0d_f64.kurtosis(method="quadrature"), np.float64)

###
# order_statistic

assert_type(order_statistic(Normal(mu=0.0, sigma=1.0), r=3, n=5).r, np.float64)
assert_type(order_statistic(_norm_1d_f32, r=3, n=5).n, onp.Array1D[np.float64])
