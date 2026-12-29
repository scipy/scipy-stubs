# Generic types

These SciPy classes are generic in `scipy-stubs`.
All type parameters are optional.
The classes link to the SciPy documentation, if they have a page there.

The `scipy-stubs` column shows the first version with these type parameters.
The `scipy` column shows the first SciPy version in which the class is also
[subscriptable at runtime](typing.md#at-runtime); `*` means all versions, and empty means none.

In the type parameters, `f64`, `c128`, and `ld` stand for `np.float64`, `np.complex128`, and `np.longdouble`, the other
names are abstract NumPy scalar types, and `(int, ...)` is a shape: a tuple of integers.
`Array` is an [array API](array-api.md) type such as `torch.Tensor`, and `None` stands for NumPy there.
Rows in *italics* are older signatures.

## `scipy.cluster.hierarchy`

| generic type                                                                                                                | `scipy-stubs` | `scipy` |
| --------------------------------------------------------------------------------------------------------------------------- | ------------- | ------- |
| [`DisjointSet[T: hashable]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.cluster.hierarchy.DisjointSet.html) | `>=1.14.1.0`  |         |

## `scipy.integrate`

| generic type                                                                                                           | `scipy-stubs` | `scipy`  |
| ---------------------------------------------------------------------------------------------------------------------- | ------------- | -------- |
| [`BDF[T: f64 or c128]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.BDF.html)                 | `>=1.14.0.1`  | `>=1.17` |
| [`DOP853[T: f64 or c128]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.DOP853.html)           | `>=1.14.0.1`  | `>=1.17` |
| [`RK23[T: f64 or c128]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.RK23.html)               | `>=1.14.0.1`  | `>=1.17` |
| [`RK45[T: f64 or c128]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.RK45.html)               | `>=1.14.0.1`  | `>=1.17` |
| [`OdeSolver[T: f64 or c128]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.OdeSolver.html)     | `>=1.16.2.1`  | `>=1.17` |
| [`DenseOutput[T: inexact]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.DenseOutput.html)     | `>=1.16.2.1`  | `>=1.17` |
| [`OdeSolution[D: DenseOutput]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.OdeSolution.html) | `>=1.16.1.0`  |          |
| [`ode[T: f64 or c128, *ArgTs]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.ode.html)         | `>=1.16.0.3`  | `>=1.17` |
| [`complex_ode[*ArgTs]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.complex_ode.html)         | `>=1.14.0.0`  | `>=1.17` |

## `scipy.interpolate`

| generic type                                                                                                                                                                   | `scipy-stubs` | `scipy`    |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------- | ---------- |
| [`AAA[T: inexact]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.AAA.html)                                                                           | `>=1.15.0.0`  | `>=1.17`   |
| *[`Akima1DInterpolator[S: (int, ...)]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.Akima1DInterpolator.html)*                                      | `>=1.18.0.1`  | `>=1.18.1` |
| [`Akima1DInterpolator[S: (int, ...), A: Array or None = None]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.Akima1DInterpolator.html)               | `>=2.0.0.0`   | `>=1.18.1` |
| [`BarycentricInterpolator[T: f64 or c128]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.BarycentricInterpolator.html)                               | `>=1.16.0.1`  | `>=1.17`   |
| *[`BPoly[T: f64 or c128]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.BPoly.html)*                                                                 | `>=1.14.1.4`  | `>=1.17`   |
| *[`BPoly[T: f64 or c128, S: (int, ...)]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.BPoly.html)*                                                  | `>=1.18.0.1`  | `>=1.17`   |
| [`BPoly[T: f64 or c128, S: (int, ...), A: Array or None = None]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.BPoly.html)                           | `>=2.0.0.0`   | `>=1.17`   |
| *[`BSpline[T: f64 or c128]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.BSpline.html)*                                                             | `>=1.14.1.6`  | `>=1.17`   |
| [`BSpline[T: f64 or c128, A: Array or None = None]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.BSpline.html)                                      | `>=2.0.0.0`   | `>=1.17`   |
| [`CloughTocher2DInterpolator[T: f64 or c128]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.CloughTocher2DInterpolator.html)                         | `>=1.14.1.6`  | `>=1.17`   |
| *[`CubicHermiteSpline[T: f64 or c128]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.CubicHermiteSpline.html)*                                       | `>=1.14.1.4`  | `>=1.17`   |
| *[`CubicHermiteSpline[T: f64 or c128, S: (int, ...)]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.CubicHermiteSpline.html)*                        | `>=1.18.0.1`  | `>=1.17`   |
| [`CubicHermiteSpline[T: f64 or c128, S: (int, ...), A: Array or None = None]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.CubicHermiteSpline.html) | `>=2.0.0.0`   | `>=1.17`   |
| *[`CubicSpline[T: f64 or c128]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.CubicSpline.html)*                                                     | `>=1.14.1.4`  | `>=1.17`   |
| *[`CubicSpline[T: f64 or c128, S: (int, ...)]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.CubicSpline.html)*                                      | `>=1.18.0.1`  | `>=1.17`   |
| [`CubicSpline[T: f64 or c128, S: (int, ...), A: Array or None = None]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.CubicSpline.html)               | `>=2.0.0.0`   | `>=1.17`   |
| [`FloaterHormannInterpolator[T: inexact, S: (int, ...)]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.FloaterHormannInterpolator.html)              | `>=1.15.0.0`  | `>=1.17`   |
| [`interp1d[T: f64 or c128]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.interp1d.html)                                                             | `>=1.18.1.0`  | `>=1.17`   |
| [`KroghInterpolator[T: f64 or c128, X: real]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.KroghInterpolator.html)                                  | `>=1.16.0.1`  | `>=1.17`   |
| [`LinearNDInterpolator[T: f64 or c128]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.LinearNDInterpolator.html)                                     | `>=1.15.0.0`  | `>=1.17`   |
| [`NdBSpline[T: f64 or c128]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.NdBSpline.html)                                                           | `>=1.15.2.1`  | `>=1.17`   |
| [`NdPPoly[T: f64 or c128]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.NdPPoly.html)                                                               | `>=1.14.1.4`  | `>=1.18.1` |
| [`NearestNDInterpolator[T: f64 or c128]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.NearestNDInterpolator.html)                                   | `>=1.14.1.6`  | `>=1.17`   |
| *[`PchipInterpolator[S: (int, ...)]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.PchipInterpolator.html)*                                          | `>=1.18.0.1`  | `>=1.18.1` |
| [`PchipInterpolator[S: (int, ...), A: Array or None = None]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.PchipInterpolator.html)                   | `>=2.0.0.0`   | `>=1.18.1` |
| *[`PPoly[T: f64 or c128]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.PPoly.html)*                                                                 | `>=1.14.1.4`  | `>=1.17`   |
| *[`PPoly[T: f64 or c128, S: (int, ...)]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.PPoly.html)*                                                  | `>=1.18.0.1`  | `>=1.17`   |
| [`PPoly[T: f64 or c128, S: (int, ...), A: Array or None = None]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.PPoly.html)                           | `>=2.0.0.0`   | `>=1.17`   |
| [`RBFInterpolator[T: f64 or c128, S: (int, ...)]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.RBFInterpolator.html)                                | `>=1.16.0.1`  | `>=1.17`   |
| [`RegularGridInterpolator[T: f64 or c128]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.RegularGridInterpolator.html)                               | `>=1.14.1.6`  | `>=1.17`   |

In SciPy 1.18.0, `BPoly`, `PPoly`, `CubicSpline`, and `CubicHermiteSpline` aren't subscriptable at runtime.

## `scipy.io`

| generic type                                                                                                                      | `scipy-stubs` | `scipy` |
| --------------------------------------------------------------------------------------------------------------------------------- | ------------- | ------- |
| [`netcdf_variable[S: (int, ...), T: scalar]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.io.netcdf_variable.html) | `>=1.14.1.1`  |         |

### `scipy.io.matlab`

| generic type                                                                                                                | `scipy-stubs` | `scipy` |
| --------------------------------------------------------------------------------------------------------------------------- | ------------- | ------- |
| [`MatlabFunction[S: (int, ...)]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.io.matlab.MatlabFunction.html) | `>=1.14.1.1`  | `*`     |
| [`MatlabObject[S: (int, ...)]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.io.matlab.MatlabObject.html)     | `>=1.14.1.1`  | `*`     |
| [`MatlabOpaque[S: (int, ...)]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.io.matlab.MatlabOpaque.html)     | `>=1.14.1.1`  | `*`     |

## `scipy.optimize`

| generic type                                                                                                                                        | `scipy-stubs` | `scipy`  |
| --------------------------------------------------------------------------------------------------------------------------------------------------- | ------------- | -------- |
| [`BroydenFirst[T: inexact]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.BroydenFirst.html)                                 | `>=1.15.2.0`  | `>=1.17` |
| [`InverseJacobian[T: inexact]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.InverseJacobian.html)                           | `>=1.15.2.0`  | `>=1.17` |
| [`KrylovJacobian[T: inexact]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.KrylovJacobian.html)                             | `>=1.15.2.0`  | `>=1.17` |
| [`Bounds[S: (int, ...), T: number]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.Bounds.html)                               | `>=1.16.0.1`  | `>=1.17` |
| [`NonlinearConstraint[B: float scalar/1d, K = bool]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.NonlinearConstraint.html) | `>=1.18.0.1`  | `>=2.0`  |
| [`OptimizeResult[T]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.OptimizeResult.html)                                      | `>=1.15.2.0`  | `*`      |
| [`RootResults[T: float or inexact]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.RootResults.html)                          | `>=1.14.1.3`  | `*`      |

## `scipy.signal`

| generic type                                                                                                                                       | `scipy-stubs` | `scipy`  |
| -------------------------------------------------------------------------------------------------------------------------------------------------- | ------------- | -------- |
| *[`ShortTimeFFT[T: inexact]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.ShortTimeFFT.html)*                                | `>=1.16.0.0`  | `>=1.17` |
| [`ShortTimeFFT[T: inexact, I: f64 or c128]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.ShortTimeFFT.html)                  | `>=1.18.0.0`  | `>=1.17` |
| [`StateSpace[Z: number, P: number, D: scalar or None]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.StateSpace.html)         | `>=1.15.2.0`  | `>=1.17` |
| [`TransferFunction[P: number, D: scalar or None]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.TransferFunction.html)        | `>=1.15.2.0`  | `>=1.17` |
| [`ZerosPolesGain[Z: number, P: number, D: scalar or None]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.ZerosPolesGain.html) | `>=1.15.2.0`  | `>=1.17` |
| [`lti[Z: number, P: number]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.lti.html)                                          | `>=1.15.2.0`  | `>=1.17` |
| [`dlti[Z: number, P: number, D: scalar or None]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.dlti.html)                     | `>=1.15.2.0`  | `>=1.17` |

Here, `Z` and `P` don't accept half and extended precision.

## `scipy.sparse`

| generic type                                                                                                                        | `scipy-stubs` | `scipy`  |
| ----------------------------------------------------------------------------------------------------------------------------------- | ------------- | -------- |
| [`bsr_array[T: scalar]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.bsr_array.html)                          | `>=1.14.1.6`  | `>=1.16` |
| [`bsr_matrix[T: scalar]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.bsr_matrix.html)                        | `>=1.14.1.6`  | `>=1.16` |
| [`coo_array[T: scalar, S: (int, ...)]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.coo_array.html)           | `>=1.14.1.6`  | `>=1.16` |
| [`coo_matrix[T: scalar]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.coo_matrix.html)                        | `>=1.14.1.6`  | `>=1.16` |
| [`csc_array[T: scalar]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.csc_array.html)                          | `>=1.14.1.6`  | `>=1.16` |
| [`csc_matrix[T: scalar]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.csc_matrix.html)                        | `>=1.14.1.6`  | `>=1.16` |
| [`csr_array[T: scalar, S: (int,) or (int, int)]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.csr_array.html) | `>=1.14.1.6`  | `>=1.16` |
| [`csr_matrix[T: scalar]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.csr_matrix.html)                        | `>=1.14.1.6`  | `>=1.16` |
| [`dia_array[T: scalar]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.dia_array.html)                          | `>=1.14.1.6`  | `>=1.16` |
| [`dia_matrix[T: scalar]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.dia_matrix.html)                        | `>=1.14.1.6`  | `>=1.16` |
| [`dok_array[T: scalar, S: (int,) or (int, int)]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.dok_array.html) | `>=1.14.1.6`  | `>=1.16` |
| [`dok_matrix[T: scalar]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.dok_matrix.html)                        | `>=1.14.1.6`  | `>=1.16` |
| [`lil_array[T: scalar]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.lil_array.html)                          | `>=1.14.1.6`  | `>=1.16` |
| [`lil_matrix[T: scalar]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.lil_matrix.html)                        | `>=1.14.1.6`  | `>=1.16` |
| [`sparray[T: scalar, S: (int, ...)]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.sparray.html)               | `>=1.15.2.0`  | `>=1.16` |
| [`spmatrix[T: scalar]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.spmatrix.html)                            | `>=1.14.1.6`  | `>=1.16` |

### `scipy.sparse.linalg`

| generic type                                                                                                                                    | `scipy-stubs` | `scipy`  |
| ----------------------------------------------------------------------------------------------------------------------------------------------- | ------------- | -------- |
| [`LaplacianNd[T: real]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.LaplacianNd.html)                             | `>=1.14.1.6`  | `>=1.17` |
| *[`LinearOperator[T: scalar]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.LinearOperator.html)*                   | `>=1.14.1.6`  | `>=1.17` |
| [`LinearOperator[T: scalar, S: (int, int, ...)]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.LinearOperator.html) | `>=1.18.0.0`  | `>=1.17` |
| [`SuperLU[T: inexact]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.SuperLU.html)                                  | `>=1.16.0.1`  | `>=1.17` |

## `scipy.spatial`

| generic type                                                                                                                                   | `scipy-stubs` | `scipy`   |
| ---------------------------------------------------------------------------------------------------------------------------------------------- | ------------- | --------- |
| [`Rectangle[T: floating]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.Rectangle.html)                                  | `>=2.0.0.0`   | `>=2.0.0` |
| [`KDTree[B: 1d f64 array or None, D: 1d f64 array or None]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.KDTree.html)   | `>=1.15.1.0`  |           |
| [`cKDTree[B: 1d f64 array or None, D: 1d f64 array or None]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.cKDTree.html) | `>=1.15.1.0`  |           |

## `scipy.spatial.transform`

| generic type                                                                                                                                                 | `scipy-stubs` | `scipy`  |
| ------------------------------------------------------------------------------------------------------------------------------------------------------------ | ------------- | -------- |
| *[`Rotation[S: (int, ...)]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.transform.Rotation.html)*                                    | `>=1.17.1.1`  | `>=1.18` |
| [`Rotation[S: (int, ...), A: Array or None = None]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.transform.Rotation.html)             | `>=2.0.0.0`   | `>=1.18` |
| *[`RigidTransform[S: (int, ...)]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.transform.RigidTransform.html)*                        | `>=1.17.1.1`  | `>=1.18` |
| [`RigidTransform[S: (int, ...), A: Array or None = None]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.transform.RigidTransform.html) | `>=2.0.0.0`   | `>=1.18` |
| [`Slerp[A: Array or None = None]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.transform.Slerp.html)                                  | `>=2.0.0.0`   |          |

## `scipy.stats`

| generic type                                                                                                                                                            | `scipy-stubs` | `scipy`  |
| ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------- | -------- |
| [`Covariance[T: real]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.Covariance.html)                                                               | `>=1.14.0.0`  | `>=1.17` |
| [`Uniform[S: (int, ...), T: floating]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.Uniform.html)                                                  | `>=1.15.0.0`  | `>=1.17` |
| [`Normal[S: (int, ...), T: floating]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.Normal.html)                                                    | `>=1.15.0.0`  | `>=1.17` |
| [`VonMises[S: (int, ...), T: floating]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.VonMises.html)                                                | `>=2.0.0.0`   | `>=2.0`  |
| [`Binomial[S: (int, ...)]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.Binomial.html)                                                             | `>=1.16.0.0`  | `>=1.17` |
| [`Mixture[T: floating]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.Mixture.html)                                                                 | `>=1.15.0.0`  | `>=1.17` |
| `rv_frozen[D: rv_generic, T: scalar or array]`                                                                                                                          | `>=1.14.0.0`  | `>=1.17` |
| `multi_rv_frozen[D: multi_rv_generic]`                                                                                                                                  | `>=1.14.0.0`  | `>=1.17` |
| [`CensoredData[X: f64 or c128, L: f64 or c128, R: f64 or c128, I: f64 or c128]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.CensoredData.html)    | `>=1.17.0.2`  | `>=1.18` |
| [`gaussian_kde[T: number or bool]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.gaussian_kde.html)                                                 | `>=1.17.0.2`  | `>=1.18` |
| [`FitResult[F: (float, *) -> f64]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats._result_classes.FitResult.html)                                    | `>=1.15.0.0`  |          |
| [`DunnettResult[T: f64 or ld]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats._result_classes.DunnettResult.html)                                    | `>=1.17.1.4`  | `>=1.18` |
| [`PearsonRResult[T: floating scalar/array, P: f64 scalar/array]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats._result_classes.PearsonRResult.html) | `>=1.14.1.0`  | `*`      |
| [`TtestResult[T: floating scalar/array, D: real scalar/array = T]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats._result_classes.TtestResult.html)  | `>=1.14.1.0`  | `*`      |

### `scipy.stats.contingency`

| generic type                                                                                                                     | `scipy-stubs` | `scipy` |
| -------------------------------------------------------------------------------------------------------------------------------- | ------------- | ------- |
| [`Chi2ContingencyResult[S: (int, ...)]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.chi2_contingency.html) | `>=1.17.1.2`  | `*`     |

### `scipy.stats.qmc`

| generic type                                                                                                                             | `scipy-stubs` | `scipy` |
| ---------------------------------------------------------------------------------------------------------------------------------------- | ------------- | ------- |
| [`QMCEngine[T: inexact]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.qmc.QMCEngine.html)                           | `>=1.15.0.0`  |         |
| [`MultinomialQMC[E: QMCEngine]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.qmc.MultinomialQMC.html)               | `>=1.15.0.0`  |         |
| [`MultivariateNormalQMC[E: QMCEngine]`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.qmc.MultivariateNormalQMC.html) | `>=1.15.0.0`  |         |
