# Generic types

These SciPy classes are generic in `scipy-stubs`.
All type parameters are optional.

The `scipy-stubs` column shows the first version with these type parameters.
The `scipy` column shows the first SciPy version in which the class is also
[subscriptable at runtime](typing.md#at-runtime); `*` means all versions, and empty means none.

In the type parameters, `f64`, `c128`, and `ld` stand for `np.float64`, `np.complex128`, and `np.longdouble`, the other
names are abstract NumPy scalar types, and `(int, ...)` is a shape: a tuple of integers.
Rows in *italics* are older signatures.

## `scipy.cluster.hierarchy`

| generic type               | `scipy-stubs` | `scipy` | reference                                                                                             |
| -------------------------- | ------------- | ------- | ----------------------------------------------------------------------------------------------------- |
| `DisjointSet[T: hashable]` | `>=1.14.1.0`  |         | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.cluster.hierarchy.DisjointSet.html) |

## `scipy.integrate`

| generic type                  | `scipy-stubs` | `scipy`  | reference                                                                                     |
| ----------------------------- | ------------- | -------- | --------------------------------------------------------------------------------------------- |
| `BDF[T: f64 or c128]`         | `>=1.14.0.1`  | `>=1.17` | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.BDF.html)         |
| `DOP853[T: f64 or c128]`      | `>=1.14.0.1`  | `>=1.17` | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.DOP853.html)      |
| `RK23[T: f64 or c128]`        | `>=1.14.0.1`  | `>=1.17` | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.RK23.html)        |
| `RK45[T: f64 or c128]`        | `>=1.14.0.1`  | `>=1.17` | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.RK45.html)        |
| `OdeSolver[T: f64 or c128]`   | `>=1.16.2.1`  | `>=1.17` | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.OdeSolver.html)   |
| `DenseOutput[T: inexact]`     | `>=1.16.2.1`  | `>=1.17` | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.DenseOutput.html) |
| `OdeSolution[D: DenseOutput]` | `>=1.16.1.0`  |          | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.OdeSolution.html) |
| `ode[T: f64 or c128, *ArgTs]` | `>=1.16.0.3`  | `>=1.17` | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.ode.html)         |
| `complex_ode[*ArgTs]`         | `>=1.14.0.0`  | `>=1.17` | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.integrate.complex_ode.html) |

## `scipy.interpolate`

| generic type                                            | `scipy-stubs` | `scipy`    | reference                                                                                                      |
| ------------------------------------------------------- | ------------- | ---------- | -------------------------------------------------------------------------------------------------------------- |
| `AAA[T: inexact]`                                       | `>=1.15.0.0`  | `>=1.17`   | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.AAA.html)                        |
| `Akima1DInterpolator[S: (int, ...)]`                    | `>=1.18.0.1`  | `>=1.18.1` | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.Akima1DInterpolator.html)        |
| `BarycentricInterpolator[T: f64 or c128]`               | `>=1.16.0.1`  | `>=1.17`   | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.BarycentricInterpolator.html)    |
| *`BPoly[T: f64 or c128]`*                               | `>=1.14.1.4`  | `>=1.17`   | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.BPoly.html)                      |
| `BPoly[T: f64 or c128, S: (int, ...)]`                  | `>=1.18.0.1`  | `>=1.17`   | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.BPoly.html)                      |
| `BSpline[T: f64 or c128]`                               | `>=1.14.1.6`  | `>=1.17`   | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.BSpline.html)                    |
| `CloughTocher2DInterpolator[T: f64 or c128]`            | `>=1.14.1.6`  | `>=1.17`   | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.CloughTocher2DInterpolator.html) |
| *`CubicHermiteSpline[T: f64 or c128]`*                  | `>=1.14.1.4`  | `>=1.17`   | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.CubicHermiteSpline.html)         |
| `CubicHermiteSpline[T: f64 or c128, S: (int, ...)]`     | `>=1.18.0.1`  | `>=1.17`   | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.CubicHermiteSpline.html)         |
| *`CubicSpline[T: f64 or c128]`*                         | `>=1.14.1.4`  | `>=1.17`   | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.CubicSpline.html)                |
| `CubicSpline[T: f64 or c128, S: (int, ...)]`            | `>=1.18.0.1`  | `>=1.17`   | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.CubicSpline.html)                |
| `FloaterHormannInterpolator[T: inexact, S: (int, ...)]` | `>=1.15.0.0`  | `>=1.17`   | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.FloaterHormannInterpolator.html) |
| `interp1d[T: f64 or c128]`                              | `>=1.18.1.0`  | `>=1.17`   | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.interp1d.html)                   |
| `KroghInterpolator[T: f64 or c128, X: real]`            | `>=1.16.0.1`  | `>=1.17`   | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.KroghInterpolator.html)          |
| `LinearNDInterpolator[T: f64 or c128]`                  | `>=1.15.0.0`  | `>=1.17`   | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.LinearNDInterpolator.html)       |
| `NdBSpline[T: f64 or c128]`                             | `>=1.15.2.1`  | `>=1.17`   | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.NdBSpline.html)                  |
| `NdPPoly[T: f64 or c128]`                               | `>=1.14.1.4`  | `>=1.18.1` | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.NdPPoly.html)                    |
| `NearestNDInterpolator[T: f64 or c128]`                 | `>=1.14.1.6`  | `>=1.17`   | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.NearestNDInterpolator.html)      |
| `PchipInterpolator[S: (int, ...)]`                      | `>=1.18.0.1`  | `>=1.18.1` | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.PchipInterpolator.html)          |
| *`PPoly[T: f64 or c128]`*                               | `>=1.14.1.4`  | `>=1.17`   | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.PPoly.html)                      |
| `PPoly[T: f64 or c128, S: (int, ...)]`                  | `>=1.18.0.1`  | `>=1.17`   | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.PPoly.html)                      |
| `RBFInterpolator[T: f64 or c128, S: (int, ...)]`        | `>=1.16.0.1`  | `>=1.17`   | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.RBFInterpolator.html)            |
| `RegularGridInterpolator[T: f64 or c128]`               | `>=1.14.1.6`  | `>=1.17`   | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.RegularGridInterpolator.html)    |

In SciPy 1.18.0, `BPoly`, `PPoly`, `CubicSpline`, and `CubicHermiteSpline` aren't subscriptable at runtime.

## `scipy.io`

| generic type                                | `scipy-stubs` | `scipy` | reference                                                                                  |
| ------------------------------------------- | ------------- | ------- | ------------------------------------------------------------------------------------------ |
| `netcdf_variable[S: (int, ...), T: scalar]` | `>=1.14.1.1`  |         | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.io.netcdf_variable.html) |

### `scipy.io.matlab`

| generic type                    | `scipy-stubs` | `scipy` | reference                                                                                        |
| ------------------------------- | ------------- | ------- | ------------------------------------------------------------------------------------------------ |
| `MatlabFunction[S: (int, ...)]` | `>=1.14.1.1`  | `*`     | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.io.matlab.MatlabFunction.html) |
| `MatlabObject[S: (int, ...)]`   | `>=1.14.1.1`  | `*`     | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.io.matlab.MatlabObject.html)   |
| `MatlabOpaque[S: (int, ...)]`   | `>=1.14.1.1`  | `*`     | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.io.matlab.MatlabOpaque.html)   |

## `scipy.optimize`

| generic type                                        | `scipy-stubs` | `scipy`  | reference                                                                                            |
| --------------------------------------------------- | ------------- | -------- | ---------------------------------------------------------------------------------------------------- |
| `BroydenFirst[T: inexact]`                          | `>=1.15.2.0`  | `>=1.17` | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.BroydenFirst.html)        |
| `InverseJacobian[T: inexact]`                       | `>=1.15.2.0`  | `>=1.17` | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.InverseJacobian.html)     |
| `KrylovJacobian[T: inexact]`                        | `>=1.15.2.0`  | `>=1.17` | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.KrylovJacobian.html)      |
| `Bounds[S: (int, ...), T: number]`                  | `>=1.16.0.1`  | `>=1.17` | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.Bounds.html)              |
| `NonlinearConstraint[B: float scalar/1d, K = bool]` | `>=1.18.0.1`  | `>=2.0`  | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.NonlinearConstraint.html) |
| `OptimizeResult[T]`                                 | `>=1.15.2.0`  | `*`      | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.OptimizeResult.html)      |
| `RootResults[T: float or inexact]`                  | `>=1.14.1.3`  | `*`      | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.RootResults.html)         |

## `scipy.signal`

| generic type                                              | `scipy-stubs` | `scipy`  | reference                                                                                       |
| --------------------------------------------------------- | ------------- | -------- | ----------------------------------------------------------------------------------------------- |
| *`ShortTimeFFT[T: inexact]`*                              | `>=1.16.0.0`  | `>=1.17` | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.ShortTimeFFT.html)     |
| `ShortTimeFFT[T: inexact, I: f64 or c128]`                | `>=1.18.0.0`  | `>=1.17` | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.ShortTimeFFT.html)     |
| `StateSpace[Z: number, P: number, D: scalar or None]`     | `>=1.15.2.0`  | `>=1.17` | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.StateSpace.html)       |
| `TransferFunction[P: number, D: scalar or None]`          | `>=1.15.2.0`  | `>=1.17` | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.TransferFunction.html) |
| `ZerosPolesGain[Z: number, P: number, D: scalar or None]` | `>=1.15.2.0`  | `>=1.17` | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.ZerosPolesGain.html)   |
| `lti[Z: number, P: number]`                               | `>=1.15.2.0`  | `>=1.17` | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.lti.html)              |
| `dlti[Z: number, P: number, D: scalar or None]`           | `>=1.15.2.0`  | `>=1.17` | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.dlti.html)             |

Here, `Z` and `P` don't accept half and extended precision.

## `scipy.sparse`

| generic type                                    | `scipy-stubs` | `scipy`  | reference                                                                                 |
| ----------------------------------------------- | ------------- | -------- | ----------------------------------------------------------------------------------------- |
| `bsr_array[T: scalar]`                          | `>=1.14.1.6`  | `>=1.16` | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.bsr_array.html)  |
| `bsr_matrix[T: scalar]`                         | `>=1.14.1.6`  | `>=1.16` | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.bsr_matrix.html) |
| `coo_array[T: scalar, S: (int, ...)]`           | `>=1.14.1.6`  | `>=1.16` | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.coo_array.html)  |
| `coo_matrix[T: scalar]`                         | `>=1.14.1.6`  | `>=1.16` | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.coo_matrix.html) |
| `csc_array[T: scalar]`                          | `>=1.14.1.6`  | `>=1.16` | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.csc_array.html)  |
| `csc_matrix[T: scalar]`                         | `>=1.14.1.6`  | `>=1.16` | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.csc_matrix.html) |
| `csr_array[T: scalar, S: (int,) or (int, int)]` | `>=1.14.1.6`  | `>=1.16` | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.csr_array.html)  |
| `csr_matrix[T: scalar]`                         | `>=1.14.1.6`  | `>=1.16` | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.csr_matrix.html) |
| `dia_array[T: scalar]`                          | `>=1.14.1.6`  | `>=1.16` | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.dia_array.html)  |
| `dia_matrix[T: scalar]`                         | `>=1.14.1.6`  | `>=1.16` | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.dia_matrix.html) |
| `dok_array[T: scalar, S: (int,) or (int, int)]` | `>=1.14.1.6`  | `>=1.16` | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.dok_array.html)  |
| `dok_matrix[T: scalar]`                         | `>=1.14.1.6`  | `>=1.16` | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.dok_matrix.html) |
| `lil_array[T: scalar]`                          | `>=1.14.1.6`  | `>=1.16` | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.lil_array.html)  |
| `lil_matrix[T: scalar]`                         | `>=1.14.1.6`  | `>=1.16` | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.lil_matrix.html) |
| `sparray[T: scalar, S: (int, ...)]`             | `>=1.15.2.0`  | `>=1.16` | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.sparray.html)    |
| `spmatrix[T: scalar]`                           | `>=1.14.1.6`  | `>=1.16` | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.spmatrix.html)   |

### `scipy.sparse.linalg`

| generic type                                    | `scipy-stubs` | `scipy`  | reference                                                                                            |
| ----------------------------------------------- | ------------- | -------- | ---------------------------------------------------------------------------------------------------- |
| `LaplacianNd[T: real]`                          | `>=1.14.1.6`  | `>=1.17` | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.LaplacianNd.html)    |
| *`LinearOperator[T: scalar]`*                   | `>=1.14.1.6`  | `>=1.17` | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.LinearOperator.html) |
| `LinearOperator[T: scalar, S: (int, int, ...)]` | `>=1.18.0.0`  | `>=1.17` | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.LinearOperator.html) |
| `SuperLU[T: inexact]`                           | `>=1.16.0.1`  | `>=1.17` | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.SuperLU.html)        |

## `scipy.spatial`

| generic type                                                | `scipy-stubs` | `scipy`   | reference                                                                                 |
| ----------------------------------------------------------- | ------------- | --------- | ----------------------------------------------------------------------------------------- |
| `Rectangle[T: floating]`                                    | `>=2.0.0.0`   | `>=2.0.0` | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.Rectangle.html) |
| `KDTree[B: 1d f64 array or None, D: 1d f64 array or None]`  | `>=1.15.1.0`  |           | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.KDTree.html)    |
| `cKDTree[B: 1d f64 array or None, D: 1d f64 array or None]` | `>=1.15.1.0`  |           | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.cKDTree.html)   |

## `scipy.spatial.transform`

| generic type                    | `scipy-stubs` | `scipy`  | reference                                                                                                |
| ------------------------------- | ------------- | -------- | -------------------------------------------------------------------------------------------------------- |
| `Rotation[S: (int, ...)]`       | `>=1.17.1.1`  | `>=1.18` | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.transform.Rotation.html)       |
| `RigidTransform[S: (int, ...)]` | `>=1.17.1.1`  | `>=1.18` | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.transform.RigidTransform.html) |

## `scipy.stats`

| generic type                                                                   | `scipy-stubs` | `scipy`  | reference                                                                                                    |
| ------------------------------------------------------------------------------ | ------------- | -------- | ------------------------------------------------------------------------------------------------------------ |
| `Covariance[T: real]`                                                          | `>=1.14.0.0`  | `>=1.17` | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.Covariance.html)                     |
| `Uniform[S: (int, ...), T: floating]`                                          | `>=1.15.0.0`  | `>=1.17` | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.Uniform.html)                        |
| `Normal[S: (int, ...), T: floating]`                                           | `>=1.15.0.0`  | `>=1.17` | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.Normal.html)                         |
| `VonMises[S: (int, ...), T: floating]`                                         | `>=2.0.0.0`   | `>=2.0`  | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.VonMises.html)                       |
| `Binomial[S: (int, ...)]`                                                      | `>=1.16.0.0`  | `>=1.17` | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.Binomial.html)                       |
| `Mixture[T: floating]`                                                         | `>=1.15.0.0`  | `>=1.17` | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.Mixture.html)                        |
| `rv_frozen[D: rv_generic, T: scalar or array]`                                 | `>=1.14.0.0`  | `>=1.17` |                                                                                                              |
| `multi_rv_frozen[D: multi_rv_generic]`                                         | `>=1.14.0.0`  | `>=1.17` |                                                                                                              |
| `CensoredData[X: f64 or c128, L: f64 or c128, R: f64 or c128, I: f64 or c128]` | `>=1.17.0.2`  | `>=1.18` | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.CensoredData.html)                   |
| `gaussian_kde[T: number or bool]`                                              | `>=1.17.0.2`  | `>=1.18` | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.gaussian_kde.html)                   |
| `FitResult[F: (float, *) -> f64]`                                              | `>=1.15.0.0`  |          | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats._result_classes.FitResult.html)      |
| `DunnettResult[T: f64 or ld]`                                                  | `>=1.17.1.4`  | `>=1.18` | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats._result_classes.DunnettResult.html)  |
| `PearsonRResult[T: floating scalar/array, P: f64 scalar/array]`                | `>=1.14.1.0`  | `*`      | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats._result_classes.PearsonRResult.html) |
| `TtestResult[T: floating scalar/array, D: real scalar/array = T]`              | `>=1.14.1.0`  | `*`      | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats._result_classes.TtestResult.html)    |

### `scipy.stats.contingency`

| generic type                           | `scipy-stubs` | `scipy` | reference                                                                                      |
| -------------------------------------- | ------------- | ------- | ---------------------------------------------------------------------------------------------- |
| `Chi2ContingencyResult[S: (int, ...)]` | `>=1.17.1.2`  | `*`     | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.chi2_contingency.html) |

### `scipy.stats.qmc`

| generic type                          | `scipy-stubs` | `scipy` | reference                                                                                               |
| ------------------------------------- | ------------- | ------- | ------------------------------------------------------------------------------------------------------- |
| `QMCEngine[T: inexact]`               | `>=1.15.0.0`  |         | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.qmc.QMCEngine.html)             |
| `MultinomialQMC[E: QMCEngine]`        | `>=1.15.0.0`  |         | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.qmc.MultinomialQMC.html)        |
| `MultivariateNormalQMC[E: QMCEngine]` | `>=1.15.0.0`  |         | [docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.qmc.MultivariateNormalQMC.html) |
