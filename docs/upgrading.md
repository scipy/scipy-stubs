# Upgrading to 2.0

`scipy-stubs` 2.0 follows SciPy 2.0, which deprecates creating sparse matrices and removes many old modules.
This page lists what your type checker reports after upgrading from 1.18, and what to write instead.
The most common changes come first.
For everything else that changed, see the
[SciPy 2.0 release notes](https://scipy.github.io/devdocs/release/2.0.0-notes.html).

Deprecated code still works in SciPy 2.0, but removed code doesn't.
Unless noted otherwise, the replacements also work with SciPy 1.18, so you can change your code before you upgrade.

## Sparse matrices

Creating a sparse matrix, such as with `csr_matrix(x)`, is deprecated.
Some functions also warn when they return one.
Use sparse arrays instead:

| deprecated                                 | use instead                                           |
| ------------------------------------------ | ----------------------------------------------------- |
| `csr_matrix(x)`, `coo_matrix(x)`, ...      | `csr_array(x)`, `coo_array(x)`, ...                   |
| `eye(m, n, k)`                             | `eye_array(m, n, k=k)`                                |
| `identity(n)`                              | `eye_array(n)`                                        |
| `diags(d, k)`                              | `diags_array(d, offsets=k)`                           |
| `spdiags(d, k, m, n)`                      | `dia_array((d, k), shape=(m, n))`                     |
| `random(m, n, density)`, `rand(...)`       | `random_array((m, n), density=density)`               |
| `kron(a, b)` with 2-d NumPy arrays         | `kron(coo_array(a), b)`, same for `triu`, `tril`, ... |
| `io.mmread(f)`, `loadmat(f)`, `hb_read(f)` | `io.mmread(f, spmatrix=False)`, same for the others   |
| `tree.sparse_distance_matrix(other, r)`    | add `output_type="dok_array"`                         |

The deprecation message of `spdiags` suggests `diags_array`, but that places the diagonals above the main one
differently.
For a 1-d input of `kron`, `triu`, or `tril`, use `coo_array(np.atleast_2d(a))`.

### Sparse arrays behave differently

Renaming is not enough, because sparse arrays work like NumPy arrays:

| sparse matrix            | equivalent for a sparse array      | without the change                       |
| ------------------------ | ---------------------------------- | ---------------------------------------- |
| `a * b`, `a * v`         | `a @ b`, `a @ v`                   | `*` is elementwise                       |
| `a ** 2`                 | `sparse.linalg.matrix_power(a, 2)` | `**` is elementwise                      |
| `a[i]`, `a.getrow(i)`    | `a[[i]]`                           | `a[i]` is 1-d, `getrow` doesn't exist    |
| `a[:, j]`, `a.getcol(j)` | `a[:, [j]]`                        | `a[:, j]` is 1-d, `getcol` doesn't exist |
| `a.sum(axis=1)`          | `a.sum(axis=1)[:, None]`           | 1-d, same for `mean`                     |
| `a.max(axis=1)`          | `a.max(axis=1).reshape(-1, 1)`     | 1-d, same for `min`                      |
| `csr_matrix(v)`, 1-d `v` | `csr_array([v])`                   | 1-d                                      |
| `a.getnnz()`             | `a.nnz`                            | doesn't exist                            |
| `a.getH()`               | `a.conj().T`                       | doesn't exist                            |

DIA and BSR arrays don't support indexing, so convert them first: `a.tocsr()[[i]]`.
For example, `eye_array` and `diags_array` return DIA arrays, and `kron` can return a BSR array.

Often you don't need the 2-d result, and can remove a workaround instead:

```python
# before
import numpy as np
from scipy import sparse


def normalize(adj):
    adj = sparse.csr_matrix(adj) + sparse.eye(adj.shape[0])
    degree = np.array(adj.sum(1)).flatten()
    d = sparse.diags(degree**-0.5)
    return d * adj * d
```

```python
# after
from scipy import sparse


def normalize(adj):
    adj = sparse.csr_array(adj) + sparse.eye_array(adj.shape[0])
    d = sparse.diags_array(adj.sum(axis=1) ** -0.5)
    return d @ adj @ d
```

> [!WARNING]
> Type checkers can't find every mistake here.
> For square arrays, `a * b` is valid but elementwise, and `a / a.sum(axis=1)` divides the columns instead of the rows.
> Search your code for `*`, `**`, and `axis=`, also where a sparse matrix is passed to another function.

Some other differences:

- Dense results are regular NumPy arrays instead of `np.matrix`, for example from `a.todense()` and `a + dense`.
- If one operand is a sparse matrix and the other a sparse array, then `*` does what the left one does.
- Sparse arrays keep `int64` index arrays.
  `csr_array((data, (row, col)))` has `int64` indices if `row` and `col` are `int64`, but `csr_matrix` uses `int32` if
  they fit.
- For integer input, `diags_array` and `diags` return integers in SciPy 2.0, and `float64` in 1.18.
  Pass `dtype` to get the same result in both.

SciPy also has a detailed
[migration guide](https://docs.scipy.org/doc/scipy/reference/sparse.migration_to_sparray.html).

### Annotations

A `csr_array` is not a `csr_matrix`, so change the annotations together with the code: `csr_matrix[np.float64]` becomes
`csr_array[np.float64]`, and `spmatrix` becomes `sparray`.
To accept both during the migration, use a union such as `csr_array | csr_matrix`.

`sparray` and `spmatrix` have no `data`, `indices`, or `indptr`, because those depend on the format.
If you need them, annotate with a specific format, or convert with `x.tocsr()` first.

## Removed modules and functions

Import from the public module instead of the old submodules.
The names of the functions and classes are the same.

| removed                                                                   | use instead          |
| ------------------------------------------------------------------------- | -------------------- |
| `scipy.ndimage.filters`, `.interpolation`, `.morphology`, `.measurements` | `scipy.ndimage`      |
| `scipy.sparse.csr`, `.csc`, `.coo`, `.base`, ...                          | `scipy.sparse`       |
| `scipy.stats.stats`, `.kde`, `.morestats`                                 | `scipy.stats`        |
| `scipy.stats.mstats_basic`, `.mstats_extras`                              | `scipy.stats.mstats` |
| `scipy.signal.signaltools`, `.ltisys`, `.filter_design`, ...              | `scipy.signal`       |
| `scipy.spatial.qhull`, `.ckdtree`, `.kdtree`                              | `scipy.spatial`      |
| `scipy.fftpack.helper`, `.realtransforms`, ...                            | `scipy.fftpack`      |
| `scipy.io.netcdf`, `.idl`                                                 | `scipy.io`           |
| `scipy.io.matlab.mio5_params`, ...                                        | `scipy.io.matlab`    |
| `scipy.special.orthogonal`                                                | `scipy.special`      |

The other packages work the same way: remove the last part of the module name.
The low-level functions `lsoda` and `slsqp` are gone.
Use `solve_ivp(..., method="LSODA")` and `minimize(..., method="SLSQP")` instead.

These need more than a new import:

| removed                      | use instead                                                                   |
| ---------------------------- | ----------------------------------------------------------------------------- |
| `scipy.misc`                 | nothing: it was already empty, so remove the import                           |
| `scipy.interpolate.interp2d` | `RectBivariateSpline`, see [below](#interp2d)                                 |
| `scipy.odr`                  | the [`odrpack`](https://pypi.org/project/odrpack/) package, see [below](#odr) |

## `seed` and `random_state`

The `seed` and `random_state` keywords are deprecated in functions and classes such as `qmc.Sobol`,
`differential_evolution`, `bootstrap`, and `Rotation.random`.
Use `rng` instead:

```python
sampler = qmc.Sobol(d=2, seed=0)  # before
sampler = qmc.Sobol(d=2, rng=0)  # after
```

With the same integer, `rng` usually gives **different random numbers** than `seed` or `random_state`.
Update the expected values in your tests if they depend on them.
A `np.random.Generator` gives the same numbers with either keyword.
If you have a `np.random.RandomState`, use a `Generator` instead.

The `random_state` of distributions, as in `stats.norm.rvs(random_state=0)`, isn't deprecated.

## `isspmatrix_csr` and similar

| old                 | use instead                         |
| ------------------- | ----------------------------------- |
| `isspmatrix_csr(x)` | `issparse(x) and x.format == "csr"` |
| `isspmatrix(x)`     | `issparse(x)`                       |

The same goes for the other formats.
The replacements accept both sparse arrays and sparse matrices, while the old functions return `False` for a sparse
array.
`isspmatrix` itself is not deprecated.

## `stats.mstats`

`scipy.stats.mstats` is deprecated.
For regular arrays, most functions have a replacement with the same name in `scipy.stats`:

| deprecated                                                                  | use instead                                                                        |
| --------------------------------------------------------------------------- | ---------------------------------------------------------------------------------- |
| `gmean`, `zscore`, `rankdata`, `pearsonr`, `linregress`, `skew`, `kurtosis` | same name in `scipy.stats`                                                         |
| `mode(x)`                                                                   | `stats.mode(x, keepdims=True)`                                                     |
| `mquantiles(x, p)`                                                          | `stats.quantile(x, p, keepdims=True)`, with a different formula                    |
| `hdquantiles(x, p)`                                                         | `stats.quantile(x, p, keepdims=True, method="harrell-davis")`                      |
| `plotting_positions(x)`                                                     | `(stats.rankdata(x, method="ordinal") - 0.4) / (x.size + 0.2)`                     |
| `winsorize`, `trimmed_mean`, ...                                            | see SciPy's [guide](https://docs.scipy.org/doc/scipy/tutorial/stats/outliers.html) |

The results of `quantile` can be very different for small samples.
For `[0, 100]` and `p=0.25`, `mquantiles` gives 0, and `quantile` gives 25.
The replacement of `plotting_positions` may order equal values differently, and returns only `nan` if `x` contains one.

Some defaults are different for n-d arrays.
To use all values together, as before:

- `rankdata`: use `stats.rankdata(x).reshape(x.shape)`.
- `pearsonr` and `linregress`: pass `axis=None`.
- `mquantiles` and `hdquantiles`: pass `x.ravel()` to `quantile`.

Masked arrays are deprecated in the rest of `scipy.stats` too.
If the function has a `nan_policy` parameter, replace the masked values by `nan`, and pass `nan_policy="omit"`:

```python
stats.mstats.gmean(x)  # before
stats.gmean(x.filled(np.nan), nan_policy="omit")  # after
```

This needs a floating point array, since integers can't be `nan`.
In results with the shape of the input, such as those of `zscore` and `rankdata`, the masked values are then `nan`.
`pearsonr` has no `nan_policy`, so remove each pair in which either value is masked.

## `spsolve`

The result of `spsolve(a, b)` changed for a `b` with a single column.
SciPy 1.18 doesn't warn about this, and your type checker may not report it.

| `b`                    | SciPy 1.18          | SciPy 2.0              |
| ---------------------- | ------------------- | ---------------------- |
| sparse, shape `(n, 1)` | NumPy array, `(n,)` | sparse, shape `(n, 1)` |
| NumPy array, `(n, 1)`  | NumPy array, `(n,)` | NumPy array, `(n, 1)`  |

If `y` has shape `(n,)`, then `spsolve(a, b) - y` has shape `(n, n)` for a NumPy array `b` in SciPy 2.0.
To get a 1-d array in both versions, pass a 1-d array:

```python
x = spsolve(a, b)  # before
x = spsolve(a, b.toarray().ravel())  # after, if b is sparse
x = spsolve(a, b.ravel())  # after, if b is a NumPy array
```

If `a` is singular, SciPy 2.0 raises a `LinAlgError`, and `MatrixRankWarning` is deprecated.
SciPy 1.18 warns and returns `nan` instead.
So replace `except MatrixRankWarning` by `except LinAlgError`, from `scipy.linalg`.
If you turn warnings into errors and also support SciPy 1.18, catch both.

## Other changes

| old                                            | use instead                                                           |
| ---------------------------------------------- | --------------------------------------------------------------------- |
| `s, crit, sig = anderson(x)`                   | `s, p = anderson(x, method="interpolate")`                            |
| `s, crit, p = anderson_ksamp(xs)`              | `s, p = anderson_ksamp(xs, variant="midrank")`                        |
| `anderson_ksamp(xs, midrank=False)`            | `anderson_ksamp(xs, variant="right")`                                 |
| `lombscargle(x, y, w, precenter=True)`         | `lombscargle(x, y - y.mean(), w)`                                     |
| `use_solver(useUmfpack=False)`                 | `spsolve(a, b, use_umfpack=False)`                                    |
| `jensenshannon(p, q)` with n-d arrays          | `jensenshannon(p, q, axis=0)`                                         |
| `mathieu_cem(m, q, x)`, `mathieu_sem(m, q, x)` | `mathieu_ce(m, q, np.deg2rad(x))`, `mathieu_se(...)`, needs SciPy 2.0 |
| `tiecorrect(ranks)`                            | no replacement, see [below](#tiecorrect)                              |
| `fft.set_backend(...)` and similar             | no direct replacement, see [below](#fft-backends)                     |

The results of `anderson` and `anderson_ksamp` no longer have `critical_values`.
Compare the p-value to your significance level instead: `p > 0.05` instead of `s < crit[2]` for `anderson`.
This can differ very close to the cutoff, because SciPy 1.18 rounds the critical values.

## Examples

### `interp2d`

`interp2d` already raised an error when called since SciPy 1.14.
For data on a regular grid, this gives the same result as the old `interp2d(x, y, z)`:

```python
import numpy as np
from scipy.interpolate import RectBivariateSpline

x = np.linspace(0, 4, 13)
y = np.linspace(0, 3, 9)
z = np.sin(x) * np.cos(y[:, None])  # shape (y.size, x.size)

f = RectBivariateSpline(x, y, z.T, kx=1, ky=1)
znew = f([0.5, 1.5], [1.0, 2.0]).T
```

Note the two transposes.
For `kind="cubic"`, leave out `kx` and `ky`.

`RegularGridInterpolator` gives the same linear interpolation inside the grid, but takes its input differently, and
raises an error outside the grid by default.
For scattered data, see SciPy's
[transition guide](https://docs.scipy.org/doc/scipy/tutorial/interpolate/interp_transition_guide.html).

### `odr`

In `odrpack`, the model takes `x` as its first argument instead of `beta`.
There is no `Data`, `RealData`, or `Model`.
Standard deviations become weights: `sx=0.1` is `weight_x=1 / 0.1**2`, and `sy` is `weight_y`:

```python
import numpy as np
from odrpack import odr_fit

x = np.linspace(0, 5, 20)
y = 2 * x + 1


def line(x, beta):
    return beta[0] * x + beta[1]


out = odr_fit(
    line,
    x,
    y,
    beta0=np.array([1.0, 0.0]),
    weight_x=1 / 0.1**2,
    weight_y=1 / 0.2**2,
)
```

The result still has the attributes `beta`, `sd_beta`, and `cov_beta`.

### `tiecorrect`

This gives the same result as `tiecorrect(ranks)`:

```python
_, t = np.unique(ranks, return_counts=True, equal_nan=False)
t = t.astype(float)
n = np.size(ranks)
correction = 1.0 if n < 2 else 1 - (t**3 - t).sum() / (n**3 - n)
```

### FFT backends

`set_backend`, `set_global_backend`, `skip_backend`, and `register_backend` in `scipy.fft` are deprecated.
To use another FFT library for NumPy arrays, call it directly:

```python
# before
with fft.set_backend(pyfftw.interfaces.scipy_fft):
    y = fft.fft(x)

# after
y = pyfftw.interfaces.scipy_fft.fft(x)
```

This doesn't change which library other SciPy functions use, such as `signal.fftconvolve`.
There is no replacement for that.
Arrays from other libraries can be passed directly to the functions in `scipy.fft`, see [Array API](array-api.md).
