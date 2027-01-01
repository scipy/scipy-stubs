# Typing guide

This page shows how to annotate your own code that uses SciPy.
For arrays, dtypes, and shapes, see NumPy's [static typing guide](https://numpy.org/devdocs/user/basics.typing.html).

The examples need Python 3.12 and NumPy 2.6.

## Sparse arrays

Type checkers know what you get when you index or reduce a sparse array:

```python
from typing import reveal_type

import numpy as np
from scipy import sparse

a = sparse.csr_array(np.eye(3))

reveal_type(a[0, 1])  # float64
reveal_type(a[0])  # coo_array[float64, tuple[int]]
reveal_type(a.sum(axis=0))  # ndarray[tuple[int], dtype[float64]]
```

In annotations, `csr_array[np.float64]` is a 2-d CSR array of `float64`.
This example ranks web pages by the links between them.
It assumes that every page has at least one outgoing link:

```python
import numpy as np
import numpy.typing as npt
from scipy import sparse


def transition_matrix(
    links: list[tuple[int, int]], n: int
) -> sparse.csr_array[np.float64]:
    source, target = np.array(links).T
    counts = sparse.coo_array(
        (np.ones(len(links)), (target, source)), shape=(n, n)
    )
    return (counts / counts.sum(axis=0)).tocsr()


def pagerank(
    p: sparse.csr_array[np.float64], damping: float = 0.85
) -> npt.Array1D[np.float64]:
    n, _ = p.shape
    rank = np.full(n, 1 / n)
    for _ in range(100):
        rank = damping * (p @ rank) + (1 - damping) / n
    return rank


pages = transition_matrix([(0, 1), (0, 2), (1, 2), (2, 0)], n=3)
rank = pagerank(pages)
```

Without the `.tocsr()`, type checkers report that `transition_matrix` returns a `coo_array`.

To support several dtypes, use a type parameter.
The result then has the same dtype as the input.
This example assumes that the values are positive:

```python
import numpy as np
from scipy import sparse


def normalize_rows[T: np.floating](
    a: sparse.csr_array[T],
) -> sparse.csr_array[T]:
    out = a.copy()
    out.data /= np.repeat(a.sum(axis=1), np.diff(a.indptr))
    return out
```

A `csr_matrix` is not a `csr_array`: `*` is a matrix product for one, and elementwise for the other.
To accept any sparse array use `sparse.sparray`, and for any sparse matrix use `sparse.spmatrix`.

## Optimization

Type checkers know which attributes a result has, and that some can be missing.
For example, `linprog` has no solution if the constraints contradict each other, and then `x` is `None`:

```python
import numpy as np
import numpy.typing as npt
from scipy import optimize


def cheapest_diet(
    price: npt.Array1D[np.float64],
    nutrients: npt.Array2D[np.float64],
    required: npt.Array1D[np.float64],
) -> npt.Array1D[np.float64]:
    res = optimize.linprog(price, A_ub=-nutrients, b_ub=-required)
    if res.x is None:
        raise ValueError(res.message)
    return res.x
```

Without the `if`, this is a type error.

Return the values that you need instead of the whole result, like `res.x` here.
Annotating a function with `-> OptimizeResult` works, but the type of each attribute is then lost.

## Linear operators

The first type parameter of `LinearOperator` is its dtype.
This example sharpens a blurry image with damped least squares, without ever storing the blur as a matrix:

```python
import numpy as np
import numpy.typing as npt
from scipy import ndimage
from scipy.sparse.linalg import LinearOperator, lsmr


def blur(
    shape: tuple[int, int], sigma: float
) -> LinearOperator[np.float64]:
    def matvec(x: npt.Array1D[np.float64]) -> npt.Array1D[np.float64]:
        return ndimage.gaussian_filter(x.reshape(shape), sigma).ravel()

    size = shape[0] * shape[1]
    return LinearOperator(
        (size, size), matvec=matvec, rmatvec=matvec, dtype=np.float64
    )


def deblur(
    image: npt.Array2D[np.float64], sigma: float
) -> npt.Array2D[np.float64]:
    x = lsmr(blur(image.shape, sigma), image.ravel(), damp=0.1)[0]
    return x.reshape(image.shape)
```

## Distributions

Calling a distribution with its parameters, like `stats.norm(0, 1)`, returns an `rv_frozen`.
Use it to write functions that work for any continuous distribution.
This example computes the average loss in the worst 5% of the cases, assuming that it is finite:

```python
import numpy as np
from scipy import stats
from scipy.stats.distributions import rv_frozen


def expected_shortfall(
    loss: rv_frozen[stats.rv_continuous, np.float64],
    level: float = 0.95,
) -> float:
    return loss.expect(
        lambda x: x, lb=loss.ppf(level), conditional=True
    )


expected_shortfall(stats.norm(0, 1))  # 2.06
expected_shortfall(stats.t(4))  # 3.20
```

A discrete distribution, such as `stats.poisson(3)`, is a type error here.

The newer `stats.Normal` and `stats.Uniform` also know the shape of their parameters.
`Normal[tuple[()], np.float64]` is a single normal distribution, and `Normal[tuple[int], np.float64]` is a 1-d array of
them.

## Differential equations

Annotate the right-hand side like any other function.
Pass its extra parameters as `args`.
Type checkers report an error if you forget them:

```python
from typing import reveal_type

import numpy as np
import numpy.typing as npt
from scipy.integrate import solve_ivp


def pendulum(
    t: float, y: npt.Array1D[np.float64], damping: float
) -> npt.Array1D[np.float64]:
    angle, velocity = y
    return np.array([velocity, -np.sin(angle) - damping * velocity])


sol = solve_ivp(pendulum, (0, 10), [1.0, 0.0], args=(0.1,))
reveal_type(sol.y)  # ndarray[tuple[int, int], dtype[float64]]
```

## Splines

A spline has a dtype, and the shape of a single point.
For a path through 2-d or 3-d waypoints, a point is a vector, so its shape is `tuple[int]`:

```python
from typing import reveal_type

import numpy as np
import numpy.typing as npt
from scipy.interpolate import CubicSpline


def smooth_path(
    times: npt.Array1D[np.float64], waypoints: npt.Array2D[np.float64]
) -> CubicSpline[np.float64, tuple[int]]:
    return CubicSpline(times, waypoints, bc_type="clamped")


path = smooth_path(
    np.array([0.0, 1.0, 3.0]),
    np.array([[0.0, 0.0], [1.0, 2.0], [4.0, 2.0]]),
)
velocity = path.derivative()
reveal_type(velocity(1.5))  # ndarray[tuple[int], dtype[float64]]
```

See [Generic types](generics.md) for the other classes with type parameters.

## At runtime

Some classes are generic in the stubs, but not in SciPy itself.
For example, `rv_frozen[...]` raises a `TypeError` before SciPy 1.17.
The [Generic types](generics.md) page lists the required SciPy version for each class.

On Python 3.14 and later, annotations aren't evaluated until something asks for them, so this usually isn't a problem.
On older versions, add `from __future__ import annotations`.

This only helps in annotations.
Elsewhere, such as in a base class, the class has to be subscriptable at runtime.
