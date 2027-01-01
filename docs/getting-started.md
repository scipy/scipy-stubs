# Getting started

## Installation

`scipy-stubs` is available on [PyPI](https://pypi.org/project/scipy-stubs/) and
[conda-forge](https://anaconda.org/conda-forge/scipy-stubs).
Install it in the same environment as SciPy and your type checker.

### uv

```bash
uv add --dev "scipy-stubs[scipy]"
```

The `scipy` extra lets uv choose the version that matches your SciPy version.

### Pixi

```bash
pixi add scipy-stubs
```

The [`scipy-typed`](https://anaconda.org/conda-forge/scipy-typed) package installs both `scipy` and `scipy-stubs`:

```bash
pixi add scipy-typed
```

## Check your setup

No configuration is needed, as long as the type checker looks at the environment that `scipy-stubs` is installed in.
To check that, save this as `check.py`, and run your type checker on it, for example with `uv run mypy check.py`:

```python
from typing import reveal_type

from scipy import integrate

reveal_type(integrate.quad(abs, -1, 1))
```

This should show `tuple[float, float]`.
If it shows `Any` or `Unknown`, or reports missing stubs, check that `scipy-stubs` is installed in the
environment that the type checker uses.

## Versions

Versions look like `{scipy_version}.{stubs_version}`: `scipy-stubs` 1.18.1.2 is the third release for SciPy 1.18.1.
With the commands above, uv and Pixi choose the version that matches your SciPy version.
Other SciPy versions aren't guaranteed to be fully compatible.

`scipy-stubs` requires NumPy 2.0 or later, and is tested with every minor NumPy version since then.
