---
hide: [navigation, toc]
---

# scipy-stubs

The official type stubs for [SciPy](https://scipy.org/).
They tell type checkers and IDEs what SciPy functions accept and return, including array shapes and dtypes.

This site only covers the types.
To learn how to use SciPy itself, see the [SciPy documentation](https://docs.scipy.org/doc/scipy/).

```bash
uv add --dev "scipy-stubs[scipy]"
```

No configuration is needed, and nothing changes at runtime.
Once installed, your type checker understands code like this:

```python
from typing import reveal_type

import numpy as np
from scipy import linalg, sparse

a = np.eye(3)
reveal_type(linalg.inv(a))  # ndarray[tuple[int, int], dtype[float64]]

b = sparse.csr_array([[1.0, 0.0], [0.0, 2.0]])
reveal_type(b[0])  # coo_array[float64, tuple[int]]

linalg.inv([1.0, 2.0])  # error: not a matrix
```

<div class="grid cards" markdown>

- **[Getting started](getting-started.md)**: install with uv or Pixi, and check that your type checker finds the stubs.
- **[Typing guide](typing.md)**: annotate your own code that uses SciPy, with examples.
- **[Upgrading to 2.0](upgrading.md)**: what your type checker reports after upgrading from 1.18, and what to write
  instead.
- **[Type checkers](checkers.md)**: which type checkers are supported, and their known limitations.
- **[Generic types](generics.md)**: the generic classes, and whether they are subscriptable at runtime.

</div>
