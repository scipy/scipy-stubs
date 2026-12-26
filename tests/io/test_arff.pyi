import io
from typing import assert_type

import numpy as np
import optype.numpy as onp

from scipy.io._typing import FileLike
from scipy.io.arff import MetaData, loadarff

###

_str_literal: str
_str_io: io.StringIO
_str_file: FileLike[str]

###

assert_type(loadarff(_str_literal), tuple[onp.Array1D[np.void], MetaData])
assert_type(loadarff(_str_io), tuple[onp.Array1D[np.void], MetaData])
loadarff(_str_file)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
