import io
from typing import assert_type

import numpy as np
import optype.numpy as onp

from scipy.io._typing import FileLike
from scipy.io.arff import MetaData, loadarff

###

str_literal: str
str_io: io.StringIO
str_file: FileLike[str]

###

assert_type(loadarff(str_literal), tuple[onp.Array1D[np.void], MetaData])
assert_type(loadarff(str_io), tuple[onp.Array1D[np.void], MetaData])
loadarff(str_file)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]  # pyrefly: ignore[bad-argument-type]
