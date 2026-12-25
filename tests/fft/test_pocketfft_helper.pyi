from typing import assert_type

import numpy as np

from scipy import fft

_i64: np.int64

###

with fft.set_workers(4) as ctx:
    assert_type(ctx, None)

with fft.set_workers(_i64) as ctx:
    assert_type(ctx, None)

assert_type(fft.get_workers(), int)
