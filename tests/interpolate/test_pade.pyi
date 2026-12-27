from typing import assert_type

import numpy as np

from scipy.interpolate import pade  # pyrefly:ignore[deprecated]

_coeffs: list[float]
_coeffs_c: list[complex]

assert_type(pade(_coeffs, 3), tuple[np.poly1d, np.poly1d])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(pade(_coeffs, 3, n=2), tuple[np.poly1d, np.poly1d])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(pade(_coeffs_c, 3), tuple[np.poly1d, np.poly1d])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
