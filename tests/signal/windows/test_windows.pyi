# type-tests for `signal/windows/_windows.pyi`

from typing import assert_type

import array_api_strict as xp
import numpy as np
import optype.numpy as onp
from array_api_strict._array_object import Array

from scipy.signal import get_window as signal_get_window
from scipy.signal.windows import (
    barthann,
    bartlett,
    blackman,
    blackmanharris,
    bohman,
    boxcar,
    chebwin,
    cosine,
    dpss,
    exponential,
    flattop,
    gaussian,
    general_cosine,
    general_gaussian,
    general_hamming,
    get_window,
    hamming,
    hann,
    kaiser,
    kaiser_bessel_derived,
    lanczos,
    nuttall,
    parzen,
    taylor,
    triang,
    tukey,
)

###

_i64: np.int64
_f32: np.float32

###

# get_window
assert_type(signal_get_window("hann", 64), onp.Array1D[np.float64])
assert_type(signal_get_window(4.0, 64), onp.Array1D[np.float64])
assert_type(signal_get_window(("hann",), 64), onp.Array1D[np.float64])
assert_type(signal_get_window(("kaiser", 4.0), 64), onp.Array1D[np.float64])
assert_type(signal_get_window(("gaussian", 3.0), 64), onp.Array1D[np.float64])
assert_type(signal_get_window(("exponential", None, 1.0), 64), onp.Array1D[np.float64])
assert_type(signal_get_window(("dpss", 2, 4, True), 64), onp.Array1D[np.float64])
assert_type(signal_get_window("hann", 64, fftbins=False), onp.Array1D[np.float64])
assert_type(signal_get_window("hann", 64, xp=xp), Array)
assert_type(get_window("hann", 64), onp.Array1D[np.float64])
assert_type(get_window(4.0, 64), onp.Array1D[np.float64])
assert_type(get_window(("hann",), 64), onp.Array1D[np.float64])
assert_type(get_window(("kaiser", 4.0), 64), onp.Array1D[np.float64])
assert_type(get_window(("gaussian", 3.0), 64), onp.Array1D[np.float64])
assert_type(get_window(("general_gaussian", 1.5, 3.0), 64), onp.Array1D[np.float64])
assert_type(get_window(("dpss", 2, 4, True), 64), onp.Array1D[np.float64])
assert_type(get_window(("taylor", 4, 30.0, True), 64), onp.Array1D[np.float64])
assert_type(get_window("hann", 64, fftbins=False), onp.Array1D[np.float64])
assert_type(get_window("hann", 64, xp=xp), Array)
assert_type(get_window("hann", _i64), onp.Array1D[np.float64])

# barthann
assert_type(barthann(64), onp.Array1D[np.float64])
assert_type(barthann(64, xp=xp), Array)

# bartlett
assert_type(bartlett(64), onp.Array1D[np.float64])
assert_type(bartlett(64, xp=xp), Array)

# blackman
assert_type(blackman(64), onp.Array1D[np.float64])
assert_type(blackman(64, xp=xp), Array)

# blackmanharris
assert_type(blackmanharris(64), onp.Array1D[np.float64])
assert_type(blackmanharris(64, xp=xp), Array)

# bohman
assert_type(bohman(64), onp.Array1D[np.float64])
assert_type(bohman(64, xp=xp), Array)

# boxcar
assert_type(boxcar(64), onp.Array1D[np.float64])
assert_type(boxcar(64, xp=xp), Array)

# cosine
assert_type(cosine(64), onp.Array1D[np.float64])
assert_type(cosine(64, xp=xp), Array)

# flattop
assert_type(flattop(64), onp.Array1D[np.float64])
assert_type(flattop(64, xp=xp), Array)

# hamming
assert_type(hamming(64), onp.Array1D[np.float64])
assert_type(hamming(64, xp=xp), Array)

# hann
assert_type(hann(64), onp.Array1D[np.float64])
assert_type(hann(_i64), onp.Array1D[np.float64])
assert_type(hann(64, xp=xp), Array)

# lanczos
assert_type(lanczos(64), onp.Array1D[np.float64])
assert_type(lanczos(64, xp=xp), Array)

# nuttall
assert_type(nuttall(64), onp.Array1D[np.float64])
assert_type(nuttall(64, xp=xp), Array)

# parzen
assert_type(parzen(64), onp.Array1D[np.float64])
assert_type(parzen(64, xp=xp), Array)

# triang
assert_type(triang(64), onp.Array1D[np.float64])
assert_type(triang(64, xp=xp), Array)

# chebwin
assert_type(chebwin(64, 100.0), onp.Array1D[np.float64])
assert_type(chebwin(64, _f32), onp.Array1D[np.float64])
assert_type(chebwin(64, 100.0, xp=xp), Array)

# gaussian
assert_type(gaussian(64, 3.0), onp.Array1D[np.float64])
assert_type(gaussian(64, _f32), onp.Array1D[np.float64])
assert_type(gaussian(64, 3.0, xp=xp), Array)

# general_hamming
assert_type(general_hamming(64, 0.5), onp.Array1D[np.float64])
assert_type(general_hamming(64, _f32), onp.Array1D[np.float64])
assert_type(general_hamming(64, 0.5, xp=xp), Array)

# kaiser
assert_type(kaiser(64, 3.0), onp.Array1D[np.float64])
assert_type(kaiser(64, _f32), onp.Array1D[np.float64])
assert_type(kaiser(64, 3.0, xp=xp), Array)

# kaiser_bessel_derived
assert_type(kaiser_bessel_derived(64, 3.0), onp.Array1D[np.float64])
assert_type(kaiser_bessel_derived(64, _f32), onp.Array1D[np.float64])
assert_type(kaiser_bessel_derived(64, 3.0, xp=xp), Array)

# tukey
assert_type(tukey(64), onp.Array1D[np.float64])
assert_type(tukey(64, _f32), onp.Array1D[np.float64])
assert_type(tukey(64, alpha=0.25, xp=xp), Array)

# general_cosine
assert_type(general_cosine(64, np.ones(3)), onp.Array1D[np.float64])
assert_type(general_cosine(64, xp.ones(3)), Array)

# exponential
assert_type(exponential(64), onp.Array1D[np.float64])
assert_type(exponential(64, None, _f32), onp.Array1D[np.float64])
assert_type(exponential(64, center=0.0, tau=2.0), onp.Array1D[np.float64])
assert_type(exponential(64, xp=xp), Array)

# general_gaussian
assert_type(general_gaussian(64, 1.5, 2.0), onp.Array1D[np.float64])
assert_type(general_gaussian(64, _f32, _f32), onp.Array1D[np.float64])
assert_type(general_gaussian(64, 1.5, 2.0, xp=xp), Array)

# taylor
assert_type(taylor(64), onp.Array1D[np.float64])
assert_type(taylor(64, nbar=6, sll=25.5, norm=False, sym=False), onp.Array1D[np.float64])
assert_type(taylor(64, sll=25.5, xp=xp), Array)

# dpss
assert_type(dpss(64, 3), onp.Array1D[np.float64])
assert_type(dpss(64, _f32), onp.Array1D[np.float64])
assert_type(dpss(_i64, 3), onp.Array1D[np.float64])
assert_type(dpss(64, 3, 2), onp.Array2D[np.float64])
assert_type(dpss(64, 3, _i64), onp.Array2D[np.float64])
assert_type(dpss(64, 3, return_ratios=True), tuple[onp.Array1D[np.float64], onp.Array0D[np.float64]])
assert_type(dpss(64, 3, 2, return_ratios=True), tuple[onp.Array2D[np.float64], onp.Array1D[np.float64]])
assert_type(dpss(64, 3, 2, xp=xp), Array)
assert_type(dpss(64, 3, 2, return_ratios=True, xp=xp), tuple[Array, Array])
