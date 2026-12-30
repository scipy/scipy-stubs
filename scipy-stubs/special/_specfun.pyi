import enum

import numpy as np
import optype.numpy as onp

from scipy._typing import Complex1D, Float1D

###

type _Int1D = onp.Array1D[np.int32]

###

class Status(enum.IntEnum):  # undocumented
    OK = 0
    NoMemory = 1
    Other = 2

def airyzo(nt: int, kf: int) -> tuple[Float1D, Float1D, Float1D, Float1D]: ...  # undocumented
def cerzo(nt: int) -> Complex1D: ...  # undocumented
def cpbdn(n: int, z: complex) -> tuple[Complex1D, Complex1D]: ...  # undocumented
def cyzo(nt: int, kf: int, kc: int) -> tuple[Complex1D, Complex1D]: ...  # undocumented
def eulerb(n: int) -> Float1D: ...  # undocumented
def fcoef(kd: int, m: int, q: float, a: float) -> Float1D: ...  # undocumented
def fcszo(kf: int, nt: int) -> Complex1D: ...  # undocumented
def jdzo(nt: int) -> tuple[_Int1D, _Int1D, _Int1D, Float1D]: ...  # undocumented
def jyzo(n: int, nt: int) -> tuple[Float1D, Float1D, Float1D, Float1D]: ...  # undocumented
def klvnzo(nt: int, kd: int) -> Float1D: ...  # undocumented
def lamn(n: int, x: float) -> tuple[int, Float1D, Float1D]: ...  # undocumented
def lamv(v: float, x: float) -> tuple[float, Float1D, Float1D]: ...  # undocumented
def pbdv(v: float, x: float) -> tuple[Float1D, Float1D, float, float]: ...  # undocumented
def pbvv(v: float, x: float) -> tuple[Float1D, Float1D, float, float]: ...  # undocumented
def segv(m: int, n: int, c: float, kd: int) -> tuple[float, Float1D]: ...  # undocumented
