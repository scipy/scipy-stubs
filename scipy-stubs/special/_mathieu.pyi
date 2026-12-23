from typing import Literal as L

from ._ufuncs import _UFunc32f, mathieu_cem, mathieu_sem

__all__ = ["mathieu_ce", "mathieu_cem", "mathieu_se", "mathieu_sem"]

###

mathieu_ce: _UFunc32f[L["mathieu_ce"]] = ...
mathieu_se: _UFunc32f[L["mathieu_se"]] = ...
