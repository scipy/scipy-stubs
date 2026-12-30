# NOTE(scipy-stubs): This private module should not be used outside of scipy-stubs

from typing import Never

import optype.numpy as onp
import optype.numpy.compat as npc

__all__ = "AsC64ND", "AsF32ND", "as_c128", "as_f64"

type AsF32ND = onp.ToArrayND[Never, npc.floating32 | npc.integer16 | npc.integer8]
type AsC64ND = onp.ToArrayND[Never, npc.inexact32 | npc.integer16 | npc.integer8]

type as_f64 = npc.floating64 | npc.floating80 | npc.integer64 | npc.integer32  # ruff: ignore[snake-case-type-alias]
type as_c128 = npc.complexfloating128 | npc.complexfloating160  # ruff: ignore[snake-case-type-alias]
