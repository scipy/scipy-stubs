import types
from collections.abc import Callable, Iterable, Sequence
from typing import (
    Any,
    Concatenate,
    Final,
    Generic,
    Literal,
    Never,
    NotRequired,
    SupportsIndex,
    TypedDict,
    overload,
    type_check_only,
)
from typing_extensions import TypeVar

import numpy as np
import optype as op
import optype.numpy as onp
import optype.numpy.compat as npc

from scipy.optimize._differentiable_functions import LinearVectorFunction, VectorFunction
from scipy.optimize._hessian_update_strategy import HessianUpdateStrategy
from scipy.optimize._typing import Bound
from scipy.sparse._base import _spbase
from scipy.sparse._typing import _Sparse2D
from scipy.sparse.linalg import LinearOperator

###

_NumberT_co = TypeVar("_NumberT_co", bound=npc.number, default=np.float64 | Any, covariant=True)
_ShapeT_co = TypeVar("_ShapeT_co", bound=tuple[int, *tuple[int, ...]], default=_AnyShape, covariant=True)
_BoundT_co = TypeVar("_BoundT_co", bound=onp.ToFloat | onp.ToFloat1D, default=float | Any, covariant=True)
_KeepFeasibleT_co = TypeVar("_KeepFeasibleT_co", default=bool | Any, covariant=True)

type _Tuple2[T] = tuple[T, T]
type _MethodJac = Literal["2-point", "3-point", "cs"]

type _ToJac = Callable[[onp.Array1D[np.float64]], onp.ToFloat | onp.ToFloat1D | _ToFloat2D] | _MethodJac
type _ToHess = (
    Callable[[onp.Array1D[np.float64], onp.Array1D[np.float64]], onp.ToFloat | _ToFloat2D | LinearOperator]
    | _MethodJac
    | HessianUpdateStrategy
)

type _ToFloat2D = onp.ToFloat2D | _Sparse2D[npc.floating | npc.integer]

type _AnyShape = tuple[Any, ...]
# workaround for mypy & pyright's failure to conform to the overload typing specification
type _JustAnyShape = tuple[Never, Never, Never]

@type_check_only
class _OldConstraint(TypedDict):
    type: Literal["eq", "ineq"]
    fun: Callable[Concatenate[onp.Array1D[np.float64], ...], onp.ToFloat1D]
    jac: NotRequired[Callable[Concatenate[onp.Array1D[np.float64], ...], _ToFloat2D]]
    args: NotRequired[tuple[object, ...]]

@type_check_only
class _Constraint(Generic[_ShapeT_co, _NumberT_co]):
    keep_feasible: onp.ArrayND[np.bool, _ShapeT_co]
    lb: onp.ArrayND[_NumberT_co, _ShapeT_co]
    ub: onp.ArrayND[_NumberT_co, _ShapeT_co]

###

class Bounds(_Constraint[_ShapeT_co, _NumberT_co], Generic[_ShapeT_co, _NumberT_co]):
    @classmethod
    def __class_getitem__(cls, arg: object, /) -> types.GenericAlias: ...

    #
    @overload
    def __init__(
        self: Bounds[tuple[int], np.int_],
        /,
        lb: int | Sequence[int],
        ub: int | Sequence[int],
        keep_feasible: bool | onp.ToBoolStrict1D = False,
    ) -> None: ...
    @overload  # mypy accepts `list[float]` literals as `onp.SequenceND[int]`  (workaround)
    def __init__(
        self: Bounds[_AnyShape, np.int_],
        /,
        lb: Sequence[Sequence[int]],
        ub: Sequence[Sequence[int]],
        keep_feasible: bool | onp.ToBoolStrict1D = False,
    ) -> None: ...
    @overload
    def __init__(
        self: Bounds[tuple[int], np.float64],
        /,
        lb: op.Just[float] | list[float] = ...,  # = np.inf
        ub: float | Sequence[float] = ...,  # = -np.inf
        keep_feasible: bool | onp.ToBoolStrict1D = False,
    ) -> None: ...
    @overload
    def __init__(
        self: Bounds[tuple[int], np.float64],
        /,
        lb: float | Sequence[float] = ...,  # = -np.inf
        ub: op.Just[float] | list[float] = ...,  # = np.inf
        keep_feasible: bool | onp.ToBoolStrict1D = False,
    ) -> None: ...
    @overload
    def __init__(
        self: Bounds[_AnyShape, np.float64],
        /,
        lb: onp.SequenceND[list[float]],
        ub: float | onp.SequenceND[float] = ...,  # = -np.inf
        keep_feasible: bool | onp.ToBoolStrict1D = False,
    ) -> None: ...
    @overload
    def __init__(
        self: Bounds[_AnyShape, np.float64],
        /,
        lb: float | onp.SequenceND[float],
        ub: onp.SequenceND[list[float]],
        keep_feasible: bool | onp.ToBoolStrict1D = False,
    ) -> None: ...
    @overload  # ?d, Nd
    def __init__[ST: npc.number](
        self: Bounds[_AnyShape, ST],
        /,
        lb: onp.ArrayND[ST, _JustAnyShape],
        ub: onp.ArrayND[ST],
        keep_feasible: bool | onp.ToBoolStrict1D = False,
    ) -> None: ...
    @overload  # Nd, ?d
    def __init__[ST: npc.number](
        self: Bounds[_AnyShape, ST],
        /,
        lb: onp.ArrayND[ST],
        ub: onp.ArrayND[ST, _JustAnyShape],
        keep_feasible: bool | onp.ToBoolStrict1D = False,
    ) -> None: ...
    @overload  # 1d, 1d
    def __init__[ST: npc.number](
        self: Bounds[tuple[int], ST],
        /,
        lb: ST | onp.Array1D[ST],
        ub: ST | onp.Array1D[ST],
        keep_feasible: bool | onp.ToBoolStrict1D = False,
    ) -> None: ...
    @overload  # 2d, <=2d
    def __init__[ST: npc.number](
        self: Bounds[tuple[int, int], ST],
        /,
        lb: onp.Array2D[ST],
        ub: onp.Array2D[ST] | onp.Array1D[ST],
        keep_feasible: bool | onp.ToBoolStrict1D | onp.ToBoolStrict2D = False,
    ) -> None: ...
    @overload  # <=2d, 2d
    def __init__[ST: npc.number](  # zuban: ignore[overload-cannot-match]
        self: Bounds[tuple[int, int], ST],
        /,
        lb: onp.Array2D[ST] | onp.Array1D[ST],
        ub: onp.Array2D[ST],
        keep_feasible: bool | onp.ToBoolStrict1D | onp.ToBoolStrict2D = False,
    ) -> None: ...
    @overload  # Nd
    def __init__(
        self,
        /,
        lb: onp.ToFloat | onp.ToFloatND = ...,  # = -np.inf
        ub: onp.ToFloat | onp.ToFloatND = ...,  # = np.inf
        keep_feasible: bool | onp.ToBoolND = False,
    ) -> None: ...

    #
    @overload  # known scalar type
    def residual[ST: npc.number, ShapeT: tuple[int, *tuple[int, ...]]](
        self: Bounds[ShapeT, ST], /, x: onp.ToInt | onp.ToInt1D
    ) -> _Tuple2[onp.ArrayND[ST, ShapeT]]: ...
    @overload  # known inexact scalar type
    def residual[ST: npc.inexact, ShapeT: tuple[int, *tuple[int, ...]]](
        self: Bounds[ShapeT, npc.integer], /, x: onp.CanArray[tuple[()] | tuple[int], np.dtype[ST]] | Sequence[ST]
    ) -> _Tuple2[onp.ArrayND[ST, ShapeT]]: ...
    @overload  # c64 scalar type
    def residual[ShapeT: tuple[int, *tuple[int, ...]]](
        self: Bounds[ShapeT, npc.integer | np.float64], /, x: onp.ToJustFloat64 | onp.ToJustFloat64_1D
    ) -> _Tuple2[onp.ArrayND[np.float64, ShapeT]]: ...
    @overload  # f16 | f32 scalar type
    def residual[ShapeT: tuple[int, *tuple[int, ...]]](
        self: Bounds[ShapeT, npc.floating32 | np.float16], /, x: onp.ToFloat | onp.ToFloat1D
    ) -> _Tuple2[onp.ArrayND[np.float64 | Any, ShapeT]]: ...
    @overload  # known floating type
    def residual[ST: npc.floating64 | npc.floating80, ShapeT: tuple[int, *tuple[int, ...]]](
        self: Bounds[ShapeT, ST], /, x: onp.ToFloat64 | onp.ToFloat64_1D
    ) -> _Tuple2[onp.ArrayND[ST, ShapeT]]: ...
    @overload  # c128 scalar type
    def residual[ShapeT: tuple[int, *tuple[int, ...]]](
        self: Bounds[ShapeT, npc.integer | np.float16 | npc.inexact32 | npc.inexact64],
        /,
        x: onp.ToJustComplex128 | onp.ToJustComplex128_1D,
    ) -> _Tuple2[onp.ArrayND[np.complex128, ShapeT]]: ...
    @overload  # known complex type
    def residual[ST: np.complex128 | npc.complexfloating160, ShapeT: tuple[int, *tuple[int, ...]]](
        self: Bounds[ShapeT, ST], /, x: onp.ToComplex128 | onp.ToComplex128_1D
    ) -> _Tuple2[onp.ArrayND[ST, ShapeT]]: ...

class LinearConstraint(_Constraint[tuple[int], np.float64]):
    A: Final[onp.Array2D[np.float64] | _spbase[np.float64 | Any, tuple[int, int]]]

    def __init__(
        self,
        /,
        A: _ToFloat2D | onp.ToFloat1D,
        lb: onp.ToFloat | onp.ToFloat1D = ...,
        ub: onp.ToFloat | onp.ToFloat1D = ...,
        keep_feasible: bool | onp.ToBool1D = False,
    ) -> None: ...
    def residual(self, /, x: onp.ToFloat1D) -> _Tuple2[onp.Array1D[np.float64]]: ...

class NonlinearConstraint(Generic[_BoundT_co, _KeepFeasibleT_co]):
    fun: Callable[[onp.Array1D[np.float64]], onp.ToFloat | onp.ToFloat1D]
    lb: _BoundT_co
    ub: _BoundT_co
    keep_feasible: _KeepFeasibleT_co
    finite_diff_rel_step: onp.ToFloat | onp.ToFloat1D | None
    finite_diff_jac_sparsity: _ToFloat2D | None
    jac: _ToJac
    hess: _ToHess

    @classmethod
    def __class_getitem__(cls, arg: object, /) -> types.GenericAlias: ...

    #
    @overload
    def __init__[BoundT: onp.ToFloat | onp.ToFloat1D](
        self: NonlinearConstraint[BoundT, bool],
        /,
        fun: Callable[[onp.Array1D[np.float64]], onp.ToFloat | onp.ToFloat1D],
        lb: BoundT,
        ub: BoundT,
        jac: _ToJac = "2-point",
        hess: _ToHess | None = None,
        keep_feasible: bool = False,
        finite_diff_rel_step: onp.ToFloat | onp.ToFloat1D | None = None,
        finite_diff_jac_sparsity: _ToFloat2D | None = None,
    ) -> None: ...
    @overload
    def __init__(
        self,
        /,
        fun: Callable[[onp.Array1D[np.float64]], onp.ToFloat | onp.ToFloat1D],
        lb: _BoundT_co,
        ub: _BoundT_co,
        jac: _ToJac = "2-point",
        hess: _ToHess | None = None,
        *,
        keep_feasible: _KeepFeasibleT_co,
        finite_diff_rel_step: onp.ToFloat | onp.ToFloat1D | None = None,
        finite_diff_jac_sparsity: _ToFloat2D | None = None,
    ) -> None: ...
    @overload  # workaround for mypy, which joins mixed `lb` and `ub` to `object`
    def __init__[LowerT: onp.ToFloat | onp.ToFloat1D, UpperT: onp.ToFloat | onp.ToFloat1D](
        self: NonlinearConstraint[LowerT | UpperT, bool | Any],
        /,
        fun: Callable[[onp.Array1D[np.float64]], onp.ToFloat | onp.ToFloat1D],
        lb: LowerT,
        ub: UpperT,
        jac: _ToJac = "2-point",
        hess: _ToHess | None = None,
        keep_feasible: bool | onp.ToBool1D = False,
        finite_diff_rel_step: onp.ToFloat | onp.ToFloat1D | None = None,
        finite_diff_jac_sparsity: _ToFloat2D | None = None,
    ) -> None: ...

class PreparedConstraint:  # undocumented
    fun: Final[VectorFunction | LinearVectorFunction]
    bounds: Final[_Tuple2[onp.Array1D[np.float64]]]
    keep_feasible: Final[onp.Array1D[np.bool]]

    @classmethod
    def __class_getitem__(cls, arg: object, /) -> types.GenericAlias: ...
    def __init__(
        self,
        /,
        constraint: Bounds | LinearConstraint | NonlinearConstraint,
        x0: onp.ToFloat1D,
        sparse_jacobian: bool | None = None,
        finite_diff_bounds: _Tuple2[onp.ToFloat | onp.ToFloat2D] = ...,
    ) -> None: ...
    def violation(self, /, x: onp.ToFloat1D) -> onp.Array1D[np.float64]: ...

def new_bounds_to_old(lb: onp.ToFloat1D, ub: onp.ToFloat1D, n: SupportsIndex) -> list[_Tuple2[float]]: ...  # undocumented
def old_bound_to_new(bounds: Iterable[_Tuple2[float]]) -> _Tuple2[onp.Array1D[np.float64]]: ...  # undocumented
def strict_bounds(
    lb: onp.ToFloat1D, ub: onp.ToFloat1D, keep_feasible: onp.ToBool1D, n_vars: SupportsIndex
) -> _Tuple2[onp.Array1D[np.float64]]: ...  # undocumented
def standardize_bounds(
    bounds: Bounds | Iterable[Bound], x0: onp.ArrayND[npc.floating], meth: str
) -> Bounds | Iterable[Bound]: ...  # undocumented

# undocumented
def new_constraint_to_old(con: LinearConstraint | NonlinearConstraint, x0: onp.ToFloatND) -> list[_OldConstraint]: ...
def old_constraint_to_new(ic: int, con: _OldConstraint) -> NonlinearConstraint: ...  # undocumented
