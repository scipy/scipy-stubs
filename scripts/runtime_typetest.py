"""Check the `assert_type` and `assert_subtype` calls in `tests/` at runtime.

The input values are built from the annotations of the test variables, for several array
ranks and contents. Assertions that can't be evaluated with those are skipped. The known
mismatches are listed in `runtime_typetest.ignore`.

Usage: `just runtime-typetest [PYTEST_ARG...]`
"""

# ruff: file-ignore[exec, eval, magic-value-comparison, catch-exception-or-base-exception]
# pyright: reportUnknownArgumentType=false, reportUnknownVariableType=false

import ast
import collections.abc
import contextlib
import functools
import os
import re
import resource
import signal
import types
import typing
from collections.abc import Callable, Generator, Iterator
from pathlib import Path
from typing import Any, Final, Literal, NamedTuple

import numpy as np
import optype.test as opt_test
import pytest

from scipy import sparse, special
from scipy.spatial.transform import RigidTransform, Rotation

_TESTS: Final = Path(__file__).resolve().parent.parent / "tests"
_IGNOREFILE: Final = Path(__file__).with_suffix(".ignore")
_EXCLUDED: Final = "datasets/", "io/"  # these download or write files

_MEMORY_LIMIT: Final = 5 * 1024**3  # bytes, per process
_TIMEOUT: Final = 2  # seconds of CPU time, per call

# these can corrupt the memory or (almost) never return for the generated input values
_UNSAFE: Final = re.compile(
    r"(lu_solve\(|construct_dist_matrix\(|quad_vec\(_f_(f32|c64)_)"
)


class _Profile(NamedTuple):
    ndim: int  # for shape-types of unknown rank
    size: int  # of each dimension
    fill: Literal["ramp", "wave", "spd"]


_PROFILES: Final = (
    _Profile(1, 4, "ramp"),
    _Profile(2, 8, "wave"),
    _Profile(3, 3, "spd"),
)

_UNIONS: Final = {types.UnionType, typing.Union}  # pyright: ignore[reportDeprecated]

_PY_VALUES: Final[dict[object, object]] = {
    bool: True,
    int: 2,
    float: 0.5,
    complex: 0.5 + 0.25j,
    str: "a",
    bytes: b"a",
    object: 1.0,
    slice: slice(None),
    None: None,
    types.NoneType: None,
}
_PY_DTYPES: Final[dict[object, type[np.generic]]] = {
    bool: np.bool,
    int: np.int64,
    float: np.float64,
    complex: np.complex128,
}
# concrete dtypes for the abstract ones
_ABSTRACT_DTYPES: Final[dict[Any, type[np.generic]]] = {
    np.generic: np.float64,
    np.number: np.float64,
    np.inexact: np.float64,
    np.floating: np.float64,
    np.complexfloating: np.complex128,
    np.integer: np.int64,
    np.signedinteger: np.int64,
    np.unsignedinteger: np.uint8,
}


type _Array = np.ndarray[Any, np.dtype[Any]]

_assert_subtype: Final[Any] = opt_test.assert_subtype


class _UnsupportedError(Exception):
    pass


###
# types


def _expand(tp: Any) -> Any:
    """Recursively replace type aliases and type parameters by what they stand for."""
    while True:
        origin = typing.get_origin(tp)
        if isinstance(tp, typing.TypeVar):
            tp = tp.__bound__ or Any
        elif isinstance(tp, typing.TypeAliasType):
            tp = tp.__value__
        elif isinstance(origin, typing.TypeAliasType):
            params, args = origin.__type_params__, typing.get_args(tp)
            args += tuple(getattr(p, "__default__", Any) for p in params[len(args) :])
            mapping = dict(zip(params, args, strict=True))
            tp = origin.__value__
            tp = tp[tuple(mapping[param] for param in tp.__parameters__)]
        else:
            return tp


def _members(tp: Any) -> list[Any]:
    tp = _expand(tp)
    if typing.get_origin(tp) in _UNIONS:
        return [tp_ for arg in typing.get_args(tp) for tp_ in _members(arg)]
    return [tp]


def _subscript(tp: Any, args: Any) -> Any:
    try:
        return tp[args]
    except TypeError:
        return tp  # only generic in the stubs


class _SubscriptTransformer(ast.NodeTransformer):
    @typing.override
    def visit_Subscript(self, node: ast.Subscript) -> ast.expr:
        args = [self.visit(node.value), self.visit(node.slice)]
        return ast.Call(ast.Name("__subscript__", ast.Load()), args, [])


###
# values


def _build_dtype(tp: Any) -> Any:
    tp = _members(tp)[0]
    if tp is Any:
        return np.float64
    cls = typing.get_origin(tp) or tp
    return _ABSTRACT_DTYPES.get(cls, cls)


def _build_ndim(tp: Any, profile: _Profile) -> int:
    tp = _members(tp)[0]
    args = typing.get_args(tp)
    if tp is Any or tp is tuple or Ellipsis in args:
        return profile.ndim
    if any(getattr(arg, "__unpacked__", False) for arg in args):
        return max(profile.ndim, len(args) - 1)
    return 0 if args == ((),) else len(args)


def _build_array(ndim: int, dtype: type[np.generic], profile: _Profile) -> _Array:
    n = profile.size
    shape = (n,) * ndim

    if issubclass(dtype, np.character):
        return np.full(shape, "a", dtype)
    if issubclass(dtype, np.bool):
        return (np.indices(shape).sum(0) % 2 == 0) if ndim else np.array(True)

    values = np.arange(1.0, n**ndim + 1).reshape(shape)
    if profile.fill == "spd" and ndim >= 2:
        values = np.broadcast_to(np.diag(np.arange(n) + n + 2.0) + 1, shape)
    elif profile.fill == "wave":
        values = 4 + 3 * np.sin(1.7 * values)
    return values.astype(dtype)


def _build_sequence(item: Any, profile: _Profile) -> list[Any]:
    ndim = 1
    leaf = _expand(item)
    while typing.get_origin(leaf) is list:
        (leaf,), ndim = typing.get_args(leaf), ndim + 1
        leaf = _expand(leaf)
    if leaf in _PY_DTYPES:
        values: list[Any] = _build_array(ndim, _PY_DTYPES[leaf], profile).tolist()
        return values
    return [_build(item, profile) for _ in range(profile.size)]


def _build_scipy(cls: Any, args: tuple[Any, ...], profile: _Profile) -> Any:
    if issubclass(cls, (sparse.sparray, sparse.spmatrix)):
        dtype, shape = (*args, Any, Any)[:2]
        ndim = _build_ndim(shape, profile._replace(ndim=2))
        return cls(_build_array(ndim, _build_dtype(dtype), profile))
    if issubclass(cls, (Rotation, RigidTransform)):
        shape = (profile.size,) * (_build_ndim(args[0], profile) if args else 1)
        return cls.identity(shape=shape)
    raise _UnsupportedError(cls)


def _build_numpy(cls: Any, args: tuple[Any, ...], profile: _Profile) -> Any:
    if issubclass(cls, np.ndarray):
        shape, dtype_ = args if len(args) == 2 else (Any, Any)
        dtype = _build_dtype((*typing.get_args(_members(dtype_)[0]), Any)[0])
        array = _build_array(_build_ndim(shape, profile), dtype, profile)
        return array.view(cls) if issubclass(cls, np.ma.MaskedArray) else array
    if issubclass(cls, np.generic):
        dtype = _build_dtype(types.GenericAlias(cls, args) if args else cls)
        if issubclass(dtype, np.floating):
            return dtype(0.5)
        return _build_array(0, dtype, profile)[()]
    if issubclass(cls, np.dtype):
        return np.dtype(_build_dtype(args[0]))
    if cls is np.random.Generator:
        return np.random.default_rng(0)
    if cls is np.random.RandomState:
        return np.random.RandomState(0)
    raise _UnsupportedError(cls)


def _constant(value: object) -> Callable[..., object]:
    def f(*_args: object, **_kwargs: object) -> object:
        return value

    return f


def _build_python(cls: Any, args: tuple[Any, ...], profile: _Profile) -> object:
    if cls is type:
        return args[0]
    if cls is tuple:
        if len(args) == 2 and args[1] is Ellipsis:
            args = args[:1] * profile.ndim
        return tuple(_build(arg, profile) for arg in args if arg != ())
    if cls in {list, collections.abc.Sequence, collections.abc.Iterable}:
        return _build_sequence(args[0], profile)
    if cls is dict:
        return {_build(args[0], profile): _build(args[1], profile)}
    if cls.__name__ == "Callable":
        return _constant(_build(args[-1], profile))
    raise _UnsupportedError(cls)


def _build(tp: Any, profile: _Profile) -> object:
    tp = _members(tp)[0]
    origin, args = typing.get_origin(tp), typing.get_args(tp)
    if tp is Any:
        return _build_array(profile.ndim, np.float64, profile)
    if tp in _PY_VALUES:
        return _PY_VALUES[tp]
    if origin is Literal:
        return args[0]
    match (origin or tp).__module__.partition(".")[0]:
        case "numpy":
            return _build_numpy(origin or tp, args, profile)
        case "scipy":
            return _build_scipy(origin or tp, args, profile)
        case _:
            return _build_python(origin or tp, args, profile)


###
# evaluation


@contextlib.contextmanager
def _time_limit() -> Generator[None]:
    _ = signal.setitimer(signal.ITIMER_PROF, _TIMEOUT)
    try:
        yield
    finally:
        _ = signal.setitimer(signal.ITIMER_PROF, 0)


def _on_timeout(*_: object) -> None:
    raise TimeoutError


def _parse(path: Path) -> list[ast.stmt]:
    return ast.parse(path.read_text(encoding="utf-8")).body


def _eval_type(tp: str, namespace: dict[str, Any]) -> Any:
    tree = _SubscriptTransformer().visit(ast.parse(tp, mode="eval"))
    return eval(compile(ast.fix_missing_locations(tree), tp, "eval"), namespace)


def _define(node: ast.stmt, namespace: dict[str, Any], profile: _Profile) -> None:
    match node:
        case ast.AnnAssign(
            ast.Name(name), tp, None | ast.Constant(value=types.EllipsisType())
        ):
            tp = _eval_type(ast.unparse(tp), namespace)
            namespace[name] = _build(tp, profile)
        case ast.FunctionDef(name=name, returns=ast.expr() as tp):
            tp = _eval_type(ast.unparse(tp), namespace)
            namespace[name] = _constant(_build(tp, profile))
        case _:
            exec(ast.unparse(node), namespace)


@functools.lru_cache(maxsize=8)
def _load(path: Path, profile: _Profile) -> dict[str, Any]:
    namespace = {"__name__": path.stem, "__subscript__": _subscript}
    for node in _parse(path):
        match node:
            case ast.Expr():
                continue
            case ast.ImportFrom(module=str(module), level=1):
                namespace |= _load(path.with_name(f"{module}.pyi"), profile)
                continue
            case ast.ImportFrom(names=names):  # some only exist in the stubs
                nodes = [ast.ImportFrom(node.module, [name], 0) for name in names]
            case _:
                nodes = [node]
        # an interrupted import would break the module for the entire process
        is_import = isinstance(node, (ast.Import, ast.ImportFrom))
        for node_ in nodes:
            # assertions that use an undefined name are skipped
            with (
                contextlib.suppress(Exception),
                contextlib.nullcontext() if is_import else _time_limit(),
            ):
                _define(node_, namespace, profile)
    return namespace


def _is_checked(value: object, tp: Any) -> bool:
    """Whether beartype supports the type; raises an `AssertionError` on mismatch."""
    try:
        _ = _assert_subtype[tp](value)
        if typing.get_origin(tp) is type(value) and sparse.issparse(value):
            # beartype only checks the class
            dtype = types.GenericAlias(np.dtype, typing.get_args(tp)[0])
            array_type = types.GenericAlias(np.ndarray, (Any, dtype))
            _ = _assert_subtype[array_type](np.empty(0, value.dtype))
    except AssertionError:
        raise
    except Exception:
        return False
    return True


###
# tests


def _find_assertions() -> Iterator[Any]:
    lines = _IGNOREFILE.read_text("utf-8").splitlines()
    ignored = [re.compile(line) for line in lines if line and line[0] != "#"]

    for path in sorted(_TESTS.rglob("*.pyi")):
        name = path.relative_to(_TESTS).as_posix()
        if name.startswith(_EXCLUDED):
            continue
        for node in _parse(path):
            match node:
                case ast.Expr(ast.Call(ast.Name("assert_type"), [expr, tp])) | ast.Expr(
                    ast.Call(ast.Subscript(ast.Name("assert_subtype"), tp), [expr])
                ):
                    args = path, ast.unparse(expr), ast.unparse(tp)
                    key = f"{name}: {args[1]}"
                    is_ignored = any(pattern.fullmatch(key) for pattern in ignored)
                    marks = [pytest.mark.xfail] if is_ignored else []
                    id_ = f"{name}:{node.lineno}"
                    yield pytest.param(*args, id=id_, marks=marks)
                case _:
                    pass


@pytest.fixture(scope="session")
def worker_setup(tmp_path_factory: pytest.TempPathFactory) -> None:
    with pytest.raises(AssertionError):  # `optype.test` checks nothing without beartype
        _ = _assert_subtype[str](0)
    os.chdir(tmp_path_factory.mktemp("cwd"))
    resource.setrlimit(resource.RLIMIT_AS, (_MEMORY_LIMIT, _MEMORY_LIMIT))
    _ = signal.signal(signal.SIGPROF, _on_timeout)


@pytest.mark.usefixtures("worker_setup")
@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize(("path", "expr", "tp"), list(_find_assertions()))
def test_runtime(path: Path, expr: str, tp: str) -> None:
    if _UNSAFE.match(expr):
        pytest.skip("unsafe")

    is_checked, reason = False, "not supported by beartype"
    for profile in _PROFILES:
        namespace = _load(path, profile)
        try:
            expected = _eval_type(tp, namespace)
            with (
                _time_limit(),
                np.errstate(all="ignore"),
                special.errstate(all="ignore"),
            ):
                value = eval(expr, namespace)
        except Exception as e:
            reason = f"{type(e).__name__}: {e}"
            continue
        try:
            is_checked |= _is_checked(value, expected)
        except AssertionError as e:
            message = f"{expr}\nexpected: {tp}\n{e}"
            raise pytest.fail.Exception(message, pytrace=False) from None

    if not is_checked:
        pytest.skip(reason)
