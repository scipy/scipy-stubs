"""Check the `assert_type` and `assert_subtype` calls in `tests/` at runtime.

The input values are built from the annotations of the test variables, for several array
ranks and contents. Assertions that can't be evaluated with those are skipped. The known
mismatches are listed in `runtime_typetest.ignore`.

Usage: `just runtime-typetest [PYTEST_ARG...]`
"""

# ruff: file-ignore[exec, eval, magic-value-comparison, catch-exception-or-base-exception]
# mypy: disable-error-code=valid-type
# ^ zuban false positives for `TypeForm`
# pyright: reportUnknownArgumentType=false, reportUnknownVariableType=false

import ast
import collections.abc
import contextlib
import functools
import importlib
import os
import re
import resource
import signal
import types
import typing
from collections.abc import Callable, Generator, Iterator
from pathlib import Path
from typing import Any, Final, Literal, NamedTuple
from typing_extensions import TypeForm

import numpy as np
import optype as op
import optype.numpy as onp
import pytest
from optype.test import assert_subtype

from scipy import sparse, special
from scipy.interpolate import BPoly, PPoly
from scipy.spatial.transform import RigidTransform, Rotation

_TESTS: Final = Path(__file__).resolve().parent.parent / "tests"
_IGNOREFILE: Final = Path(__file__).with_suffix(".ignore")
_EXCLUDED: Final = "datasets/", "io/"  # these download or write files

# `ARRAY_API=torch` only runs the array API type-tests, with PyTorch tensors, and
# `ARRAY_API=jax.numpy` with JAX arrays
_STRICT: Final = "array_api_strict"
_JAX: Final = "jax.numpy"
_ARRAY_API: Final = os.environ.get("ARRAY_API", _STRICT)

_MEMORY_LIMIT: Final = 5 * 1024**3  # bytes, per process
_TIMEOUT: Final = 2  # seconds of CPU time, per call

# these can corrupt the memory or (almost) never return for the generated input values,
# or affect other assertions
_UNSAFE: Final = re.compile(
    r"(lu_solve|construct_dist_matrix|quad_vec\(_f_(f32|c64)_|use_solver\(use)"
)

# for JAX, these return a lazy 0-d array instead of a `bool`
_LAZY_BOOL: Final = re.compile(r"is_valid_(dm|im|linkage)\(")


class _Profile(NamedTuple):
    ndim: int  # for shape-types of unknown rank
    size: int  # of each dimension
    fill: Literal["ramp", "wave", "spd"]


class _Assertion(NamedTuple):
    path: Path
    expr: str
    tp: str

    @property
    def key(self) -> str:
        return f"{self.path.relative_to(_TESTS).as_posix()}: {self.expr}"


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
_ABSTRACT_DTYPES: Final[dict[object, type[np.generic]]] = {
    np.generic: np.float64,
    np.number: np.float64,
    np.inexact: np.float64,
    np.floating: np.float64,
    np.complexfloating: np.complex128,
    np.integer: np.int64,
    np.signedinteger: np.int64,
    np.unsignedinteger: np.uint8,
}


class _UnsupportedError(Exception):
    pass


###
# types


def _expand(tp: TypeForm[object]) -> TypeForm[object]:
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
            value = origin.__value__
            tp = value[tuple(mapping[param] for param in value.__parameters__)]
        else:
            return tp


def _members(tp: TypeForm[object]) -> list[TypeForm[object]]:
    tp = _expand(tp)
    if typing.get_origin(tp) in _UNIONS:
        return [tp_ for arg in typing.get_args(tp) for tp_ in _members(arg)]
    return [tp]


def _subscript(tp: op.CanGetitem[object, object], args: object) -> object:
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


def _build_dtype(tp: TypeForm[object]) -> type[np.generic]:
    tp = _members(tp)[0]
    if tp is Any:
        return np.float64
    cls = typing.get_origin(tp) or tp
    if cls is np.dtype:
        return _build_dtype((*typing.get_args(tp), Any)[0])
    if isinstance(cls, type) and issubclass(cls, np.generic):
        return _ABSTRACT_DTYPES.get(cls, cls)
    raise _UnsupportedError(tp)


def _build_ndim(tp: TypeForm[object], profile: _Profile) -> int:
    tp = _members(tp)[0]
    args = typing.get_args(tp)
    if tp is Any or tp is tuple or Ellipsis in args:
        return profile.ndim
    if any(getattr(arg, "__unpacked__", False) for arg in args):
        return max(profile.ndim, len(args) - 1)
    return 0 if args == ((),) else len(args)


def _build_array(
    ndim: int, dtype: type[np.generic], profile: _Profile
) -> onp.ArrayND[np.generic]:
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
    return np.array(values, dtype)


def _build_sequence(item: TypeForm[object], profile: _Profile) -> list[object]:
    ndim = 1
    leaf = _expand(item)
    while typing.get_origin(leaf) is list:
        (leaf,), ndim = typing.get_args(leaf), ndim + 1
        leaf = _expand(leaf)
    if leaf in _PY_DTYPES:
        values: list[object] = _build_array(ndim, _PY_DTYPES[leaf], profile).tolist()
        return values
    return [_build(item, profile) for _ in range(profile.size)]


def _build_scipy(tp: TypeForm[object], cls: type, profile: _Profile) -> object:
    args = typing.get_args(tp)
    if cls.__module__.startswith("scipy.sparse"):
        dtype, shape = (*args, Any, Any)[:2]
        ndim = _build_ndim(shape, profile._replace(ndim=2))
        return cls(_build_array(ndim, _build_dtype(dtype), profile))
    if issubclass(cls, (Rotation, RigidTransform)):
        if args[1:]:
            rotation = Rotation.from_quat(importlib.import_module(_ARRAY_API).eye(4))
            if issubclass(cls, RigidTransform):
                return RigidTransform.from_rotation(rotation)
            return rotation
        shape = (profile.size,) * (_build_ndim(args[0], profile) if args else 1)
        return cls.identity(shape=shape)
    if issubclass(cls, (BPoly, PPoly)):
        xp = importlib.import_module(_ARRAY_API)
        if args[-1:] == (type(xp.ones(1)),):
            c, x = xp.ones((4, 7), dtype=xp.float64), xp.arange(8, dtype=xp.float64)
            # `BPoly.construct_fast` uses the wrong basis: https://github.com/scipy/scipy/issues/27425
            return cls(c, x) if cls is BPoly else cls.construct_fast(c, x)
    raise _UnsupportedError(cls)


def _build_numpy(tp: TypeForm[object], cls: type, profile: _Profile) -> object:
    args = typing.get_args(tp)
    if issubclass(cls, np.ndarray):
        shape, dtype = (*args, Any, Any)[:2]
        array = _build_array(_build_ndim(shape, profile), _build_dtype(dtype), profile)
        return array.view(cls) if issubclass(cls, np.ma.MaskedArray) else array
    if issubclass(cls, np.generic):
        dtype = _build_dtype(tp)
        if issubclass(dtype, np.floating):
            return dtype(0.5)
        return _build_array(0, dtype, profile)[()]
    if issubclass(cls, np.dtype):
        return _build_array(0, _build_dtype(tp), profile).dtype
    if cls is np.random.Generator:
        return np.random.default_rng(0)
    if cls is np.random.RandomState:
        return np.random.RandomState(0)
    raise _UnsupportedError(cls)


def _constant(value: object) -> Callable[..., object]:
    def f(*_args: object, **_kwargs: object) -> object:
        return value

    return f


def _build_python(tp: TypeForm[object], cls: type, profile: _Profile) -> object:
    args = typing.get_args(tp)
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


def _build(tp: TypeForm[object], profile: _Profile) -> object:
    tp = _members(tp)[0]
    origin, args = typing.get_origin(tp), typing.get_args(tp)
    if tp is Any:
        return _build_array(profile.ndim, np.float64, profile)
    if tp in _PY_VALUES:
        return _PY_VALUES[tp]
    if origin is Literal:
        return args[0]
    cls = origin or tp
    if not isinstance(cls, type):
        raise _UnsupportedError(tp)
    match cls.__module__.partition(".")[0]:
        case "numpy":
            return _build_numpy(tp, cls, profile)
        case "scipy":
            return _build_scipy(tp, cls, profile)
        case _:
            return _build_python(tp, cls, profile)


###
# evaluation


def _check(value: object, tp: TypeForm[object]) -> None:
    # `assert_subtype[tp]` is only accepted by type-checkers for static types
    _ = assert_subtype.__class_getitem__(tp)(value)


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


def _eval_type(tp: str, namespace: dict[str, object]) -> TypeForm[object]:
    tree = _SubscriptTransformer().visit(ast.parse(tp, mode="eval"))
    code = compile(ast.fix_missing_locations(tree), tp, "eval")
    value: TypeForm[object] = eval(code, namespace)
    return value


def _define(node: ast.stmt, namespace: dict[str, object], profile: _Profile) -> None:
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
def _load(path: Path, profile: _Profile) -> dict[str, object]:
    namespace: dict[str, object] = {"__name__": path.stem, "__subscript__": _subscript}
    for node in _parse(path):
        match node:
            case ast.Expr():
                continue
            case ast.Import([ast.alias("array_api_strict", str(name))]):
                namespace[name] = importlib.import_module(_ARRAY_API)
                continue
            case ast.ImportFrom("array_api_strict._array_object", [ast.alias(name)]):
                namespace[name] = type(importlib.import_module(_ARRAY_API).ones(1))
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


def _is_checked(value: object, tp: TypeForm[object]) -> bool:
    """Whether beartype supports the type; raises an `AssertionError` on mismatch."""
    try:
        _check(value, tp)
        if typing.get_origin(tp) is type(value) and sparse.issparse(value):
            # beartype only checks the class
            _check(value.dtype.type(), typing.get_args(tp)[0])
    except AssertionError:
        raise
    except Exception:
        return False
    return True


###
# tests


def _find_assertions() -> Iterator[tuple[str, _Assertion]]:
    for path in sorted(_TESTS.rglob("*.pyi")):
        name = path.relative_to(_TESTS).as_posix()
        if name.startswith(_EXCLUDED):
            continue
        for node in _parse(path):
            match node:
                case ast.Expr(ast.Call(ast.Name("assert_type"), [expr, tp])) | ast.Expr(
                    ast.Call(ast.Subscript(ast.Name("assert_subtype"), tp), [expr])
                ):
                    assertion = _Assertion(path, ast.unparse(expr), ast.unparse(tp))
                    if _ARRAY_API == _STRICT or re.search(
                        r"(\b|_)xp\b", assertion.expr
                    ):
                        yield f"{name}:{node.lineno}", assertion
                case _:
                    pass


_ASSERTIONS: Final = dict(_find_assertions())
_LINES: Final = _IGNOREFILE.read_text("utf-8").splitlines()
_IGNORED: Final = {
    line: [a for a in _ASSERTIONS.values() if re.fullmatch(line, a.key)]
    for line in _LINES
    if line and line[0] != "#"
}
_EXPECTED: Final = {a for matches in _IGNORED.values() for a in matches}
if _ARRAY_API == _JAX:
    _EXPECTED.update(a for a in _ASSERTIONS.values() if _LAZY_BOOL.match(a.expr))
_XFAIL: Final = pytest.mark.xfail(raises=AssertionError)


pytestmark = [
    pytest.mark.usefixtures("worker_setup"),
    pytest.mark.filterwarnings("ignore"),
]


@pytest.fixture(scope="session")
def worker_setup(tmp_path_factory: pytest.TempPathFactory) -> None:
    with pytest.raises(AssertionError):  # `optype.test` checks nothing without beartype
        _check(0, str)
    os.chdir(tmp_path_factory.mktemp("cwd"))
    if _ARRAY_API != _JAX:  # reserves a lot more memory than it uses
        resource.setrlimit(resource.RLIMIT_AS, (_MEMORY_LIMIT, _MEMORY_LIMIT))
    _ = signal.signal(signal.SIGPROF, _on_timeout)


def _evaluate(assertion: _Assertion) -> str | None:
    """Raises an `AssertionError` on mismatch, or returns why it can't be evaluated."""
    path, expr, tp = assertion
    if _UNSAFE.match(expr):
        return "unsafe"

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
        else:
            is_checked |= _is_checked(value, expected)

    return None if is_checked else reason


@pytest.mark.parametrize(
    "assertion",
    [
        pytest.param(a, id=id_, marks=_XFAIL if a in _EXPECTED else ())
        for id_, a in _ASSERTIONS.items()
    ],
)
def test_runtime(assertion: _Assertion) -> None:
    if reason := _evaluate(assertion):
        pytest.skip(reason)


@pytest.mark.parametrize("pattern", _IGNORED)
def test_unused_ignore(pattern: str) -> None:
    with pytest.raises(AssertionError):
        _ = [_evaluate(assertion) for assertion in _IGNORED[pattern]]
