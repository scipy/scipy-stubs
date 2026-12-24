"""Check the `assert_type` and `assert_subtype` calls in `tests/` at runtime.

The input values are built from the annotations of the test variables, for several array
ranks and contents. Assertions that can't be evaluated with those are skipped. The known
mismatches are listed in `runtime_typetest.ignore`.

Usage: `uv run --with=beartype scripts/runtime_typetest.py [PATH...]`
"""

# ruff: file-ignore[print, exec, eval, catch-exception-or-base-exception]
# ruff: file-ignore[magic-value-comparison, suspicious-subprocess-import]
# pyright: reportUnknownArgumentType=false, reportUnknownVariableType=false

import argparse
import ast
import collections.abc
import contextlib
import importlib.util
import json
import os
import re
import resource
import signal
import subprocess
import sys
import tempfile
import types
import typing
import warnings
from collections import Counter
from collections.abc import Callable, Generator, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Final, Literal, NamedTuple

import numpy as np
import optype.test as opt_test

from scipy import sparse
from scipy.spatial.transform import RigidTransform, Rotation

_TESTS: Final = Path(__file__).resolve().parent.parent / "tests"
_IGNOREFILE: Final = Path(__file__).with_suffix(".ignore")
_EXCLUDED: Final = "datasets", "io"  # these download or write files

_MEMORY_LIMIT: Final = 5 * 1024**3  # bytes, per process
_TIMEOUT_CALL: Final = 2  # seconds
_TIMEOUT_FILE: Final = 90  # seconds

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


class _Record(NamedTuple):
    status: Literal["ok", "mismatch", "skipped", "undefined"]
    lineno: int
    expr: str
    expected: str
    actual: str


###
# types


def _substitute(tp: Any, args: dict[object, object]) -> Any:
    if tp in args:
        return args[tp]
    origin, tp_args = typing.get_origin(tp), typing.get_args(tp)
    if not tp_args or origin is Literal:
        return tp
    tp_args = tuple(_substitute(arg, args) for arg in tp_args)
    if origin in _UNIONS:
        union = tp_args[0]
        for arg in tp_args[1:]:
            union |= arg
        return union
    return types.GenericAlias(origin, tp_args)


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
            tp = _substitute(origin.__value__, dict(zip(params, args, strict=True)))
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
    if re.search(r"_(80|96|128)Bit", str(tp)):
        return np.longdouble if cls is np.floating else np.clongdouble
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
        return np.ma.array(array) if issubclass(cls, np.ma.MaskedArray) else array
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


def _describe(value: Any) -> str:
    name = type(value).__name__
    if hasattr(value, "nonzero") and not isinstance(value, np.generic):
        return f"{name}[{value.dtype}, {value.ndim}d]"
    if isinstance(value, (tuple, list)):
        items = typing.cast("list[object]", value)[:8]
        return f"{name}[{', '.join(map(_describe, items))}]"
    return name


@contextlib.contextmanager
def _time_limit() -> Generator[None]:
    _ = signal.alarm(_TIMEOUT_CALL)
    try:
        yield
    finally:
        _ = signal.alarm(0)


def _on_alarm(*_: object) -> None:
    raise TimeoutError


class _Module:
    def __init__(self, path: Path, profile: _Profile, /) -> None:
        super().__init__()
        self.path: Path = path
        self.profile: _Profile = profile
        self.namespace: dict[str, Any] = {
            "__name__": "__runtime_typetest__",
            "__subscript__": _subscript,
        }

    def _eval(self, node: ast.expr) -> Any:
        code = compile(ast.Expression(node), self.path, "eval")
        return eval(code, self.namespace)

    def _eval_type(self, node: ast.expr) -> Any:
        node = ast.parse(ast.unparse(node), mode="eval").body  # copy
        return self._eval(
            ast.fix_missing_locations(_SubscriptTransformer().visit(node))
        )

    def _exec(self, node: ast.stmt) -> None:
        exec(compile(ast.Module([node], []), self.path, "exec"), self.namespace)

    def _import(self, node: ast.ImportFrom) -> None:
        if node.level:
            sibling = _Module(self.path.parent / f"{node.module}.pyi", self.profile)
            _ = list(sibling.run())
            for alias in node.names:
                if alias.name in sibling.namespace:
                    name = alias.asname or alias.name
                    self.namespace[name] = sibling.namespace[alias.name]
            return
        for alias in node.names:
            with contextlib.suppress(ImportError):  # only exists in the stubs
                stmt = ast.ImportFrom(node.module, [alias], 0)
                self._exec(ast.copy_location(stmt, node))

    def _check(self, lineno: int, expr: ast.expr, tp: ast.expr) -> _Record:
        record = _Record("skipped", lineno, ast.unparse(expr), ast.unparse(tp), "")
        if _UNSAFE.match(record.expr):
            return record._replace(actual="unsafe")
        try:
            expected = self._eval_type(tp)
            with _time_limit():
                value = self._eval(expr)
        except Exception as e:
            return record._replace(actual=f"{type(e).__name__}: {e}")

        record = record._replace(actual=_describe(value))
        try:
            _ = _assert_subtype[expected](value)
            if typing.get_origin(expected) is type(value) and sparse.issparse(value):
                # beartype only checks the class
                dtype = types.GenericAlias(np.dtype, typing.get_args(expected)[0])
                array_type = types.GenericAlias(np.ndarray, (Any, dtype))
                _ = _assert_subtype[array_type](np.empty(0, value.dtype))
        except AssertionError:
            return record._replace(status="mismatch")
        except Exception as e:  # unsupported by beartype
            return record._replace(actual=f"{type(e).__name__}: {e}")
        return record._replace(status="ok")

    def run(self) -> Iterator[_Record]:
        for node in ast.parse(self.path.read_text(encoding="utf-8")).body:
            match node:
                case ast.Expr(ast.Call(ast.Name("assert_type"), [expr, tp])) | ast.Expr(
                    ast.Call(ast.Subscript(ast.Name("assert_subtype"), tp), [expr])
                ):
                    yield self._check(node.lineno, expr, tp)
                case ast.Expr():
                    pass
                case _:
                    # assertions that use an undefined name are skipped
                    try:
                        with _time_limit():
                            self._define(node)
                    except Exception as e:
                        expr, actual = ast.unparse(node), f"{type(e).__name__}: {e}"
                        yield _Record("undefined", node.lineno, expr, "", actual)

    def _define(self, node: ast.stmt) -> None:
        match node:
            case ast.ImportFrom():
                self._import(node)
            case ast.AnnAssign(
                ast.Name(name),
                annotation,
                None | ast.Constant(value=types.EllipsisType()),
            ):
                value = _build(self._eval_type(annotation), self.profile)
                self.namespace[name] = value
            case ast.FunctionDef(name=name, returns=ast.expr() as returns):
                value = _build(self._eval_type(returns), self.profile)
                self.namespace[name] = _constant(value)
            case _:
                self._exec(node)


###
# processes


def _run_worker(path: Path, output: Path) -> typing.NoReturn:
    resource.setrlimit(resource.RLIMIT_AS, (_MEMORY_LIMIT, _MEMORY_LIMIT))
    _ = signal.signal(signal.SIGALRM, _on_alarm)
    warnings.simplefilter("ignore")
    _ = np.seterr(all="ignore")

    with output.open("w", encoding="utf-8") as f:
        for profile in _PROFILES:
            for record in _Module(path, profile).run():
                print(json.dumps(record), file=f, flush=True)
    os._exit(0)  # don't wait for the subprocesses of interrupted calls


def _run_file(path: Path) -> tuple[list[_Record], str | None]:
    env = os.environ | {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    with tempfile.TemporaryDirectory() as tmp:
        output = Path(tmp, "output.jsonl")
        cmd = [sys.executable, __file__, "--worker", str(output), str(path)]
        try:
            _ = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
                cmd,
                cwd=tmp,
                env=env,
                capture_output=True,
                timeout=_TIMEOUT_FILE,
                check=True,
            )
        except subprocess.TimeoutExpired:
            error = "timeout"
        except subprocess.CalledProcessError as e:
            error = f"exit code {e.returncode}\n{e.stderr.decode()}"
        else:
            error = None
        lines = output.read_text("utf-8").splitlines() if output.exists() else []
    records = [_Record(*json.loads(line)) for line in lines if line.endswith("]")]
    return records, error


def _find_files(paths: list[Path]) -> dict[str, Path]:
    files = [file for p in paths for file in (p.rglob("*.pyi") if p.is_dir() else [p])]
    names = {f.resolve().relative_to(_TESTS).as_posix(): f.resolve() for f in files}
    return {k: names[k] for k in sorted(names) if k.split("/")[0] not in _EXCLUDED}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n", 1)[0])
    _ = parser.add_argument("paths", nargs="*", type=Path, default=[_TESTS])
    _ = parser.add_argument("--jobs", "-j", type=int, default=4)
    _ = parser.add_argument("--skipped", action="store_true", help="show skipped ones")
    _ = parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    if not importlib.util.find_spec("beartype"):
        parser.error("beartype is required")  # `optype.test` checks nothing without it
    return parser.parse_args()


def _read_ignorefile() -> dict[str, re.Pattern[str]]:
    lines = _IGNOREFILE.read_text("utf-8").splitlines()
    return {line: re.compile(line) for line in lines if line and line[0] != "#"}


def _merge_profiles(records: list[_Record]) -> list[_Record]:
    order = "mismatch", "ok", "skipped", "undefined"
    merged = dict[tuple[int, str], _Record]()
    for record in sorted(records, key=lambda record: order.index(record.status)):
        _ = merged.setdefault((record.lineno, record.expr), record)
    return sorted(merged.values(), key=lambda record: record.lineno)


def _main() -> int:
    args = _parse_args()
    if args.worker:
        _run_worker(args.paths[0], args.worker)

    files = _find_files(args.paths)
    ignored = _read_ignorefile()
    unused = set(ignored)
    counts = Counter[str]()

    pool = ThreadPoolExecutor(args.jobs)
    try:
        results = zip(files, pool.map(_run_file, files.values()), strict=True)
        for name, (records, error) in results:
            if error:
                counts["incomplete files"] += 1
                print(f"{name}: incomplete: {error}")

            for status, lineno, expr, expected, actual in _merge_profiles(records):
                if status == "mismatch":
                    key = f"{name}: {expr}"
                    if matches := {k for k, v in ignored.items() if v.fullmatch(key)}:
                        unused -= matches
                        counts["ignored"] += 1
                        continue
                counts[status] += 1
                if status == "mismatch" or (args.skipped and status != "ok"):
                    print(f"{name}:{lineno}: {status}: {expr}")
                    print(f"    expected: {expected}\n    actual:   {actual}")
    finally:
        pool.shutdown(cancel_futures=True)

    if [path.resolve() for path in args.paths] == [_TESTS]:
        for line in sorted(unused):
            print(f"unused ignore: {line}")
    print(", ".join(f"{n} {status}" for status, n in counts.most_common()))
    return int(counts["mismatch"] + counts["incomplete files"] > 0)


if __name__ == "__main__":
    sys.exit(_main())
