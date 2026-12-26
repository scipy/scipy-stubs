from collections.abc import Callable
from types import ModuleType
from typing import Any, ClassVar, assert_type, type_check_only

from scipy import fft

@type_check_only
class _MyBackend:
    __ua_domain__: ClassVar[str] = ...
    @staticmethod
    def __ua_function__(method: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any], /) -> Any: ...

_backend_module: ModuleType

# set_global_backend
assert_type(fft.set_global_backend("scipy"), None)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(fft.set_global_backend("scipy", coerce=True), None)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(fft.set_global_backend("scipy", only=True), None)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(fft.set_global_backend("scipy", try_last=True), None)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(fft.set_global_backend(_MyBackend), None)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(fft.set_global_backend(_MyBackend()), None)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

# register_backend
assert_type(fft.register_backend("scipy"), None)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(fft.register_backend(_MyBackend), None)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(fft.register_backend(_backend_module), None)  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]

# set_backend
with fft.set_backend("scipy") as ctx1:  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
    assert_type(ctx1, None)
with fft.set_backend("scipy", coerce=True) as ctx2:  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
    assert_type(ctx2, None)
with fft.set_backend("scipy", only=True) as ctx3:  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
    assert_type(ctx3, None)
with fft.set_backend(_MyBackend) as ctx4:  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
    assert_type(ctx4, None)
with fft.set_backend(_backend_module) as ctx7:  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
    assert_type(ctx7, None)

# skip_backend
with fft.skip_backend("scipy") as ctx5:  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
    assert_type(ctx5, None)
with fft.skip_backend(_MyBackend) as ctx6:  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
    assert_type(ctx6, None)
with fft.skip_backend(_backend_module) as ctx8:  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
    assert_type(ctx8, None)
