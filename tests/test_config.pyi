# type-tests for `__config__.pyi`

from typing import Literal, assert_type

from scipy import show_config

# show_config
assert_type(show_config("dicts")["Build Dependencies"]["numpy"]["version"], str)
assert_type(show_config("dicts")["Python Information"]["version"], Literal["3.12", "3.13", "3.14", "3.15"])
