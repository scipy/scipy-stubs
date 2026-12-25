from typing import Any, assert_type

from scipy.io import readsav
from scipy.io._idl import AttrDict

_py_dict: dict[str, Any]

###

# readsav
assert_type(readsav("file.sav"), AttrDict[Any])
assert_type(readsav("file.sav").x, Any)
assert_type(readsav("file.sav", python_dict=True), dict[str, Any])
assert_type(readsav("file.sav", _py_dict), dict[str, Any])
