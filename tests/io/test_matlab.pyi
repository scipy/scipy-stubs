import io
from typing import Any, Literal, assert_type

from scipy.io import loadmat, savemat, whosmat
from scipy.io.matlab import mat_struct, matfile_version

_bytes_io: io.BytesIO
_s: mat_struct

###

# loadmat
assert_type(loadmat("file.mat"), dict[str, Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(loadmat("file.mat", mdict={}), dict[str, Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(loadmat("file.mat", appendmat=False), dict[str, Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(loadmat("file.mat", spmatrix=True), dict[str, Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(loadmat("file.mat", spmatrix=False), dict[str, Any])
assert_type(loadmat("file.mat", byte_order="native"), dict[str, Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(loadmat("file.mat", mat_dtype=True), dict[str, Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(loadmat("file.mat", squeeze_me=False), dict[str, Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(loadmat("file.mat", chars_as_strings=False), dict[str, Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(loadmat("file.mat", matlab_compatible=True), dict[str, Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(loadmat("file.mat", struct_as_record=True), dict[str, Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(loadmat("file.mat", verify_compressed_data_integrity=True), dict[str, Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(loadmat("file.mat", simplify_cells=True), dict[str, Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(loadmat("file.mat", variable_names=("a", "b")), dict[str, Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(loadmat("file.mat", spmatrix=False, variable_names="a"), dict[str, Any])
assert_type(loadmat("file.mat", uint16_codec=None), dict[str, Any])  # pyright:ignore[reportDeprecated] # pyrefly:ignore[deprecated]
assert_type(loadmat("file.mat", spmatrix=False, uint16_codec="utf-8"), dict[str, Any])
assert_type(loadmat("file.mat", spmatrix=False, byte_order="BIG"), dict[str, Any])

# savemat
assert_type(savemat("file.mat", {"": ""}), None)
assert_type(savemat("file.mat", {"": ""}, appendmat=False), None)
assert_type(savemat("file.mat", {"": ""}, format="4"), None)
assert_type(savemat("file.mat", {"": ""}, long_field_names=True), None)
assert_type(savemat("file.mat", {"": ""}, do_compression=True), None)
assert_type(savemat("file.mat", {"": ""}, oned_as="column"), None)

# whosmat
assert_type(
    whosmat("file.mat"),
    list[
        tuple[
            str,
            tuple[int, ...],
            Literal[
                "int8",
                "uint8",
                "int16",
                "uint16",
                "int32",
                "uint32",
                "int64",
                "uint64",
                "single",
                "double",
                "cell",
                "struct",
                "object",
                "char",
                "sparse",
                "function",
                "opaque",
                "logical",
                "unknown",
            ],
        ]
    ],
)

# mat_struct
assert_type(_s._fieldnames, list[str])  # ruff: ignore[private-member-access]
assert_type(_s.stringfield, Any)

# matfile_version
assert_type(matfile_version("file.mat"), tuple[Literal[0, 1, 2], int])
assert_type(matfile_version(_bytes_io), tuple[Literal[0, 1, 2], int])
