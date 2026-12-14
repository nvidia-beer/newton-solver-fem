# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Parameters of an optimizer network as NumPy arrays with their declaration, and their file format; no torch."""

import json
import math
import tokenize
import zipfile
import zlib
from pathlib import Path

import numpy as np

from .declaration import NetworkDeclaration

FORMAT_VERSION = 2
"""Version of the ``.npz`` layout written by :func:`save_weights`: the declaration as JSON and the arrays.

Version 1 held the width and the depth of the bundled family in place of the declaration; its files are read."""

LAYER_NORM_EPSILON = 1.0e-5
"""Variance offset of every LayerNorm, shared by all implementations of the network."""

INITIAL_LOG_SCALE = math.log(1.0e-4)
"""Logarithm of the step scale [m] an episode starts from, per axis."""

MIN_LOG_SCALE = -20.0
"""Lower bound of the logarithm of the step scale [m]; ``exp(-20)`` is about 2.06e-9 m.

That is below the spacing of single-precision positions of 1 m, 1.2e-7 m: an update at the bound can leave such an
iterate unchanged.
"""

UNREADABLE_ARCHIVE = (
    EOFError,
    OSError,
    OverflowError,
    RuntimeError,
    SyntaxError,
    tokenize.TokenError,
    zipfile.BadZipFile,
    zlib.error,
)
"""What reading a damaged ``.npz`` raises besides ``ValueError``; the loaders of this package turn it into one.

``zipfile`` raises ``BadZipFile`` for a wrong magic number or checksum, ``EOFError`` for a member that ends
early, ``OSError`` or ``OverflowError`` when a lost or inserted byte sends it to an offset that no file has,
``RuntimeError`` for a member flagged as encrypted, its subclass ``NotImplementedError`` for a compression or a
format version it does not know, and ``zlib.error`` for a member flagged as compressed. NumPy parses the header
of an array as Python source and lets ``SyntaxError`` and ``tokenize.TokenError`` through.
"""


class NetworkWeights:
    """All parameters of one optimizer network, with the declaration of that network.

    ``arrays`` maps each name of ``declaration.shapes`` to a finite float32 array of that shape. The constructor
    copies the arrays and refuses a set that is incomplete, has extra entries or has a wrong shape or type.
    """

    def __init__(self, declaration: NetworkDeclaration, arrays: dict[str, np.ndarray]):
        expected = declaration.shapes
        problems = []
        missing = [name for name in expected if name not in arrays]
        if missing:
            problems.append(f"missing arrays {missing}")
        unexpected = sorted(name for name in arrays if name not in expected)
        if unexpected:
            problems.append(f"unexpected arrays {unexpected}")
        for name, shape in expected.items():
            if name not in arrays:
                continue
            array = np.asarray(arrays[name])
            if array.shape != shape:
                problems.append(f"array {name!r} of shape {array.shape} instead of {shape}")
            elif array.dtype != np.float32:
                problems.append(f"array {name!r} of type {array.dtype} instead of float32")
            elif not np.isfinite(array).all():
                problems.append(f"array {name!r} with non-finite values")
        if problems:
            raise ValueError("The network weights have " + "; ".join(problems) + ".")
        self.declaration = declaration
        self.arrays = {name: np.array(arrays[name], dtype=np.float32, order="C") for name in expected}

    @property
    def parameter_count(self) -> int:
        """Number of scalar parameters; 113,574 for the bundled family at width 96 and depth 1."""
        return sum(array.size for array in self.arrays.values())


def save_weights(path: str | Path, weights: NetworkWeights) -> None:
    """Write ``weights`` to ``path`` as one uncompressed ``.npz``: the format version, the declaration, the arrays."""
    declaration = json.dumps({"stages": weights.declaration.stages, "units": weights.declaration.units})
    # An open file keeps the given name; numpy would append ".npz" to a bare path.
    with open(path, "wb") as file:
        np.savez(file, format_version=np.int64(FORMAT_VERSION), declaration=np.array(declaration), **weights.arrays)


def load_weights(path: str | Path) -> NetworkWeights:
    """Read a file written by :func:`save_weights`, of this format version or of version 1.

    A file of version 1 holds the bundled family at its ``width`` and ``depth``. Raises ``ValueError`` naming the
    cause when the file is empty, cut short or damaged, holds a single array instead of an archive, has a header
    that is incomplete or of another kind than its version writes, has another format version, declares a
    network that does not fit the frame, or has an array that is missing, unexpected, wrongly shaped or not
    finite float32. A file that does not exist or cannot be opened raises the ``OSError`` of ``open``.
    """
    # Opened here, so that a missing file is not taken for a damaged one below.
    with open(path, "rb") as source:
        try:
            loaded = np.load(source, allow_pickle=False)
            if not isinstance(loaded, np.lib.npyio.NpzFile):
                raise ValueError(f"Weight file {path} holds a single array, not the archive that save_weights writes.")
            with loaded as file:
                members = {name: file[name] for name in file.files}
        except UNREADABLE_ARCHIVE as error:
            raise ValueError(
                f"Weight file {path} is empty, cut short or damaged: {type(error).__name__}: {error}."
            ) from error

    def scalar(name: str, kind) -> bool:
        # A member without the magic number of an array comes back as its bytes.
        entry = members[name]
        return isinstance(entry, np.ndarray) and entry.ndim == 0 and np.issubdtype(entry.dtype, kind)

    if "format_version" not in members:
        raise ValueError(f"Weight file {path} lacks the header entry 'format_version'.")
    version = int(members["format_version"]) if scalar("format_version", np.integer) else None
    if version not in (1, FORMAT_VERSION):
        raise ValueError(
            f"Weight file {path} has the format version {members['format_version']!r}; this package reads 1 and "
            f"{FORMAT_VERSION}."
        )
    header, kind = (("width", "depth"), np.integer) if version == 1 else (("declaration",), np.str_)
    absent = [name for name in header if name not in members]
    if absent:
        raise ValueError(f"Weight file {path} lacks the header entries {absent}.")
    if not all(scalar(name, kind) for name in header):
        kinds = "integer scalars" if version == 1 else "a text"
        raise ValueError(f"Weight file {path} needs {kinds} as its header entries {list(header)}.")
    arrays = {name: entry for name, entry in members.items() if name not in ("format_version", *header)}
    if version == 1:
        return NetworkWeights(NetworkDeclaration.bundled(int(members["width"]), int(members["depth"])), arrays)
    try:
        declaration = NetworkDeclaration(**json.loads(str(members["declaration"])))
    except (TypeError, ValueError) as error:
        raise ValueError(f"Weight file {path} holds a declaration that cannot be read: {error}") from error
    return NetworkWeights(declaration, arrays)
