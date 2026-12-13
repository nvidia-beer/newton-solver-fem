# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# The LayerNorm folding is adapted and modified from NeDO (https://github.com/zhojyu/nedo), Apache-2.0.
"""Parameters of the optimizer network as NumPy arrays, their file format and the LayerNorm folding; no torch."""

import math
import numbers
import tokenize
import zipfile
import zlib
from pathlib import Path

import numpy as np

FORMAT_VERSION = 1
"""Version of the ``.npz`` layout written by :func:`save_weights`; files of another version are refused."""

FEATURE_COUNT = 9
"""Inputs per vertex: the three components of the gradient, of the last gradient and of the last update."""

LAYER_NORM_EPSILON = 1.0e-5
"""Variance offset of every LayerNorm, shared by all implementations of the network."""

INITIAL_LOG_SCALE = math.log(1.0e-4)
"""Logarithm of the step scale [m] an episode starts from, per axis."""

MIN_LOG_SCALE = -20.0
"""Lower bound of the logarithm of the step scale [m]; ``exp(-20)`` is about 2.06e-9 m.

That is below the spacing of single-precision positions of 1 m, 1.2e-7 m: an update at the bound can leave such an
iterate unchanged.
"""

_HEADER = ("format_version", "width", "depth")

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


def parameter_shapes(width: int, depth: int) -> dict[str, tuple[int, ...]]:
    """Return the name and shape of every parameter, in the order in which the network applies its layers.

    Weights of linear layers have shape ``(outputs, inputs)``. Names and shapes are those of the state of NeDO's
    ``LearnedOptimizer``, a torch module.
    """
    shapes: dict[str, tuple[int, ...]] = {}

    def linear(name: str, inputs: int, outputs: int) -> None:
        shapes[f"{name}.weight"] = (outputs, inputs)
        shapes[f"{name}.bias"] = (outputs,)

    def layer_norm(name: str) -> None:
        shapes[f"{name}.weight"] = (width,)
        shapes[f"{name}.bias"] = (width,)

    linear("input_encoder.0", FEATURE_COUNT, width)
    linear("input_encoder.2", width, width)
    for block in range(depth):
        layer_norm(f"blocks.{block}.norm1")
        linear(f"blocks.{block}.projection", width, width)
        layer_norm(f"blocks.{block}.norm2")
        linear(f"blocks.{block}.mlp.0", width, 4 * width)
        linear(f"blocks.{block}.mlp.2", 4 * width, width)
    layer_norm("output_norm")
    linear("direction_head.0", width, width)
    linear("direction_head.2", width, 3)
    linear("scale_head.0", width, width)
    linear("scale_head.2", width, 3)
    return shapes


class NetworkWeights:
    """All parameters of one optimizer network.

    ``arrays`` maps each name of :func:`parameter_shapes` to a finite float32 array of that shape. The constructor
    copies the arrays and refuses a set that is incomplete, has extra entries or has a wrong shape or type. Width
    and depth are positive integers, of Python or of NumPy, and are kept as ``int``.
    """

    def __init__(self, width: int, depth: int, arrays: dict[str, np.ndarray]):
        if not all(isinstance(value, numbers.Integral) and value >= 1 for value in (width, depth)):
            raise ValueError(f"Network width and depth must be positive integers, got {width!r} and {depth!r}.")
        width, depth = int(width), int(depth)
        expected = parameter_shapes(width, depth)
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
            raise ValueError(f"Network weights for width {width} and depth {depth} have " + "; ".join(problems) + ".")
        self.width = width
        self.depth = depth
        self.arrays = {name: np.array(arrays[name], dtype=np.float32, order="C") for name in expected}

    @property
    def parameter_count(self) -> int:
        """Number of scalar parameters; 113,574 at width 96 and depth 1."""
        return sum(array.size for array in self.arrays.values())


def save_weights(path: str | Path, weights: NetworkWeights) -> None:
    """Write ``weights`` to ``path`` as one uncompressed ``.npz`` holding the format version, width, depth and arrays."""
    header = (FORMAT_VERSION, weights.width, weights.depth)
    # An open file keeps the given name; numpy would append ".npz" to a bare path.
    with open(path, "wb") as file:
        np.savez(file, **dict(zip(_HEADER, map(np.int64, header), strict=True)), **weights.arrays)


def load_weights(path: str | Path) -> NetworkWeights:
    """Read a file written by :func:`save_weights`.

    Raises ``ValueError`` naming the cause when the file is empty, cut short or damaged, holds a single array
    instead of an archive, has a header that is incomplete or not made of integer scalars, has another format
    version, or has an array that is missing, unexpected, wrongly shaped or not finite float32. A file that
    does not exist or cannot be opened raises the ``OSError`` of ``open``.
    """
    # Opened here, so that a missing file is not taken for a damaged one below.
    with open(path, "rb") as source:
        try:
            loaded = np.load(source, allow_pickle=False)
            if not isinstance(loaded, np.lib.npyio.NpzFile):
                raise ValueError(f"Weight file {path} holds a single array, not the archive that save_weights writes.")
            with loaded as file:
                absent = [name for name in _HEADER if name not in file.files]
                if absent:
                    raise ValueError(f"Weight file {path} lacks the header entries {absent}.")
                header = [file[name] for name in _HEADER]
                # A member without the magic number of an array comes back as its bytes.
                if not all(
                    isinstance(entry, np.ndarray) and entry.ndim == 0 and np.issubdtype(entry.dtype, np.integer)
                    for entry in header
                ):
                    raise ValueError(f"Weight file {path} needs integer scalars as its header entries {list(_HEADER)}.")
                version, width, depth = map(int, header)
                if version != FORMAT_VERSION:
                    raise ValueError(
                        f"Weight file {path} has format version {version}; this package reads {FORMAT_VERSION}."
                    )
                arrays = {name: file[name] for name in file.files if name not in _HEADER}
        except UNREADABLE_ARCHIVE as error:
            raise ValueError(
                f"Weight file {path} is empty, cut short or damaged: {type(error).__name__}: {error}."
            ) from error
    return NetworkWeights(width, depth, arrays)


def fold_layer_norms(weights: NetworkWeights) -> dict[str, np.ndarray]:
    """Return the parameters in float64 with every LayerNorm that feeds a linear layer reduced to its normalisation.

    A LayerNorm computes ``gamma * n(x) + beta``, where ``n`` shifts and scales to zero mean and unit variance. A
    linear layer ``W, b`` behind it then equals ``W diag(gamma)`` and ``b + W beta`` applied to ``n(x)``. This holds
    for ``norm2`` of each block, which feeds ``mlp.0``, and for ``output_norm``, which feeds the first layer of both
    heads. The entries of those norms are removed from the result and the layers behind them replaced. ``norm1``
    feeds the neighbour mean and stays as it is, as do all other arrays.
    """
    folded = {name: array.astype(np.float64) for name, array in weights.arrays.items()}

    def fold(norm: str, layers: tuple[str, ...]) -> None:
        gamma = folded.pop(f"{norm}.weight")
        beta = folded.pop(f"{norm}.bias")
        for layer in layers:
            weight = folded[f"{layer}.weight"]
            folded[f"{layer}.bias"] = folded[f"{layer}.bias"] + weight @ beta
            folded[f"{layer}.weight"] = weight * gamma

    for block in range(weights.depth):
        fold(f"blocks.{block}.norm2", (f"blocks.{block}.mlp.0",))
    fold("output_norm", ("direction_head.0", "scale_head.0"))
    return folded
