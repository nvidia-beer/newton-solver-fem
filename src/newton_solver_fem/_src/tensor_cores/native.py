# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# The padding and single rounding in float16 are adapted from NeDO (https://github.com/zhojyu/nedo), Apache-2.0.
"""Native CUDA code on tensor cores inside a Warp module: where it runs, its source, its loading and its weights.

A network is declared as steps in Python, and ``stage.py`` uses this file for it: it writes the native code of
a stage from the pieces of ``tensor_cores.cuh``, places it in a Warp module of its own with
:func:`cuda_preamble`, loads it with :func:`load_kernels` and packs its weights with :func:`float16`,
:func:`weight_records` and :func:`column_records`. Native code of one's own on top of the header, for what no
step offers, goes the same way, called through ``wp.func_native`` inside ``#ifdef TENSOR_CORES_AVAILABLE``;
only ``tests/test_tensor_cores.py`` does that, for the pieces of the header.

What this relies on beyond the Warp language, all as found in Warp 1.17.0 and 1.20.0:

* ``wp.ModuleBuildOptions(extra_cuda_preamble=...)`` in the module option ``"extra_build_options"``, which Warp
  marks experimental. It places the source behind Warp's own headers in the CUDA source of the Warp module. The
  text is part of the options that Warp hashes into the name of the compiled module, so an edit of a native file
  is compiled anew in the next process and never taken from the kernel cache.
* ``wp.func_native``: the snippet is the body of a C++ function whose parameters have the Python names; an array
  arrives as ``wp::array_t<T>`` with the member ``data`` pointing at its first element and the member ``shape``
  holding its dimensions, and a ``wp.vec3`` is three consecutive floats.
* The names ``wp::half`` with its member ``u``, ``wp::float_to_half`` and ``wp::half_to_float`` of Warp's headers.
* NVRTC, with which Warp compiles CUDA code, accepting inline PTX and defining ``__CUDA_ARCH__``.
* The thread index of a one-dimensional launch being ``threadIdx.x`` modulo the block size given as
  ``block_dim``. Consecutive indices then share warps and blocks, which the shuffles and the shared memory of the
  native code need. The dimension of every launch is a multiple of 32, and of the block size where the threads
  of a block exchange data.
* The macro ``WP_TILE_BLOCK_DIM`` of the code Warp writes for a kernel: the block size of its launch, with which
  ``warp_sum`` and ``warp_max`` of ``stage.py`` refuse one that splits a warp.
* ``Device.get_cuda_compile_arch()``, documented for Warp's own use: the architecture Warp compiles for, which
  can lie below that of the device. The instruction needs sm_80 or newer; :func:`load_kernels` checks that the
  compiled code agrees.

What was run: every figure and test of this code comes from one device, an NVIDIA GB10 (sm_121). That the
instruction assembles for a target of sm_80 and is refused for sm_75 was checked on that device with
``wp.config.ptx_target_arch``; no older GPU ran it. Warp follows that setting only where it writes PTX: where
its CUDA toolkit is newer than the driver, as with Warp 1.20.0 on that machine, it compiles for the device
itself unless ``wp.config.cuda_output = "ptx"`` is set as well.
"""

from collections.abc import Mapping
from pathlib import Path

import numpy as np
import warp as wp

MINIMUM_ARCHITECTURE = 80
"""Oldest CUDA architecture with the matrix instruction of the native code: sm_80."""


def is_available(device) -> bool:
    """Whether the native code can run on ``device``: a CUDA device for which Warp compiles sm_80 or newer."""
    device = wp.get_device(device)
    return device.is_cuda and device.get_cuda_compile_arch() >= MINIMUM_ARCHITECTURE


def cuda_preamble(constants: Mapping[str, str], source: str) -> str:
    """The CUDA source of a Warp module that uses tensor cores, for ``wp.ModuleBuildOptions(extra_cuda_preamble=...)``.

    It holds one ``#define`` line per entry of ``constants``, name and value as given, then ``tensor_cores.cuh``,
    then ``source``: the native code of the caller, which may use the constants and the header.
    """
    defines = "".join(f"#define {name} {value}\n" for name, value in constants.items())
    header = Path(__file__).with_name("tensor_cores.cuh").read_text(encoding="utf-8")
    return defines + header + source


# The snippet is empty where the native file is: on the CPU and for CUDA targets older than sm_80.
@wp.func_native(
    """
#ifdef TENSOR_CORES_AVAILABLE
    architecture.data[0] = tensor_cores::compiled_architecture();
#endif
"""
)
def compiled_architecture(architecture: wp.array[wp.int32]):
    """Write to ``architecture[0]`` the CUDA architecture the calling Warp module was compiled for, 800 for sm_80.

    A Warp function for the reporter kernel that :func:`load_kernels` launches. Where the native code is empty
    it writes nothing.
    """


def load_kernels(reporter, device, block_dims=(256,)) -> None:
    """Compile and load the Warp module of ``reporter`` on ``device`` and check that it holds the instruction.

    ``reporter`` is a kernel of the module that takes one ``wp.array[wp.int32]`` and passes it to
    :func:`compiled_architecture`; the module is loaded for every block size of ``block_dims`` that its kernels
    are launched with.

    Raises ``RuntimeError`` if Warp cannot build or load the native code, and if the code was compiled for an
    architecture without the instruction, in which case the kernels would do nothing.
    """
    device = wp.get_device(device)
    relies = (
        f"This code relies on experimental and internal features of Warp as found in 1.17.0 and 1.20.0, this is "
        f"{wp.__version__}; see the docstring of {__name__}."
    )
    try:
        for block_dim in block_dims:
            wp.load_module(reporter.module, device=device, block_dim=block_dim)
    except Exception as error:
        raise RuntimeError(f"The tensor-core kernels did not compile or load on {device}: {error} {relies}") from error
    architecture = wp.zeros(1, dtype=wp.int32, device=device)
    wp.launch(reporter, 1, [architecture], device=device, block_dim=block_dims[-1])
    compiled = int(architecture.numpy()[0])
    if compiled < 10 * MINIMUM_ARCHITECTURE:
        target = f"Warp {device.get_cuda_compile_arch()}0" if device.is_cuda else "and it is no CUDA device"
        raise RuntimeError(
            f"The tensor-core kernels were compiled without their matrix instruction on {device}: the native code "
            f"reports architecture {compiled}, {target}. {relies}"
        )


def float16(matrix: np.ndarray, rows: int, columns: int) -> np.ndarray:
    """Zero-pad the float64 ``matrix`` (outputs, inputs) to (rows, columns) and round it once to float16.

    Raises ``OverflowError``, without a text, when an entry is not finite or too large for float16, whose largest
    finite value is 65504: stored as infinity or NaN it would turn the outputs into NaN. The caller refuses the
    parameter by its name.
    """
    padded = np.zeros((rows, columns), dtype=np.float64)
    padded[: matrix.shape[0], : matrix.shape[1]] = matrix
    with np.errstate(over="ignore"):
        rounded = padded.astype(np.float16)
    if not np.isfinite(rounded).all():
        raise OverflowError
    return rounded


def _check_even(output_fragments: int) -> None:
    """``ValueError`` for an odd number of fragments, whose last one the native code would leave out."""
    if output_fragments % 2:
        raise ValueError(
            f"output_fragments must be even, got {output_fragments}: the native code takes the fragments of 8 "
            f"outputs in pairs, so sizes are padded to multiples of 16."
        )


def weight_records(
    weights: np.ndarray, input_steps: int, output_fragments: int, first_input: int = 0, first_output: int = 0
) -> np.ndarray:
    """Right operands of the products of one layer in multiplication order, uint32 of shape (records, 32, 4).

    ``weights`` is float16 of shape (outputs, inputs) and holds the ``8 output_fragments`` outputs from
    ``first_output`` on and the ``16 input_steps`` inputs from ``first_input`` on, as :func:`float16` pads it.
    Product ``(k, n)`` multiplies the inputs ``first_input + 16 k`` to ``+ 15`` into the outputs ``first_output +
    8 n`` to ``+ 7``. Lane ``l = 4 g + t`` passes it two words: of output ``first_output + 8 n + g`` the inputs
    ``first_input + 16 k + 2 t``, ``+ 1`` and the inputs ``first_input + 16 k + 8 + 2 t``, ``+ 1``. Record ``k *
    output_fragments / 2 + j`` of a lane holds the two words of product ``(k, 2 j)`` and the two of product ``(k,
    2 j + 1)``; ``output_fragments`` is even, or ``ValueError`` is raised.
    """
    _check_even(output_fragments)
    words = np.ascontiguousarray(weights).view(np.uint32)
    k = np.arange(input_steps)[:, None, None]
    n = np.arange(output_fragments)[None, :, None]
    lane = np.arange(32)[None, None, :]
    g, t = lane >> 2, lane & 3
    row = first_output + 8 * n + g + 0 * k
    word = (first_input + 16 * k + 2 * t) // 2 + 0 * n
    pairs = np.stack((words[row, word], words[row, word + 4]), axis=-1)
    pairs = pairs.reshape(input_steps, output_fragments // 2, 2, 32, 2).transpose(0, 1, 3, 2, 4)
    return pairs.reshape(input_steps * (output_fragments // 2), 32, 4)


def column_records(values: np.ndarray, output_fragments: int) -> np.ndarray:
    """One float per column as records, float32 of shape (output_fragments / 2, 4, 4).

    Record ``j`` of lane position ``t`` holds the columns ``16 j + 2 t``, ``+ 1``, ``+ 8`` and ``+ 9``: the share
    of a lane in the output fragments ``2 j`` and ``2 j + 1``. ``values`` is zero-padded to ``8 output_fragments``
    columns; ``output_fragments`` is even, or ``ValueError`` is raised.
    """
    _check_even(output_fragments)
    padded = np.zeros(8 * output_fragments, dtype=np.float32)
    padded[: len(values)] = values
    column = 16 * np.arange(output_fragments // 2)[:, None] + 2 * np.arange(4)[None, :]
    return np.stack((padded[column], padded[column + 1], padded[column + 8], padded[column + 9]), axis=-1)
