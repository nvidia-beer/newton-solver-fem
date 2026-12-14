# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# Computing a wide layer in chunks of units that are multiplied into the next layer at once is adapted from NeDO
# (https://github.com/zhojyu/nedo), Apache-2.0.
"""A network on tensor cores declared as steps in Python: every stage is one fused kernel written from its steps.

A stage is one launch. It carries one value ``x`` per row through its steps, with float16 weights and float32
sums, and never leaves the registers of a warp between two steps. The steps are tuples::

    ("input", columns)                 x = the row of the float32 array ``inputs`` of shape (rows, columns)
    ("lanes", columns)                 x = what the Warp kernel that calls the stage computed; see ``run_lanes``
    ("neighbour_mean", slot, columns)  x = mean of the rows of ``slot`` that the list of the row names
    ("linear", name)                   x = W x + b, with ``name.weight`` (outputs, inputs) and ``name.bias``
    ("silu",) ("gelu",) ("relu",) ("tanh",)   x = the function of x; a bare string names it as well
    ("layer_norm",)                    x = (x - mean) / sqrt(variance + epsilon) over the columns of the row
    ("layer_norm", name)               the same, times ``name.weight`` plus ``name.bias`` per column
    ("keep",)                          remembers x as it is, in float32
    ("add",)                           x = x + the remembered value
    ("add", slot)                      x = x + the row as an earlier stage stored it in ``slot``
    ("store", slot)                    writes x, rounded to float16, to ``slot`` for a later stage; x stays as it is
    ("pool",)                          adds x to the sum over all rows, which ``pooled_mean`` reads
    ("clear_pool", columns)            sets the ``columns`` sums of a later stage's ``"pool"`` to zero; x stays as it is
    ("output", columns)                writes the first columns of x to the float32 array ``outputs``

The parameters are a mapping of names to NumPy arrays, named like the state of a torch module. A stage begins
with one of the first three steps, holds at least one ``"linear"`` and ends with ``"store"``, ``"pool"`` or
``"output"``, the steps that leave it. For example, per row ``y = h + LayerNorm(W2 gelu(W1 h + b1) + b2)`` with
``h = W0 x + b0``::

    steps = (
        ("input", 12),
        ("linear", "embed"),            # parameters["embed.weight"] has the shape (32, 12)
        ("keep",),
        ("linear", "hidden"),           # (48, 32)
        ("gelu",),
        ("linear", "back"),             # (32, 48)
        ("layer_norm", "norm"),         # parameters["norm.weight"] and ["norm.bias"] have the shape (32,)
        ("add",),
        ("output", 32),
    )
    stage = Stage(steps, parameters, device="cuda:0")   # compiles; before a recording
    stage.bind(rows, inputs=x, outputs=y)               # float32 arrays of the shapes (rows, 12) and (rows, 32)
    stage.launch()                                      # one launch; can be recorded in a graph and replayed

What needs all rows at once passes through memory between two stages: rows that read other rows
(``"store"`` in one stage, ``"neighbour_mean"`` or ``"add"`` with the slot in a later one) and the mean over all
rows (``"pool"``, read by Warp code through :func:`pooled_mean`). A network whose rows read their neighbours once
is two stages. What is no layer per row stays with the network that needs it, as ordinary Warp kernels.

A ``"pool"`` adds to its sums and never clears them: sums that are not cleared hold the rows of the launches
before as well. A stage launched earlier in the evaluation sets them to zero with the step ``"clear_pool"``,
which costs no launch; a network of one stage calls ``pool.zero_()`` before every launch, and a graph records
that with the launch.

How the steps become a kernel. :func:`native_source` writes the CUDA function ``tensor_cores::stage`` as one call
per step of the pieces in ``tensor_cores.cuh``; the weights go, in the order of the steps, into one stream of
records per lane, the biases, gains and offsets into one table per lane position. C++ needs the sizes when it
compiles, so every stage is a Warp module of its own, named after its source; stages of the same steps and
shapes share it.

Limits. A ``"layer_norm"`` needs a number of columns that is a multiple of 16, the rows of a slot one that is a
multiple of 32, and all slots of a stage hold rows of one size. A layer of more than ``MAX_WIDTH`` units does not
fit the registers of a warp: it has to stand between two ``"linear"`` steps with only an activation between
them, and its units are then computed ``CHUNK`` at a time, each chunk multiplied into the next layer at once,
which gives the bits of the whole layer. A ``"pool"`` stands right behind a ``"layer_norm"`` without a name: its
sums are 64-bit integers in units of 2^-32, which hold neither a NaN nor a sum of 2^31 or more, and only a
normalised row is known to be at most ``sqrt(columns)`` in size and NaN in every column once it held a NaN or an
infinity. The sum of a column over all rows is then at most ``rows * sqrt(columns)``, and :meth:`Stage.bind`
refuses a number of rows for which that reaches 2^31. There is no gradient.

Order of an addition. An ``"add"`` right behind a ``"linear"`` is taken before the products of that layer: its
sums start from the bias plus the added value. Added behind the products the sum would be as correct and round
differently. ``tests/test_tensor_core_stages.py`` holds a case in which the two orders differ, and
``tests/test_neural_soft_tensor_core.py`` holds digests of what the two stages of the neural soft optimizer give
in this order.
"""

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
import warp as wp

from .native import (
    MINIMUM_ARCHITECTURE,
    column_records,
    compiled_architecture,
    cuda_preamble,
    float16,
    is_available,
    load_kernels,
    weight_records,
)

ACTIVATIONS = ("silu", "gelu", "relu", "tanh")
"""Names of the activation steps."""

STEPS = {
    "input": (1,),
    "lanes": (1,),
    "neighbour_mean": (2,),
    "linear": (1,),
    **dict.fromkeys(ACTIVATIONS, (0,)),
    "layer_norm": (0, 1),
    "keep": (0,),
    "add": (0, 1),
    "store": (1,),
    "pool": (0,),
    "clear_pool": (1,),
    "output": (1,),
}
"""Every kind of step with the numbers of arguments it takes."""

FIRST_STEPS = ("input", "lanes", "neighbour_mean")
"""The steps a stage begins with, and only begins with."""

SLOT_READERS = ("neighbour_mean", "add")
"""The steps that read a slot, which they name by their first argument; an ``"add"`` without one reads none."""

LEAVING_STEPS = ("output", "store", "pool")
"""The steps through which something leaves a stage; the last step is one of them."""

MAX_WIDTH = 256
"""Largest number of units of a layer whose sums a warp keeps in its registers; a wider layer goes in chunks.

The bound was measured on an NVIDIA GB10 with layers that were kept whole in registers, before wider layers were
computed in chunks: up to 256 units the time per matrix instruction did not rise, above it did. "Networks on
tensor cores" in docs/method.md gives the numbers."""

CHUNK = 64
"""Units of a wider layer that are computed at a time."""

MAX_ROWS = 2**30 - 16
"""Largest number of rows of one launch: two threads per row, rounded up to whole warps, stay below 2^31."""

POOL_SHARDS = 16
"""Copies of the sum over all rows that the warps spread their atomic additions over; the kernel is given it."""

POOL_UNIT = 2.0**-32
"""What one integer of the sum over all rows is worth; the kernel is given its reciprocal."""

LAYER_NORM_EPSILON = 1.0e-5
"""Variance offset of a ``"layer_norm"`` step unless the stage is given another."""


@wp.struct
class StageArrays:
    """The arrays of one stage as its kernel takes them; :meth:`Stage.bind` sets them."""

    inputs: wp.array2d[wp.float32]
    """Step ``"input"``: shape (rows, columns)."""
    weights: wp.array[wp.uint32]
    """The stream of weight records, made by :class:`Stage`."""
    biases: wp.array[wp.float32]
    """The table of column records, made by :class:`Stage`."""
    stored: wp.array2d[wp.uint32]
    """Steps ``"store"``, ``"add"`` with a slot and ``"neighbour_mean"``: see :func:`stored_rows`."""
    neighbours: wp.array[wp.int32]
    """Step ``"neighbour_mean"``: see :func:`neighbour_lists`, like the next three."""
    trips: wp.array[wp.int32]
    inverse_degree: wp.array[wp.float32]
    slots: int
    pool: wp.array[wp.int64]
    """Step ``"pool"``: see :func:`pool_sums`."""
    outputs: wp.array2d[wp.float32]
    """Step ``"output"``: shape (rows, columns)."""
    rows: int
    """Number of rows; one warp of 32 threads owns 16 of them."""


vec8 = wp.types.vector(length=8, dtype=wp.float32)
"""The share of a lane in a ``"lanes"`` step: value ``i`` is column ``lane_column(tid, i)`` of row ``lane_row(tid, i)``.

A value whose column is not one of the step's, or whose row lies past the last row, is zero or any other number
within the float16 range: it reaches no output and no sum. A NaN, an infinity or a larger number in such a
column makes its row NaN, and in such a row every mean of a ``"pool"``."""


@wp.func
def lane_row(tid: int, i: int):
    """Row whose value ``i`` of a ``"lanes"`` step thread ``tid`` computes; it can lie past the last row."""
    return 16 * (tid >> 5) + ((tid & 31) >> 2) + 8 * ((i >> 1) & 1)


@wp.func
def lane_column(tid: int, i: int):
    """Column whose value ``i`` of a ``"lanes"`` step thread ``tid`` computes, 0 to 15."""
    return 8 * (i >> 2) + 2 * (tid & 3) + (i & 1)


_WARP_REDUCTION = """
#ifdef __CUDA_ARCH__
    static_assert(WP_TILE_BLOCK_DIM % 32 == 0,
        "A reduction over the 32 lanes of a warp needs a block size that is a multiple of 32.");
    for (int mask = 16; mask > 0; mask >>= 1)
    {
        const float other = __shfl_xor_sync(0xffffffffu, value, mask);
        value = COMBINED;
    }
#endif
    return value;
"""


@wp.func_native(_WARP_REDUCTION.replace("COMBINED", "value + other"))
def warp_sum(value: float) -> float:
    """Sum of ``value`` over the 32 lanes of the warp of the calling thread: the same bits in every lane and run.

    For a number that every thread of a launch needs and that is a sum over a few terms, such as a norm of the
    inputs in the kernel of a ``"lanes"`` stage: lane ``tid & 31`` takes every 32nd term and the warp adds what
    its lanes hold, without atomic additions and with nothing to clear. In five rounds every lane ``l`` adds what
    lane ``l ^ 16`` holds to what it holds itself, then lane ``l ^ 8``, ``l ^ 4``, ``l ^ 2`` and ``l ^ 1``::

        def normalised(x: wp.array2d[float], squares: wp.array[float], arrays: StageArrays):
            tid = wp.tid()
            total = float(0.0)
            for i in range(tid & 31, squares.shape[0], 32):
                total += squares[i]
            norm = wp.sqrt(warp_sum(total))  # the root of the sum of all squares, in every thread
            ...

    The launch has to consist of whole warps, as that of a stage does: a number of threads and a block size that
    are multiples of 32. Only the block size is checked, when the kernel is compiled: a number of threads that is
    no multiple of 32, and a lane that does not reach the call, are the caller's error and can give other numbers
    without a message. On the CPU, where a launch has no warps, the result is ``value``.
    """


@wp.func_native(_WARP_REDUCTION.replace("COMBINED", "fmaxf(value, other)"))
def warp_max(value: float) -> float:
    """Largest ``value`` over the 32 lanes of the warp, taken like :func:`warp_sum`; NaN only if every value is."""


@wp.func
def pooled_mean(pool: wp.array[wp.int64], column: int, rows: int):
    """Mean of ``column`` over the ``rows`` rows that a ``"pool"`` step added, at most ``sqrt(columns)`` in size.

    NaN if a row held a NaN or an infinity, which the last entry of ``pool`` counts. The copies of the sum are
    added in their order, so the mean repeats bit for bit. Their total is one 64-bit integer of 2^-32, which holds
    a sum below 2^31: :meth:`Stage.bind` refuses the rows of a launch whose sum could reach that. The mean is the
    one of the launches since the sums were last set to zero.
    """
    columns = (pool.shape[0] - 1) / POOL_SHARDS
    total = wp.int64(0)
    for shard in range(POOL_SHARDS):
        total += pool[shard * columns + column]
    mean = wp.float32(total) * POOL_UNIT / wp.float32(rows)
    return wp.where(pool[pool.shape[0] - 1] != wp.int64(0), wp.nan, mean)


# The snippets are empty where the native code is: on the CPU and for CUDA targets older than sm_80.
_CALL = """
#ifdef TENSOR_CORES_AVAILABLE
    tensor_cores::stage({inputs}, (const uint4*)a.weights.data, (const float4*)a.biases.data, a.stored.data,
        a.neighbours.data, a.trips.data, a.inverse_degree.data, a.slots, (tensor_cores::u64*)a.pool.data,
        a.outputs.data, a.rows, tid);
#endif
"""


@wp.func_native(_CALL.format(inputs="a.inputs.data"))
def run(a: StageArrays, tid: int):
    """The stage of the calling Warp module for thread ``tid``."""


@wp.func_native(_CALL.format(inputs="values.c"))
def run_lanes(values: vec8, a: StageArrays, tid: int):
    """The stage of the calling Warp module, which begins with ``"lanes"``, on the values of thread ``tid``.

    A network computes the inputs of such a stage in a Warp kernel of its own, whose last statement is this
    call, and gives the body of that kernel, an undecorated function with Warp annotations, to :class:`Stage`
    as ``kernel``. Every thread of it has to reach the call: the products wait for all 32 lanes of a warp. What
    the kernel leaves in the values of columns the step does not have and of rows past the last is zero or
    another number within the float16 range; see :data:`vec8`.
    """


def run_stage(arrays: StageArrays):
    """Body of the kernel of a stage that does not begin with ``"lanes"``."""
    run(arrays, wp.tid())


def _report(architecture: wp.array[wp.int32]):
    compiled_architecture(architecture)


def _padded(size: int) -> int:
    return 16 * -(-size // 16)


@dataclass
class _Written:
    """What :func:`_write` makes of the steps of a stage."""

    described: str
    """The steps in one line."""
    lines: list[str]
    """The body of the native function."""
    needs: dict
    """The arrays the steps name: ``inputs``, ``lanes`` and ``outputs`` with their columns, ``pool`` with its
    padded columns, ``stored`` with the number of slots and the columns of a row, ``neighbours``."""
    stream: list[np.ndarray] = field(default_factory=list)
    """The weight records in the order the function reads them, if parameters were given."""
    table: list[np.ndarray] = field(default_factory=list)
    """The column records in that order."""


def _checked_steps(steps) -> list[tuple]:
    """The steps as tuples; ``ValueError`` for what is no step of ``STEPS`` with a number of arguments it takes."""
    checked = []
    for step in steps:
        step = (step,) if isinstance(step, str) else step
        if not isinstance(step, (tuple, list)) or not step or not isinstance(step[0], str) or step[0] not in STEPS:
            known = ", ".join(f'"{kind}"' for kind in STEPS)
            raise ValueError(f"A stage has no step {step!r}: a step is a tuple that begins with one of {known}.")
        if len(step) - 1 not in STEPS[step[0]]:
            takes = " or ".join(map(str, STEPS[step[0]]))
            raise ValueError(f'The step "{step[0]}" takes {takes} argument(s) behind its name, got {tuple(step)!r}.')
        checked.append(tuple(step))
    return checked


def _whole(value, what: str) -> int:
    """``value`` as an ``int``; ``ValueError`` for what is no whole number, such as 12.7."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{what} is a whole number, got {value!r}.")
    return int(value)


def _write(steps, shapes, parameters, block_dim: int, epsilon: float, guard: bool) -> _Written:
    """The native function of ``steps`` and, if ``parameters`` are given, its records."""
    steps = _checked_steps(steps)
    lines, stream, table = [], [], []
    count = {"w": 0, "b": 0}
    needs = {}
    staging = 0
    stored_slots, read_slots = set(), set()
    value, columns, kept = None, 0, None

    def shape(name: str) -> tuple[int, ...]:
        if name not in shapes:
            raise ValueError(f"A step names the parameter {name!r}, which is not among those given.")
        return tuple(shapes[name])

    def layer(name) -> tuple[int, int]:
        """Outputs and inputs of the layer ``name``, whose weight has these two dimensions."""
        weight = shape(f"{name}.weight")
        if len(weight) != 2 or 0 in weight:
            raise ValueError(
                f"The weight of the layer {name!r} needs the shape (outputs, inputs) with at least one of each, "
                f"got {weight}."
            )
        return weight

    def rounded(name: str, outputs: int, inputs: int):
        """The weight ``name`` zero-padded and in float16, or nothing where only the source is written."""
        if parameters is None:
            return None
        try:
            return float16(np.asarray(parameters[name], dtype=np.float64), outputs, inputs)
        except OverflowError:
            error = OverflowError(
                f"The weight {name!r} has an entry that is not finite or lies beyond the float16 range, whose "
                f"largest finite value is 65504."
            )
            error.parameter = name
            raise error from None

    def pack(weights, steps_in: int, fragments: int, **first) -> None:
        if weights is not None:
            stream.append(weight_records(weights, steps_in, fragments, **first))
        count["w"] += steps_in * fragments // 2

    def columnwise(name: str, fragments: int, first: int = 0) -> int:
        """Append the per-column values ``name[first : first + 8 * fragments]``; return their place in the table."""
        place = count["b"]
        if parameters is not None:
            with np.errstate(over="ignore"):
                values = np.asarray(parameters[name], dtype=np.float64).ravel().astype(np.float32)
            if not np.isfinite(values).all():
                raise ValueError(
                    f"The parameter {name!r} has an entry that is not finite in float32, in which the kernel adds it."
                )
            table.append(column_records(values[first : first + 8 * fragments], fragments))
        count["b"] += fragments // 2
        return place

    def slot(index, width: int) -> str:
        if not isinstance(index, (int, np.integer)) or index < 0:
            raise ValueError(f"A slot is named by a number from zero on, got {index!r}.")
        if width % 32:
            raise ValueError(f"The rows of a slot need a number of columns that is a multiple of 32, got {width}.")
        slots, columns_of_row = needs.get("stored", (0, width))
        if columns_of_row != width:
            raise ValueError(f"The slots of a stage hold rows of one size, got {columns_of_row} and {width} columns.")
        needs["stored"] = (max(slots, int(index) + 1), width)
        return f"stored + {int(index)} * slot_words"

    def operand() -> tuple[str, int]:
        """The value as the left operand of a product: its name and its steps of 16 columns."""
        fragments = _padded(columns) // 8
        name = f"x{len(lines)}"
        if guard:
            lines.append(f"float16_or_nan<{4 * fragments}>({value});")
        lines.append(f"u32 {name}[{2 * fragments}];")
        lines.append(f"to_operand<{fragments // 2}>({name}, {value});")
        return name, fragments // 2

    def added(target: str, step) -> None:
        """``target``, a value of the current ``columns``, plus what ``step`` names: the kept value or a slot."""
        fragments = _padded(columns) // 8
        if len(step) == 1:
            if kept is None or kept[1] != columns:
                found = "there is none" if kept is None else f"the kept value has {kept[1]}"
                raise ValueError(
                    f'An "add" needs a "keep" before it of as many columns as it is added to, here {columns}; {found}.'
                )
            lines.append(f"add<{4 * fragments}>({target}, {kept[0]});")
        else:
            read_slots.add(step[1])
            lines.append(f"add_rows<{fragments}>({target}, {slot(step[1], columns)}, tid);")

    index = 0
    while index < len(steps):
        kind, *arguments = steps[index]
        index += 1
        if index == 1:
            if kind not in FIRST_STEPS:
                raise ValueError(f'A stage begins with "input", "lanes" or "neighbour_mean", got {kind!r}.')
            columns = _whole(arguments[-1], f'The number of columns of "{kind}"')
            if columns < 1:
                raise ValueError(f"The first step of a stage needs at least one column, got {columns}.")
            value = "v0"
            if kind == "input":
                fragments = _padded(columns) // 8
                needs["inputs"] = columns
                lines.append(f"float v0[{4 * fragments}];")
                lines.append(f"load_input<{fragments}>(v0, inputs, {columns}, rows, tid);")
            elif kind == "lanes":
                if columns > 16:
                    raise ValueError(f'A "lanes" step hands over at most 16 columns, got {columns}.')
                needs["lanes"] = columns
                lines += ["float v0[8];", "copy<8>(v0, inputs);"]
            elif kind == "neighbour_mean":
                read_slots.add(arguments[0])
                needs["neighbours"] = True
                place = slot(arguments[0], columns)
                lines.append(f"float v0[{columns // 2}];")
                lines.append(
                    f"neighbour_mean<{columns // 8}>(v0, {place}, neighbours, trips, inverse_degree, slots, tid);"
                )
            else:
                raise ValueError(f'The tensor-core kernels have no code for a stage that begins with "{kind}".')
            continue
        fragments = _padded(columns) // 8
        if kind == "linear":
            name = arguments[0]
            outputs, inputs = layer(name)
            if inputs != columns or shape(f"{name}.bias") != (outputs,):
                raise ValueError(
                    f"The layer {name!r} takes {inputs} columns and has a bias of shape {shape(f'{name}.bias')}; "
                    f"it is given {columns} columns and needs a bias of shape ({outputs},)."
                )
            wide = outputs > MAX_WIDTH
            if wide:
                # The units of this layer, CHUNK at a time, straight into the layer behind its activation.
                behind = steps[index : index + 2]
                if len(behind) < 2 or behind[0][0] not in ACTIVATIONS or behind[1][0] != "linear":
                    raise ValueError(
                        f"The layer {name!r} has {outputs} units, more than the {MAX_WIDTH} a warp keeps in its "
                        'registers: it needs an activation and a "linear" step behind it.'
                    )
                activation, second = behind[0][0], behind[1][1]
                index += 2
                units, wide_units = -(-outputs // CHUNK) * CHUNK, outputs
                outputs, inputs = layer(second)
                if inputs != wide_units or outputs > MAX_WIDTH:
                    raise ValueError(
                        f"The layer {second!r} does not take the units of {name!r} into {MAX_WIDTH} columns."
                    )
                if shape(f"{second}.bias") != (outputs,):
                    raise ValueError(f"The layer {second!r} needs a bias of shape ({outputs},).")
            x, steps_in = operand()
            target, out = f"v{len(lines)}", _padded(outputs) // 8
            bias = columnwise(f"{second if wide else name}.bias", out)
            lines.append(f"float {target}[{4 * out}];")
            lines.append(f"load_bias<{out}>({target}, b + {4 * bias});")
            if index < len(steps) and steps[index][0] == "add":
                # An addition right behind a layer starts its sums; see "Order of an addition" in the docstring.
                columns = outputs
                added(target, steps[index])
                index += 1
            if wide:
                into, out_of = (
                    rounded(f"{name}.weight", units, 16 * steps_in),
                    rounded(f"{second}.weight", 8 * out, units),
                )
                records_into, records_out = steps_in * (CHUNK // 8) // 2, (CHUNK // 16) * out // 2
                first_weight, first_bias = count["w"], count["b"]
                for first in range(0, units, CHUNK):
                    pack(into, steps_in, CHUNK // 8, first_output=first)
                    pack(out_of, CHUNK // 16, out, first_input=first)
                    columnwise(f"{name}.bias", CHUNK // 8, first)
                lines += [
                    f"for (int chunk = 0; chunk < {units // CHUNK}; ++chunk) {{",
                    f"    const uint4* c = w + {32 * first_weight} + {32 * (records_into + records_out)} * chunk;",
                    f"    float a[{CHUNK // 2}];",
                    f"    load_bias<{CHUNK // 8}>(a, b + {4 * first_bias} + {4 * (CHUNK // 8) // 2} * chunk);",
                    f"    linear<{steps_in}, {CHUNK // 8}>(a, {x}, c);",
                    f"    activate<{activation.upper()}, {CHUNK // 2}>(a);",
                    *([f"    float16_or_nan<{CHUNK // 2}>(a);"] if guard else []),
                    f"    u32 units[{CHUNK // 4}];",
                    f"    to_operand<{CHUNK // 16}>(units, a);",
                    f"    linear<{CHUNK // 16}, {out}>({target}, units, c + {32 * records_into});",
                    "}",
                ]
            else:
                lines.append(f"linear<{steps_in}, {out}>({target}, {x}, w + {32 * count['w']});")
                pack(rounded(f"{name}.weight", 8 * out, 16 * steps_in), steps_in, out)
            value, columns = target, outputs
        elif kind in ACTIVATIONS:
            lines.append(f"activate<{kind.upper()}, {4 * fragments}>({value});")
        elif kind == "layer_norm":
            if columns % 16:
                raise ValueError(f'A "layer_norm" needs a number of columns that is a multiple of 16, got {columns}.')
            lines.append(f"layer_norm<{fragments}>({value}, {epsilon:.9e}f);")
            if arguments:
                if shape(f"{arguments[0]}.weight") != (columns,) or shape(f"{arguments[0]}.bias") != (columns,):
                    raise ValueError(f"The gain and the offset of {arguments[0]!r} need the shape ({columns},).")
                gain = columnwise(f"{arguments[0]}.weight", fragments)
                offset = columnwise(f"{arguments[0]}.bias", fragments)
                lines.append(f"affine<{fragments}>({value}, b + {4 * gain}, b + {4 * offset});")
        elif kind == "keep":
            kept = (f"k{len(lines)}", columns)
            lines.append(f"float {kept[0]}[{4 * fragments}];")
            lines.append(f"copy<{4 * fragments}>({kept[0]}, {value});")
        elif kind == "add":
            added(value, steps[index - 1])
        elif kind == "store":
            stored_slots.add(arguments[0])
            place = slot(arguments[0], columns)
            rounded_value = value
            if guard:
                # The guard works on a copy: the value itself goes on as it is.
                rounded_value = f"s{len(lines)}"
                lines.append(f"float {rounded_value}[{4 * fragments}];")
                lines.append(f"copy<{4 * fragments}>({rounded_value}, {value});")
                lines.append(f"float16_or_nan<{4 * fragments}>({rounded_value});")
            staging = max(staging, 16 * fragments)
            lines.append(f"store_sums<{fragments}>({place}, staging_of_warp, {rounded_value}, tid);")
        elif kind in ("pool", "clear_pool") and "pool" in needs:
            raise ValueError('A stage adds to one sum over all rows or clears it, got a second "pool" or "clear_pool".')
        elif kind == "pool":
            if steps[index - 2] != ("layer_norm",):
                raise ValueError(
                    'A "pool" needs a "layer_norm" without a name right before it: its integer sums hold neither a '
                    "NaN nor a value of 2^31 or more, and only a normalised row is bounded and NaN in every column "
                    "once it held a NaN or an infinity."
                )
            needs["pool"] = 8 * fragments
            lines.append(f"pool_rows<{fragments}, {POOL_SHARDS}>({value}, pool, {1.0 / POOL_UNIT:.1f}f, rows, tid);")
        elif kind == "clear_pool":
            cleared = _whole(arguments[0], 'The number of columns of "clear_pool"')
            if cleared < 1:
                raise ValueError(f'A "clear_pool" names the columns of the "pool" it clears, 1 or more, got {cleared}.')
            needs["pool"] = _padded(cleared)
            lines.append(f"clear_pool<{needs['pool'] * POOL_SHARDS + 1}>(pool, rows, tid);")
        elif kind == "output":
            first = _whole(arguments[0], 'The number of columns of "output"')
            if "outputs" in needs or not 1 <= first <= columns:
                raise ValueError(f'A stage has one "output" step, of 1 to {columns} columns here, got {first}.')
            needs["outputs"] = first
            lines.append(f"store_output<{fragments}>(outputs, {first}, rows, tid, {value});")
        elif kind in FIRST_STEPS:
            raise ValueError(f'The step "{kind}" can only be the first of a stage.')
        else:
            raise ValueError(f'The tensor-core kernels have no code for the step "{kind}".')
    if value is None or count["w"] == 0:
        raise ValueError("A stage needs a first step and at least one linear layer.")
    if steps[-1][0] not in LEAVING_STEPS:
        raise ValueError(
            'A stage ends with a step that leaves it, "output", "store" or "pool": what stands behind the last of '
            f"them is computed and never used, here {steps[-1]!r}."
        )
    if stored_slots & read_slots:
        raise ValueError(f"A stage cannot store to the slots it reads, {sorted(stored_slots & read_slots)}.")
    head = ["const uint4* w = stream + (tid & 31);", "const float4* b = table + (tid & 3);"]
    if "stored" in needs:
        head.append(f"const size_t slot_words = (size_t)(16 * ((rows + 15) / 16) + 1) * {needs['stored'][1] // 2};")
    if staging:
        # A warp writes its sixteen rows through shared memory, so that every store covers 512 consecutive bytes.
        head.append(f"__shared__ uint4 staging[{block_dim // 32} * {staging}];")
        head.append(f"uint4* staging_of_warp = staging + (threadIdx.x >> 5) * {staging};")
    described = " > ".join(" ".join(map(str, step)) for step in steps)
    return _Written(described, head + lines, needs, stream, table)


def _source(written: _Written) -> str:
    body = "\n".join("    " + line for line in written.lines)
    return f"""
#ifdef TENSOR_CORES_AVAILABLE
namespace tensor_cores {{
// Written by stage.py from the steps: {written.described}
__device__ __forceinline__ void stage(
    const float* __restrict__ inputs, const uint4* __restrict__ stream, const float4* __restrict__ table,
    u32* __restrict__ stored, const int* __restrict__ neighbours, const int* __restrict__ trips,
    const float* __restrict__ inverse_degree, const int slots, u64* __restrict__ pool, float* __restrict__ outputs,
    const int rows, const int tid)
{{
{body}
}}
}}  // namespace tensor_cores
#endif
"""


def native_source(
    steps: Sequence,
    shapes: Mapping[str, tuple[int, ...]],
    *,
    block_dim: int = 256,
    epsilon: float = LAYER_NORM_EPSILON,
    guard: bool = True,
) -> str:
    """The CUDA function ``tensor_cores::stage`` of ``steps``, written out of the pieces of ``tensor_cores.cuh``.

    ``shapes`` holds the shape of every parameter the steps name. Every size is padded to a multiple of 16: an
    operand of ``size / 16`` steps and sums in ``size / 8`` fragments. The offsets count the records of the steps
    before: ``steps * fragments / 2`` per layer in the stream of weights, which a lane reads at every 32nd 16-byte
    record, and ``fragments / 2`` per bias, gain or offset in the table, which a lane position reads at every
    fourth. Raises ``ValueError`` for steps that do not fit one another or the limits of this file.
    """
    return _source(_write(steps, shapes, None, block_dim, epsilon, guard))


_KERNELS = {}
"""The kernel and the reporter of every stage made in this process, by its source and the kernel that calls it."""


def kernels(source: str, kernel=None, label: str = "stage"):
    """The kernel of the stage ``source`` and the reporter of its Warp module, made at the first request.

    ``kernel`` is the body of a Warp kernel that ends with :func:`run_lanes`; without one the kernel is
    :func:`run_stage`, which takes a :class:`StageArrays`. The Warp module is named by ``label`` and a digest of the
    source: Warp puts the name into the file names of its kernel cache, and a name that spelled out the steps
    would be too long for a file name. As found in Warp 1.17.0 and 1.20.0: a module made by name with
    ``wp.get_module`` takes ``wp.set_module_options`` and kernels like the module of a Python file; the same Python
    function registers as a kernel in any number of modules; modules of two stages load side by side, and a graph
    recorded with one stays valid when another is built. A second ``wp.kernel`` on a module would mark it changed
    and reload it, which this table prevents.
    """
    key = (source, kernel)
    if key not in _KERNELS:
        module = wp.get_module(f"{__name__}.{label}_{hashlib.sha256(source.encode()).hexdigest()[:16]}")
        build = wp.ModuleBuildOptions(extra_cuda_preamble=cuda_preamble({}, source))
        wp.set_module_options({"enable_backward": False, "extra_build_options": build}, module=module)
        _KERNELS[key] = wp.kernel(kernel or run_stage, module=module), wp.kernel(_report, module=module)
    return _KERNELS[key]


def _on_device(values: np.ndarray, dtype, device) -> wp.array:
    """``values`` as a Warp array of ``dtype`` on ``device``; every array this module makes is made here."""
    return wp.array(values, dtype=dtype, device=device)


def _row_words(rows: int, columns: int) -> int:
    """32-bit words of a slot of ``rows`` rows of ``columns`` float16 columns; the kernels index them with 32 bits."""
    words = (_padded(rows) + 1) * (columns // 2)
    if columns < 32 or columns % 32 or words >= 2**31:
        raise ValueError(
            f"A slot holds rows of a multiple of 32 columns in fewer than 2^31 words, got {rows} rows of {columns} "
            f"columns."
        )
    return words


def stored_rows(rows: int, columns: int, slots: int, device) -> wp.array:
    """Memory of ``slots`` sets of float16 rows of ``columns`` columns, zero, for the ``stored`` of the stages.

    A slot holds the rows up to the last one of the last warp and one more row, which stays zero: unused entries
    of the neighbour lists name it. The array has one row of ``columns / 2`` words per stored row.
    """
    words = np.zeros(slots * _row_words(rows, columns), dtype=np.uint32)
    return _on_device(words.reshape(-1, columns // 2), wp.uint32, device)


def pool_sums(columns: int, device) -> wp.array:
    """The sums of a ``"pool"`` step over ``columns`` columns, zero, and behind them the count of warps with a NaN.

    The stage only adds: before each launch every entry is set to zero, by the step ``"clear_pool"`` of a stage
    launched earlier or with ``zero_()``. :func:`pooled_mean` reads the mean behind the launch.
    """
    return _on_device(np.zeros(_padded(columns) * POOL_SHARDS + 1, dtype=np.int64), wp.int64, device)


def neighbour_lists(offsets: np.ndarray, sources: np.ndarray, device) -> tuple[wp.array, wp.array, wp.array, int]:
    """The lists of a ``"neighbour_mean"`` step: ``neighbours``, ``trips``, ``inverse_degree`` and ``slots``.

    Row ``i`` reads the rows ``sources[offsets[i]:offsets[i + 1]]``. The table has the largest length, rounded up
    to an even number, as its slots per row; an unused entry, and every entry of the rows that fill the last warp,
    names the row of zeros behind the rows of a slot. A row without sources gets the mean zero.
    """
    offsets, sources = np.asarray(offsets, dtype=np.int64), np.asarray(sources, dtype=np.int64)
    count = len(offsets) - 1
    if count < 1 or offsets[0] != 0 or offsets[-1] != len(sources) or (np.diff(offsets) < 0).any():
        raise ValueError("The offsets of the neighbour lists must rise from zero to the number of sources.")
    if len(sources) and not (0 <= sources.min() and sources.max() < count):
        raise ValueError(f"The sources of the neighbour lists must name rows from 0 to {count - 1}.")
    degree = np.zeros(_padded(count), dtype=np.int64)
    degree[:count] = np.diff(offsets)
    slots = 2 * -(-int(degree.max()) // 2)
    if len(degree) * slots >= 2**31:
        raise ValueError(
            f"The neighbour lists are indexed with 32 bits: {len(degree)} rows times {slots} entries must stay "
            f"below 2^31."
        )
    table = np.full((len(degree), slots), len(degree), dtype=np.int32)
    row = np.repeat(np.arange(count), degree[:count])
    table[row, np.arange(len(sources)) - offsets[row]] = sources
    trips = -(-degree.reshape(-1, 16).max(axis=1) // 2)
    return (
        _on_device(table.ravel(), wp.int32, device),
        _on_device(trips.astype(np.int32), wp.int32, device),
        _on_device((1.0 / np.maximum(degree, 1)).astype(np.float32), wp.float32, device),
        slots,
    )


class Stage:
    """One fused kernel on the tensor cores of a CUDA device, written from ``steps``; see the module docstring.

    Construction compiles or loads the kernel of the steps and the shapes, which stages of the same source
    share, places the weights on the device and reads back what was compiled: it belongs before a recording.
    ``bind`` checks the arrays of the steps against the number of rows and keeps them; ``launch`` only launches:
    it allocates nothing and reads nothing back, so it can be recorded in a ``wp.ScopedCapture`` graph and
    replayed, and repeated launches on the same arrays give the same bits. ``needs`` holds, by the names of the
    arguments of ``bind``, what the steps use: the columns of ``inputs``, ``outputs`` and ``pool``, the number of
    slots and the columns of a row for ``stored``, and ``neighbours``.
    """

    def __init__(
        self,
        steps: Sequence,
        parameters: Mapping[str, np.ndarray],
        *,
        device,
        block_dim: int = 256,
        epsilon: float = LAYER_NORM_EPSILON,
        guard: bool = True,
        kernel=None,
        label: str = "stage",
    ):
        """
        Args:
            steps: The steps in the order they are applied.
            parameters: The arrays the steps name; they are copied.
            device: Warp CUDA device for which :func:`~.native.is_available` holds.
            block_dim: Threads per block of the launch, a multiple of 32.
            epsilon: Variance offset of the ``"layer_norm"`` steps.
            guard: Whether a value beyond the float16 range, 65520 or more in size, becomes NaN where it is
                rounded: as the operand of a ``"linear"``, whose sums are then NaN in every column of the row,
                and in the row a ``"store"`` writes, where it is NaN in its own column until a ``"linear"`` of
                the stage that reads the row spreads it. The value itself goes on as it is behind a
                ``"store"``. Without the guard such a value rounds to an infinity, whose products with zero
                weights are NaN in some columns only; a network whose values are known to stay in range saves
                the comparisons.
            kernel: For a stage that begins with ``"lanes"``: the body of the Warp kernel that computes them and
                ends with :func:`run_lanes`, as an undecorated function. The caller launches :attr:`kernel`
                with ``threads(rows)`` threads, ``block_dim`` and :attr:`arrays` among its inputs.
            label: First part of the name of the Warp module, which a profile shows.

        Raises ``ValueError`` for steps that do not fit, for a bias, gain or offset that is not finite in
        float32 and for a device without the instruction, ``OverflowError`` with the attribute ``parameter``
        for a weight that is not finite or lies beyond the float16 range, and ``RuntimeError`` where the native
        code does not build or load.
        """
        self.device = wp.get_device(device)
        if not is_available(self.device):
            raise ValueError(
                f"A stage needs a CUDA device for which Warp compiles sm_{MINIMUM_ARCHITECTURE} or newer, got "
                f"{self.device}."
            )
        if block_dim < 32 or block_dim % 32:
            raise ValueError(f"The threads per block must be a multiple of 32, got {block_dim}.")
        self.block_dim = block_dim
        shapes = {key: np.shape(parameters[key]) for key in parameters}
        written = _write(steps, shapes, parameters, block_dim, epsilon, guard)
        if ("lanes" in written.needs) != (kernel is not None):
            raise ValueError('A stage that begins with "lanes" needs the kernel that computes them, and no other does.')
        self.needs = written.needs
        self.kernel, reporter = kernels(_source(written), kernel, label)
        load_kernels(reporter, self.device, (block_dim,))
        self.arrays = StageArrays()
        self.arrays.weights = _on_device(np.concatenate(written.stream).ravel(), wp.uint32, self.device)
        self.arrays.biases = _on_device(np.concatenate(written.table).ravel(), wp.float32, self.device)
        self._bound = False

    @staticmethod
    def threads(rows: int) -> int:
        """Threads of a launch over ``rows`` rows: one warp of 32 owns 16 rows."""
        return 32 * -(-rows // 16)

    def _checked(self, name: str, array, dtype, shape: tuple[int, ...]) -> wp.array:
        """``array`` if it is a contiguous Warp array of ``dtype`` and ``shape`` on the device of the stage."""
        if not isinstance(array, wp.array) or array.dtype != dtype or array.shape != shape:
            found = f"{array.dtype.__name__} of shape {array.shape}" if isinstance(array, wp.array) else type(array)
            raise ValueError(
                f"The array {name!r} must be a Warp array of {dtype.__name__} of shape {shape}, got {found}."
            )
        if array.device != self.device or not array.is_contiguous:
            raise ValueError(f"The array {name!r} must be contiguous and live on {self.device}.")
        return array

    def bind(self, rows: int, *, inputs=None, outputs=None, stored=None, neighbours=None, pool=None) -> None:
        """Set the number of rows and the arrays the steps name; ``ValueError`` unless they fit one another.

        Args:
            rows: Number of rows, 1 to ``MAX_ROWS``; with a ``"pool"`` fewer than ``2^31 / sqrt(columns)``.
            inputs: Step ``"input"``: ``wp.float32`` array of shape (rows, columns).
            outputs: Step ``"output"``: ``wp.float32`` array of shape (rows, columns), sharing no memory with
                ``inputs``.
            stored: Steps with a slot: the array of :func:`stored_rows` for these rows, columns and slots of the steps.
            neighbours: Step ``"neighbour_mean"``: the four values :func:`neighbour_lists` returned for these
                rows.
            pool: Steps ``"pool"`` and ``"clear_pool"``: the array of :func:`pool_sums` for the columns pooled.
                A ``"pool"`` adds to it and a ``"clear_pool"`` sets it to zero.
        """
        given = {"inputs": inputs, "outputs": outputs, "stored": stored, "neighbours": neighbours, "pool": pool}
        for name, array in given.items():
            if (array is not None) != (name in self.needs):
                raise ValueError(
                    f"The steps of this stage {'need' if name in self.needs else 'have no use for'} {name!r}."
                )
        if not isinstance(rows, (int, np.integer)) or not 1 <= rows <= MAX_ROWS:
            raise ValueError(f"A stage runs on 1 to {MAX_ROWS} rows, got {rows!r}.")
        if pool is not None and rows * math.sqrt(self.needs["pool"]) >= 2.0**31:
            columns = self.needs["pool"]
            raise ValueError(
                f'A "pool" adds the rows as integers of 2^-32, which hold a sum below 2^31: {rows} rows of '
                f"{columns} normalised columns, each at most sqrt({columns}) in size, could reach it. This width "
                f"takes at most {math.ceil(2.0**31 / math.sqrt(columns)) - 1} rows in one launch."
            )
        # Everything is checked before anything is kept: a refused call leaves the stage as it was.
        checked = {"rows": int(rows)}
        rows = checked["rows"]
        if inputs is not None:
            checked["inputs"] = self._checked("inputs", inputs, wp.float32, (rows, self.needs["inputs"]))
        if outputs is not None:
            checked["outputs"] = self._checked("outputs", outputs, wp.float32, (rows, self.needs["outputs"]))
            # Both are contiguous float32: four bytes per entry from the first.
            if (
                inputs is not None
                and inputs.ptr < outputs.ptr + 4 * outputs.size
                and outputs.ptr < inputs.ptr + 4 * inputs.size
            ):
                raise ValueError("The outputs need a buffer of their own; they share memory with 'inputs'.")
        if stored is not None:
            slots, columns = self.needs["stored"]
            words = _row_words(rows, columns)
            made = 2 * stored.shape[1] if isinstance(stored, wp.array) and stored.ndim == 2 else 0
            if made != columns or stored.size % words or stored.size < slots * words:
                raise ValueError(
                    f"The array 'stored' must hold at least the {slots} slots of the steps for {rows} rows of "
                    f"{columns} columns, {words} words each, as stored_rows makes it; it holds rows of {made} columns."
                )
            checked["stored"] = self._checked("stored", stored, wp.uint32, stored.shape)
        if neighbours is not None:
            entries = neighbours[3] if isinstance(neighbours, (tuple, list)) and len(neighbours) == 4 else None
            if isinstance(entries, bool) or not isinstance(entries, (int, np.integer)) or entries < 0 or entries % 2:
                raise ValueError(
                    "The 'neighbours' of a stage are the four values that neighbour_lists returns: the table, the "
                    "trips, the inverse degrees and the even number of entries per row."
                )
            table, trips, inverse_degree, _ = neighbours
            padded = _padded(rows)
            checked["neighbours"] = self._checked("neighbours", table, wp.int32, (padded * entries,))
            checked["trips"] = self._checked("trips", trips, wp.int32, (padded // 16,))
            checked["inverse_degree"] = self._checked("inverse_degree", inverse_degree, wp.float32, (padded,))
            checked["slots"] = int(entries)
        if pool is not None:
            checked["pool"] = self._checked("pool", pool, wp.int64, (self.needs["pool"] * POOL_SHARDS + 1,))
        for name, value in checked.items():
            setattr(self.arrays, name, value)
        self._bound = True

    def launch(self) -> None:
        """Run the steps on the rows and the arrays of the last ``bind``."""
        if not self._bound:
            raise RuntimeError("The stage has no rows and arrays yet; call bind before launch.")
        if "lanes" in self.needs:
            raise RuntimeError('A stage that begins with "lanes" is launched by the kernel that computes them.')
        wp.launch(
            self.kernel, self.threads(self.arrays.rows), [self.arrays], device=self.device, block_dim=self.block_dim
        )
