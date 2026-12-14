# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# The bundled network is adapted and modified from NeDO (https://github.com/zhojyu/nedo), Apache-2.0.
"""The optimizer network declared once, as stages of steps: what the float32 kernels, the tensor-core kernels and
the training read.

The network reads, per vertex of one mesh, the gradient of the incremental potential, the gradient of the
iteration before and the update of the iteration before, and returns an update [m] per vertex and a new logarithm
of the step scale [m] per axis. A declaration gives the layers between the features and the direction; the frame
around them is the same for every declaration. With ``tiny`` the smallest normal float32 number, ``soft_clip(u) =
10 tanh(u / 10)``, ``silu(u) = u / (1 + exp(-u))`` and every sum over vertices taken over the mesh::

    r = max(sqrt(sum over the free vertices of |gradient_i|^2 / max(3 * free vertices, 1)), tiny)
    s = max(exp(log_scale), tiny)                                                    per axis
    f_i = [soft_clip(gradient_i / r), soft_clip(last_gradient_i / r), soft_clip(last_update_i / s)]
    d_i, p = the stages on the rows f_i                                              direction and pooled row
    z = S_2 silu(S_0 p + b_0) + b_2                                                  scale head
    new_log_scale = max(log_scale + 2 tanh(z / 2) - 1, MIN_LOG_SCALE)                per axis
    update_i = exp(new_log_scale) * d_i

A fixed vertex has ``f_i = 0`` whatever its inputs hold, is a row of the stages like a free one and gets a zero
update.

The stages. Each stage is a tuple of steps that carries one value ``x`` per vertex, a row of some number of
columns, from its first step to its last. The steps and their meaning are those listed at the top of
``tensor_cores/stage.py``, without ``"lanes"`` and ``"clear_pool"``, which serve its kernels alone: ``"input"``,
``"neighbour_mean"``, ``"linear"``, the activations ``"silu"``, ``"gelu"``, ``"relu"`` and ``"tanh"``,
``"layer_norm"`` with or without a name, ``"keep"``, ``"add"``, ``"store"``, ``"pool"`` and ``"output"``. The
neighbours of a vertex are the vertex itself and every vertex it shares an edge with; a LayerNorm adds
``LAYER_NORM_EPSILON`` to the variance of the row.

What a declaration contains to fit the frame, which :class:`NetworkDeclaration` checks:

* The first stage begins with ``("input", 9)``, the features ``f_i``. Every later stage begins with
  ``("neighbour_mean", slot, columns)``, the mean over the neighbours of the rows that an earlier ``("store",
  slot)`` kept: a row reads other rows only between two stages.
* One step of all stages is ``("pool",)``: the mean of ``x`` there over all vertices, fixed ones included, is the
  pooled row ``p``.
* The last stage ends with a ``"linear"`` of three units, ``("tanh",)`` and ``("output", 3)``: the direction
  ``d_i``, which the tanh keeps in (-1, 1). There is no other ``"output"``.
* ``units`` gives the number of units of every ``"linear"`` by its name, and of ``"scale_head.0"``, the first
  layer ``S_0`` of the scale head; its last layer ``"scale_head.2"`` has three.

The parameters are named like the state of a torch module: ``name.weight`` of shape (units, inputs) and
``name.bias`` of shape (units,) for a ``"linear"``, ``name.weight`` and ``name.bias`` of shape (columns,) for a
``"layer_norm"`` with a name. A name that stands at two steps is one set of parameters used twice. A name is a
``str`` of parts joined by dots; none begins another up to a dot, and none is ``"scale_head.0"`` or
``"scale_head.2"``, which the frame holds. A slot is an ``int`` from zero on.

A new kind of step is written once per reader; "A variant of the network" in docs/method.md lists the places.
"""

import numbers

from ...tensor_cores import stage

FEATURE_COUNT = 9
"""Inputs per vertex: the three components of the gradient, of the last gradient and of the last update."""

STEPS = {kind: counts for kind, counts in stage.STEPS.items() if kind not in ("lanes", "clear_pool")}
"""Every kind of step of a declaration with the numbers of arguments it takes."""

SCALE_HEAD = ("scale_head.0", "scale_head.2")
"""The two layers of the scale head, which the frame holds for every declaration."""


class NetworkDeclaration:
    """The layers of one optimizer network: ``stages`` of steps and the ``units`` of its linear layers.

    The module docstring says what the steps mean and what fits the frame. ``shapes`` holds the name and the
    shape of every parameter, in the order in which the steps name them and with the scale head last. Raises
    ``ValueError`` for steps that do not fit one another or the frame. :meth:`bundled` is the declaration of the
    bundled weights and of its other sizes.
    """

    def __init__(self, stages, units):
        self.stages = tuple(tuple(_checked(step) for step in steps) for steps in stages)
        self.units = dict(units)
        self.shapes = _shapes(self.stages, self.units)

    @classmethod
    def bundled(cls, width: int = 96, depth: int = 1) -> "NetworkDeclaration":
        """The bundled family: an encoder, ``depth`` graph blocks of ``width`` columns and two heads.

        Its stages compute, per vertex ``i`` and with one stage per graph block::

            h_i = E_2 silu(E_0 f_i + b_0) + b_2                                              input encoder
            h_i += P mean over the neighbours j of i, i included, of norm1(h_j) + b_P        per graph block
            h_i += M_2 gelu(M_0 norm2(h_i) + b_0) + b_2                                      per graph block
            n_i = output_norm(h_i)                                                           pooled over all vertices
            d_i = tanh(D_2 silu(D_0 n_i + b_0) + b_2)                                        direction

        The parameters have the names and shapes of the state of NeDO's ``LearnedOptimizer``, a torch module; the
        bundled weights have width 96 and depth 1, 113,574 numbers. The graph blocks pass the residual stream and
        its first LayerNorm on in two slots, which alternate with two others from block to block.
        """
        if not all(isinstance(value, numbers.Integral) and value >= 1 for value in (width, depth)):
            raise ValueError(f"Network width and depth must be positive integers, got {width!r} and {depth!r}.")
        width, depth = int(width), int(depth)
        stages = [[("input", FEATURE_COUNT), ("linear", "input_encoder.0"), ("silu",), ("linear", "input_encoder.2")]]
        units = {"input_encoder.0": width, "input_encoder.2": width}
        for block in range(depth):
            name, hidden, normed = f"blocks.{block}", 2 * (block % 2), 2 * (block % 2) + 1
            stages[-1] += [("store", hidden), ("layer_norm", f"{name}.norm1"), ("store", normed)]
            stages.append(
                [
                    ("neighbour_mean", normed, width),
                    ("linear", f"{name}.projection"),
                    ("add", hidden),
                    ("keep",),
                    ("layer_norm", f"{name}.norm2"),
                    ("linear", f"{name}.mlp.0"),
                    ("gelu",),
                    ("linear", f"{name}.mlp.2"),
                    ("add",),
                ]
            )
            units |= {f"{name}.projection": width, f"{name}.mlp.0": 4 * width, f"{name}.mlp.2": width}
        stages[-1] += [
            ("layer_norm", "output_norm"),
            ("pool",),
            ("linear", "direction_head.0"),
            ("silu",),
            ("linear", "direction_head.2"),
            ("tanh",),
            ("output", 3),
        ]
        return cls(stages, units | {"direction_head.0": width, "direction_head.2": 3, "scale_head.0": width})


def _checked(step) -> tuple:
    """``step`` as a tuple; ``ValueError`` for what is no step of ``STEPS`` with arguments it takes.

    A layer is named by a ``str`` of parts joined by dots, as a torch module names its state; a slot and a number
    of columns are an ``int`` from zero on, an index of the kernels. The weights file writes both as they are.
    """
    step = (step,) if isinstance(step, str) else tuple(step)
    if not step or step[0] not in STEPS or len(step) - 1 not in STEPS[step[0]]:
        known = ", ".join(f'"{kind}" with {" or ".join(map(str, counts))}' for kind, counts in STEPS.items())
        raise ValueError(f"A declaration has no step {step!r}: a step is a kind and its arguments, {known}.")
    kind, *arguments = step
    if kind in ("linear", "layer_norm"):
        for name in arguments:
            if not isinstance(name, str) or "" in name.split("."):
                raise ValueError(
                    f'The name of a "{kind}" is a str of parts joined by dots, none of them empty, got {name!r}.'
                )
            if name in SCALE_HEAD:
                raise ValueError(
                    f"The layers {SCALE_HEAD[0]!r} and {SCALE_HEAD[1]!r} are the scale head of the frame, which "
                    f"no step names, got {step!r}."
                )
    elif any(type(argument) is not int or argument < 0 for argument in arguments):
        raise ValueError(f"A slot and a number of columns are whole numbers from zero on (int), got {step!r}.")
    return step


def _shapes(stages: tuple, units: dict) -> dict[str, tuple[int, ...]]:
    """Name and shape of every parameter of ``stages``; ``ValueError`` for what does not fit, with the reason."""
    shapes, slots, pooled, unused = {}, {}, [], set(units)

    def parameter(name: str, shape: tuple[int, ...]) -> None:
        if shapes.setdefault(name, shape) != shape:
            raise ValueError(f"The parameter {name!r} is named for the shapes {shapes[name]} and {shape}.")

    def linear(name: str, inputs: int) -> int:
        outputs = units.get(name)
        if isinstance(outputs, bool) or not isinstance(outputs, int) or outputs < 1:
            raise ValueError(f"The layer {name!r} needs its number of units in ``units``, got {outputs!r}.")
        unused.discard(name)
        parameter(f"{name}.weight", (outputs, inputs))
        parameter(f"{name}.bias", (outputs,))
        return outputs

    for index, steps in enumerate(stages):
        if not steps or (steps[0][0] != "neighbour_mean" if index else steps[0] != ("input", FEATURE_COUNT)):
            raise ValueError(
                f'The first stage begins with ("input", {FEATURE_COUNT}), the features, and every later stage with '
                f'a "neighbour_mean"; stage {index} begins with {steps[:1]}.'
            )
        columns = kept = None
        for position, (kind, *arguments) in enumerate(steps):
            if kind in stage.FIRST_STEPS:
                if position:
                    raise ValueError(f'The step "{kind}" can only be the first of a stage.')
                columns = arguments[-1]
            if kind in stage.SLOT_READERS and arguments and slots.get(arguments[0]) != columns:
                held = slots.get(arguments[0])
                raise ValueError(
                    f'The "{kind}" of stage {index} reads rows of {columns} columns from slot {arguments[0]}, which '
                    + ("no step before it stored." if held is None else f"holds rows of {held} columns.")
                )
            if kind == "linear":
                columns = linear(arguments[0], columns)
            elif kind == "layer_norm" and arguments:
                parameter(f"{arguments[0]}.weight", (columns,))
                parameter(f"{arguments[0]}.bias", (columns,))
            elif kind == "keep":
                kept = columns
            elif kind == "add" and not arguments and kept != columns:
                raise ValueError(
                    f'An "add" of stage {index} adds what a "keep" before it remembered to a row of {columns} columns; '
                    + ("the stage has no such step." if kept is None else f"the remembered row has {kept}.")
                )
            elif kind == "store":
                slots[arguments[0]] = columns
            elif kind == "pool":
                pooled.append(columns)
            elif kind not in (*stage.FIRST_STEPS, *stage.SLOT_READERS, *stage.ACTIVATIONS, "layer_norm", "output"):
                raise ValueError(f'declaration.py does not say what the step "{kind}" does to the columns of a row.')
    ends = stages[-1][-3:] if stages else ()
    if len(ends) != 3 or ends[0][0] != "linear" or ends[1:] != (("tanh",), ("output", 3)):
        raise ValueError('The last stage ends with a "linear" of three units, ("tanh",) and ("output", 3).')
    outputs = sum(step[0] == "output" for steps in stages for step in steps)
    if outputs != 1 or units[ends[0][1]] != 3:
        raise ValueError(
            f'The direction is the only "output" and its "linear" has three units; the stages hold {outputs} '
            f'"output" steps and the layer {ends[0][1]!r} has {units[ends[0][1]]} units.'
        )
    if len(pooled) != 1:
        raise ValueError(f'One step of the stages is "pool", the row that the scale head reads; {len(pooled)} are.')
    hidden = linear(SCALE_HEAD[0], pooled[0])
    parameter(f"{SCALE_HEAD[1]}.weight", (3, hidden))
    parameter(f"{SCALE_HEAD[1]}.bias", (3,))
    if unused:
        raise ValueError(f"``units`` names {sorted(unused)}, which no step of the stages is.")
    layers = {name.rpartition(".")[0] for name in shapes}
    inside = sorted(name for name in layers if any(other.startswith(f"{name}.") for other in layers))
    if inside:
        raise ValueError(
            f"The layers {inside} begin the names of other layers up to a dot: a layer is no part of another, "
            "as the submodules of a torch module are not."
        )
    return shapes
