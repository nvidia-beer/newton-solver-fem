# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# Adapted from NeDO (https://github.com/zhojyu/nedo), Apache-2.0.
"""Shared vocabulary for the stages validated by ``NetworkDeclaration``.

Each stage carries a row ``x`` per vertex through these steps::

    ("input", columns)                 x = input features
    ("neighbour_mean", slot, columns)  x = mean of the neighbours' stored rows
    ("linear", name)                   x = W x + b
    ("silu",) ("gelu",) ("relu",) ("tanh",)   apply the activation to x
    ("layer_norm",)                    normalize x over its columns
    ("layer_norm", name)               normalize, then apply a learned gain and bias
    ("keep",)                          remember x within this stage
    ("add",)                           add the remembered row to x
    ("add", slot)                      add the row stored in slot to x
    ("store", slot)                    save x for another stage
    ("pool",)                          take the mean over vertices for the scale head
    ("output", columns)                return x as the direction
"""

ACTIVATIONS = ("silu", "gelu", "relu", "tanh")
"""Names of the activation steps."""

STEPS = {
    "input": (1,),
    "neighbour_mean": (2,),
    "linear": (1,),
    **dict.fromkeys(ACTIVATIONS, (0,)),
    "layer_norm": (0, 1),
    "keep": (0,),
    "add": (0, 1),
    "store": (1,),
    "pool": (0,),
    "output": (1,),
}
"""Every kind of step with the numbers of arguments it takes."""

FIRST_STEPS = ("input", "neighbour_mean")
"""The steps a stage begins with, and only begins with."""

SLOT_READERS = ("neighbour_mean", "add")
"""The steps that read a slot, which they name by their first argument; an ``"add"`` without one reads none."""

LAYER_NORM_EPSILON = 1.0e-5
"""Offset added to the row variance before taking its square root."""
