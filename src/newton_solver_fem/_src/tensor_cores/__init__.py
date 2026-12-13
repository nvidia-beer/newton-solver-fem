# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Small networks evaluated inside a simulation step on the tensor cores of a CUDA device, from Warp alone.

What for: a network per particle, element or contact as one launch among the kernels of a step, without torch.
On an NVIDIA GB10 a perceptron over 262,144 rows ran 20 and 31 times as fast as with tuned float32 layer kernels;
"Networks on tensor cores" in docs/method.md gives the measurements. At what cost: inputs, weights and hidden
activations are float16, about three digits, and it needs a CUDA device for which Warp compiles sm_80 or newer.
Where to start: :class:`TensorCoreMLP` is a multi-layer perceptron ready to use; another network is declared in
Python as a list of steps and handed to :class:`Stage`, whose module docstring (``stage.py``) lists the steps and
shows an example.

How: native CUDA with the instruction ``mma.sync`` inside a Warp module. ``tensor_cores.cuh`` holds the matrix
products in float16 with float32 sums and one piece per kind of step; ``stage.py`` writes the fused kernel of a
stage out of those pieces and packs its weights; ``native.py`` tells where that code runs, compiles it into a
Warp module and checks what was compiled; ``mlp.py`` is a perceptron per row declared that way, with its float32
counterpart. No network has native code of its own: what is no layer per row is ordinary Warp kernels of the
network that needs it.
"""

from . import native, stage
from .mlp import Float32MLP, TensorCoreMLP
from .native import is_available, load_kernels
from .stage import (
    Stage,
    StageArrays,
    lane_column,
    lane_row,
    neighbour_lists,
    pool_sums,
    pooled_mean,
    run_lanes,
    stored_rows,
    vec8,
    warp_max,
    warp_sum,
)

__all__ = [
    "Float32MLP",
    "Stage",
    "StageArrays",
    "TensorCoreMLP",
    "is_available",
    "lane_column",
    "lane_row",
    "load_kernels",
    "native",
    "neighbour_lists",
    "pool_sums",
    "pooled_mean",
    "run_lanes",
    "stage",
    "stored_rows",
    "vec8",
    "warp_max",
    "warp_sum",
]
