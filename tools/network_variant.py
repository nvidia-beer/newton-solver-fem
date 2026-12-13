# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""A second optimizer network, declared beside the bundled one: two rounds over the neighbours and no perceptron.

Per vertex ``i``, with the features ``f_i`` of the frame, ReLU as the activation and 64 columns::

    h_i = relu(E f_i + b_E)
    h_i += relu(M_0 mean over the neighbours j of i, i included, of h_j + b_0)
    h_i += relu(M_1 mean over the neighbours j of i, i included, of h_j + b_1)
    n_i = norm(h_i)                                                    pooled over all vertices
    d_i = tanh(D_1 relu(D_0 n_i + b_0) + b_1)                          direction

The bundled family reads the neighbours once per graph block, through a LayerNorm, and holds two thirds of its
parameters in a perceptron four times its width; this network has 13,446 parameters against 113,574. Both the
float32 and the tensor-core kernels of the solver evaluate it. ``docs/method.md`` says under "A variant of the
network" what a declaration may hold.
"""

from newton_solver_fem import NetworkDeclaration

WIDTH = 64

DECLARATION = NetworkDeclaration(
    stages=(
        (("input", 9), ("linear", "encoder"), ("relu",), ("store", 0)),
        (("neighbour_mean", 0, WIDTH), ("linear", "rounds.0"), ("relu",), ("add", 0), ("store", 1)),
        (
            ("neighbour_mean", 1, WIDTH),
            ("linear", "rounds.1"),
            ("relu",),
            ("add", 1),
            ("layer_norm", "norm"),
            ("pool",),
            ("linear", "direction.0"),
            ("relu",),
            ("linear", "direction.1"),
            ("tanh",),
            ("output", 3),
        ),
    ),
    units={
        "encoder": WIDTH,
        "rounds.0": WIDTH,
        "rounds.1": WIDTH,
        "direction.0": 32,
        "direction.1": 3,
        "scale_head.0": 32,
    },
)
