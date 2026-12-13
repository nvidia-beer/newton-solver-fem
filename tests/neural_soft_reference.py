# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# The network is adapted and modified from NeDO (https://github.com/zhojyu/nedo), Apache-2.0.
"""Float64 NumPy reference of the optimizer network and of its backward pass, with the small cases the tests share.

The network reads, for N vertices of B packed episodes, the gradient of the incremental potential, the gradient of
the iteration before and the update of the iteration before, and returns an update [m] per vertex and a new
logarithm of the step scale [m] per episode and axis. It runs in three stages:

* :func:`input_features` scales and clips the inputs; it has no parameters.
* :func:`head_outputs` holds every parameter: the encoder, the graph blocks, the output LayerNorm and the two
  heads. It returns a direction in (-1, 1) per vertex and axis and an increment in (-3, 1) per episode and axis.
* :func:`compose` adds the increment to the logarithm of the step scale, floors it and scales the direction.

:func:`forward` is their composition. The backward pass of the network is the derivative of that function except
for three rules, each given here as a function: :func:`neighbour_mean_adjoint`, :func:`normalize_episodes` and
:func:`normalize_rows`. :func:`expected_parameter_gradient` joins central differences of ``compose`` and of
``head_outputs`` with those rules into the gradient of every parameter array.

The network has fixed rows and no other kind of inactive row: an implementation that keeps unused episodes in its
arrays is compared on the episodes it uses, packed without the others.

The constants below are written out and not imported from the package, so a constant changed there fails the
comparison with this file.

Validation. This file states what ``OptimizerNetwork`` computed, the torch module that trained the bundled weights
``examples/assets/neural_soft_optimizer.npz``. On 2026-12-10 it was compared with that module as it stood in
``newton_solver_fem/_src/solvers/neural_soft_optimizer/network.py`` (SHA-256
``d2bad90cd580260ca1fb4726f9c45dd80925455c582c47756a67f49c4a8e432e``) under torch 2.10.0+cu130 and NumPy 2.5.4, with
the module in float64 on the CPU. Differences of the update are given in units of the step scale of its axis,
``exp(new_log_scale)``, in which a direction is of order one.

* :func:`forward`: random weights of widths 8, 16 and 96 at depths 1 and 2, a new network of the module, and the
  bundled weights on the Baymax mesh of 8,965 vertices. The cases were one episode and three packed episodes; with
  and without history; no, some and all rows fixed; gradient scales 1e-3, 1 and 50; a zero gradient with and
  without history; a quarter to half of the features beyond 9, where the soft clip saturates; the logarithm of
  the step scale at its floor on all axes and on two of the three. The update differed by at most 6.2e-15 and the
  new logarithm of the step scale by at most 5e-14.
* ``TINY``: in float64 the module bounded its two divisors by the float64 tiny, not by the float32 tiny of this
  file. Every case above was therefore compared twice, with the same result: this file given the float64 tiny
  against the module, and this file as it is against the module given the float32 tiny. In two of the cases the
  two bounds give updates more than a tenth of the step scale apart.
* The three rules against the autograd functions of the module: at most 2.3e-16, also on a table that is not
  symmetric, where the rule of the neighbour mean was 0.2 away from the derivative.
* :func:`expected_parameter_gradient` against autograd, with upstream gradients on the update alone and on both
  outputs: random weights of widths 8 and 12 at depths 1 and 2 and of width 16 at depth 1, and a new network of
  the module, on 12 to 36 vertices in one to three episodes with the cases above, with an episode without
  upstream gradient and with two episodes whose upstream gradients are a factor 1e6 apart; and at width 96 the
  bundled weights and random ones on 24 vertices. No parameter array differed by more than 7e-9 of its largest
  entry, and every array that autograd left zero was exactly zero.
* The module in float32, the precision it trained and ran in, in the same cases: its update within 3.4e-6 and
  its logarithm of the step scale within 3e-6 of this file, and every parameter-gradient array of its autograd
  within 2e-6 of the largest entry of that array in float64. One case was worse, with 4e-5 in the logarithm of the
  step scale: Baymax with a zero gradient and no history. All 8,965 hidden rows are equal there, and their float32
  mean, summed in sequence, was off by 2.6e-4.

The torch module was retired after that comparison. This file is what remains of it as the function the Warp
kernels of the inference and of the trainer are tested against.
"""

import dataclasses
import math
from collections.abc import Callable, Mapping, Sequence

import numpy as np

from newton_solver_fem._src.solvers.neural_soft_optimizer.declaration import NetworkDeclaration, bundled
from newton_solver_fem._src.solvers.neural_soft_optimizer.weights import NetworkWeights

SENTINEL = -1
"""Entry of an unused slot of a neighbour table."""

SOFT_CLIP = 10.0
"""Bound of every input feature: a feature ``u`` enters the network as ``SOFT_CLIP * tanh(u / SOFT_CLIP)``."""

LAYER_NORM_EPSILON = 1.0e-5
"""Variance offset of every LayerNorm."""

MIN_LOG_SCALE = -20.0
"""Floor of the logarithm of the step scale [m]."""

TINY = float(np.finfo(np.float32).tiny)
"""Lower bound of the two divisors of the input features: the smallest normal float32 number, about 1.18e-38.

The network runs in float32, where this is the bound that the torch module took from ``torch.finfo``.
"""

DIFFERENCE_STEP = 3.0e-6
"""Default step of the central differences, in the units of the varied quantity.

Of the steps 1e-4 to 1e-7 this one and 1e-5 came closest to autograd in float64: a larger step leaves the error of
the difference formula, a smaller one the rounding of the differences.
"""

Weights = Mapping[str, np.ndarray]
"""Parameters by name: ``NetworkWeights.arrays`` or float64 copies of them."""


def episode_rows(episode_sizes: np.ndarray) -> list[slice]:
    """Rows of each episode in the packed arrays: episode ``e`` holds ``episode_sizes[e]`` consecutive vertices."""
    ends = np.cumsum(episode_sizes)
    return [slice(int(end - size), int(end)) for size, end in zip(episode_sizes, ends, strict=True)]


def episode_index(episode_sizes: np.ndarray) -> np.ndarray:
    """Episode of each vertex, shape (N,)."""
    return np.repeat(np.arange(len(episode_sizes)), episode_sizes)


def block_count(weights: Weights) -> int:
    """Number of graph blocks (the depth) that ``weights`` holds parameters for."""
    count = 0
    while f"blocks.{count}.projection.weight" in weights:
        count += 1
    return count


def linear(weights: Weights, name: str, x: np.ndarray) -> np.ndarray:
    """Linear layer ``name``: ``y = x W^T + b`` with ``W`` of shape (outputs, inputs) and ``b`` of shape (outputs,)."""
    return x @ weights[f"{name}.weight"].T + weights[f"{name}.bias"]


def layer_norm(weights: Weights, name: str, x: np.ndarray) -> np.ndarray:
    """LayerNorm ``name`` over the last axis: ``y = gamma * (x - m) / sqrt(v + LAYER_NORM_EPSILON) + beta``.

    ``m`` is the mean of the row and ``v`` the mean of its squared deviations from ``m`` (divided by the width, not
    by the width minus one).
    """
    centred = x - x.mean(axis=-1, keepdims=True)
    normed = centred / np.sqrt(np.square(centred).mean(axis=-1, keepdims=True) + LAYER_NORM_EPSILON)
    return normed * weights[f"{name}.weight"] + weights[f"{name}.bias"]


def silu(x: np.ndarray) -> np.ndarray:
    """SiLU: ``y = x / (1 + exp(-x))``."""
    return x / (1.0 + np.exp(-x))


_erf = np.vectorize(math.erf, otypes=[np.float64])


def gelu(x: np.ndarray) -> np.ndarray:
    """GELU in its exact form: ``y = x / 2 * (1 + erf(x / sqrt(2)))``."""
    return 0.5 * x * (1.0 + _erf(x / math.sqrt(2.0)))


def soft_clip(x: np.ndarray) -> np.ndarray:
    """Soft clip: ``y = SOFT_CLIP * tanh(x / SOFT_CLIP)``, the identity near zero and bounded by ``SOFT_CLIP``."""
    return SOFT_CLIP * np.tanh(x / SOFT_CLIP)


def free_rms(gradient: np.ndarray, fixed: np.ndarray, episode_sizes: np.ndarray) -> np.ndarray:
    """Root mean square of ``gradient`` (N, 3) over the free components of each episode, shape (B,).

    With ``g`` the free rows of episode ``e``, ``p = max |g|`` over their components (1 where that is zero) and
    ``c = max(3 * number of free rows, 1)``::

        r_e = max(p * sqrt(max(sum((g / p)^2) / c, TINY)), TINY)

    That is ``sqrt(sum(g^2) / c)``, bounded below by ``TINY``; the division by the peak is the order in which the
    float32 network avoids squares outside its range. Fixed rows do not count.
    """
    rms = []
    for rows in episode_rows(episode_sizes):
        free = gradient[rows][~fixed[rows]]
        peak = np.abs(free).max(initial=0.0)
        scaled = free / (peak if peak > 0.0 else 1.0)
        mean_square = np.square(scaled).sum() / max(free.size, 1)
        rms.append(max(peak * math.sqrt(max(mean_square, TINY)), TINY))
    return np.array(rms)


def input_features(
    fixed: np.ndarray,
    episode_sizes: np.ndarray,
    gradient: np.ndarray,
    last_gradient: np.ndarray,
    last_update: np.ndarray,
    log_scale: np.ndarray,
) -> np.ndarray:
    """The nine inputs of each vertex, shape (N, 9).

    For a free vertex ``i`` of episode ``e``, with ``r_e`` of :func:`free_rms` and the step scale
    ``s_e = max(exp(log_scale_e), TINY)`` per axis::

        f_i = [soft_clip(gradient_i / r_e), soft_clip(last_gradient_i / r_e), soft_clip(last_update_i / s_e)]

    The row of a fixed vertex is zero whatever its inputs hold.
    """
    segments = episode_index(episode_sizes)
    free = ~fixed[:, None]
    gradient, last_gradient, last_update = (
        np.where(free, np.asarray(vector, dtype=np.float64), 0.0) for vector in (gradient, last_gradient, last_update)
    )
    rms = free_rms(gradient, fixed, episode_sizes)[segments, None]
    step = np.maximum(np.exp(np.asarray(log_scale, dtype=np.float64)), TINY)[segments]
    return np.concatenate(
        (soft_clip(gradient / rms), soft_clip(last_gradient / rms), soft_clip(last_update / step)), axis=1
    )


def neighbour_degree(neighbours: np.ndarray) -> np.ndarray:
    """Number of entries of each row of the table (N, K) that are not ``SENTINEL``, shape (N,)."""
    return (neighbours != SENTINEL).sum(axis=1)


def neighbour_sum(values: np.ndarray, neighbours: np.ndarray) -> np.ndarray:
    """Sum of the rows of ``values`` (N, W) over the neighbours of each vertex: ``y_i = sum_{j in row i} v_j``.

    Every row of the table holds at least one vertex.
    """
    present = neighbours != SENTINEL
    degree = present.sum(axis=1)
    # Selecting row-major lists the neighbours of vertex 0, then those of vertex 1 and so on.
    return np.add.reduceat(values[neighbours[present]], np.cumsum(degree) - degree, axis=0)


def neighbour_mean(values: np.ndarray, neighbours: np.ndarray) -> np.ndarray:
    """Mean of the rows of ``values`` (N, W) over the neighbours of each vertex: ``y_i = sum_{j in row i} v_j / d_i``.

    ``d_i`` is the number of neighbours in row ``i``, the vertex itself included. In matrix form ``y = D^-1 A v``
    with the adjacency ``A`` of the table and ``D = diag(d)``.
    """
    return neighbour_sum(values, neighbours) / neighbour_degree(neighbours)[:, None]


def neighbour_mean_adjoint(gradient: np.ndarray, neighbours: np.ndarray) -> np.ndarray:
    """Backward rule of the neighbour mean: ``a_i = sum_{j in row i} g_j / d_j`` for ``gradient`` (N, W).

    In matrix form ``a = A D^-1 g``: the gradient is divided by the degree of its own vertex and then gathered
    over the rows of the table, the same gather as in the forward pass. The derivative of the mean is
    ``(D^-1 A)^T g = A^T D^-1 g``, a scatter. The two agree exactly when the table is symmetric, which every table
    of a mesh is; for another table the rule is not the derivative.
    """
    return neighbour_sum(gradient / neighbour_degree(neighbours)[:, None], neighbours)


def is_symmetric(neighbours: np.ndarray) -> bool:
    """True when vertex ``j`` is in the row of ``i`` exactly when ``i`` is in the row of ``j``."""
    present = neighbours != SENTINEL
    rows = np.repeat(np.arange(len(neighbours)), present.sum(axis=1))
    pairs = set(zip(rows.tolist(), neighbours[present].tolist(), strict=True))
    return all((column, row) in pairs for row, column in pairs)


def input_encoder(weights: Weights, features: np.ndarray) -> np.ndarray:
    """Encoder of the features (N, 9) to the hidden state (N, W): ``h = W_2 silu(W_0 f + b_0) + b_2``."""
    return linear(weights, "input_encoder.2", silu(linear(weights, "input_encoder.0", features)))


def graph_block(weights: Weights, block: int, hidden: np.ndarray, neighbours: np.ndarray) -> np.ndarray:
    """Graph block ``block`` on the hidden state (N, W); both halves are residual and normalise first.

    ::

        h' = h + P neighbour_mean(norm1(h)) + b_P
        h'' = h' + M_2 gelu(M_0 norm2(h') + b_0) + b_2

    ``P`` is the projection (W, W), ``M_0`` (4 W, W) and ``M_2`` (W, 4 W) are the two layers of the perceptron.
    """
    prefix = f"blocks.{block}"
    mean = neighbour_mean(layer_norm(weights, f"{prefix}.norm1", hidden), neighbours)
    hidden = hidden + linear(weights, f"{prefix}.projection", mean)
    wide = gelu(linear(weights, f"{prefix}.mlp.0", layer_norm(weights, f"{prefix}.norm2", hidden)))
    return hidden + linear(weights, f"{prefix}.mlp.2", wide)


def episode_mean(values: np.ndarray, episode_sizes: np.ndarray) -> np.ndarray:
    """Mean of the rows of ``values`` (N, W) over all vertices of each episode, fixed ones included, shape (B, W)."""
    return np.stack([values[rows].mean(axis=0) for rows in episode_rows(episode_sizes)])


def direction_head(weights: Weights, hidden: np.ndarray) -> np.ndarray:
    """Direction of each vertex (N, 3) from the normalised hidden state: ``d = tanh(W_2 silu(W_0 h + b_0) + b_2)``."""
    return np.tanh(linear(weights, "direction_head.2", silu(linear(weights, "direction_head.0", hidden))))


def scale_head(weights: Weights, hidden: np.ndarray, episode_sizes: np.ndarray) -> np.ndarray:
    """Increment of the logarithm of the step scale of each episode, shape (B, 3).

    With ``q_e`` the :func:`episode_mean` of the normalised hidden state and
    ``z_e = W_2 silu(W_0 q_e + b_0) + b_2``::

        c_e = 2 tanh(z_e / 2) - 1

    which lies in (-3, 1).
    """
    pooled = episode_mean(hidden, episode_sizes)
    logits = linear(weights, "scale_head.2", silu(linear(weights, "scale_head.0", pooled)))
    return 2.0 * np.tanh(logits / 2.0) - 1.0


def head_outputs(
    weights: Weights, neighbours: np.ndarray, episode_sizes: np.ndarray, features: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The part of the network that holds its parameters: features (N, 9) to direction and increment.

    The hidden state is the :func:`input_encoder` of the features, passed through every :func:`graph_block` and
    the LayerNorm ``output_norm``. Fixed vertices take part like free ones, with their zero features.

    Returns:
        The direction of :func:`direction_head`, shape (N, 3), and the increment of :func:`scale_head`, shape
        (B, 3).
    """
    hidden = input_encoder(weights, features)
    for block in range(block_count(weights)):
        hidden = graph_block(weights, block, hidden, neighbours)
    hidden = layer_norm(weights, "output_norm", hidden)
    return direction_head(weights, hidden), scale_head(weights, hidden, episode_sizes)


def compose(
    fixed: np.ndarray, episode_sizes: np.ndarray, log_scale: np.ndarray, direction: np.ndarray, increment: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Update (N, 3) and new logarithm of the step scale (B, 3) from the direction and the increment.

    For episode ``e`` and a free vertex ``i`` of it, per axis::

        new_log_scale_e = max(log_scale_e + c_e, MIN_LOG_SCALE)
        update_i = exp(new_log_scale_e) * d_i

    The update of a fixed vertex is zero.
    """
    new_log_scale = np.maximum(np.asarray(log_scale, dtype=np.float64) + increment, MIN_LOG_SCALE)
    scaled = np.exp(new_log_scale)[episode_index(episode_sizes)] * direction
    return np.where(fixed[:, None], 0.0, scaled), new_log_scale


def forward(
    weights: Weights,
    neighbours: np.ndarray,
    fixed: np.ndarray,
    episode_sizes: np.ndarray,
    gradient: np.ndarray,
    last_gradient: np.ndarray,
    last_update: np.ndarray,
    log_scale: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Update and new logarithm of the step scale of B packed episodes with N vertices in total, in float64.

    Args:
        weights: Parameters by name, see :data:`Weights`; width and depth follow from them.
        neighbours: Neighbour table, integers of shape (N, K): row ``i`` lists vertex ``i`` and every vertex it
            shares an edge with, by their index in the packed arrays, and ``SENTINEL`` in its unused slots. No row
            links two episodes.
        fixed: True where a vertex is held, shape (N,).
        episode_sizes: Number of vertices of each episode, positive integers of shape (B,) with sum N; the
            vertices of an episode are consecutive.
        gradient: Gradient of the incremental potential at the current iterate [N], shape (N, 3).
        last_gradient: Gradient at the iterate before [N], shape (N, 3); zero in the first iteration.
        last_update: Update of the iteration before [m], shape (N, 3); zero in the first iteration.
        log_scale: Logarithm of the step scale [m] per episode and axis, shape (B, 3).

    Returns:
        The update [m], shape (N, 3), and the new logarithm of the step scale, shape (B, 3).
    """
    _check_batch(neighbours, fixed, episode_sizes, (gradient, last_gradient, last_update), log_scale)
    features = input_features(fixed, episode_sizes, gradient, last_gradient, last_update, log_scale)
    direction, increment = head_outputs(weights, neighbours, episode_sizes, features)
    return compose(fixed, episode_sizes, log_scale, direction, increment)


FUNCTIONS = {"silu": silu, "gelu": gelu, "relu": lambda u: np.maximum(u, 0.0), "tanh": np.tanh}
"""The activation steps of a stage by name."""


def float64_stages(stages, parameters, x, sources=None, epsilon=LAYER_NORM_EPSILON) -> dict:
    """The stages in float64 NumPy, one after the other: ``outputs``, the mean ``pooled`` and the slots ``stored``.

    The steps are those of ``tensor_cores/stage.py``, which a declaration of the optimizer network is written in.
    ``x`` holds the rows that the first stage reads and ``sources[i]`` lists the rows whose mean a
    ``"neighbour_mean"`` step gives row ``i``; an empty list gives zero.
    """
    result = {"stored": {}}
    for steps in stages:
        value = kept = None
        for step in steps:
            kind, *arguments = (step,) if isinstance(step, str) else step
            if kind in ("input", "lanes"):
                value = np.asarray(x, dtype=np.float64)
            elif kind == "neighbour_mean":
                rows = result["stored"][arguments[0]]
                value = np.stack([rows[list(s)].mean(axis=0) if len(s) else 0.0 * rows[0] for s in sources])
            elif kind == "linear":
                weight = np.asarray(parameters[f"{arguments[0]}.weight"], dtype=np.float64)
                value = value @ weight.T + parameters[f"{arguments[0]}.bias"]
            elif kind in FUNCTIONS:
                value = FUNCTIONS[kind](value)
            elif kind == "layer_norm":
                value = value - value.mean(axis=1, keepdims=True)
                value = value / np.sqrt(np.square(value).mean(axis=1, keepdims=True) + epsilon)
                if arguments:
                    value = value * parameters[f"{arguments[0]}.weight"] + parameters[f"{arguments[0]}.bias"]
            elif kind == "keep":
                kept = value
            elif kind == "add":
                value = value + (result["stored"][arguments[0]] if arguments else kept)
            elif kind == "store":
                result["stored"][arguments[0]] = value
            elif kind == "pool":
                result["pooled"] = value.mean(axis=0)
            elif kind == "output":
                result["outputs"] = value[:, : arguments[0]]
            elif kind != "clear_pool":
                raise ValueError(kind)
    return result


def declared_forward(
    stages,
    weights: Weights,
    neighbours: np.ndarray,
    fixed: np.ndarray,
    gradient: np.ndarray,
    last_gradient: np.ndarray,
    last_update: np.ndarray,
    log_scale: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Update (N, 3) and new logarithm of the step scale (3,) of one mesh for the ``stages`` of any declaration.

    The frame of ``declaration.py`` in float64 around :func:`float64_stages`: the features of
    :func:`input_features`, the scale head on the pooled row and :func:`compose`. The other arguments are those of
    :func:`forward` for one episode, with ``log_scale`` of shape (3,).
    """
    sizes = np.array([len(fixed)])
    features = input_features(fixed, sizes, gradient, last_gradient, last_update, log_scale[None])
    result = float64_stages(stages, weights, features, [row[row != SENTINEL] for row in neighbours])
    logits = linear(weights, "scale_head.2", silu(linear(weights, "scale_head.0", result["pooled"])))
    increment = 2.0 * np.tanh(logits / 2.0) - 1.0
    update, new_log_scale = compose(fixed, sizes, log_scale[None], result["outputs"], increment[None])
    return update, new_log_scale[0]


def unit_length(values: np.ndarray) -> np.ndarray:
    """``values`` divided by their Euclidean norm over all entries; an all-zero array stays zero.

    With ``p = max |values|`` (1 where that is zero) and ``n = sqrt(sum((values / p)^2))`` (1 where that is zero)
    the result is ``values / p / n``. The division by the peak is the order in which the float32 network avoids
    squares outside its range.
    """
    peak = np.abs(values).max()
    scaled = values / (peak if peak > 0.0 else 1.0)
    norm = math.sqrt(np.square(scaled).sum())
    return scaled / (norm if norm > 0.0 else 1.0)


def normalize_episodes(gradient: np.ndarray, episode_sizes: np.ndarray) -> np.ndarray:
    """Backward rule at the direction: the rows of each episode of ``gradient`` (N, 3) get :func:`unit_length`.

    In the forward pass the direction passes unchanged. In the backward pass the gradient that reaches it is
    replaced, episode by episode, by itself divided by its Euclidean norm over the 3 * size entries of the
    episode. The loss of an episode scales with its mass, stiffness and time step; after the rule every episode
    of a batch weighs the same. An episode whose gradient is zero keeps a zero gradient.
    """
    normalized = np.empty_like(gradient, dtype=np.float64)
    for rows in episode_rows(episode_sizes):
        normalized[rows] = unit_length(gradient[rows])
    return normalized


def normalize_rows(gradient: np.ndarray) -> np.ndarray:
    """Backward rule at the increment: each row of ``gradient`` (B, 3) gets :func:`unit_length`.

    In the forward pass the increment passes unchanged. In the backward pass the gradient that reaches the
    increment of an episode is replaced by itself divided by its Euclidean norm over the three axes.
    """
    return np.stack([unit_length(row) for row in gradient])


def head_gradients(
    fixed: np.ndarray,
    episode_sizes: np.ndarray,
    log_scale: np.ndarray,
    direction: np.ndarray,
    increment: np.ndarray,
    update_gradient: np.ndarray,
    log_scale_gradient: np.ndarray,
    *,
    step: float = DIFFERENCE_STEP,
) -> tuple[np.ndarray, np.ndarray]:
    """Gradients that the backward pass of the network hands to the direction and to the increment.

    The upstream gradients ``update_gradient`` (N, 3) and ``log_scale_gradient`` (B, 3) are pulled back through
    :func:`compose` by central differences with ``step``, then normalised with :func:`normalize_episodes` and
    :func:`normalize_rows`. The derivative of the floor is zero below it and one above it. At the floor itself it
    does not exist (torch took one there), so a sum ``log_scale + increment`` within ``step`` of ``MIN_LOG_SCALE``
    is refused.

    Returns:
        The gradient with respect to the direction, shape (N, 3), and to the increment, shape (B, 3).
    """
    log_scale = np.asarray(log_scale, dtype=np.float64)
    if np.any(np.abs(log_scale + increment - MIN_LOG_SCALE) <= step):
        raise ValueError(f"A step scale lies within {step} of its floor, where its derivative does not exist.")
    upstream = (np.asarray(update_gradient, dtype=np.float64), np.asarray(log_scale_gradient, dtype=np.float64))
    if upstream[0].shape != direction.shape or upstream[1].shape != increment.shape:
        raise ValueError(
            f"The upstream gradients need the shapes {direction.shape} and {increment.shape}, got "
            f"{upstream[0].shape} and {upstream[1].shape}."
        )
    to_direction = _pull_back(
        lambda trial: compose(fixed, episode_sizes, log_scale, trial, increment), direction, upstream, step
    )
    to_increment = _pull_back(
        lambda trial: compose(fixed, episode_sizes, log_scale, direction, trial), increment, upstream, step
    )
    return normalize_episodes(to_direction, episode_sizes), normalize_rows(to_increment)


def expected_parameter_gradient(
    weights: Weights,
    neighbours: np.ndarray,
    fixed: np.ndarray,
    episode_sizes: np.ndarray,
    gradient: np.ndarray,
    last_gradient: np.ndarray,
    last_update: np.ndarray,
    log_scale: np.ndarray,
    update_gradient: np.ndarray,
    log_scale_gradient: np.ndarray,
    *,
    step: float = DIFFERENCE_STEP,
) -> dict[str, np.ndarray]:
    """Gradient of every parameter array that the backward pass of the network produces, in float64.

    The first eight arguments are those of :func:`forward`. ``update_gradient`` (N, 3) and ``log_scale_gradient``
    (B, 3) are the upstream gradients of a loss with respect to the update and to the new logarithm of the step
    scale; the trainer sends the gradient of the potential at the updated positions as the first and zero as the
    second.

    The result is built in two steps. :func:`head_gradients` gives the gradients ``a`` (N, 3) at the direction
    and ``b`` (B, 3) at the increment, which carry the two normalisation rules. Then, for every entry ``t`` of
    every parameter array, the central difference of :func:`head_outputs` with ``step`` gives::

        gradient_t = sum(a * d direction / d t) + sum(b * d increment / d t)

    The inputs receive no gradient. :func:`head_outputs` is differentiated as it stands, which is the backward
    pass of the network only for a symmetric neighbour table, see :func:`neighbour_mean_adjoint`; another table
    is refused.

    One call evaluates :func:`head_outputs` twice per parameter, which is affordable for tiny networks only.
    Measured on the aarch64 development machine: about 0.14 s at width 8 and depth 1 with 12 vertices, 0.6 s at
    width 16 and depth 1 with 12 vertices and 1.0 s with 30, 1.5 s at width 12 and depth 2 with 30 vertices, and
    two minutes at width 96 and depth 1 with 24 vertices. For the accuracy against autograd see the module
    docstring.

    Returns:
        One float64 array per entry of ``weights``, of the same shape.
    """
    _check_batch(neighbours, fixed, episode_sizes, (gradient, last_gradient, last_update), log_scale)
    if not is_symmetric(neighbours):
        raise ValueError("The neighbour table is not symmetric, so the backward rule of its mean is not a derivative.")
    features = input_features(fixed, episode_sizes, gradient, last_gradient, last_update, log_scale)
    parameters = {name: np.array(array, dtype=np.float64) for name, array in weights.items()}
    direction, increment = head_outputs(parameters, neighbours, episode_sizes, features)
    cotangents = head_gradients(
        fixed, episode_sizes, log_scale, direction, increment, update_gradient, log_scale_gradient, step=step
    )

    def gradient_of(name: str) -> np.ndarray:
        def outputs(trial: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            return head_outputs({**parameters, name: trial}, neighbours, episode_sizes, features)

        return _pull_back(outputs, parameters[name], cotangents, step)

    return {name: gradient_of(name) for name in parameters}


def _pull_back(
    function: Callable[[np.ndarray], Sequence[np.ndarray]],
    point: np.ndarray,
    cotangents: Sequence[np.ndarray],
    step: float,
) -> np.ndarray:
    """Pull ``cotangents`` back through ``function`` at ``point`` by central differences, shape of ``point``.

    Entry ``t`` of the result is ``sum_k sum(cotangents[k] * d outputs[k] / d point_t)``. The outputs at
    ``point_t + step`` and ``point_t - step`` are subtracted before they are weighted, so an output that an entry
    does not reach adds exactly zero instead of the rounding of a large sum.
    """
    gradient = np.empty_like(point)
    trial = point.copy()
    for index in np.ndindex(point.shape):
        trial[index] = point[index] + step
        above = function(trial)
        trial[index] = point[index] - step
        below = function(trial)
        trial[index] = point[index]
        gradient[index] = sum(
            np.vdot(cotangent, high - low) for cotangent, high, low in zip(cotangents, above, below, strict=True)
        ) / (2.0 * step)
    return gradient


def _check_batch(
    neighbours: np.ndarray,
    fixed: np.ndarray,
    episode_sizes: np.ndarray,
    vectors: Sequence[np.ndarray],
    log_scale: np.ndarray,
) -> None:
    """Refuse packed arrays whose shapes or types do not fit each other or whose table links two episodes."""
    episode_sizes = np.asarray(episode_sizes)
    if episode_sizes.ndim != 1 or not np.issubdtype(episode_sizes.dtype, np.integer) or np.any(episode_sizes < 1):
        raise ValueError(f"Episode sizes must be positive integers of shape (B,), got {episode_sizes!r}.")
    count = int(episode_sizes.sum())
    if fixed.shape != (count,) or fixed.dtype != np.bool_:
        raise ValueError(f"The fixed mask must be boolean of shape ({count},), got {fixed.dtype} {fixed.shape}.")
    if any(np.shape(vector) != (count, 3) for vector in vectors):
        raise ValueError(f"Gradient, last gradient and last update need shape ({count}, 3).")
    if np.shape(log_scale) != (len(episode_sizes), 3):
        raise ValueError(f"The step scale needs shape ({len(episode_sizes)}, 3), got {np.shape(log_scale)}.")
    if neighbours.ndim != 2 or len(neighbours) != count or not np.issubdtype(neighbours.dtype, np.integer):
        raise ValueError(f"The neighbour table must hold integers in {count} rows, got {neighbours.shape}.")
    present = neighbours != SENTINEL
    if not present.any(axis=1).all() or neighbours[present].min() < 0 or neighbours[present].max() >= count:
        raise ValueError(f"Every row of the neighbour table must list at least one of the {count} vertices.")
    segments = episode_index(episode_sizes)
    if np.any(segments[neighbours[present]] != np.repeat(segments, present.sum(axis=1))):
        raise ValueError("A row of the neighbour table lists a vertex of another episode.")


def drawn_weights(rng: np.random.Generator, declaration: NetworkDeclaration) -> NetworkWeights:
    """Draw float32 parameters of the network of ``declaration`` in which every layer acts.

    Weight and bias of a linear layer with ``n`` inputs are uniform in ``[-1 / sqrt(n), 1 / sqrt(n)]``, the last
    layer of both heads included. The gain of a LayerNorm is uniform in [0.5, 1.5] and its offset normal with
    standard deviation 0.2. A new network differs: its LayerNorms have gain one and offset zero, and the last
    layers of its heads give a zero direction and no increment, which would hide most of the network from a
    comparison.
    """
    shapes = declaration.shapes
    arrays = {}
    for name, shape in shapes.items():
        layer, kind = name.rsplit(".", 1)
        inputs = shapes[f"{layer}.weight"][1:]
        if not inputs:
            values = rng.uniform(0.5, 1.5, shape) if kind == "weight" else rng.normal(0.0, 0.2, shape)
        else:
            bound = 1.0 / math.sqrt(inputs[0])
            values = rng.uniform(-bound, bound, shape)
        arrays[name] = values.astype(np.float32)
    return NetworkWeights(declaration, arrays)


def drawn_declaration(rng: np.random.Generator) -> NetworkDeclaration:
    """Draw a declaration within the limits of the float32 and of the tensor-core kernels.

    One to three stages of 32 or 64 columns, each with the layer ``"shared"``; a stage behind the first reads the
    neighbour mean of the rows that the stage before stored. Among the draws: every activation, behind a layer
    and on its own; LayerNorms with and without a name, one of them in front of the layer that several stages
    use; a residual perceptron of up to 512 units; a row added from a slot right behind a layer and behind its
    activation; the ``"pool"`` in any stage.
    """
    width, count = int(rng.choice((32, 64))), int(rng.integers(1, 4))
    pooled = int(rng.integers(count))
    units = {"encoder": width, "shared": width, "direction": 3, "scale_head.0": int(rng.choice((4, 32, 96)))}

    def activation() -> tuple:
        return (str(rng.choice(("silu", "gelu", "relu", "tanh"))),)

    stages = []
    for index in range(count):
        first = [("input", 9), ("linear", "encoder"), activation(), ("layer_norm", "norm")]
        steps = [("neighbour_mean", index - 1, width)] if index else first
        steps.append(("linear", "shared"))
        if index and rng.random() < 0.5:
            steps.append(("add", index - 1))
        steps.append(activation())
        if index and rng.random() < 0.5:
            steps.append(("add", index - 1))
        if rng.random() < 0.7:
            units |= {f"wide.{index}": int(rng.choice((width, 128, 512))), f"narrow.{index}": width}
            steps += [("keep",), ("layer_norm", f"norm.{index}"), ("linear", f"wide.{index}"), activation()]
            steps += [("linear", f"narrow.{index}"), ("add",)]
        if rng.random() < 0.5:
            steps += [("layer_norm",), activation()]
        last = index == count - 1
        if index == pooled:
            # The tensor-core kernels pool a LayerNorm without a name, or one they fold into the layer behind.
            steps += [("layer_norm", "pooled") if last and rng.random() < 0.5 else ("layer_norm",), ("pool",)]
        steps += [("linear", "direction"), ("tanh",), ("output", 3)] if last else [("store", index)]
        stages.append(steps)
    return NetworkDeclaration(stages, units)


def random_weights(rng: np.random.Generator, width: int, depth: int) -> NetworkWeights:
    """:func:`drawn_weights` of the bundled family at ``width`` and ``depth``."""
    return drawn_weights(rng, bundled(width, depth))


def grid_tetrahedra(cells: tuple[int, int, int]) -> np.ndarray:
    """Tetrahedra of a box of ``cells[0] * cells[1] * cells[2]`` cubes, int32 of shape (6 * cubes, 4).

    Vertex ``(i, j, k)`` of the grid has the index ``(i * (cells[1] + 1) + j) * (cells[2] + 1) + k``. Each cube is
    split into the six tetrahedra that share its diagonal from corner (0, 0, 0) to corner (1, 1, 1): one per order
    in which the three axes are walked from the first corner to the second. The split of a cube matches that of
    its neighbours on their common face, and every vertex of the grid belongs to a tetrahedron.
    """
    counts = np.array(cells) + 1
    strides = np.array([counts[1] * counts[2], counts[2], 1])
    corners = np.stack(np.meshgrid(*(np.arange(count) for count in cells), indexing="ij"), axis=-1).reshape(-1, 3)
    first = corners @ strides
    tetrahedra = []
    for order in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
        walk = np.cumsum(strides[list(order)])
        tetrahedra.append(np.stack((first, first + walk[0], first + walk[1], first + walk[2]), axis=1))
    return np.concatenate(tetrahedra).astype(np.int32)


def tetrahedron_edges(tetrahedra: np.ndarray) -> np.ndarray:
    """All six edges of every tetrahedron (T, 4), int32 of shape (6 T, 2); a shared edge appears once per element."""
    pairs = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
    return np.concatenate([tetrahedra[:, pair] for pair in pairs]).astype(np.int32)


def neighbour_table(edges: np.ndarray, vertex_count: int) -> np.ndarray:
    """Neighbour table of one mesh from its undirected ``edges`` (M, 2), int32 of shape (vertex_count, K).

    Row ``i`` lists vertex ``i`` and every vertex it shares an edge with in ascending order, then ``SENTINEL`` up
    to the largest row length ``K``. The table is symmetric.
    """
    rows = [{vertex} for vertex in range(vertex_count)]
    for first, second in edges.tolist():
        rows[first].add(second)
        rows[second].add(first)
    table = np.full((vertex_count, max(len(row) for row in rows)), SENTINEL, dtype=np.int32)
    for vertex, row in enumerate(rows):
        table[vertex, : len(row)] = sorted(row)
    return table


@dataclasses.dataclass(frozen=True, eq=False)
class Episode:
    """Mesh and network inputs of one episode with V vertices."""

    edges: np.ndarray
    """Undirected edges of the mesh, int32 of shape (M, 2)."""
    fixed: np.ndarray
    """True where a vertex is held, shape (V,)."""
    gradient: np.ndarray
    """Gradient of the incremental potential [N], float32 of shape (V, 3)."""
    last_gradient: np.ndarray
    """Gradient at the iterate before [N], float32 of shape (V, 3)."""
    last_update: np.ndarray
    """Update of the iteration before [m], float32 of shape (V, 3)."""
    log_scale: np.ndarray
    """Logarithm of the step scale [m] per axis, float32 of shape (3,)."""


@dataclasses.dataclass(frozen=True, eq=False)
class Batch:
    """Packed episodes; the fields are the arguments of :func:`forward` after the weights, in its order."""

    neighbours: np.ndarray
    """Neighbour table of all N vertices, int32 of shape (N, K)."""
    fixed: np.ndarray
    """True where a vertex is held, shape (N,)."""
    episode_sizes: np.ndarray
    """Number of vertices of each episode, int32 of shape (B,)."""
    gradient: np.ndarray
    """Gradient of the incremental potential [N], float32 of shape (N, 3)."""
    last_gradient: np.ndarray
    """Gradient at the iterate before [N], float32 of shape (N, 3)."""
    last_update: np.ndarray
    """Update of the iteration before [m], float32 of shape (N, 3)."""
    log_scale: np.ndarray
    """Logarithm of the step scale [m] per episode and axis, float32 of shape (B, 3)."""


def random_episode(
    rng: np.random.Generator,
    tetrahedra: np.ndarray,
    *,
    fixed_count: int = 0,
    gradient_scale: float = 1.0,
    history: bool = True,
) -> Episode:
    """Draw the inputs of one episode on the mesh of ``tetrahedra`` (T, 4), whose vertices all belong to an element.

    * Gradient: each row is a standard normal vector times ``gradient_scale`` times the exponential of a standard
      normal number, so the rows span orders of magnitude and the largest leave the linear range of the soft clip.
    * Last gradient: 0.6 times the gradient plus 0.4 ``gradient_scale`` times a standard normal vector.
    * Logarithm of the step scale: ``ln(1e-4)`` plus a uniform number in [-1, 1] per axis.
    * Last update: a standard normal vector times twice the step scale of its axis.
    * Fixed rows: ``fixed_count`` different vertices, uniformly drawn. Their inputs keep the values drawn above,
      which the network must ignore.

    Without ``history`` the last gradient and the last update are zero, as in the first iteration of a time step.
    """
    count = int(tetrahedra.max()) + 1
    gradient = gradient_scale * rng.standard_normal((count, 3)) * np.exp(rng.standard_normal((count, 1)))
    last_gradient = 0.6 * gradient + 0.4 * gradient_scale * rng.standard_normal((count, 3))
    log_scale = math.log(1.0e-4) + rng.uniform(-1.0, 1.0, 3)
    last_update = 2.0 * np.exp(log_scale) * rng.standard_normal((count, 3))
    fixed = np.zeros(count, dtype=bool)
    fixed[rng.choice(count, size=fixed_count, replace=False)] = True
    if not history:
        last_gradient = np.zeros((count, 3))
        last_update = np.zeros((count, 3))
    return Episode(
        tetrahedron_edges(tetrahedra),
        fixed,
        gradient.astype(np.float32),
        last_gradient.astype(np.float32),
        last_update.astype(np.float32),
        log_scale.astype(np.float32),
    )


def pack(episodes: Sequence[Episode]) -> Batch:
    """Join ``episodes`` into one batch: the vertices of each follow those of the episodes before."""
    tables = [neighbour_table(episode.edges, len(episode.fixed)) for episode in episodes]
    sizes = np.array([len(table) for table in tables], dtype=np.int32)
    neighbours = np.full((int(sizes.sum()), max(table.shape[1] for table in tables)), SENTINEL, dtype=np.int32)
    for rows, table in zip(episode_rows(sizes), tables, strict=True):
        neighbours[rows, : table.shape[1]] = np.where(table == SENTINEL, SENTINEL, table + rows.start)
    return Batch(
        neighbours,
        np.concatenate([episode.fixed for episode in episodes]),
        sizes,
        np.concatenate([episode.gradient for episode in episodes]),
        np.concatenate([episode.last_gradient for episode in episodes]),
        np.concatenate([episode.last_update for episode in episodes]),
        np.stack([episode.log_scale for episode in episodes]),
    )
