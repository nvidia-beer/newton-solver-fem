# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# The network is adapted and modified from NeDO (https://github.com/zhojyu/nedo), Apache-2.0.
"""Float64 NumPy reference of the optimizer network and of the two rules of its backward pass, with the small cases
the tests share.

The network reads, for the N vertices of one episode, the gradient of the incremental potential, the gradient of
the iteration before and the update of the iteration before, and returns an update [m] per vertex and a new
logarithm of the step scale [m] per axis. It runs in three parts:

* :func:`input_features` scales and clips the inputs; it has no parameters.
* The layers hold every parameter. They give a direction in (-1, 1) per vertex and axis and, through
  :func:`scale_head`, an increment in (-3, 1) per axis.
* :func:`compose` adds the increment to the logarithm of the step scale, floors it and scales the direction.

:func:`forward` writes the layers of the bundled family out by hand, and :func:`declared_forward` is the same
frame around the stages of any declaration. The backward pass that trains the network is the derivative of that
function except for two rules, each given here as a function: :func:`normalize_episodes` and
:func:`normalize_rows`.

The network has fixed rows and no other kind of inactive row, and no episode reads another: an implementation
that packs several episodes into its arrays is compared episode by episode.

The constants below are written out and not imported from the package, so a constant changed there fails the
comparison with this file.

Validation. This file states what ``OptimizerNetwork`` computed, the torch module that trained the bundled weights
``examples/assets/neural_soft_optimizer.npz``. On 2026-12-10 it was compared with that module as it stood in
``newton_solver_fem/_src/solvers/neural_soft_optimizer/network.py`` (SHA-256
``d2bad90cd580260ca1fb4726f9c45dd80925455c582c47756a67f49c4a8e432e``) under torch 2.10.0+cu130 and NumPy 2.5.4, with
the module in float64 on the CPU. Differences of the update are given in units of the step scale of its axis,
``exp(new_log_scale)``, in which a direction is of order one.

* :func:`forward`: random weights of widths 8, 16 and 96 at depths 1 and 2, a new network of the module, and the
  bundled weights on the Baymax mesh of 8,965 vertices. The cases were one episode and three packed episodes. With
  and without history; no, some and all rows fixed; gradient scales 1e-3, 1 and 50; a zero gradient with and
  without history; a quarter to half of the features beyond 9, where the soft clip saturates; the logarithm of
  the step scale at its floor on all axes and on two of the three. The update differed by at most 6.2e-15 and the
  new logarithm of the step scale by at most 5e-14.
* ``TINY``: in float64 the module bounded its two divisors by the float64 tiny, not by the float32 tiny of this
  file. Every case above was therefore compared twice, with the same result: this file given the float64 tiny
  against the module, and this file as it is against the module given the float32 tiny. In two of the cases the
  two bounds give updates more than a tenth of the step scale apart.
* The two rules against the autograd functions of the module: at most 2.3e-16.
* The module in float32, the precision it trained and ran in, in the same cases: its update within 3.4e-6 and
  its logarithm of the step scale within 3e-6 of this file. One case was worse, with 4e-5 in the logarithm of the
  step scale: Baymax with a zero gradient and no history. All 8,965 hidden rows are equal there, and their float32
  mean, summed in sequence, was off by 2.6e-4.

The Warp kernels of the solver and ``torch_network.TorchNetwork``, the module that the trainer differentiates, are
tested against this file.
"""

import dataclasses
import importlib.util
import math
import runpy
import unittest
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from newton_solver_fem._src.solvers.neural_soft_optimizer.declaration import NetworkDeclaration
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

Weights = Mapping[str, np.ndarray]
"""Parameters by name: ``NetworkWeights.arrays`` or float64 copies of them."""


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


def free_rms(gradient: np.ndarray, fixed: np.ndarray) -> float:
    """Root mean square of ``gradient`` (N, 3) over the free components of the episode.

    With ``g`` the free rows, ``p = max |g|`` over their components (1 where that is zero) and
    ``c = max(3 * number of free rows, 1)``::

        r = max(p * sqrt(max(sum((g / p)^2) / c, TINY)), TINY)

    That is ``sqrt(sum(g^2) / c)``, bounded below by ``TINY``; the division by the peak is the order in which the
    float32 network avoids squares outside its range. Fixed rows do not count.
    """
    free = gradient[~fixed]
    peak = np.abs(free).max(initial=0.0)
    scaled = free / (peak if peak > 0.0 else 1.0)
    mean_square = np.square(scaled).sum() / max(free.size, 1)
    return max(peak * math.sqrt(max(mean_square, TINY)), TINY)


def input_features(episode: "Episode") -> np.ndarray:
    """The nine inputs of each vertex, shape (N, 9).

    For a free vertex ``i``, with ``r`` of :func:`free_rms` and the step scale ``s = max(exp(log_scale), TINY)``
    per axis::

        f_i = [soft_clip(gradient_i / r), soft_clip(last_gradient_i / r), soft_clip(last_update_i / s)]

    The row of a fixed vertex is zero whatever its inputs hold.
    """
    free = ~episode.fixed[:, None]
    gradient, last_gradient, last_update = (
        np.where(free, np.asarray(vector, dtype=np.float64), 0.0)
        for vector in (episode.gradient, episode.last_gradient, episode.last_update)
    )
    rms = free_rms(gradient, episode.fixed)
    step = np.maximum(np.exp(np.asarray(episode.log_scale, dtype=np.float64)), TINY)
    return np.concatenate(
        (soft_clip(gradient / rms), soft_clip(last_gradient / rms), soft_clip(last_update / step)), axis=1
    )


def neighbour_mean(values: np.ndarray, neighbours: np.ndarray) -> np.ndarray:
    """Mean of the rows of ``values`` (N, W) over the neighbours of each vertex: ``y_i = sum_{j in row i} v_j / d_i``.

    ``d_i`` is the number of entries of row ``i`` of the table (N, K) that are not ``SENTINEL``, the vertex itself
    included and at least one. In matrix form ``y = D^-1 A v`` with the adjacency ``A`` of the table and
    ``D = diag(d)``.
    """
    present = neighbours != SENTINEL
    degree = present.sum(axis=1)
    # Selecting row-major lists the neighbours of vertex 0, then those of vertex 1 and so on.
    return np.add.reduceat(values[neighbours[present]], np.cumsum(degree) - degree, axis=0) / degree[:, None]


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


def direction_head(weights: Weights, hidden: np.ndarray) -> np.ndarray:
    """Direction of each vertex (N, 3) from the normalised hidden state: ``d = tanh(W_2 silu(W_0 h + b_0) + b_2)``."""
    return np.tanh(linear(weights, "direction_head.2", silu(linear(weights, "direction_head.0", hidden))))


def scale_head(weights: Weights, pooled: np.ndarray) -> np.ndarray:
    """Increment of the logarithm of the step scale, shape (3,), from the pooled row.

    With ``q`` the mean of the pooled rows over all vertices, fixed ones included, and
    ``z = W_2 silu(W_0 q + b_0) + b_2``::

        c = 2 tanh(z / 2) - 1

    which lies in (-3, 1).
    """
    logits = linear(weights, "scale_head.2", silu(linear(weights, "scale_head.0", pooled)))
    return 2.0 * np.tanh(logits / 2.0) - 1.0


def compose(episode: "Episode", direction: np.ndarray, increment: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Update (N, 3) and new logarithm of the step scale (3,) from the direction and the increment.

    For a free vertex ``i``, per axis::

        new_log_scale = max(log_scale + c, MIN_LOG_SCALE)
        update_i = exp(new_log_scale) * d_i

    The update of a fixed vertex is zero.
    """
    new_log_scale = np.maximum(np.asarray(episode.log_scale, dtype=np.float64) + increment, MIN_LOG_SCALE)
    return np.where(episode.fixed[:, None], 0.0, np.exp(new_log_scale) * direction), new_log_scale


def forward(weights: Weights, episode: "Episode") -> tuple[np.ndarray, np.ndarray]:
    """Update [m], shape (N, 3), and new logarithm of the step scale, shape (3,), of the bundled family in float64.

    The hidden state is the :func:`input_encoder` of the :func:`input_features`, passed through every
    :func:`graph_block` and the LayerNorm ``output_norm``; the :func:`direction_head` reads its rows and the
    :func:`scale_head` their mean, and :func:`compose` gives the outputs. Width and depth follow from ``weights``.
    Fixed vertices take part like free ones, with their zero features.
    """
    neighbours = neighbour_table(episode.edges, len(episode.fixed))
    hidden = input_encoder(weights, input_features(episode))
    for block in range(block_count(weights)):
        hidden = graph_block(weights, block, hidden, neighbours)
    hidden = layer_norm(weights, "output_norm", hidden)
    return compose(episode, direction_head(weights, hidden), scale_head(weights, hidden.mean(axis=0)))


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


def declared_forward(stages, weights: Weights, episode: "Episode") -> tuple[np.ndarray, np.ndarray]:
    """The outputs of :func:`forward` for the ``stages`` of any declaration.

    The frame of ``declaration.py`` in float64 around :func:`float64_stages`: the features of
    :func:`input_features`, the :func:`scale_head` on the pooled row and :func:`compose`.
    """
    neighbours = neighbour_table(episode.edges, len(episode.fixed))
    sources = [row[row != SENTINEL] for row in neighbours]
    result = float64_stages(stages, weights, input_features(episode), sources)
    return compose(episode, result["outputs"], scale_head(weights, result["pooled"]))


def expected(weights: NetworkWeights, episode: "Episode") -> tuple[np.ndarray, np.ndarray]:
    """:func:`declared_forward` of the declaration and the arrays of ``weights``.

    NumPy warns where the inputs of a case are not finite; the outputs are compared as they come.
    """
    with np.errstate(invalid="ignore", over="ignore"):
        return declared_forward(weights.declaration.stages, weights.arrays, episode)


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

    Episode ``e`` holds ``episode_sizes[e]`` consecutive rows. In the forward pass the direction passes unchanged.
    In the backward pass the gradient that reaches it is replaced, episode by episode, by itself divided by its
    Euclidean norm over the 3 * size entries of the episode. The loss of an episode scales with its mass,
    stiffness and time step; after the rule every episode of a batch weighs the same. An episode whose gradient
    is zero keeps a zero gradient.
    """
    return np.concatenate([unit_length(part) for part in np.split(gradient, np.cumsum(episode_sizes)[:-1])])


def normalize_rows(gradient: np.ndarray) -> np.ndarray:
    """Backward rule at the increment: each row of ``gradient`` (B, 3) gets :func:`unit_length`.

    In the forward pass the increment passes unchanged. In the backward pass the gradient that reaches the
    increment of an episode is replaced by itself divided by its Euclidean norm over the three axes.
    """
    return np.stack([unit_length(row) for row in gradient])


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
            steps += [("keep",), ("layer_norm", f"norms.{index}"), ("linear", f"wide.{index}"), activation()]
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


EVERY_STEP = NetworkDeclaration(
    (
        (("input", 9), ("linear", "a"), ("silu",), ("store", 0), ("layer_norm", "norm"), ("gelu",), ("store", 1)),
        (
            ("neighbour_mean", 1, 32),
            ("linear", "b"),
            ("relu",),
            ("keep",),
            ("linear", "c"),
            ("tanh",),
            ("add",),
            ("layer_norm",),
            ("pool",),
            ("store", 2),
        ),
        (("neighbour_mean", 0, 32), ("linear", "d"), ("add", 2), ("linear", "e"), ("tanh",), ("output", 3)),
    ),
    {"a": 32, "b": 32, "c": 32, "d": 32, "e": 3, "scale_head.0": 32},
)
"""Every kind of step of a declaration in one network that both sets of kernels take.

Slot 0 is read two stages behind its ``"store"`` and by a ``"neighbour_mean"`` alone: a reader that lost sight of
it in the stage between would write other rows into its memory."""


VARIANT = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools/network_variant.py"))["DECLARATION"]
"""The second declaration of the repository."""

needs_torch = unittest.skipUnless(importlib.util.find_spec("torch") is not None, "Install the train extra for PyTorch")
"""Skips the tests that train the optimizer network where torch is not installed."""


def random_weights(rng: np.random.Generator, width: int, depth: int) -> NetworkWeights:
    """:func:`drawn_weights` of the bundled family at ``width`` and ``depth``."""
    return drawn_weights(rng, NetworkDeclaration.bundled(width, depth))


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
