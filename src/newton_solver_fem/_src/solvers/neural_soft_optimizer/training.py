# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# Adapted and modified from NeDO (https://github.com/zhojyu/nedo), Apache-2.0.
"""Self-supervised training of the optimizer network on a pool of randomised episodes of tetrahedral solids.

A step runs in Warp kernels from end to end: :class:`TrainingNetwork` evaluates the network on the episodes of a
batch and turns the gradients of their potentials into parameter gradients, and :class:`Optimizers` takes the
step of Muon and AdamW. The iterates of all episodes lie in the arrays of the pool, see :class:`PoolArrays`.

Two known differences to NeDO are kept on purpose:

* The stiffness ramp is frozen per episode. An episode takes the factor on its floor stiffness and on its
  self-contact stiffness from the training step at which it is drawn and keeps it until it is replaced, whereas
  NeDO applies the factor of the current step at every step. An episode of horizon ``H`` and budget ``B`` lives
  about ``H * B * pool_size / batch_size`` training steps, 5,760 for the longest one of the default schedule
  (128 time steps of 30 iterations, eight of twelve episodes per step), and lags the ramp by at most that.
* Training does not cap the step scale. An episode hands the logarithm of the step scale back to the network as
  the network returned it, whereas :class:`SolverNeuralSoftOptimizer` with self-contact keeps it at or below
  ``ln(travel_radius)``, ``travel_radius = gamma * query_radius / 2``. The network is therefore also trained on
  step scales that the solver would have cut.
"""

import dataclasses
import hashlib
import itertools
import json
import math
import os
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import NamedTuple

import newton
import numpy as np
import warp as wp

from ...geometry import boundary_faces
from .declaration import bundled
from .detection import SurfaceContactDetector
from .energy import IncrementalPotential, area_lumped_stiffness
from .self_contact import SelfContactPenalty
from .surface import ContactSurface
from .training_network import GROUP, TrainingNetwork
from .training_optimizers import Optimizers
from .weights import INITIAL_LOG_SCALE, UNREADABLE_ARCHIVE, NetworkWeights

CHECKPOINT_VERSION = 3
"""Version of the file written by :meth:`Trainer.save_checkpoint`; files of another version are refused.

Versions 1 and 2 were written with torch and held no pool; a file of that kind is refused as such.
"""

CONVERGENCE_WINDOW = 100
"""The convergence statistic of an iteration budget is the plain mean of its first 100 samples and from then on a
running mean in which each new sample weighs 1/100. A sample is a completed time step of that budget that ended
in a sound state with residuals that have a logarithm; see :meth:`Trainer.step`."""

# Draws of a pre-deformed start shape before the rest shape is used instead.
_PREDEFORMATION_ATTEMPTS = 8

_TET_EDGES = np.array(((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)))


@dataclasses.dataclass(frozen=True)
class TrainingConfig:
    """Schedule of one training run.

    The defaults of the schedule are the values of NeDO's released training configuration: the number of steps,
    the pool and batch size, the iteration budgets, the horizons with their unlocking, window and caps, the
    learning rates, the weight decay, the stiffness ramp and the rule for degenerate edges. Width 96 and depth 1
    are the size of its network. ``max_inverted_tets``, ``region`` and ``seed`` are this package's own.

    One training step applies one network iteration to ``batch_size`` episodes drawn from a pool of ``pool_size``.
    Step numbers count from 1; the schedules below are evaluated at the number of the step being taken.
    """

    steps: int = 500_000
    """Number of training steps of the run."""
    pool_size: int = 12
    """Number of episodes that are kept running."""
    batch_size: int = 8
    """Number of episodes that take part in one training step."""
    iteration_budgets: tuple[int, ...] = (10, 20, 30)
    """Network iterations per time step; every episode draws one of them."""
    horizons: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 64, 128)
    """Numbers of time steps after which an episode is replaced, ascending; every episode draws one of them."""
    horizon_unlock_steps: int = 5_000
    """Training steps after which one more horizon is unlocked; the first one is unlocked from the start."""
    horizon_window: int = 6
    """Episodes draw from this many of the longest unlocked horizons."""
    long_horizon: int = 32
    """A horizon of at least this many time steps is held by at most ``long_horizon_slots`` episodes at a time."""
    long_horizon_slots: int = 2
    """Largest number of episodes that hold the same long horizon."""
    initial_learning_rate: float = 1.0e-4
    """Learning rate of both optimizers at step 0."""
    final_learning_rate: float = 1.0e-7
    """Learning rate of both optimizers at the last step, reached along half a cosine."""
    weight_decay: float = 1.0e-6
    """Decoupled weight decay of both optimizers."""
    ramp_start: float = 1.0 / 300.0
    """Factor on the floor stiffness and the self-contact stiffness at step 0."""
    ramp_steps: int = 100_000
    """Training steps over which that factor grows linearly to 1."""
    max_edge_ratio: float = 4.0
    """An edge is degenerate when its length differs from its rest length by more than this factor."""
    max_degenerate_edges: float = 0.05
    """Largest fraction of degenerate edges at the end of a time step before the episode is replaced."""
    max_inverted_tets: float = 0.01
    """Largest fraction of inverted tetrahedra at the end of a time step before the episode is replaced."""
    region: float = 4.0
    """An episode is replaced once a coordinate of a vertex exceeds this distance from the origin [m]."""
    seed: int = 20261210
    """Seed of the initial weights and of every random draw of the run, a nonnegative integer.

    The default is this package's own; NeDO's released configuration has the seed 317.
    """
    width: int = 96
    """Width of the network, a positive multiple of 8: the training kernels take eight channels per thread."""
    depth: int = 1
    """Number of graph blocks of the network, at least 1."""

    def __post_init__(self):
        def positive_integers(values) -> bool:
            return len(values) > 0 and all(isinstance(value, int) and value > 0 for value in values)

        counts = (self.steps, self.pool_size, self.batch_size, self.horizon_unlock_steps, self.horizon_window)
        if not positive_integers((*counts, self.long_horizon, self.long_horizon_slots, self.ramp_steps)):
            raise ValueError("Step counts, pool size, batch size and horizon settings must be positive integers.")
        if self.batch_size > self.pool_size:
            raise ValueError(f"A batch of {self.batch_size} episodes needs a pool of at least that size.")
        if not positive_integers(self.iteration_budgets):
            raise ValueError("The iteration budgets must be a non-empty tuple of positive integers.")
        if not positive_integers(self.horizons) or list(self.horizons) != sorted(set(self.horizons)):
            raise ValueError("The horizons must be distinct positive integers in ascending order.")
        rates = (self.initial_learning_rate, self.final_learning_rate)
        if not all(math.isfinite(rate) and rate > 0.0 for rate in rates):
            raise ValueError("The learning rates must be finite and positive.")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0.0:
            raise ValueError("The weight decay must be finite and nonnegative.")
        if not 0.0 < self.ramp_start <= 1.0:
            raise ValueError("The stiffness ramp must start from a factor in (0, 1].")
        if not self.max_edge_ratio > 1.0 or not self.region > 0.0:
            raise ValueError("The edge ratio limit must exceed 1 and the region must be positive.")
        if not (0.0 <= self.max_degenerate_edges <= 1.0 and 0.0 <= self.max_inverted_tets <= 1.0):
            raise ValueError("The limits on degenerate edges and inverted tetrahedra are fractions in [0, 1].")
        if not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError(f"The seed must be a nonnegative integer, got {self.seed!r}.")
        if not isinstance(self.width, int) or self.width < 8 or self.width % 8 != 0:
            raise ValueError(
                "The training kernels take eight channels per thread, so the width must be a positive multiple of "
                f"8, got {self.width!r}."
            )
        if not isinstance(self.depth, int) or self.depth < 1:
            raise ValueError(f"The network needs at least one graph block, got a depth of {self.depth!r}.")
        for unlocked in range(1, len(self.horizons) + 1):
            window = self.horizons[max(0, unlocked - self.horizon_window) : unlocked]
            if window[0] >= self.long_horizon and len(window) * self.long_horizon_slots < self.pool_size:
                raise ValueError(
                    f"With the horizons {window} active, at most {len(window) * self.long_horizon_slots} episodes "
                    f"can hold a horizon, fewer than the pool of {self.pool_size}."
                )

    def learning_rate(self, step: int) -> float:
        """Learning rate at training step ``step``: half a cosine from the initial to the final rate."""
        progress = 0.5 * (1.0 - math.cos(math.pi * step / self.steps))
        return self.initial_learning_rate + progress * (self.final_learning_rate - self.initial_learning_rate)

    def stiffness_scale(self, step: int) -> float:
        """Factor on the floor and self-contact stiffness of an episode drawn at training step ``step``."""
        return self.ramp_start + min(step / self.ramp_steps, 1.0) * (1.0 - self.ramp_start)

    def active_horizons(self, step: int) -> tuple[int, ...]:
        """Horizons an episode drawn at training step ``step`` chooses from."""
        unlocked = min(1 + step // self.horizon_unlock_steps, len(self.horizons))
        return self.horizons[max(0, unlocked - self.horizon_window) : unlocked]


def draw_horizon(config: TrainingConfig, step: int, held: Sequence[int], rng: np.random.Generator) -> int:
    """Draw the horizon of an episode created at training step ``step``.

    ``held`` lists the horizons of the other episodes of the pool. A long horizon that already has
    ``config.long_horizon_slots`` holders is not offered.
    """
    offered = [
        horizon
        for horizon in config.active_horizons(step)
        if horizon < config.long_horizon or list(held).count(horizon) < config.long_horizon_slots
    ]
    return int(rng.choice(offered))


def initial_weights(width: int, depth: int, rng: np.random.Generator) -> NetworkWeights:
    """Draw the parameters that a network of ``width`` and ``depth`` starts with from ``rng``.

    Weight and bias of a linear layer with ``n`` inputs are uniform within ``1 / sqrt(n)`` of zero, drawn array
    by array in the order of the declaration ``bundled``. A LayerNorm starts as the identity, gain 1 and offset 0.
    The last layer of the direction head is zero and the last layer of the scale head has zero weights and the
    bias ``ln 3``: a new network proposes a zero update and leaves the step scale as it is, because the
    increment ``2 tanh(z / 2) - 1`` of its logarithm is zero at ``z = ln 3``.
    """
    declaration = bundled(width, depth)
    shapes = declaration.shapes
    arrays = {}
    for name, shape in shapes.items():
        layer, kind = name.rsplit(".", 1)
        if "norm" in layer:
            arrays[name] = (np.ones if kind == "weight" else np.zeros)(shape, dtype=np.float32)
        else:
            bound = 1.0 / math.sqrt(shapes[f"{layer}.weight"][1])
            arrays[name] = rng.uniform(-bound, bound, shape).astype(np.float32)
    for name in ("direction_head.2.weight", "direction_head.2.bias", "scale_head.2.weight"):
        arrays[name][...] = 0.0
    arrays["scale_head.2.bias"][...] = math.log(3.0)
    return NetworkWeights(declaration, arrays)


def tetrahedral_block(
    cells: Sequence[int],
    size: Sequence[float],
    *,
    grading: Sequence[float] = (1.0, 1.0, 1.0),
    jitter: float = 0.0,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return a box of hexahedral cells, each split into six positively oriented tetrahedra.

    Along axis ``a`` the cell sizes form a geometric sequence whose last entry is ``grading[a]`` times its first.
    Every vertex is then moved along each axis by a uniform random share, at most ``jitter``, of the smaller of its
    two adjacent cell sizes along that axis. The six tetrahedra of a cell walk from its low corner to its high
    corner along the six orders of the axes, which conforms between cells. A jitter below 1/6 cannot invert a
    tetrahedron: in units of its cell the three edges along such a walk are unit vectors changed by at most
    ``2 * jitter`` per component, a matrix that stays strictly diagonally dominant.

    Args:
        cells: Number of cells along x, y and z.
        size: Side lengths of the box [m].
        grading: Ratio of the last to the first cell size along each axis; 1 gives equal cells.
        jitter: Largest vertex displacement as a fraction of the adjacent cell size, in [0, 1/6).
        rng: Generator of the jitter; needed only when ``jitter`` is positive.

    Returns:
        Vertex positions [m] centred at the origin, float64 of shape (V, 3), and tetrahedra, int32 of shape (T, 4).
    """
    cells = tuple(cells)
    size = np.asarray(size, dtype=np.float64)
    grading = np.asarray(grading, dtype=np.float64)
    if len(cells) != 3 or not all(isinstance(count, int | np.integer) and count > 0 for count in cells):
        raise ValueError(f"A block needs a positive integer number of cells along each of three axes, got {cells}.")
    if size.shape != (3,) or grading.shape != (3,) or not (np.isfinite(size) & np.isfinite(grading)).all():
        raise ValueError("The size and the grading of a block must be three finite numbers each.")
    if np.any(size <= 0.0) or np.any(grading <= 0.0):
        raise ValueError("The size and the grading of a block must be positive.")
    if not 0.0 <= jitter < 1.0 / 6.0:
        raise ValueError(f"The jitter of a block must lie in [0, 1/6), got {jitter}.")
    if jitter > 0.0 and rng is None:
        raise ValueError("A block with jitter needs a random generator.")

    axes = []
    for count, length, ratio in zip(cells, size, grading, strict=True):
        steps = ratio ** (np.arange(count) / max(count - 1, 1))
        nodes = np.concatenate(([0.0], np.cumsum(steps))) * (length / steps.sum())
        if jitter > 0.0:
            steps = np.diff(nodes)
            reach = np.minimum(np.concatenate((steps[:1], steps)), np.concatenate((steps, steps[-1:])))
        else:
            reach = np.zeros(count + 1)
        axes.append((nodes - 0.5 * length, reach))
    points = np.stack(np.meshgrid(*(nodes for nodes, _ in axes), indexing="ij"), axis=-1).reshape(-1, 3)
    if jitter > 0.0:
        reach = np.stack(np.meshgrid(*(reach for _, reach in axes), indexing="ij"), axis=-1).reshape(-1, 3)
        points += jitter * reach * rng.uniform(-1.0, 1.0, points.shape)

    counts = np.asarray(cells) + 1
    low = np.arange(counts.prod()).reshape(counts)[:-1, :-1, :-1].ravel()
    strides = (counts[1] * counts[2], counts[2], 1)
    walks = []
    for order in itertools.permutations(range(3)):
        first, second, third = (strides[axis] for axis in order)
        walk = [low, low + first, low + first + second, low + first + second + third]
        # An odd order of the axes walks a mirrored path.
        if order in ((0, 2, 1), (1, 0, 2), (2, 1, 0)):
            walk[2], walk[3] = walk[3], walk[2]
        walks.append(np.stack(walk, axis=1))
    return points, np.stack(walks, axis=1).reshape(-1, 4).astype(np.int32)


def _signed_volumes(positions: np.ndarray, tets: np.ndarray) -> np.ndarray:
    """Six times the signed volume of every tetrahedron [m^3], shape (T,)."""
    corners = positions[tets]
    edges = corners[:, 1:] - corners[:, :1]
    return np.einsum("ij,ij->i", edges[:, 0], np.cross(edges[:, 1], edges[:, 2]))


class Body:
    """Host tables of one tetrahedral mesh that scene draws and episodes read.

    Args:
        points: Rest positions [m], shape (V, 3).
        tets: Vertex ids of positively oriented tetrahedra, integer array of shape (T, 4).

    Attributes:
        points: Rest positions [m] moved so that their bounding box is centred at the origin, float64, shape (V, 3).
        tets: Tetrahedra, int32, shape (T, 4).
        edges: The distinct edges of all tetrahedra, lower vertex id first, shape (M, 2).
        faces: Outward boundary triangles, shape (F, 3).
        surface: True for boundary vertices, shape (V,).
        centroids: Rest centroids of the tetrahedra [m], shape (T, 3).
        lumped_volume: Rest volume lumped to the vertices [m^3], a quarter of each tetrahedron per corner, shape (V,).
        lumped_area: Boundary area lumped to the vertices [m^2], a third of each triangle per corner, shape (V,).
        extent: Longest side of the bounding box [m].
        median_edge: Median rest length of ``edges`` [m], the size of the elements that the self-contact lengths
            of :meth:`SceneDistribution.contact_lengths` follow.
    """

    def __init__(self, points, tets):
        points = np.asarray(points, dtype=np.float64)
        tets = np.asarray(tets)
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError("The rest positions of a training mesh must be finite with shape (V, 3).")
        if tets.ndim != 2 or tets.shape[1] != 4 or len(tets) == 0 or not np.issubdtype(tets.dtype, np.integer):
            raise ValueError("The tetrahedra of a training mesh must be a non-empty integer array of shape (T, 4).")
        if tets.min() < 0 or tets.max() >= len(points) or len(np.unique(tets)) != len(points):
            raise ValueError("The tetrahedra of a training mesh must use every vertex and no other index.")
        volumes = _signed_volumes(points, tets) / 6.0
        if not np.all(volumes > 0.0):
            raise ValueError("Every tetrahedron of a training mesh must be positively oriented at rest.")

        self.points = points - 0.5 * (points.min(axis=0) + points.max(axis=0))
        self.tets = tets.astype(np.int32)
        self.edges = np.unique(np.sort(self.tets[:, _TET_EDGES].reshape(-1, 2), axis=1), axis=0)
        self.faces = boundary_faces(self.tets)[0]
        self.surface = np.zeros(len(points), dtype=bool)
        self.surface[self.faces] = True
        self.centroids = self.points[self.tets].mean(axis=1)
        self.lumped_volume = np.zeros(len(points))
        np.add.at(self.lumped_volume, self.tets.reshape(-1), np.repeat(volumes / 4.0, 4))
        self.lumped_area = area_lumped_stiffness(self.points, self.faces, 1.0)
        self.extent = float(np.ptp(self.points, axis=0).max())
        lengths = np.linalg.norm(self.points[self.edges[:, 1]] - self.points[self.edges[:, 0]], axis=1)
        self.median_edge = float(np.median(lengths))


@dataclasses.dataclass(frozen=True)
class Scene:
    """One drawn episode: material, loads and start state of a body. ``V`` vertices, ``T`` tetrahedra."""

    dt: float
    """Time step [s]."""
    young_modulus: np.ndarray
    """Young's modulus of every tetrahedron [Pa], shape (T,)."""
    poisson_ratio: float
    """Poisson ratio."""
    density: float
    """Mass density [kg/m^3]."""
    mass_damping: float
    """Mass-proportional damping rate [1/s]."""
    gravity: np.ndarray
    """Gravitational acceleration [m/s^2], shape (3,)."""
    positions: np.ndarray
    """Start positions [m], shape (V, 3)."""
    velocities: np.ndarray
    """Start velocities [m/s], shape (V, 3)."""
    fixed: np.ndarray
    """True for vertices that are held at their start position, shape (V,)."""
    floor_stiffness: float
    """Penalty of the floor z = 0 before the ramp [N/m^3]; 0 without a floor."""
    spring_stiffness: float
    """Stiffness of the spring patch in total over its vertices [N/m]; 0 without a spring."""
    spring_weights: np.ndarray
    """Share of each vertex in the spring stiffness, shape (V,); the entries of a patch sum to 1."""
    spring_velocity: np.ndarray
    """Velocity of the spring target [m/s], shape (3,)."""
    spring_release: float
    """Time [s] after which the spring is gone."""


def _log_uniform(rng: np.random.Generator, low: float, high: float) -> float:
    return math.exp(rng.uniform(math.log(low), math.log(high)))


def _unit_vector(rng: np.random.Generator) -> np.ndarray:
    """A direction drawn uniformly from the sphere."""
    vector = rng.normal(size=3)
    return vector / np.linalg.norm(vector)


def _rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rotation matrix about the unit vector ``axis`` by ``angle`` [rad]."""
    x, y, z = axis
    cross = np.array(((0.0, -z, y), (z, 0.0, -x), (-y, x, 0.0)))
    return np.eye(3) + math.sin(angle) * cross + (1.0 - math.cos(angle)) * cross @ cross


def _wave(points: np.ndarray, extent: float, periods: tuple[float, float], rng: np.random.Generator) -> np.ndarray:
    """A plane sine wave of random direction and phase with between ``periods`` cycles across the body, shape (P,)."""
    cycles = rng.uniform(*periods) * (points @ _unit_vector(rng)) / extent
    return np.sin(2.0 * math.pi * (cycles + rng.random()))


@dataclasses.dataclass(frozen=True)
class SceneDistribution:
    """Ranges from which the material, the loads and the start state of an episode are drawn.

    A pair is a closed range ``(low, high)``; "log-uniform" ranges are sampled uniformly in the logarithm. A
    probability is the share of episodes with that feature.
    """

    time_steps: tuple[float, ...] = (1.0 / 60.0, 1.0 / 120.0, 1.0 / 240.0, 1.0 / 300.0)
    """Time steps [s]; one is chosen with equal probability."""
    young_modulus: tuple[float, float] = (5.0e3, 5.0e5)
    """Young's modulus [Pa], log-uniform."""
    poisson_ratio: tuple[float, float] = (0.2, 0.45)
    """Poisson ratio, uniform."""
    density: tuple[float, float] = (50.0, 2000.0)
    """Mass density [kg/m^3], log-uniform."""
    mass_damping: tuple[float, float] = (0.0, 8.0)
    """Mass-proportional damping rate [1/s], uniform."""
    heterogeneous_probability: float = 0.2
    """Share of episodes whose Young's modulus is multiplied by a smooth field over the body."""
    heterogeneous_factor: tuple[float, float] = (1.0, 100.0)
    """Smallest and largest value of that field."""
    gravity: float = 9.81
    """Magnitude of the gravitational acceleration [m/s^2]; it points along -z unless tilted."""
    weightless_probability: float = 0.1
    """Share of episodes without gravity."""
    tilted_probability: float = 0.2
    """Share of episodes whose gravity is tilted away from -z."""
    gravity_tilt: float = math.radians(30.0)
    """Largest tilt [rad]; the tilt is uniform up to it, about a uniform azimuth."""
    upright_probability: float = 0.5
    """Share of episodes whose body is turned about z only; the others are turned about a random axis."""
    floor_clearance: tuple[float, float] = (1.0e-4, 0.5)
    """Height of the lowest vertex above the floor at the start [m], log-uniform."""
    downward_speed: tuple[float, float] = (0.0, 4.0)
    """Start speed along -z [m/s], uniform."""
    horizontal_speed: tuple[float, float] = (-3.0, 3.0)
    """Start velocity along x and along y [m/s], uniform."""
    spin: tuple[float, float] = (0.0, 10.0)
    """Start angular speed about a random axis through the centre [rad/s], uniform."""
    predeformed_probability: float = 0.3
    """Share of episodes that start stretched and bent."""
    stretch: tuple[float, float] = (0.6, 1.6)
    """Stretch of the start shape along each axis of the body, log-uniform."""
    displacement: float = 0.1
    """Largest smooth displacement of the start shape as a fraction of the body's extent; uniform up to it."""
    floor_stiffness: tuple[float, float] = (2.0e6, 5.0e7)
    """Penalty of the floor before the ramp [N/m^3], log-uniform."""
    floorless_probability: float = 0.1
    """Share of episodes without a floor."""
    spring_probability: float = 0.3
    """Share of episodes with a spring on a surface patch."""
    spring_stiffness: tuple[float, float] = (1.0e2, 1.0e4)
    """Spring stiffness in total over the patch [N/m], log-uniform."""
    spring_speed: tuple[float, float] = (0.1, 2.0)
    """Speed of the spring target in a random direction [m/s], uniform."""
    spring_release: tuple[float, float] = (0.0, 0.5)
    """Time after which the spring is gone [s], uniform."""
    fixed_probability: float = 0.1
    """Share of episodes with a patch of fixed vertices."""
    patch_radius: tuple[float, float] = (0.05, 0.3)
    """Radius of a spring or fixed patch as a fraction of the body's extent, uniform."""
    contact_query_radius: float = 0.01
    """Distance [m] below which self-contact pairs are recorded at the start of a time step.

    This and the two lengths below hold for a mesh whose median edge is at least ``contact_reference_edge``; a
    finer mesh takes shorter ones, see :meth:`contact_lengths`.
    """
    contact_radius: float = 0.0015
    """Distance [m] below which a recorded pair is pushed apart."""
    contact_rest_exclusion: float = 0.0025
    """Rest distance [m] below which a pair never counts as self-contact."""
    contact_reference_edge: float = 0.008
    """Median edge length [m] of a mesh below which its three contact lengths shrink in proportion to it; 0
    keeps the lengths above on every mesh. See :meth:`contact_lengths`."""
    contact_stiffness: float = 1000.0
    """Self-contact stiffness before the ramp [N/m]."""
    contact_capacity: int = 256
    """Self-contact pairs recorded per boundary vertex and per boundary edge, a positive integer.

    Detection takes the same time at any capacity. Baymax at half size, with a median edge of 9 mm, sets the
    default: at rest its fullest rows hold 35 vertex-triangle and 59 edge-edge pairs, against 13 and 24 at full
    size, and in the first 3,000 steps of a run on the default meshes they held 121 and 126. A full row keeps
    its lowest ids, not its nearest pairs, and a dropped pair is missing from the potential of that time step,
    which stays a potential. A mesh whose rows are full at rest is therefore refused when the trainer is built.
    Crushed bodies still overflow their rows in bursts: a run of 6,000 steps on the default meshes dropped
    425,038 pairs, all of them in the half-size Baymax slot during five consecutive time steps of one episode.
    :meth:`Trainer.step` reports the count.
    """

    def __post_init__(self):
        fields = dataclasses.asdict(self)
        for name, value in fields.items():
            values = value if isinstance(value, tuple) else (value,)
            if not all(math.isfinite(entry) for entry in values):
                raise ValueError(f"The scene range {name!r} must be finite, got {value}.")
            if name.endswith("_probability") and not 0.0 <= value <= 1.0:
                raise ValueError(f"The scene probability {name!r} must lie in [0, 1], got {value}.")
            if isinstance(value, tuple) and name != "time_steps" and (len(value) != 2 or value[0] > value[1]):
                raise ValueError(f"The scene range {name!r} must be a pair (low, high) with low <= high, got {value}.")
        positive = ("young_modulus", "density", "heterogeneous_factor", "floor_clearance", "stretch")
        positive += ("floor_stiffness", "spring_stiffness", "patch_radius", "time_steps")
        positive += ("contact_query_radius", "contact_radius", "contact_stiffness")
        for name in positive:
            value = fields[name]
            if min(value if isinstance(value, tuple) else (value,), default=0.0) <= 0.0:
                raise ValueError(f"The scene range {name!r} must be positive, got {value}.")
        if not (0.0 <= self.poisson_ratio[0] and self.poisson_ratio[1] < 0.5):
            raise ValueError(f"The Poisson ratio must stay in [0, 0.5), got {self.poisson_ratio}.")
        if self.weightless_probability + self.tilted_probability > 1.0:
            raise ValueError("The shares of weightless and tilted episodes must not exceed 1 together.")
        nonnegative = ("mass_damping", "gravity", "gravity_tilt", "spin", "displacement", "spring_speed")
        nonnegative += ("spring_release", "downward_speed", "contact_rest_exclusion", "contact_reference_edge")
        for name in nonnegative:
            value = fields[name]
            if min(value if isinstance(value, tuple) else (value,)) < 0.0:
                raise ValueError(f"The scene range {name!r} must be nonnegative, got {value}.")
        # A ball of less than half the extent cannot hold the whole body, so a fixed patch leaves free vertices.
        if self.patch_radius[1] >= 0.5:
            raise ValueError(f"The patch radius must stay below half the extent, got {self.patch_radius}.")
        if self.contact_radius > self.contact_query_radius:
            raise ValueError("The contact radius must not exceed the contact query radius.")
        capacity = self.contact_capacity
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:
            raise ValueError(f"The capacity of the self-contact rows must be a positive integer, got {capacity!r}.")

    def contact_lengths(self, median_edge: float) -> tuple[float, float, float]:
        """Return the query radius, the contact radius and the rest exclusion [m] of a mesh.

        A mesh whose median edge ``median_edge`` [m] is at least ``contact_reference_edge`` takes
        ``contact_query_radius``, ``contact_radius`` and ``contact_rest_exclusion`` as they are. On a finer mesh
        each of the three is multiplied by ``median_edge / contact_reference_edge``, so that the query radius
        stays at ``contact_query_radius / contact_reference_edge`` median edges, 1.25 with the defaults. Lengths
        that do not shrink with the mesh fill its rows at rest: with a query radius of 10 mm a row of a mesh
        with edges of 1.25 mm lists more than a thousand pairs, nearly all of them far outside the contact
        radius, and the pairs in contact find no room. The default reference keeps the lengths of every mesh
        down to Baymax at half size, for which ``contact_capacity`` was sized and whose query radius is 1.12
        median edges.
        """
        if median_edge >= self.contact_reference_edge:
            return self.contact_query_radius, self.contact_radius, self.contact_rest_exclusion
        scale = median_edge / self.contact_reference_edge
        return scale * self.contact_query_radius, scale * self.contact_radius, scale * self.contact_rest_exclusion

    def _patch(self, body: Body, rng: np.random.Generator) -> np.ndarray:
        """Vertices whose rest position lies in a random ball around a random boundary vertex, shape (V,), bool."""
        centre = body.points[rng.choice(np.flatnonzero(body.surface))]
        radius = rng.uniform(*self.patch_radius) * body.extent
        return np.linalg.norm(body.points - centre, axis=1) < radius

    def draw(self, body: Body, rng: np.random.Generator) -> Scene:
        """Draw one episode of ``body``; every random number comes from ``rng``."""
        points = body.points
        count = len(points)
        dt = float(rng.choice(self.time_steps))
        young_modulus = np.full(len(body.tets), _log_uniform(rng, *self.young_modulus))
        poisson_ratio = rng.uniform(*self.poisson_ratio)
        density = _log_uniform(rng, *self.density)
        mass_damping = rng.uniform(*self.mass_damping)
        if rng.random() < self.heterogeneous_probability:
            low, high = self.heterogeneous_factor
            # Half a period to two periods across the body: soft and stiff regions of the size of a limb.
            young_modulus *= low * (high / low) ** (0.5 + 0.5 * _wave(body.centroids, body.extent, (0.5, 2.0), rng))

        load = rng.random()
        gravity = np.zeros(3)
        if load >= self.weightless_probability:
            tilted = load < self.weightless_probability + self.tilted_probability
            tilt = rng.uniform(0.0, self.gravity_tilt) if tilted else 0.0
            azimuth = rng.uniform(0.0, 2.0 * math.pi) if tilted else 0.0
            gravity = -self.gravity * np.array(
                (math.sin(tilt) * math.cos(azimuth), math.sin(tilt) * math.sin(azimuth), math.cos(tilt))
            )

        shape = points
        if rng.random() < self.predeformed_probability:
            for _ in range(_PREDEFORMATION_ATTEMPTS):
                # Three waves of at most one period across the body bend it as a whole.
                bend = sum(np.outer(_wave(points, body.extent, (0.25, 1.0), rng), rng.normal(size=3)) for _ in range(3))
                bend *= rng.uniform(0.0, self.displacement) * body.extent / np.linalg.norm(bend, axis=1).max()
                candidate = points * np.exp(rng.uniform(*np.log(self.stretch), 3)) + bend
                if np.all(_signed_volumes(candidate, body.tets) > 0.0):
                    shape = candidate
                    break

        axis = np.array((0.0, 0.0, 1.0)) if rng.random() < self.upright_probability else _unit_vector(rng)
        positions = shape @ _rotation(axis, rng.uniform(0.0, 2.0 * math.pi)).T
        positions[:, 2] += _log_uniform(rng, *self.floor_clearance) - positions[:, 2].min()
        horizontal = rng.uniform(*self.horizontal_speed, 2)
        linear = np.array((horizontal[0], horizontal[1], -rng.uniform(*self.downward_speed)))
        spin = rng.uniform(*self.spin) * _unit_vector(rng)
        velocities = linear + np.cross(spin, positions - positions.mean(axis=0))

        fixed = np.zeros(count, dtype=bool)
        if rng.random() < self.fixed_probability:
            fixed = self._patch(body, rng)
            # A held body starts at rest: a patch that stops a moving body in one time step would tear it.
            velocities = np.zeros((count, 3))

        spring_stiffness = spring_release = 0.0
        spring_weights = np.zeros(count)
        spring_velocity = np.zeros(3)
        if rng.random() < self.spring_probability:
            patch = self._patch(body, rng) & body.surface & ~fixed
            if patch.any():
                spring_stiffness = _log_uniform(rng, *self.spring_stiffness)
                spring_weights = patch / patch.sum()
                spring_velocity = rng.uniform(*self.spring_speed) * _unit_vector(rng)
                spring_release = rng.uniform(*self.spring_release)

        floorless = rng.random() < self.floorless_probability
        return Scene(
            dt=dt,
            young_modulus=young_modulus,
            poisson_ratio=poisson_ratio,
            density=density,
            mass_damping=mass_damping,
            gravity=gravity,
            positions=positions,
            velocities=velocities,
            fixed=fixed,
            floor_stiffness=0.0 if floorless else _log_uniform(rng, *self.floor_stiffness),
            spring_stiffness=spring_stiffness,
            spring_weights=spring_weights,
            spring_velocity=spring_velocity,
            spring_release=spring_release,
        )


@wp.kernel(enable_backward=False)
def _predict(
    q: wp.array[wp.vec3],
    qd: wp.array[wp.vec3],
    qd_previous: wp.array[wp.vec3],
    fixed: wp.array[wp.int32],
    gravity: wp.array[wp.vec3],
    dt: float,
    damped_dt: float,
    x: wp.array[wp.vec3],
):
    i = wp.tid()
    if fixed[i] != 0:
        x[i] = q[i]
        return
    predicted = q[i] + damped_dt * qd[i]
    strength = wp.length(gravity[0])
    if strength > 0.0:
        direction = gravity[0] / strength
        # The share of gravity the vertex followed in the last time step: all of it in free fall, none at rest
        # on a support. Only that share is put into the start iterate.
        followed = wp.clamp(wp.dot(qd[i] - qd_previous[i], direction) / dt, 0.0, strength)
        predicted += dt * dt * followed * direction
    x[i] = predicted


@wp.kernel(enable_backward=False)
def _add_spring_gradient(
    x: wp.array[wp.vec3],
    anchor: wp.array[wp.vec3],
    weight: wp.array[float],
    fixed: wp.array[wp.int32],
    stiffness: float,
    offset: wp.vec3,
    gradient: wp.array[wp.vec3],
):
    i = wp.tid()
    if fixed[i] != 0:
        gradient[i] = wp.vec3(0.0)
    else:
        gradient[i] = gradient[i] + stiffness * weight[i] * (x[i] - anchor[i] - offset)


@wp.kernel(enable_backward=False)
def _clear_flags(flags: wp.array[wp.int32]):
    flags[wp.tid()] = 0


@wp.kernel(enable_backward=False)
def _propose(
    x: wp.array[wp.vec3],
    update: wp.array[wp.vec3],
    vertex_slot: wp.array[wp.int32],
    active: wp.array[wp.int32],
    trial: wp.array[wp.vec3],
):
    # trial = x + update on the vertices of the batch.
    i = wp.tid()
    if active[vertex_slot[i]] != 0:
        trial[i] = x[i] + update[i]


@wp.kernel(enable_backward=False)
def _flag_rows(
    update: wp.array[wp.vec3],
    trial_gradient: wp.array[wp.vec3],
    vertex_slot: wp.array[wp.int32],
    active: wp.array[wp.int32],
    flags: wp.array[wp.int32],
):
    # An update, or a gradient at the proposal, that is not finite marks its slot.
    i = wp.tid()
    slot = vertex_slot[i]
    if active[slot] != 0:
        if not (wp.isfinite(update[i]) and wp.isfinite(trial_gradient[i])):
            flags[slot] = 1


@wp.kernel(enable_backward=False)
def _flag_scales(new_log_scale: wp.array[wp.vec3], active: wp.array[wp.int32], flags: wp.array[wp.int32]):
    # A step scale exp(new log scale) that is not finite marks its slot.
    slot = wp.tid()
    if active[slot] != 0:
        s = new_log_scale[slot]
        if not wp.isfinite(wp.vec3(wp.exp(s[0]), wp.exp(s[1]), wp.exp(s[2]))):
            flags[slot] = 1


@wp.kernel(enable_backward=False)
def _flag_numbers(numbers: wp.array[float], entry: int, flags: wp.array[wp.int32]):
    # A number that is not finite marks the entry ``entry`` of the flags.
    if not wp.isfinite(numbers[wp.tid()]):
        flags[entry] = 1


@wp.kernel(enable_backward=False)
def _accept_rows(
    vertex_slot: wp.array[wp.int32],
    active: wp.array[wp.int32],
    update: wp.array[wp.vec3],
    trial: wp.array[wp.vec3],
    trial_gradient: wp.array[wp.vec3],
    x: wp.array[wp.vec3],
    gradient: wp.array[wp.vec3],
    last_gradient: wp.array[wp.vec3],
    last_update: wp.array[wp.vec3],
):
    # The proposal becomes the iterate, and the iterate before it the history, on the vertices of the batch.
    i = wp.tid()
    if active[vertex_slot[i]] != 0:
        last_update[i] = update[i]
        x[i] = trial[i]
        last_gradient[i] = gradient[i]
        gradient[i] = trial_gradient[i]


@wp.kernel(enable_backward=False)
def _accept_scales(active: wp.array[wp.int32], new_log_scale: wp.array[wp.vec3], log_scale: wp.array[wp.vec3]):
    slot = wp.tid()
    if active[slot] != 0:
        log_scale[slot] = new_log_scale[slot]


@wp.kernel(enable_backward=False)
def _square_groups(gradient: wp.array[wp.vec3], sums: wp.array[wp.float64]):
    # Sum of the squares over one group of consecutive vertices. In float64: the squares of a blown-up FP32
    # gradient no longer sum in FP32.
    j = wp.tid()
    total = wp.float64(0.0)
    for i in range(j * GROUP, wp.min((j + 1) * GROUP, gradient.shape[0])):
        g = gradient[i]
        total += wp.float64(g[0]) * wp.float64(g[0])
        total += wp.float64(g[1]) * wp.float64(g[1])
        total += wp.float64(g[2]) * wp.float64(g[2])
    sums[j] = total


@wp.kernel(enable_backward=False)
def _add_groups(sums: wp.array[wp.float64], entry: int, end_state: wp.array[wp.float64]):
    # One thread adds the groups in their order, so the sum repeats bit for bit.
    total = wp.float64(0.0)
    for j in range(sums.shape[0]):
        total += sums[j]
    end_state[entry] = total


@wp.kernel(enable_backward=False)
def _count_degenerate_edges(
    x: wp.array[wp.vec3],
    edges: wp.array[wp.vec2i],
    rest_length: wp.array[float],
    max_ratio: float,
    counts: wp.array[wp.int32],
):
    edge = edges[wp.tid()]
    ratio = wp.length(x[edge[1]] - x[edge[0]]) / rest_length[wp.tid()]
    if ratio > max_ratio or ratio * max_ratio < 1.0:
        wp.atomic_add(counts, 0, 1)


@wp.kernel(enable_backward=False)
def _count_inverted_tets(x: wp.array[wp.vec3], tets: wp.array[wp.vec4i], counts: wp.array[wp.int32]):
    tet = tets[wp.tid()]
    origin = x[tet[0]]
    if wp.dot(x[tet[1]] - origin, wp.cross(x[tet[2]] - origin, x[tet[3]] - origin)) <= 0.0:
        wp.atomic_add(counts, 1, 1)


@wp.kernel(enable_backward=False)
def _largest_coordinate(x: wp.array[wp.vec3], reach: wp.array[float]):
    # A coordinate that is not finite counts as infinite: a maximum would drop a NaN.
    v = x[wp.tid()]
    largest = wp.max(wp.abs(v[0]), wp.max(wp.abs(v[1]), wp.abs(v[2])))
    if not wp.isfinite(v):
        largest = wp.inf
    wp.atomic_max(reach, 0, largest)


@wp.kernel(enable_backward=False)
def _collect_end_state(
    counts: wp.array[wp.int32],
    edge_count: int,
    tet_count: int,
    reach: wp.array[float],
    dropped: wp.array[wp.int32],
    end_state: wp.array[wp.float64],
):
    end_state[2] = wp.float64(counts[0]) / wp.float64(edge_count)
    end_state[3] = wp.float64(counts[1]) / wp.float64(tet_count)
    end_state[4] = wp.float64(reach[0])
    # Each counter is an int32; their sum is taken in float64, where it cannot wrap.
    end_state[5] = wp.float64(dropped[0]) + wp.float64(dropped[1])


class PoolArrays(NamedTuple):
    """Arrays shared by the episodes of a pool of ``P`` slots, laid out as :class:`TrainingNetwork` reads them.

    An array of pool vertices has ``N`` rows. The vertices of slot ``e`` are the rows from ``first[e]`` on; the
    rows between two slots are padding, which stays zero and counts as fixed.
    """

    first: np.ndarray
    """First row of each slot, int32 of shape (P,)."""
    x: wp.array
    """Current iterates [m], ``wp.vec3`` of shape (N,)."""
    trial: wp.array
    """Proposed iterates [m], ``wp.vec3`` of shape (N,)."""
    gradient: wp.array
    """Gradients of the potentials at ``x`` [N], ``wp.vec3`` of shape (N,); fixed rows are zero."""
    trial_gradient: wp.array
    """Gradients of the potentials at ``trial`` [N], ``wp.vec3`` of shape (N,); fixed rows are zero."""
    last_gradient: wp.array
    """Gradients at the iterates before ``x`` [N], ``wp.vec3`` of shape (N,); zero in a new episode."""
    last_update: wp.array
    """Updates that led to ``x`` [m], ``wp.vec3`` of shape (N,); zero in a new episode."""
    fixed: wp.array
    """Nonzero for a held vertex and for padding, ``wp.int32`` of shape (N,)."""
    log_scale: wp.array
    """Logarithm of the step scale [m] per slot and axis, ``wp.vec3`` of shape (P,)."""
    end_state: wp.array
    """Six numbers per slot on its time step, ``wp.float64`` of shape (P, 6); see :attr:`Episode.end_state`."""

    @classmethod
    def allocate(cls, first: np.ndarray, vertex_count: int, device) -> "PoolArrays":
        """Arrays of a pool whose slots start at the rows ``first`` of ``vertex_count`` pool vertices."""

        def vectors(count):
            return wp.zeros(count, dtype=wp.vec3, device=device)

        return cls(
            first=first,
            x=vectors(vertex_count),
            trial=vectors(vertex_count),
            gradient=vectors(vertex_count),
            trial_gradient=vectors(vertex_count),
            last_gradient=vectors(vertex_count),
            last_update=vectors(vertex_count),
            fixed=wp.array(np.ones(vertex_count, dtype=np.int32), dtype=wp.int32, device=device),
            log_scale=vectors(len(first)),
            end_state=wp.zeros((len(first), 6), dtype=wp.float64, device=device),
        )


# Fields of a scene and buffers of an episode as a checkpoint stores them.
_SCENE_SCALARS = (
    "dt",
    "poisson_ratio",
    "density",
    "mass_damping",
    "floor_stiffness",
    "spring_stiffness",
    "spring_release",
)
_SCENE_ARRAYS = ("young_modulus", "gravity", "positions", "velocities", "fixed", "spring_weights", "spring_velocity")
_EPISODE_BUFFERS = ("q", "qd", "x", "gradient", "last_gradient", "last_update", "log_scale", "end_state")


class Episode:
    """One slot of the training pool: a body with its physics, its buffers and the scene it currently runs.

    The potential of an episode is ``G(X)`` of :class:`IncrementalPotential`, plus the self-contact penalty of
    :class:`SelfContactPenalty` on the pairs detected at the start iterate of the time step, plus the spring

    ``1/2 k sum_i w_i |X_i - a_i - t u|^2``

    with the stiffness ``k`` [N/m], the weights ``w``, the start positions ``a`` [m], the target velocity ``u``
    [m/s] and the time ``t`` [s] at the end of the time step. The spring is gone once ``t`` exceeds the release time.

    A time step starts from the adaptive predictor ``X0_i = x_i + h exp(-c h) v_i + h^2 a_i g/|g|`` with
    ``a_i = clamp((v_i - v'_i) . g/|g| / h, 0, |g|)``, where ``v'`` is the velocity at the start of the previous
    time step and ``v`` itself in the first one; fixed vertices stay at ``x``.

    The floor stiffness and the self-contact stiffness of a scene are multiplied by the stiffness scale given to
    :meth:`reset` and keep that value until the next reset, because the incremental potential copies the nodal
    floor stiffness when it is built.

    The iterate, its gradient and their history are the rows of the slot in the arrays of the pool, where the
    network reads them and :class:`Trainer` turns an accepted proposal into the next iterate.

    Args:
        body: Mesh of the slot.
        surface: Contact surface of the mesh, on the device of ``pool``, for a slot with self-contact, else None.
        distribution: Source of the self-contact lengths, which follow the median edge of ``body`` as
            :meth:`SceneDistribution.contact_lengths` says, of the row capacity and of the stiffness.
        pool: Arrays of the pool.
        slot: Index of the slot in the pool.

    Raises:
        ValueError: The self-contact rows of the slot do not hold the pairs that a detection at the rest
            positions finds. Rows that are full before the body deforms have no room for the pairs in contact.

    Attributes:
        body: Mesh of the slot.
        device: Warp device of the model and of every buffer.
        model: Stock Newton model of the mesh; :meth:`reset` writes masses, materials and gravity into it.
        potential: Incremental potential of the current scene.
        contact: Self-contact penalty of the slot, or None.
        scene: Scene the episode runs.
        stiffness_scale: Factor on the floor stiffness and on the self-contact stiffness of the scene.
        budget: Network iterations per time step.
        horizon: Time steps after which the episode is replaced; 0 before the first reset.
        time_step: Number of completed time steps.
        iteration: Number of accepted iterations of the current time step.
        q: Positions at the start of the time step [m], ``wp.vec3`` array of shape (V,).
        qd: Velocities at the start of the time step [m/s], shape (V,).
        x: Current iterate [m]; like the six entries below the rows of the slot in the array of the pool.
        trial: Proposed iterate [m].
        gradient: Gradient of the potential at ``x`` [N]; fixed rows are zero.
        trial_gradient: Gradient of the potential at ``trial`` [N]; fixed rows are zero.
        last_gradient: Gradient at the iterate before ``x`` [N]; zero in a new episode.
        last_update: Update that led to ``x`` [m]; zero in a new episode.
        fixed: Nonzero where a vertex is held, ``wp.int32`` of shape (V,).
        log_scale: Logarithm of the step scale [m] per axis, ``wp.vec3`` of shape (1,).
        end_state: Six ``wp.float64`` numbers: the sum of squares of the gradient [N^2] at the start iterate of
            the time step, written by :meth:`begin_time_step`, and what :meth:`finish_time_step` writes.
    """

    def __init__(
        self, body: Body, surface: ContactSurface | None, distribution: SceneDistribution, pool: PoolArrays, slot: int
    ):
        self.body = body
        self.device = device = pool.x.device
        count = len(body.points)
        first = int(pool.first[slot])
        rows = slice(first, first + count)

        self.contact = None
        # Pairs the detection of the time step could not record; none without self-contact.
        self._dropped = wp.zeros(2, dtype=wp.int32, device=device)
        if surface is not None:
            query_radius, contact_radius, _ = distribution.contact_lengths(body.median_edge)
            capacity = distribution.contact_capacity
            detector = SurfaceContactDetector(surface, query_radius, vt_capacity=capacity, ee_capacity=capacity)
            # One detection at rest, before anything else is built: no row may be full before the body deforms.
            detector.detect(surface.rest_positions)
            dropped = int(detector.overflow.numpy().astype(np.int64).sum())
            if dropped != 0:
                recorded = int(detector.vt_count.numpy().sum()) + int(detector.ee_count.numpy().sum())
                raise ValueError(
                    f"The self-contact rows of slot {slot} are full at rest: of the {recorded + dropped:,} pairs "
                    f"within the query radius of {1.0e3 * query_radius:.3g} mm, {dropped:,} find no room in rows "
                    f"of {capacity}, on a mesh of {count:,} vertices with a median edge of "
                    f"{1.0e3 * body.median_edge:.3g} mm. The pairs in contact would be dropped with them. Give the "
                    "scene distribution a larger contact_capacity, shorter contact lengths or a larger "
                    "contact_reference_edge."
                )
            self.contact = SelfContactPenalty(detector, radius=contact_radius, stiffness=0.0)
            self._dropped = detector.overflow
        self._contact_stiffness = distribution.contact_stiffness

        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        for point, volume in zip(body.points, body.lumped_volume, strict=True):
            builder.add_particle(pos=tuple(map(float, point)), vel=(0.0, 0.0, 0.0), mass=float(volume), radius=0.0)
        for tet in body.tets:
            builder.add_tetrahedron(*map(int, tet), k_mu=1.0, k_lambda=1.0, k_damp=0.0)
        self.model = builder.finalize(device=device)
        self.potential = None

        self.q = wp.zeros(count, dtype=wp.vec3, device=device)
        self.qd = wp.zeros(count, dtype=wp.vec3, device=device)
        self._qd_previous = wp.zeros(count, dtype=wp.vec3, device=device)
        self._anchor = wp.zeros(count, dtype=wp.vec3, device=device)
        self._spring_weight = wp.zeros(count, dtype=float, device=device)
        self.x = pool.x[rows]
        self.trial = pool.trial[rows]
        self.gradient = pool.gradient[rows]
        self.trial_gradient = pool.trial_gradient[rows]
        self.last_gradient = pool.last_gradient[rows]
        self.last_update = pool.last_update[rows]
        self.fixed = pool.fixed[rows]
        self.log_scale = pool.log_scale[slot : slot + 1]
        self.end_state = pool.end_state[slot]

        self._edges = wp.array(body.edges, dtype=wp.vec2i, device=device)
        rest_length = np.linalg.norm(body.points[body.edges[:, 1]] - body.points[body.edges[:, 0]], axis=1)
        self._rest_length = wp.array(rest_length, dtype=float, device=device)
        self._tets = wp.array(body.tets, dtype=wp.vec4i, device=device)
        self._squares = wp.zeros((count + GROUP - 1) // GROUP, dtype=wp.float64, device=device)
        self._counts = wp.zeros(2, dtype=wp.int32, device=device)
        self._reach = wp.zeros(1, dtype=float, device=device)

        self.scene = None
        self.stiffness_scale = 0.0
        self.budget = 0
        self.horizon = 0
        self.time_step = 0
        self.iteration = 0
        self._spring_stiffness = 0.0
        self._spring_offset = wp.vec3(0.0)
        self._mask_fixed = False

    def _build(self, scene: Scene, stiffness_scale: float) -> None:
        """Set what follows from the scene alone: masses, materials, the potential, the stiffness of the contact,
        the spring patch and the fixed flags."""
        body, model = self.body, self.model
        mass = scene.density * body.lumped_volume
        shear = scene.young_modulus / (2.0 * (1.0 + scene.poisson_ratio))
        first_lame = 2.0 * shear * scene.poisson_ratio / (1.0 - 2.0 * scene.poisson_ratio)
        model.particle_mass.assign(mass)
        model.particle_inv_mass.assign(np.where(scene.fixed, 0.0, 1.0 / mass))
        model.tet_materials.assign(np.stack((shear, first_lame, np.zeros_like(shear)), axis=1))
        model.set_gravity(scene.gravity)
        floor = stiffness_scale * scene.floor_stiffness * body.lumped_area if scene.floor_stiffness > 0.0 else None
        self.potential = IncrementalPotential(model, scene.dt, mass_damping=scene.mass_damping, floor_stiffness=floor)
        if self.contact is not None:
            self.contact.set_stiffness(stiffness_scale * self._contact_stiffness)
        self._anchor.assign(scene.positions)
        self._spring_weight.assign(scene.spring_weights)
        self.fixed.assign(scene.fixed.astype(np.int32))
        # The penalty pushes on fixed vertices too; their rows of the gradient are cleared after it.
        self._mask_fixed = self.contact is not None and bool(scene.fixed.any())
        self.scene = scene
        self.stiffness_scale = stiffness_scale

    def reset(self, scene: Scene, *, stiffness_scale: float, budget: int, horizon: int) -> None:
        """Replace the episode by ``scene`` and begin its first time step.

        Args:
            scene: Material, loads and start state.
            stiffness_scale: Factor on the floor stiffness and on the self-contact stiffness.
            budget: Network iterations per time step.
            horizon: Time steps after which the caller replaces the episode.
        """
        self._build(scene, stiffness_scale)
        self.q.assign(scene.positions)
        self.qd.assign(scene.velocities)
        self._qd_previous.assign(scene.velocities)
        self.last_gradient.zero_()
        self.last_update.zero_()
        self.log_scale.fill_(wp.vec3(INITIAL_LOG_SCALE))
        self.budget = budget
        self.horizon = horizon
        self.time_step = 0
        self.begin_time_step()

    def _predict(self, out: wp.array[wp.vec3]) -> None:
        """Write the start iterate of the time step that begins at ``q`` and ``qd`` to ``out`` [m]."""
        scene, potential = self.scene, self.potential
        damped_dt = scene.dt * math.exp(-scene.mass_damping * scene.dt)
        wp.launch(
            _predict,
            potential.particle_count,
            [self.q, self.qd, self._qd_previous, potential.fixed, self.model.gravity, scene.dt, damped_dt],
            [out],
            device=self.device,
        )

    def _begin(self, start: wp.array[wp.vec3]) -> None:
        """Set what a time step keeps beside its iterate: the inertia terms of the potential, the contact pairs
        at its start iterate ``start`` [m] and the spring."""
        scene = self.scene
        self.potential.begin_step(self.q, self.qd)
        if self.contact is not None:
            self.contact.detector.clear_overflow()
            self.contact.detector.detect(start)
        time = (self.time_step + 1) * scene.dt
        self._spring_stiffness = scene.spring_stiffness if time <= scene.spring_release else 0.0
        self._spring_offset = wp.vec3(*(time * scene.spring_velocity))

    def begin_time_step(self) -> None:
        """Set the start iterate of the next time step, detect its contact pairs and evaluate its gradient."""
        self._predict(self.x)
        self._begin(self.x)
        self.iteration = 0
        self.evaluate(self.x, self.gradient)
        self._sum_squares(0)

    def evaluate(self, x: wp.array[wp.vec3], out: wp.array[wp.vec3]) -> None:
        """Write the gradient of the episode's potential at ``x`` [m] to ``out`` [N]; fixed rows are zero."""
        self.potential.gradient(x, out)
        if self.contact is not None:
            self.contact.add_gradient(x, out)
        if self._spring_stiffness > 0.0 or self._mask_fixed:
            wp.launch(
                _add_spring_gradient,
                self.potential.particle_count,
                [
                    x,
                    self._anchor,
                    self._spring_weight,
                    self.potential.fixed,
                    self._spring_stiffness,
                    self._spring_offset,
                ],
                [out],
                device=self.device,
            )

    def _sum_squares(self, entry: int) -> None:
        """Write the sum of the squares of ``gradient`` [N^2] to ``end_state[entry]``."""
        wp.launch(_square_groups, self._squares.shape[0], [self.gradient], [self._squares], device=self.device)
        wp.launch(_add_groups, 1, [self._squares, entry], [self.end_state], device=self.device)

    def finish_time_step(self, max_edge_ratio: float) -> None:
        """End the time step at the current iterate: ``qd = (x - q) / h``, then ``q = x``.

        Five numbers go to ``end_state``, behind the sum of squares of the gradient at the start iterate: the
        sum of squares of the gradient [N^2] at the last iterate, summed in float64 like the first, the fraction
        of edges whose length differs from the rest length by more than the factor ``max_edge_ratio``, the
        fraction of inverted tetrahedra, the largest absolute coordinate [m], infinite if a coordinate is not
        finite, and the number of self-contact pairs the detection of this time step could not record.
        """
        device, counts, reach = self.device, self._counts, self._reach
        wp.copy(self._qd_previous, self.qd)
        self.potential.finish_step(self.x, self.qd)
        wp.copy(self.q, self.x)
        self.time_step += 1
        self._sum_squares(1)
        counts.zero_()
        reach.zero_()
        edges, tets = self._edges, self._tets
        wp.launch(
            _count_degenerate_edges,
            edges.shape[0],
            [self.x, edges, self._rest_length, max_edge_ratio],
            [counts],
            device=device,
        )
        wp.launch(_count_inverted_tets, tets.shape[0], [self.x, tets], [counts], device=device)
        wp.launch(_largest_coordinate, self.x.shape[0], [self.x], [reach], device=device)
        wp.launch(
            _collect_end_state,
            1,
            [counts, edges.shape[0], tets.shape[0], reach, self._dropped],
            [self.end_state],
            device=device,
        )

    def state(self) -> dict[str, np.ndarray]:
        """Return what :meth:`load_state` needs to continue the episode, as host arrays by name.

        These are the fields of the scene, its seven numbers as ``scalars`` in float64, the stiffness scale, the
        ``schedule`` of budget, horizon, time step and iteration, the velocities before those of ``qd`` as
        ``qd_previous`` and the buffers ``q``, ``qd``, ``x``, ``gradient``, ``last_gradient``, ``last_update``,
        ``log_scale`` and ``end_state``. The contact pairs are not among them: they follow from the others.
        The arrays of the buffers are copies, which later steps leave as they are.
        """
        scene = self.scene
        state = {name: np.asarray(getattr(scene, name)) for name in _SCENE_ARRAYS}
        state["scalars"] = np.array([getattr(scene, name) for name in _SCENE_SCALARS], dtype=np.float64)
        state["stiffness_scale"] = np.float64(self.stiffness_scale)
        state["schedule"] = np.array([self.budget, self.horizon, self.time_step, self.iteration], dtype=np.int64)
        # On the CPU numpy() returns a view of the buffer.
        state["qd_previous"] = self._qd_previous.numpy().copy()
        for name in _EPISODE_BUFFERS:
            state[name] = getattr(self, name).numpy().copy()
        return state

    def load_state(self, state: dict[str, np.ndarray]) -> None:
        """Continue the episode that :meth:`state` described, in the middle of its time step.

        Raises ``ValueError`` when the potential or the self-contact penalty refuses the scene or the stiffness
        scale of ``state``. The model has taken the masses, the materials and the gravity of the refused scene
        by then, so the episode needs a state that loads: :meth:`Trainer.load_state` gives it back the one it
        had.
        """
        scalars = dict(zip(_SCENE_SCALARS, map(float, state["scalars"]), strict=True))
        self._build(Scene(**scalars, **{name: state[name] for name in _SCENE_ARRAYS}), float(state["stiffness_scale"]))
        self.budget, self.horizon, self.time_step, iteration = map(int, state["schedule"])
        self._qd_previous.assign(state["qd_previous"])
        for name in _EPISODE_BUFFERS:
            getattr(self, name).assign(state[name])
        # The contact pairs of the time step were detected at its start iterate, which follows from the start
        # positions and the velocities; the buffer of the proposal is free between two training steps.
        self._predict(self.trial)
        self._begin(self.trial)
        self.iteration = iteration


class Trainer:
    """Trains the optimizer network on its own iterates, without a reference solver.

    The loss of an episode is its potential after the network's update, ``G(X + update(theta))``. One step
    proposes an update for every episode of the batch, evaluates the analytic gradient of ``G`` at ``X + update``
    and hands it to the backward pass of :class:`TrainingNetwork`. Nothing is differentiated through the physics
    or across iterations. The backward pass normalises the incoming gradient per episode, so the parameter
    gradients of the episodes are summed and divided by the batch size.

    An episode whose proposal, gradient or step scale is not finite contributes nothing and is replaced; if the
    parameter gradients are not finite, the optimizers are not stepped and the episodes of the batch are replaced.
    Otherwise every episode takes its proposal. After ``budget`` iterations its time step ends; the episode is
    replaced when its horizon is reached, when too many edges are degenerate, when too many tetrahedra are
    inverted or when the body has left the region of the configuration. A parameter of the network that is not
    finite ends the run: no step would mend it, so :meth:`step` raises before it changes an episode.

    The hidden weight matrices are trained with Muon, all other parameters with AdamW, both at the same learning
    rate; see :class:`Optimizers`. The initial weights are drawn by :func:`initial_weights` from a generator
    seeded with ``(config.seed, 1)`` and every draw of the run from one seeded with ``config.seed``.

    Every kernel of a step adds floating-point numbers in a fixed order or adds integers. Two trainers built
    alike therefore take the same steps bit for bit on one device with one installation, and so does a trainer
    that continues from :meth:`state` or from a checkpoint; ``docs/method.md`` says where that was measured.

    Args:
        meshes: One ``(points, tets)`` pair per pool slot: rest positions [m] of shape (V, 3) and positively
            oriented tetrahedra of shape (T, 4). Slots given the same two arrays share their host tables.
        config: Schedule of the run.
        distribution: Ranges of the episodes.
        self_contact: One flag per pool slot, True for a slot whose episodes include self-contact; none by default.
        device: Warp device; the current default when None.

    Raises:
        ValueError: The pool does not have one mesh and one flag per slot; a mesh is refused by :class:`Body`;
            a mesh does not fit the region, which is the case when its longest side plus the largest floor
            clearance of ``distribution`` exceeds ``config.region``: an upright body of that size starts with
            vertices beyond the region, and no time step of a body far larger is ever sampled; or the
            self-contact rows of a slot are full at rest, see :class:`Episode`.

    Attributes:
        config: Schedule of the run.
        distribution: Ranges of the episodes.
        device: Warp device.
        network: The network being trained, with one slot per episode of the pool.
        optimizers: Muon and AdamW on the parameters of ``network``.
        pool: Iterates, gradients and step scales of all episodes.
        episodes: The pool.
        step_count: Number of completed training steps.
    """

    def __init__(
        self,
        meshes: Sequence[tuple[np.ndarray, np.ndarray]],
        config: TrainingConfig,
        distribution: SceneDistribution,
        *,
        self_contact: Sequence[bool] | None = None,
        device=None,
    ):
        self_contact = [False] * len(meshes) if self_contact is None else list(self_contact)
        if len(meshes) != config.pool_size or len(self_contact) != config.pool_size:
            raise ValueError(
                f"A pool of {config.pool_size} episodes needs that many meshes and self-contact flags, "
                f"got {len(meshes)} and {len(self_contact)}."
            )
        self.config = config
        self.distribution = distribution
        self.device = device = wp.get_device(device)
        self._rng = np.random.default_rng(config.seed)
        self.step_count = 0
        self._convergence = {budget: (0.0, 0) for budget in config.iteration_budgets}

        bodies = {}
        slots = []
        for points, tets in meshes:
            mesh = (id(points), id(tets))
            if mesh not in bodies:
                bodies[mesh] = Body(points, tets)
            slots.append(mesh)
        clearance = distribution.floor_clearance[1]
        for slot, mesh in enumerate(slots):
            extent = bodies[mesh].extent
            if extent + clearance > config.region:
                raise ValueError(
                    f"The mesh of slot {slot} does not fit the region of {config.region:g} m around the origin, "
                    f"beyond which an episode is replaced: its longest side is {extent:g} m and its lowest vertex "
                    f"starts up to {clearance:g} m above the floor. Time steps of such a body end beyond the "
                    "region and are not sampled. Give the mesh in metres, or the configuration a larger region."
                )
        weights = initial_weights(config.width, config.depth, np.random.default_rng((config.seed, 1)))
        self.network = network = TrainingNetwork(
            weights, [(bodies[mesh].edges, len(bodies[mesh].points)) for mesh in slots], device=device
        )
        self.optimizers = Optimizers(
            network.layout,
            network.parameters,
            network.gradients,
            batch_size=config.batch_size,
            weight_decay=config.weight_decay,
        )
        self.pool = pool = PoolArrays.allocate(network.slot_first, network.vertex_count, device)
        padded = np.diff(np.append(network.slot_first, network.vertex_count))
        self._vertex_slot = wp.array(np.repeat(np.arange(config.pool_size), padded), dtype=wp.int32, device=device)
        # One flag per slot whose proposal, gradient there or step scale is not finite, one for the parameter
        # gradients and one for the parameters: all that a step reads back before the time steps end.
        self._flags = wp.zeros(config.pool_size + 2, dtype=wp.int32, device=device)
        self._batch = np.zeros(config.pool_size, dtype=np.int32)

        surfaces = {}
        self.episodes = []
        for slot, (mesh, contact) in enumerate(zip(slots, self_contact, strict=True)):
            body = bodies[mesh]
            if contact and mesh not in surfaces:
                rest_exclusion = distribution.contact_lengths(body.median_edge)[2]
                surfaces[mesh] = ContactSurface(
                    body.tets, body.points, rest_exclusion_radius=rest_exclusion, device=device
                )
            self.episodes.append(Episode(body, surfaces[mesh] if contact else None, distribution, pool, slot))

        self._graphs = None
        if device.is_cuda:
            # Network and proposal, and backward pass and flags, are each one recorded graph: the launches do
            # not depend on the batch. The kernels are loaded first; a recording runs nothing.
            for module in (TrainingNetwork.__module__, __name__):
                wp.load_module(module, device=device)
            with wp.ScopedCapture(device, force_module_load=False) as forward:
                self._forward()
            with wp.ScopedCapture(device, force_module_load=False) as backward:
                self._backward()
            self._graphs = (forward.graph, backward.graph)
        self.reset_pool()

    def _forward(self) -> None:
        """Clear the flags, run the network on the batch and write its proposals ``trial = x + update``."""
        network, pool, device = self.network, self.pool, self.device
        wp.launch(_clear_flags, self._flags.shape[0], [], [self._flags], device=device)
        network.forward(pool.gradient, pool.last_gradient, pool.last_update, pool.log_scale, pool.fixed)
        wp.launch(
            _propose,
            network.vertex_count,
            [pool.x, network.update, self._vertex_slot, network.active],
            [pool.trial],
            device=device,
        )

    def _backward(self) -> None:
        """Turn the gradients of the potentials at the proposals into parameter gradients and raise the flags."""
        network, pool, device, flags = self.network, self.pool, self.device, self._flags
        network.backward(pool.trial_gradient, pool.log_scale, pool.fixed)
        wp.launch(
            _flag_rows,
            network.vertex_count,
            [network.update, pool.trial_gradient, self._vertex_slot, network.active],
            [flags],
            device=device,
        )
        wp.launch(_flag_scales, network.slot_count, [network.new_log_scale, network.active], [flags], device=device)
        # The two entries after those of the slots: the parameter gradients and the parameters.
        size, slots = network.layout.size, network.slot_count
        wp.launch(_flag_numbers, size, [network.gradients, slots], [flags], device=device)
        wp.launch(_flag_numbers, size, [network.parameters, slots + 1], [flags], device=device)

    def reset_pool(self) -> None:
        """Replace every episode of the pool by a new draw at the current step."""
        for episode in self.episodes:
            episode.horizon = 0
        for slot in range(self.config.pool_size):
            self._replace(slot, self.step_count)

    def _replace(self, slot: int, step: int) -> None:
        episode = self.episodes[slot]
        held = [other.horizon for other in self.episodes if other is not episode]
        horizon = draw_horizon(self.config, step, held, self._rng)
        budget = int(self._rng.choice(self.config.iteration_budgets))
        scene = self.distribution.draw(episode.body, self._rng)
        episode.reset(scene, stiffness_scale=self.config.stiffness_scale(step), budget=budget, horizon=horizon)

    def step(self) -> dict[str, float]:
        """Take one training step.

        Returns:
            ``learning_rate`` of the step, ``stiffness_scale`` of episodes drawn at it, ``valid_episodes``, the
            number of episodes of the batch whose update was accepted, ``degenerate_episodes``, the number
            replaced for degenerate edges, inverted tetrahedra or leaving the region, ``dropped_contacts``, the
            number of self-contact pairs that found no room in their rows in the time steps that ended, and for
            every iteration budget ``b`` the entry ``convergence_b``: the running mean, see
            ``CONVERGENCE_WINDOW``, over the completed time steps of that budget of ``log10(r_last / r_first)``,
            where ``r`` is the root mean square of the gradient of the episode's potential at the last and at
            the start iterate of the time step; NaN before the first such time step. A time step that ends in
            a degenerate state, which ``degenerate_episodes`` counts, is left out, and so is one whose
            ``r_first`` or ``r_last`` is zero or not finite: the mean stays finite.

        Raises:
            RuntimeError: The schedule is complete, or a parameter of the network is not finite. In the second
                case the batch has been drawn from the generator; the episodes, the parameters, the optimizers
                and the step count are as before the call.
        """
        config = self.config
        if self.step_count >= config.steps:
            raise RuntimeError(f"The schedule of {config.steps} training steps is complete.")
        step = self.step_count + 1
        rate = config.learning_rate(step)
        selected = self._rng.permutation(config.pool_size)[: config.batch_size].tolist()
        sound, finite = self._propose(selected)
        valid = [slot for slot, good in zip(selected, sound, strict=True) if good]
        if len(valid) < len(selected):
            for slot in set(selected) - set(valid):
                self._replace(slot, step)
            if valid:
                # A non-finite episode poisons the summed parameter gradients, so the others are evaluated alone.
                _, finite = self._propose(valid)
        degenerate = dropped = 0
        if valid and finite:
            self.optimizers.step(rate)
            degenerate, dropped = self._accept(valid, step)
        else:
            for slot in valid:
                self._replace(slot, step)
            valid = []
        self.step_count = step
        record = {
            "learning_rate": rate,
            "stiffness_scale": config.stiffness_scale(step),
            "valid_episodes": len(valid),
            "degenerate_episodes": degenerate,
            "dropped_contacts": dropped,
        }
        for budget, (mean, samples) in self._convergence.items():
            record[f"convergence_{budget}"] = mean if samples else math.nan
        return record

    def _propose(self, selected: list[int]) -> tuple[list[bool], bool]:
        """Run the network on the episodes ``selected`` and sum the parameter gradients of their losses.

        The proposals stay in ``pool.trial`` and the new step scales in the network, for :meth:`_accept`.

        Returns:
            One flag per episode that is True when its proposal, the gradient there and its step scale are
            finite, and whether all parameter gradients are finite.

        Raises:
            RuntimeError: A parameter of the network is not finite.
        """
        self._batch[:] = 0
        self._batch[selected] = 1
        self.network.active.assign(self._batch)
        if self._graphs is None:
            self._forward()
        else:
            wp.capture_launch(self._graphs[0])
        for slot in selected:
            episode = self.episodes[slot]
            episode.evaluate(episode.trial, episode.trial_gradient)
        if self._graphs is None:
            self._backward()
        else:
            wp.capture_launch(self._graphs[1])
        flags = self._flags.numpy()
        if flags[-1] != 0:
            raise RuntimeError(
                f"A parameter of the network is not finite at training step {self.step_count + 1}. No step mends "
                "it: the run cannot continue from here."
            )
        return [bool(flags[slot] == 0) for slot in selected], bool(flags[-2] == 0)

    def _accept(self, valid: list[int], step: int) -> tuple[int, int]:
        """Accept the proposals of the episodes ``valid``, the batch of the last :meth:`_propose`, end the time
        steps that are due and replace episodes.

        Returns:
            The number of episodes replaced because their time step ended in a degenerate state, and the number of
            self-contact pairs that the detections of the ended time steps could not record.
        """
        config, network, pool, device = self.config, self.network, self.pool, self.device
        wp.launch(
            _accept_rows,
            network.vertex_count,
            [self._vertex_slot, network.active, network.update, pool.trial, pool.trial_gradient],
            [pool.x, pool.gradient, pool.last_gradient, pool.last_update],
            device=device,
        )
        # The logarithm of the step scale is kept as the network returned it, without a cap.
        wp.launch(
            _accept_scales, network.slot_count, [network.active, network.new_log_scale], [pool.log_scale], device=device
        )
        finished = []
        for slot in valid:
            episode = self.episodes[slot]
            episode.iteration += 1
            if episode.iteration == episode.budget:
                finished.append(slot)
        if not finished:
            return 0, 0
        for slot in finished:
            self.episodes[slot].finish_time_step(config.max_edge_ratio)
        states = pool.end_state.numpy()
        degenerate = dropped = 0
        for slot in finished:
            first, last, edges, inverted, reach, missed = states[slot].tolist()
            episode = self.episodes[slot]
            sound = (
                edges <= config.max_degenerate_edges and inverted <= config.max_inverted_tets and reach <= config.region
            )
            # A blown-up end state would enter the mean of logarithms as an outlier of ten and more, and it is
            # discarded with its episode; a residual that is zero or not finite has no logarithm.
            if sound and 0.0 < first < math.inf and 0.0 < last < math.inf:
                mean, samples = self._convergence[episode.budget]
                samples = min(samples + 1, CONVERGENCE_WINDOW)
                # The stored numbers are sums of squares, hence the factor one half. The difference of the
                # logarithms cannot overflow as their quotient can.
                value = 0.5 * (math.log10(last) - math.log10(first))
                self._convergence[episode.budget] = (mean + (value - mean) / samples, samples)
            dropped += int(missed)
            if sound and episode.time_step < episode.horizon:
                episode.begin_time_step()
            else:
                self._replace(slot, step)
                degenerate += not sound
        return degenerate, dropped

    def weights(self) -> NetworkWeights:
        """Return a copy of the network's parameters as NumPy arrays."""
        return self.network.weights()

    def state(self) -> dict[str, np.ndarray]:
        """Return everything a run needs to continue, as host arrays by name.

        These are the step count, the state of the generator as JSON, the convergence statistic of every
        iteration budget, the parameters as ``network.<name>``, the state of the optimizers as
        ``optimizer.<name>`` and the state of every episode as ``pool.<slot>.<name>``.
        """
        budgets = list(self._convergence)
        state = {
            "step": np.int64(self.step_count),
            "generator": np.array(json.dumps(self._rng.bit_generator.state)),
            "convergence.means": np.array([self._convergence[budget][0] for budget in budgets], dtype=np.float64),
            "convergence.samples": np.array([self._convergence[budget][1] for budget in budgets], dtype=np.int64),
        }
        for name, array in self.weights().arrays.items():
            state[f"network.{name}"] = array
        for name, value in self.optimizers.state().items():
            state[f"optimizer.{name}"] = value
        for slot, episode in enumerate(self.episodes):
            for name, value in episode.state().items():
                state[f"pool.{slot}.{name}"] = value
        return state

    def load_state(self, state: dict[str, np.ndarray]) -> None:
        """Continue the run that :meth:`state` described, on a trainer built like the one that returned it.

        Raises ``ValueError`` and leaves the trainer in the state it had when ``state`` is not one that a run
        of this trainer leaves:

        * an entry is missing or unexpected or has another shape or kind of number than this trainer's own;
        * a parameter is not finite, or the optimizers refuse their part, see :meth:`Optimizers.load_state`;
        * the step count lies outside the schedule or below the step count of the optimizers;
        * the generator is not the state of a generator of the trainer's kind;
        * a convergence statistic is not finite or counts more samples than ``CONVERGENCE_WINDOW``;
        * an episode stands outside its budget or its horizon, or has a budget or a horizon that the schedule
          does not hold;
        * the potential or the self-contact penalty of an episode refuses its scene or its stiffness scale.

        A state is refused as soon as one of these is found. What was taken over until then is replaced by the
        state the trainer had, restored the way a checkpoint is.
        """
        current = self.state()
        unfit = sorted(
            name
            for name in current.keys() | state.keys()
            if name not in current
            or name not in state
            or np.shape(state[name]) != np.shape(current[name])
            or np.asarray(state[name]).dtype.kind != np.asarray(current[name]).dtype.kind
        )
        if unfit:
            raise ValueError(
                f"The state does not fit this trainer: the entries {unfit} are missing, unexpected or of another "
                "shape or type."
            )
        try:
            self._restore(state)
        except ValueError:
            self._restore(current)
            raise

    def _restore(self, state: dict[str, np.ndarray]) -> None:
        """Take over ``state``, whose entries have the names, shapes and kinds of :meth:`state`.

        Raises ``ValueError`` at the first value that :meth:`load_state` refuses; the entries before it have
        been taken over by then.
        """
        config, network = self.config, self.network
        declaration = bundled(network.width, network.depth)
        weights = NetworkWeights(declaration, {name: state[f"network.{name}"] for name in declaration.shapes})
        step, optimizer_steps = int(state["step"]), int(state["optimizer.steps"])
        if not 0 <= optimizer_steps <= step <= config.steps:
            raise ValueError(
                f"The state counts {step} training steps and {optimizer_steps} optimizer steps; a run of this "
                f"trainer has at most {config.steps} steps and at most one optimizer step in each."
            )
        means, samples = state["convergence.means"], state["convergence.samples"]
        if not np.isfinite(means).all() or samples.min() < 0 or samples.max() > CONVERGENCE_WINDOW:
            raise ValueError(
                f"The state holds the convergence statistics {means.tolist()} over {samples.tolist()} samples; "
                f"a statistic is finite and counts at most {CONVERGENCE_WINDOW} samples."
            )
        generator = self._rng.bit_generator
        try:
            generator.state = json.loads(str(state["generator"]))
        except (KeyError, OverflowError, TypeError, ValueError) as error:
            raise ValueError(f"The state holds no state of a {type(generator).__name__} generator: {error}") from error
        network.set_weights(weights)
        prefix = "optimizer."
        self.optimizers.load_state(
            {name[len(prefix) :]: value for name, value in state.items() if name.startswith(prefix)}
        )
        self.step_count = step
        self._convergence = {
            budget: (float(mean), int(count))
            for budget, mean, count in zip(self._convergence, means, samples, strict=True)
        }
        for slot, episode in enumerate(self.episodes):
            prefix = f"pool.{slot}."
            entries = {name[len(prefix) :]: value for name, value in state.items() if name.startswith(prefix)}
            budget, horizon, time_step, iteration = map(int, entries["schedule"])
            scheduled = budget in config.iteration_budgets and horizon in config.horizons
            if not (scheduled and 0 <= time_step < horizon and 0 <= iteration < budget):
                raise ValueError(
                    f"The state has the episode of slot {slot} at iteration {iteration} of {budget} in time step "
                    f"{time_step} of {horizon}; the budgets of this trainer are {config.iteration_budgets}, its "
                    f"horizons {config.horizons}, and an episode stands before the end of both."
                )
            episode.load_state(entries)

    def _identity(self) -> dict:
        """What a checkpoint and the trainer that reads it must share, as JSON holds it: the schedule, the scene
        ranges and, per pool slot, the vertex and tetrahedron counts of its mesh with the SHA-256 of its centred
        rest positions and tetrahedra, and whether it has self-contact."""
        digests = {}
        meshes = []
        for episode in self.episodes:
            body = episode.body
            if id(body) not in digests:
                digests[id(body)] = hashlib.sha256(body.points.tobytes() + body.tets.tobytes()).hexdigest()
            meshes.append([len(body.points), len(body.tets), digests[id(body)]])
        identity = {
            "config": dataclasses.asdict(self.config),
            "distribution": dataclasses.asdict(self.distribution),
            "meshes": meshes,
            "self_contact": [episode.contact is not None for episode in self.episodes],
        }
        return json.loads(json.dumps(identity))

    def save_checkpoint(self, path: str | Path) -> None:
        """Write the run to ``path`` as one uncompressed ``.npz``: its version, its identity and :meth:`state`.

        The identity names the run: the configuration, the scene ranges, the mesh of every slot and the slots
        with self-contact. The file replaces an earlier one only once it is complete and on the disk, and that
        replacement is the last thing this method does. It holds the pool, so that :meth:`load_checkpoint`
        continues every episode where it was.
        """
        arrays = {
            "version": np.int64(CHECKPOINT_VERSION),
            "identity": np.array(json.dumps(self._identity())),
            **self.state(),
        }
        partial = Path(f"{path}.partial")
        # An open file keeps the given name; numpy would append ".npz" to a bare path.
        with open(partial, "wb") as file:
            np.savez(file, **arrays)
            file.flush()
            os.fsync(file.fileno())
        os.replace(partial, path)

    def load_checkpoint(self, path: str | Path) -> None:
        """Restore what :meth:`save_checkpoint` wrote; the run continues as the one that saved.

        Raises ``ValueError``, before anything is restored, when the file is not a complete archive, is damaged,
        was written with torch by the trainer of an earlier version of this package, has another version, lacks
        a part of its identity, or was written for another configuration, for other scene ranges, for other
        meshes or for other self-contact slots. A file whose state :meth:`load_state` refuses raises
        ``ValueError`` as well and leaves the trainer in the state it had. A file that does not exist or cannot
        be opened raises the ``OSError`` of ``open``.
        """
        with open(path, "rb") as file:
            if not zipfile.is_zipfile(file):
                raise ValueError(f"{path} is not a complete .npz archive, which is what this trainer writes.")
            try:
                with zipfile.ZipFile(file) as archive:
                    members = archive.namelist()
            except UNREADABLE_ARCHIVE as error:
                raise ValueError(f"Checkpoint {path} is damaged: {type(error).__name__}: {error}.") from error
        if any(member.endswith("data.pkl") for member in members):
            raise ValueError(
                f"Checkpoint {path} was written with torch by the trainer of an earlier version of this package. "
                "It holds the state of torch's optimizers and no pool, from which this trainer cannot continue "
                "that run; start a new one."
            )
        try:
            with np.load(path, allow_pickle=False) as file:
                stored = {name: file[name] for name in file.files}
        except UNREADABLE_ARCHIVE as error:
            raise ValueError(f"Checkpoint {path} is damaged: {type(error).__name__}: {error}.") from error
        version, written = stored.get("version"), stored.get("identity")
        # A member without the magic number of an array comes back as its bytes.
        if (
            not isinstance(version, np.ndarray)
            or not isinstance(written, np.ndarray)
            or version.shape != ()
            or version.dtype.kind not in "iu"
            or written.shape != ()
            or written.dtype.kind != "U"
        ):
            raise ValueError(f"{path} is an archive without the version and the identity of a checkpoint.")
        if int(version) != CHECKPOINT_VERSION:
            raise ValueError(f"Checkpoint {path} has version {int(version)}; this trainer reads {CHECKPOINT_VERSION}.")
        identity = self._identity()
        try:
            saved = json.loads(str(written))
        except json.JSONDecodeError as error:
            raise ValueError(f"Checkpoint {path} has an identity that is not JSON: {error}.") from error
        # Each part of the identity is a dictionary or a list in the file as it is in this trainer.
        named = isinstance(saved, dict) and all(type(saved.get(name)) is type(part) for name, part in identity.items())
        if not named:
            raise ValueError(
                f"Checkpoint {path} has an identity without the configuration, the scene ranges, the meshes and "
                "the self-contact flags of a run."
            )
        for name, what in (("config", "another configuration"), ("distribution", "other scene ranges")):
            current = identity[name]
            differing = sorted(field for field in current if saved[name].get(field) != current[field])
            if differing:
                raise ValueError(f"Checkpoint {path} was written for {what}: {differing} differ.")
        for name, what in (("meshes", "meshes"), ("self_contact", "self-contact flags")):
            if len(saved[name]) != len(identity[name]):
                raise ValueError(
                    f"Checkpoint {path} was written for another pool: it names the {what} of {len(saved[name])} "
                    f"slots, and this trainer has {len(identity[name])}."
                )
            pairs = zip(saved[name], identity[name], strict=True)
            slots = [slot for slot, (stored_slot, current) in enumerate(pairs) if stored_slot != current]
            if slots:
                raise ValueError(
                    f"Checkpoint {path} was written for another pool: the {what} of the slots {slots} differ."
                )
        self.load_state({name: value for name, value in stored.items() if name not in ("version", "identity")})
