# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Training hands the potential's gradient to the network, keeps NeDO's schedules and episode rules, and learns."""

import contextlib
import dataclasses
import functools
import importlib.util
import io
import json
import math
import os
import runpy
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np
import warp as wp

from newton_solver_fem import boundary_faces
from newton_solver_fem._src.solvers.neural_soft_optimizer.contact.detection import SurfaceContactDetector
from newton_solver_fem._src.solvers.neural_soft_optimizer.declaration import NetworkDeclaration
from newton_solver_fem._src.solvers.neural_soft_optimizer.energy import IncrementalPotential
from newton_solver_fem._src.solvers.neural_soft_optimizer.training import training
from newton_solver_fem._src.solvers.neural_soft_optimizer.weights import (
    INITIAL_LOG_SCALE,
    NetworkWeights,
    load_weights,
    save_weights,
)
from newton_solver_fem.examples import example_train_neural_soft_optimizer as train_example

_REFERENCE = runpy.run_path(str(Path(__file__).with_name("neural_soft_reference.py")))
VARIANT, needs_torch = _REFERENCE["VARIANT"], _REFERENCE["needs_torch"]
VARIANT_FILE = Path(__file__).resolve().parents[1] / "tools/network_variant.py"

DEVICE = os.environ.get("NEWTON_TEST_DEVICE", "cpu")

bundled = NetworkDeclaration.bundled
trainer_of = functools.partial(training.Trainer, declaration=bundled(16), device=DEVICE)
"""A trainer on ``DEVICE`` of the bundled family at width 16, where a test names no other network."""


def small_block(seed: int, cells=(3, 3, 3)):
    """A graded and jittered block of 20 cm; 64 vertices and 162 tetrahedra with the default cells."""
    return training.tetrahedral_block(
        cells, (0.2, 0.2, 0.2), grading=(1.0, 2.0, 1.0), jitter=0.1, rng=np.random.default_rng(seed)
    )


def two_cubes(gap: float):
    """Two cubes of 4 cm, one ``gap`` [m] above the other, as one mesh: points, tets and the mask of the upper one."""
    points, tets = training.tetrahedral_block((2, 2, 2), (0.04, 0.04, 0.04))
    count = len(points)
    upper = np.arange(2 * count) >= count
    return np.concatenate((points, points + (0.0, 0.0, 0.04 + gap))), np.concatenate((tets, tets + count)), upper


def scene_at_rest(body, **changes):
    """A scene of ``body`` at its rest shape without loads; ``changes`` replace single fields."""
    count = len(body.points)
    fields = {
        "dt": 1.0 / 60.0,
        "young_modulus": np.full(len(body.tets), 5.0e4),
        "poisson_ratio": 0.3,
        "density": 1000.0,
        "mass_damping": 0.0,
        "gravity": np.zeros(3),
        "positions": body.points.copy(),
        "velocities": np.zeros((count, 3)),
        "fixed": np.zeros(count, dtype=bool),
        "floor_stiffness": 0.0,
        "spring_stiffness": 0.0,
        "spring_weights": np.zeros(count),
        "spring_velocity": np.zeros(3),
        "spring_release": 0.0,
    }
    fields.update(changes)
    return training.Scene(**fields)


def small_trainer(seed=0, *, pool=2, batch=2, steps=40, budgets=(3,), horizons=(2,), distribution=None, **settings):
    """A trainer of a width-16 network on ``pool`` small blocks."""
    config = training.TrainingConfig(
        steps=steps,
        pool_size=pool,
        batch_size=batch,
        iteration_budgets=budgets,
        horizons=horizons,
        seed=seed,
        **settings,
    )
    meshes = [small_block(seed + slot) for slot in range(pool)]
    return trainer_of(meshes, config, distribution or training.SceneDistribution())


def episodes_of(mesh, *contact):
    """The episodes of a pool on ``mesh`` with one slot per flag of ``contact``, True for a slot with self-contact,
    or of one slot without it, built as a trainer builds them. The test gives them scenes of its own."""
    contact = list(contact) or [False]
    body = training.Body(*mesh)
    count, distribution = len(body.points), training.SceneDistribution()
    first = count * np.arange(len(contact), dtype=np.int32)
    pool = training.PoolArrays.allocate(first, count * len(contact), wp.get_device(DEVICE))
    surface = None
    if any(contact):
        rest_exclusion = distribution.contact_lengths(body.median_edge)[2]
        surface = training.ContactSurface(body.tets, body.points, rest_exclusion_radius=rest_exclusion, device=DEVICE)
    return [
        training.Episode(body, surface if flag else None, distribution, pool, slot) for slot, flag in enumerate(contact)
    ]


def host(array):
    """A host copy of a Warp array. On the CPU ``numpy()`` returns a view of the memory that later kernels change."""
    return array.numpy().copy()


def parameters_of(trainer):
    """Host copies of the network's parameters by name."""
    return trainer.weights().arrays


def raw_parameters(trainer):
    """Host copies of the network's parameters by name, as they stand: ``weights()`` refuses non-finite ones."""
    return {name: value.cpu().numpy().copy() for name, value in trainer.network.state_dict().items()}


def gradients_of(trainer):
    """Host copies of the parameter gradients of the last training step: the sum over its batch, which a step
    that reached the optimizers has divided by the batch size."""
    return {name: value.grad.cpu().numpy().copy() for name, value in trainer.network.named_parameters()}


def optimizer_steps(trainer):
    """Number of steps that the optimizers have taken, which AdamW counts per parameter."""
    return int(trainer.state().get("optimizer.adamw.scale_head.2.bias.step", 0))


def proposed(trainer):
    """Update [m] and new logarithm of the step scale of the batch that the trainer proposed last, in float64."""
    _, _, _, update, new_log_scale = trainer._torch._batch
    return update.detach().double().cpu().numpy(), new_log_scale.detach().double().cpu().numpy()


def perturb(trainer, seed):
    """Move every parameter by a random offset of standard deviation 0.05.

    The last layer of each head of a new network is zero: it proposes no update, and the layers before those
    take no gradient. The offsets make the network move its iterates and let a step reach every parameter.
    """
    rng = np.random.default_rng(seed)
    weights = trainer.weights()
    arrays = {
        name: array + (0.05 * rng.standard_normal(array.shape)).astype(np.float32)
        for name, array in weights.arrays.items()
    }
    trainer.set_weights(NetworkWeights(weights.declaration, arrays))


def spoil(trainer, name, value):
    """Give the first entry of the parameter ``name`` the non-finite ``value``, as a step would leave it."""
    weights = trainer.weights()
    # The weights were checked when they were built; set_weights takes the arrays as they are now.
    weights.arrays[name].flat[0] = value
    trainer.set_weights(weights)


def assert_same_state(case, state, expected):
    """Two states of trainers hold the same entries with the same bits."""
    case.assertEqual(set(state), set(expected))
    differing = [name for name in expected if np.asarray(state[name]).tobytes() != np.asarray(expected[name]).tobytes()]
    case.assertEqual(differing, [])


def read_checkpoint(path):
    """Arrays of a checkpoint by name, and its identity as the dictionary that the JSON holds."""
    with np.load(path, allow_pickle=False) as file:
        arrays = {name: file[name] for name in file.files}
    return arrays, json.loads(str(arrays["identity"]))


def write_checkpoint(path, arrays):
    with open(path, "wb") as file:
        np.savez(file, **arrays)


def damaged_archives(content):
    """Copies of the bytes of an ``.npz`` file with one byte lost, inserted or changed each, by what was done.

    Reading them raises, in this order, ``OSError``, ``zipfile.BadZipFile``, ``OSError``, ``RuntimeError``,
    ``NotImplementedError`` and, in a checkpoint, ``tokenize.TokenError`` inside ``zipfile`` and NumPy.
    """
    # The directory at the end of the archive: its first entry holds the version needed at byte 6 and the flags
    # at byte 8. The header of an array, Python source, follows ten bytes of magic number, version and length.
    directory = content.index(b"PK\x01\x02")
    header = content.index(b"\x93NUMPY", content.index(b"\x93NUMPY") + 1) + 10

    def changed(offset, value):
        return content[:offset] + bytes([value]) + content[offset + 1 :]

    return {
        "a byte lost near the start": content[:4] + content[5:],
        "a byte lost in the directory": content[: directory + 5] + content[directory + 6 :],
        "a zero byte inserted near the end": content[:-8] + b"\0" + content[-8:],
        "a member flagged as encrypted": changed(directory + 8, content[directory + 8] | 1),
        "a format version that zipfile does not read": changed(directory + 6, 109),
        "a zero byte in the header of an array": changed(header, 0),
    }


def evaluate(episode, positions):
    """Gradient of the episode's potential [N] at ``positions`` [m], float32 array of shape (V, 3)."""
    x = wp.array(positions, dtype=wp.vec3, device=DEVICE)
    out = wp.zeros(len(positions), dtype=wp.vec3, device=DEVICE)
    episode.evaluate(x, out)
    return out.numpy()


def floor_stiffness_of(episode):
    """Nodal floor stiffness [N/m] of the episode's potential, measured with the whole body below the floor.

    The potential of the episode and one without a floor, built from the same model, begin a time step at the
    rest shape moved under z = 0. Their gradients differ by ``k_i z_i`` along z.
    """
    scene = episode.scene
    reference = IncrementalPotential(episode.model, scene.dt, mass_damping=scene.mass_damping)
    below = episode.body.points.copy()
    below[:, 2] -= below[:, 2].max() + 0.01
    q = wp.array(below, dtype=wp.vec3, device=DEVICE)
    qd = wp.zeros(len(below), dtype=wp.vec3, device=DEVICE)
    gradients = []
    for potential in (episode.potential, reference):
        out = wp.zeros(len(below), dtype=wp.vec3, device=DEVICE)
        potential.begin_step(q, qd)
        potential.gradient(q, out)
        gradients.append(out.numpy()[:, 2])
    episode.potential.begin_step(episode.q, episode.qd)
    return (gradients[0] - gradients[1]) / q.numpy()[:, 2]


class TestTrainingSchedule(unittest.TestCase):
    def test_learning_rate_falls_along_half_a_cosine_from_the_initial_to_the_final_rate(self):
        config = training.TrainingConfig(steps=1000)
        self.assertEqual(config.learning_rate(0), 1.0e-4)
        self.assertAlmostEqual(config.learning_rate(500), 0.5 * (1.0e-4 + 1.0e-7), delta=1.0e-18)
        self.assertAlmostEqual(config.learning_rate(1000), 1.0e-7, delta=1.0e-18)
        # A quarter of the way the cosine has covered (1 - cos(pi/4)) / 2 = 14.6 % of the difference.
        self.assertAlmostEqual(config.learning_rate(250), 1.0e-4 - 0.14644660940672624 * (1.0e-4 - 1.0e-7), delta=1e-18)
        rates = [config.learning_rate(step) for step in range(1001)]
        self.assertTrue(all(later < earlier for earlier, later in zip(rates, rates[1:], strict=False)))

    def test_stiffness_factor_grows_linearly_from_one_three_hundredth_to_one_over_the_ramp(self):
        config = training.TrainingConfig(steps=1000, ramp_steps=200)
        self.assertEqual(config.stiffness_scale(0), 1.0 / 300.0)
        self.assertAlmostEqual(config.stiffness_scale(50), 1.0 / 300.0 + 0.25 * (1.0 - 1.0 / 300.0), delta=1.0e-15)
        self.assertEqual(config.stiffness_scale(200), 1.0)
        self.assertEqual(config.stiffness_scale(1000), 1.0)
        # NeDO's run ramps over the first fifth of its 500,000 steps.
        self.assertEqual(training.TrainingConfig().ramp_steps, training.TrainingConfig().steps // 5)

    def test_one_horizon_unlocks_every_5000_steps_and_the_longest_six_are_drawn_from(self):
        config = training.TrainingConfig()
        horizons = (1, 2, 4, 8, 16, 32, 64, 128)
        for step, expected in (
            (0, (1,)),
            (4_999, (1,)),
            (5_000, (1, 2)),
            (25_000, (1, 2, 4, 8, 16, 32)),
            (29_999, (1, 2, 4, 8, 16, 32)),
            (30_000, (2, 4, 8, 16, 32, 64)),
            (35_000, (4, 8, 16, 32, 64, 128)),
            (500_000, (4, 8, 16, 32, 64, 128)),
        ):
            with self.subTest(step=step):
                self.assertEqual(config.active_horizons(step), expected)
                count = min(1 + step // 5000, 8)
                self.assertEqual(config.active_horizons(step), horizons[:count][-6:])

    def test_a_pool_draws_every_active_horizon_and_holds_a_long_one_at_most_twice(self):
        config = training.TrainingConfig()
        rng = np.random.default_rng(7)
        for step in (0, 12_000, 27_000, 33_000, 400_000):
            with self.subTest(step=step):
                active = config.active_horizons(step)
                held = [0] * config.pool_size
                drawn = set()
                for _ in range(600):
                    slot = int(rng.integers(config.pool_size))
                    others = held[:slot] + held[slot + 1 :]
                    held[slot] = training.draw_horizon(config, step, others, rng)
                    drawn.add(held[slot])
                    self.assertIn(held[slot], active)
                    for long in (32, 64, 128):
                        self.assertLessEqual(held.count(long), 2)
                self.assertEqual(drawn, set(active))
        # With both places of every long horizon taken, only the short ones are offered.
        full = [32, 32, 64, 64, 128, 128, 4, 8, 16, 4, 8]
        self.assertEqual({training.draw_horizon(config, 400_000, full, rng) for _ in range(200)}, {4, 8, 16})

    def test_a_schedule_that_cannot_run_is_refused(self):
        for settings in (
            {"steps": 0},
            {"pool_size": 4, "batch_size": 5},
            {"iteration_budgets": ()},
            {"iteration_budgets": (10, 0)},
            {"horizons": (2, 1)},
            {"horizons": (1, 1, 2)},
            {"initial_learning_rate": 0.0},
            {"final_learning_rate": math.inf},
            {"weight_decay": -1.0e-6},
            {"ramp_start": 0.0},
            {"ramp_steps": 0},
            {"max_edge_ratio": 1.0},
            {"max_inverted_tets": 1.5},
            {"region": 0.0},
            # Two places for the horizon 32 and two for 64 cannot hold a pool of twelve.
            {"horizons": (32, 64)},
        ):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                training.TrainingConfig(**settings)


class TestTetrahedralBlock(unittest.TestCase):
    def test_block_has_the_requested_cells_size_and_grading(self):
        cells, size, grading = (3, 4, 5), (0.3, 0.2, 0.5), (4.0, 1.0, 0.25)
        points, tets = training.tetrahedral_block(cells, size, grading=grading)
        self.assertEqual(points.shape, (4 * 5 * 6, 3))
        self.assertEqual(tets.shape, (6 * 3 * 4 * 5, 4))
        self.assertEqual(tets.dtype, np.int32)
        np.testing.assert_allclose(points.min(axis=0), -0.5 * np.asarray(size), rtol=1.0e-12)
        np.testing.assert_allclose(points.max(axis=0), 0.5 * np.asarray(size), rtol=1.0e-12)
        for axis in range(3):
            sizes = np.diff(np.unique(np.round(points[:, axis], 12)))
            self.assertEqual(len(sizes), cells[axis])
            self.assertAlmostEqual(sizes[-1] / sizes[0], grading[axis], delta=1.0e-9)
            # A geometric sequence: the ratio of neighbouring cells is the same along the axis.
            np.testing.assert_allclose(sizes[1:] / sizes[:-1], grading[axis] ** (1.0 / (cells[axis] - 1)), rtol=1.0e-9)
        volumes = training._signed_volumes(points, tets) / 6.0
        self.assertGreater(volumes.min(), 0.0)
        self.assertAlmostEqual(volumes.sum(), 0.3 * 0.2 * 0.5, delta=1.0e-15)

    def test_tetrahedra_of_neighbouring_cells_share_their_faces(self):
        cells = (2, 3, 4)
        points, tets = training.tetrahedral_block(cells, (1.0, 1.0, 1.0), jitter=0.1, rng=np.random.default_rng(0))
        # Only the two triangles of every boundary quad are left without a partner.
        quads = 2 * (cells[0] * cells[1] + cells[1] * cells[2] + cells[0] * cells[2])
        self.assertEqual(len(boundary_faces(tets)[0]), 2 * quads)
        self.assertEqual(len(np.unique(tets)), len(points))

    def test_jitter_stays_within_its_share_of_the_cell_and_keeps_every_tetrahedron_positive(self):
        cells, size, grading = (4, 3, 5), (0.2, 0.3, 0.1), (10.0, 0.1, 3.0)
        regular, _ = training.tetrahedral_block(cells, size, grading=grading)
        reach = np.empty_like(regular)
        for axis in range(3):
            nodes = np.unique(np.round(regular[:, axis], 12))
            steps = np.diff(nodes)
            smaller = np.minimum(np.concatenate((steps[:1], steps)), np.concatenate((steps, steps[-1:])))
            reach[:, axis] = smaller[np.searchsorted(nodes, regular[:, axis] - 1.0e-9)]
        # Just below the bound of 1/6 that the diagonal dominance argument of the docstring allows.
        jitter = 0.166
        for seed in range(20):
            points, tets = training.tetrahedral_block(
                cells, size, grading=grading, jitter=jitter, rng=np.random.default_rng(seed)
            )
            self.assertGreater(training._signed_volumes(points, tets).min(), 0.0)
            self.assertTrue(np.all(np.abs(points - regular) <= jitter * reach * (1.0 + 1.0e-9)))
            self.assertGreater(np.abs(points - regular).max(), 0.0)
        again, _ = training.tetrahedral_block(
            cells, size, grading=grading, jitter=jitter, rng=np.random.default_rng(19)
        )
        np.testing.assert_array_equal(again, points)

    def test_a_block_that_cannot_be_built_is_refused(self):
        rng = np.random.default_rng(0)
        for arguments, options in (
            (((0, 1, 1), (1.0, 1.0, 1.0)), {}),
            (((1, 1), (1.0, 1.0, 1.0)), {}),
            (((1.5, 1, 1), (1.0, 1.0, 1.0)), {}),
            (((1, 1, 1), (1.0, -1.0, 1.0)), {}),
            (((1, 1, 1), (1.0, math.nan, 1.0)), {}),
            (((1, 1, 1), (1.0, 1.0, 1.0)), {"grading": (1.0, 0.0, 1.0)}),
            (((1, 1, 1), (1.0, 1.0, 1.0)), {"jitter": 1.0 / 6.0, "rng": rng}),
            (((1, 1, 1), (1.0, 1.0, 1.0)), {"jitter": -0.1, "rng": rng}),
            (((1, 1, 1), (1.0, 1.0, 1.0)), {"jitter": 0.1}),
        ):
            with self.subTest(arguments=arguments, options=options), self.assertRaises(ValueError):
                training.tetrahedral_block(*arguments, **options)

    def test_a_training_mesh_is_centred_and_lumps_its_volume_and_boundary_area_to_the_vertices(self):
        points, tets = training.tetrahedral_block((2, 3, 4), (0.2, 0.3, 0.4), grading=(1.0, 2.0, 0.5))
        body = training.Body(points + (1.0, -2.0, 3.0), tets)
        np.testing.assert_allclose(body.points, points, atol=1.0e-12)
        self.assertAlmostEqual(body.lumped_volume.sum(), 0.2 * 0.3 * 0.4, delta=1.0e-15)
        self.assertAlmostEqual(body.lumped_area.sum(), 2.0 * (0.2 * 0.3 + 0.3 * 0.4 + 0.2 * 0.4), delta=1.0e-12)
        # A grid of 3 x 4 x 5 vertices has 1 x 2 x 3 interior ones; they carry no area.
        self.assertEqual(int(body.surface.sum()), 60 - 6)
        self.assertTrue(np.all(body.lumped_area[~body.surface] == 0.0))
        self.assertAlmostEqual(body.extent, 0.4, delta=1.0e-12)
        self.assertEqual(
            len(body.edges), len({tuple(sorted(pair)) for tet in tets for pair in tet[training._TET_EDGES]})
        )
        flipped = tets[:, (0, 2, 1, 3)]
        for bad_points, bad_tets in (
            (points, flipped),
            (points, tets[:-6]),
            (points, tets.astype(np.float64)),
            (points[:, :2], tets),
            (np.where(np.arange(len(points))[:, None] == 3, math.inf, points), tets),
        ):
            with self.assertRaises(ValueError):
                training.Body(bad_points, bad_tets)


class TestSceneDistribution(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.body = training.Body(*small_block(11, cells=(3, 3, 4)))

    def test_draws_repeat_for_the_same_generator_seed(self):
        distribution = training.SceneDistribution()
        first, second, other = (
            [distribution.draw(self.body, rng) for _ in range(30)]
            for rng in (np.random.default_rng(5), np.random.default_rng(5), np.random.default_rng(6))
        )
        for one, two in zip(first, second, strict=True):
            for field in dataclasses.fields(training.Scene):
                np.testing.assert_array_equal(getattr(one, field.name), getattr(two, field.name))
        self.assertFalse(
            any(np.array_equal(one.positions, two.positions) for one, two in zip(first, other, strict=True))
        )

    def test_every_draw_lies_in_the_ranges_and_each_feature_has_its_share(self):
        distribution = training.SceneDistribution()
        body = self.body
        rng = np.random.default_rng(2026)
        draws = 2000
        rest_edges = np.linalg.norm(body.points[body.edges[:, 1]] - body.points[body.edges[:, 0]], axis=1)
        rest_height = body.points[:, 2] - body.points[:, 2].min()
        features = dict.fromkeys(
            ("weightless", "tilted", "heterogeneous", "fixed", "floorless", "spring", "deformed", "upright"), 0
        )
        time_steps = dict.fromkeys(distribution.time_steps, 0)
        for _ in range(draws):
            scene = distribution.draw(body, rng)
            time_steps[scene.dt] += 1
            self.assertTrue(0.2 <= scene.poisson_ratio <= 0.45)
            self.assertTrue(50.0 <= scene.density <= 2000.0)
            self.assertTrue(0.0 <= scene.mass_damping <= 8.0)

            stiffest, softest = scene.young_modulus.max(), scene.young_modulus.min()
            self.assertEqual(scene.young_modulus.shape, (len(body.tets),))
            if stiffest > softest:
                features["heterogeneous"] += 1
                self.assertTrue(5.0e3 <= softest and stiffest <= 100.0 * 5.0e5)
                self.assertLessEqual(stiffest / softest, 100.0 * (1.0 + 1.0e-12))
            else:
                self.assertTrue(5.0e3 <= softest <= 5.0e5)

            strength = np.linalg.norm(scene.gravity)
            if strength == 0.0:
                features["weightless"] += 1
            else:
                self.assertAlmostEqual(strength, 9.81, delta=1.0e-12)
                tilt = math.acos(min(-scene.gravity[2] / strength, 1.0))
                self.assertLessEqual(tilt, math.radians(30.0) + 1.0e-12)
                features["tilted"] += tilt > 0.0

            # A start shape is sound and its lowest vertex has the drawn clearance from the floor.
            self.assertGreater(training._signed_volumes(scene.positions, body.tets).min(), 0.0)
            self.assertTrue(1.0e-4 * (1.0 - 1.0e-9) <= scene.positions[:, 2].min() <= 0.5 * (1.0 + 1.0e-9))
            edges = np.linalg.norm(scene.positions[body.edges[:, 1]] - scene.positions[body.edges[:, 0]], axis=1)
            deformed = not np.allclose(edges, rest_edges, rtol=1.0e-9)
            features["deformed"] += deformed
            if not deformed:
                height = scene.positions[:, 2] - scene.positions[:, 2].min()
                features["upright"] += bool(np.allclose(height, rest_height, atol=1.0e-12))

            self.assertLess(scene.fixed.sum(), len(body.points))
            if scene.fixed.any():
                features["fixed"] += 1
                self.assertTrue(np.all(scene.velocities == 0.0))
            else:
                # The spin about the centre has no mean, so the mean velocity is the drawn linear one.
                mean = scene.velocities.mean(axis=0)
                self.assertTrue(np.all(np.abs(mean[:2]) <= 3.0 + 1.0e-9))
                self.assertTrue(-4.0 - 1.0e-9 <= mean[2] <= 1.0e-9)
                arm = np.linalg.norm(scene.positions - scene.positions.mean(axis=0), axis=1)
                self.assertTrue(np.all(np.linalg.norm(scene.velocities - mean, axis=1) <= 10.0 * arm + 1.0e-9))

            if scene.spring_stiffness > 0.0:
                features["spring"] += 1
                patch = scene.spring_weights > 0.0
                self.assertTrue(np.all(body.surface[patch] & ~scene.fixed[patch]))
                np.testing.assert_allclose(scene.spring_weights[patch], 1.0 / patch.sum(), rtol=1.0e-12)
                self.assertTrue(1.0e2 <= scene.spring_stiffness <= 1.0e4)
                self.assertTrue(0.1 <= np.linalg.norm(scene.spring_velocity) <= 2.0 + 1.0e-12)
                self.assertTrue(0.0 <= scene.spring_release <= 0.5)
            else:
                self.assertTrue(np.all(scene.spring_weights == 0.0))

            if scene.floor_stiffness == 0.0:
                features["floorless"] += 1
            else:
                self.assertTrue(2.0e6 <= scene.floor_stiffness <= 5.0e7)

        # Four and a half standard deviations of a binomial count: a correct share fails once in 150,000 seeds.
        def assert_share(count, share, total=draws):
            self.assertLessEqual(abs(count - share * total), 4.5 * math.sqrt(share * (1.0 - share) * total))

        for name in ("weightless", "fixed", "floorless"):
            with self.subTest(feature=name):
                assert_share(features[name], 0.1)
        for name in ("tilted", "heterogeneous"):
            with self.subTest(feature=name):
                assert_share(features[name], 0.2)
        for dt, count in time_steps.items():
            with self.subTest(dt=dt):
                assert_share(count, 0.25)
        with self.subTest(feature="upright"):
            assert_share(features["upright"], 0.5, draws - features["deformed"])
        # A spring whose patch is all fixed and a start shape that inverts in eight attempts are dropped, so
        # these two shares may fall below their nominal 0.3; here they are 625 and 592 of the 2,000 draws.
        for name in ("spring", "deformed"):
            with self.subTest(feature=name):
                self.assertLessEqual(features[name], 0.3 * draws + 4.5 * math.sqrt(0.21 * draws))
                self.assertGreaterEqual(features[name], 0.28 * draws - 4.5 * math.sqrt(0.21 * draws))

    def test_ranges_that_cannot_be_drawn_from_are_refused(self):
        for settings in (
            {"young_modulus": (5.0e5, 5.0e3)},
            {"young_modulus": (0.0, 5.0e3)},
            {"density": (50.0, math.inf)},
            {"poisson_ratio": (0.2, 0.5)},
            {"spring_probability": 1.5},
            {"weightless_probability": 0.6, "tilted_probability": 0.5},
            {"time_steps": ()},
            {"time_steps": (0.01, 0.0)},
            {"patch_radius": (0.05, 0.5)},
            {"contact_radius": 0.02},
            {"contact_reference_edge": -0.001},
            {"contact_capacity": 0},
            {"contact_capacity": 2.5},
            {"contact_capacity": True},
            {"spin": (-1.0, 10.0)},
            {"stretch": (0.6, 1.6, 2.0)},
        ):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                training.SceneDistribution(**settings)

    def test_contact_lengths_shrink_with_the_median_edge_of_a_mesh_below_the_reference_edge(self):
        # A block of cubic cells of 0.1 m: 300 edges along the axes, 240 face diagonals and 64 body diagonals.
        body = training.Body(*training.tetrahedral_block((4, 4, 4), (0.4, 0.4, 0.4)))
        self.assertEqual(len(body.edges), 604)
        self.assertAlmostEqual(body.median_edge, 0.1 * math.sqrt(2.0), delta=1.0e-12)

        distribution = training.SceneDistribution()
        absolute = (0.01, 0.0015, 0.0025)
        self.assertEqual((distribution.contact_reference_edge, distribution.contact_capacity), (0.008, 256))
        # Baymax, its half size and a mesh at the reference edge keep the lengths as they are given.
        for edge in (0.0179, 0.00896, 0.008):
            with self.subTest(edge=edge):
                self.assertEqual(distribution.contact_lengths(edge), absolute)
        # A finer mesh takes the same share of every length: the query radius stays at 1.25 median edges.
        for edge in (0.004, 0.00125):
            with self.subTest(edge=edge):
                lengths = distribution.contact_lengths(edge)
                np.testing.assert_allclose(lengths, np.multiply(absolute, edge / 0.008), rtol=1.0e-15)
                self.assertAlmostEqual(lengths[0] / edge, 1.25, delta=1.0e-12)
        # A reference edge of zero keeps the lengths on every mesh.
        fixed = training.SceneDistribution(contact_reference_edge=0.0)
        self.assertEqual(fixed.contact_lengths(0.00125), absolute)


class TestEpisode(unittest.TestCase):
    def test_start_iterate_adds_the_share_of_gravity_that_the_vertex_followed_in_the_last_time_step(self):
        (episode,) = episodes_of(small_block(0))
        body = episode.body
        count = len(body.points)
        rng = np.random.default_rng(1)
        gravity = np.array((1.0, -2.0, -9.0))
        strength = np.linalg.norm(gravity)
        direction = gravity / strength
        dt, damping = 1.0 / 120.0, 3.0
        damped_dt = dt * math.exp(-damping * dt)
        fixed = np.arange(count) < 5
        velocities = np.where(fixed[:, None], 0.0, rng.normal(0.0, 0.5, (count, 3)))
        scene = scene_at_rest(body, dt=dt, mass_damping=damping, gravity=gravity, velocities=velocities, fixed=fixed)
        episode.reset(scene, stiffness_scale=1.0, budget=1, horizon=4)
        # Positions of 0.1 m carry 7e-9 m of float32 rounding; 1e-7 m is 0.02 % of the gravity term below.
        # Before any time step was taken, no share of gravity is known to be followed.
        np.testing.assert_allclose(host(episode.x), body.points + damped_dt * velocities, atol=1.0e-7)

        # End two time steps, each with the velocity changed along gravity by the given multiples of h |g|,
        # and sideways. A share below zero is clamped to no gravity and one above one to all of it. The
        # shares of the second time step tell the velocity at its start from the one the episode began
        # with: against the latter the changes would be 0.3, -0.3, 1.25 and 1.5.
        start = body.points
        ended = velocities
        for time_step, shares in enumerate(((-0.5, 0.3, 1.0, 2.0), (0.8, -0.6, 0.25, -0.5)), start=1):
            share = np.array(shares)[np.arange(count) % 4]
            sideways = np.cross(rng.normal(size=(count, 3)), direction)
            ended = ended + dt * strength * share[:, None] * direction + 0.1 * sideways
            iterate = np.where(fixed[:, None], body.points, start + dt * ended)
            episode.x.assign(iterate)
            episode.finish_time_step(4.0)
            episode.begin_time_step()
            start = host(episode.q).astype(np.float64)
            velocity = host(episode.qd).astype(np.float64)
            np.testing.assert_allclose(start, iterate, atol=1.0e-7)
            np.testing.assert_allclose(velocity, np.where(fixed[:, None], 0.0, ended), atol=1.0e-5)
            followed = dt * dt * strength * np.clip(share, 0.0, 1.0)[:, None] * direction
            expected = np.where(fixed[:, None], start, start + damped_dt * velocity + followed)
            np.testing.assert_allclose(host(episode.x), expected, atol=1.0e-7)
            self.assertEqual((episode.time_step, episode.iteration), (time_step, 0))

    def test_start_iterate_of_free_fall_solves_the_time_step_and_a_body_at_rest_starts_where_it_is(self):
        (episode,) = episodes_of(small_block(0))
        body = episode.body
        gravity = np.array((0.0, 0.0, -9.81))
        dt = 1.0 / 60.0
        launch = np.array((0.3, -0.2, 1.0))
        scene = scene_at_rest(body, dt=dt, gravity=gravity, velocities=np.tile(launch, (len(body.points), 1)))
        weight = 9.81 * scene.density * body.lumped_volume
        episode.reset(scene, stiffness_scale=1.0, budget=1, horizon=4)
        # The first start iterate is x + h v; the gradient there is the weight the iterate does not yet follow.
        np.testing.assert_allclose(host(episode.gradient)[:, 2], weight, rtol=1.0e-3)
        episode.x.assign(body.points + dt * launch + dt * dt * gravity)
        episode.finish_time_step(4.0)
        episode.begin_time_step()
        second = host(episode.gradient)
        # The second start iterate is the solution. What is left is float32 rounding of positions, 1.5e-8 m on
        # the stiffness m / h^2: 3e-5 of the weight was measured, against 1 when gravity is left out.
        self.assertLess(np.linalg.norm(second), 1.0e-3 * np.linalg.norm(weight))

        # A body that did not move starts the next time step where it is although gravity pulls on it.
        resting = scene_at_rest(body, dt=dt, gravity=gravity)
        episode.reset(resting, stiffness_scale=1.0, budget=1, horizon=4)
        episode.finish_time_step(4.0)
        episode.begin_time_step()
        np.testing.assert_array_equal(host(episode.x), host(episode.q))

    def test_spring_pulls_its_patch_towards_the_moving_target_until_it_is_released(self):
        plain, sprung = episodes_of(small_block(2), False, False)
        body = plain.body
        self.assertIs(sprung.body, body)
        count = len(body.points)
        patch = body.surface & (body.points[:, 2] > 0.05)
        weights = patch / patch.sum()
        stiffness, dt = 3.0e3, 1.0 / 120.0
        velocity = np.array((0.5, -1.0, 0.25))
        plain_scene = scene_at_rest(body, dt=dt)
        spring_scene = scene_at_rest(
            body,
            dt=dt,
            spring_stiffness=stiffness,
            spring_weights=weights,
            spring_velocity=velocity,
            spring_release=2.5 * dt,
        )
        probe = (body.points + np.random.default_rng(3).normal(0.0, 1.0e-3, (count, 3))).astype(np.float32)
        plain.reset(plain_scene, stiffness_scale=1.0, budget=1, horizon=8)
        sprung.reset(spring_scene, stiffness_scale=1.0, budget=1, horizon=8)
        for time_step in range(3):
            time = (time_step + 1) * dt
            pull = evaluate(sprung, probe) - evaluate(plain, probe)
            expected = stiffness * weights[:, None] * (probe - body.points - time * velocity)
            # The spring is gone in the third time step, which ends after the release time of 2.5 h.
            expected *= time_step < 2
            # Gradients of a few newtons carry 1e-6 N of float32 rounding; the pull is up to 5 N.
            np.testing.assert_allclose(pull, expected, atol=1.0e-5)
            self.assertEqual(bool(np.abs(expected).max() > 0.1), time_step < 2)
            for episode in (plain, sprung):
                episode.finish_time_step(4.0)
                episode.begin_time_step()

    def test_self_contact_pairs_are_found_once_per_time_step_at_the_start_iterate(self):
        points, tets, upper = two_cubes(0.006)
        touching, plain = episodes_of((points, tets), True, False)
        body = touching.body
        dt = 1.0 / 60.0
        # The cubes start 30 mm apart, beyond the query radius of 10 mm, and the upper one moves 29 mm per time
        # step: only the start iterate, with 1 mm between them, is inside the contact radius of 1.5 mm.
        apart = body.points + upper[:, None] * (0.0, 0.0, 0.024)
        closing = upper[:, None] * (0.0, 0.0, -0.029 / dt)
        scene = scene_at_rest(body, dt=dt, positions=apart, velocities=closing)
        detector = touching.contact.detector
        self.assertIsNone(plain.contact)
        with mock.patch.object(detector, "detect", wraps=detector.detect) as detect:
            touching.reset(scene, stiffness_scale=1.0, budget=2, horizon=4)
            plain.reset(scene, stiffness_scale=1.0, budget=2, horizon=4)
            self.assertEqual(detect.call_count, 1)
            self.assertIs(detect.call_args.args[0], touching.x)
            pairs = int(host(detector.vt_count).sum() + host(detector.ee_count).sum())
            self.assertGreater(pairs, 0)
            self.assertEqual(float(host(touching.contact.stiffness)[0]), 1000.0)

            push = host(touching.gradient) - host(plain.gradient)
            # The facing grids are aligned, so every recorded pair is 1 mm apart along z and carries the load
            # k (r - d)^2 / r = 1/6 N. The gradient points down on the upper cube: the penalty falls when the
            # cubes part. The 340 loads sum to 57 N, of which float32 leaves 1e-6 N as net force.
            load = 1000.0 * (0.0015 - 0.001) ** 2 / 0.0015
            np.testing.assert_allclose(push[upper, 2].sum(), -pairs * load, rtol=1.0e-3)
            self.assertAlmostEqual(push[:, 2].sum(), 0.0, delta=1.0e-3)
            self.assertLess(np.abs(push[:, :2]).max(), 1.0e-4)

            # Evaluations inside the time step keep the pairs: none is searched again, and the recorded pairs
            # exert nothing where the cubes are apart.
            start = host(touching.x)
            np.testing.assert_allclose(evaluate(touching, apart), evaluate(plain, apart), atol=1.0e-9)
            np.testing.assert_allclose(evaluate(touching, start) - evaluate(plain, start), push, atol=1.0e-6)
            self.assertEqual(detect.call_count, 1)
            touching.finish_time_step(4.0)
            touching.begin_time_step()
            self.assertEqual(detect.call_count, 2)

            # A quarter of the stiffness scale gives a quarter of the push.
            touching.reset(scene, stiffness_scale=0.25, budget=2, horizon=4)
            self.assertEqual(float(host(touching.contact.stiffness)[0]), 250.0)
            weak = host(touching.gradient) - host(plain.gradient)
            np.testing.assert_allclose(weak, 0.25 * push, atol=1.0e-5)

    def test_fixed_rows_of_the_gradient_are_zero_under_self_contact_floor_and_gravity(self):
        points, tets, upper = two_cubes(0.006)
        (episode,) = episodes_of((points, tets), True)
        body = episode.body
        # The cubes rest 1 mm apart and reach below the floor; the lower face of the upper cube is held.
        near = body.points + upper[:, None] * (0.0, 0.0, -0.005)
        near[:, 2] -= near[:, 2].min() + 0.002
        fixed = upper & (body.points[:, 2] < body.points[upper, 2].min() + 1.0e-9)
        self.assertEqual(int(fixed.sum()), 9)
        scene = scene_at_rest(
            body, positions=near, fixed=fixed, gravity=np.array((0.0, 0.0, -9.81)), floor_stiffness=1.0e7
        )
        episode.reset(scene, stiffness_scale=1.0, budget=1, horizon=4)
        gradient = host(episode.gradient)
        np.testing.assert_array_equal(host(episode.fixed) != 0, fixed)
        self.assertTrue(np.all(gradient[fixed] == 0.0))
        # The held face still pushes the upper face of the lower cube down, against the weight and the floor.
        facing = ~upper & (body.points[:, 2] > body.points[~upper, 2].max() - 1.0e-9)
        self.assertGreater(gradient[facing, 2].sum(), 0.1)
        self.assertTrue(np.all(np.abs(gradient[~fixed]).sum(axis=1) > 0.0))

    def test_end_of_a_time_step_reports_residuals_degenerate_shares_reach_and_dropped_pairs(self):
        first, second = episodes_of(small_block(4, cells=(5, 5, 5)), False, False)
        body = first.body
        count = len(body.points)
        self.assertGreater(count, 128)
        rng = np.random.default_rng(4)
        scene = scene_at_rest(body, gravity=np.array((0.0, 0.0, -9.81)))
        rest_length = np.linalg.norm(body.points[body.edges[:, 1]] - body.points[body.edges[:, 0]], axis=1)

        def squares(gradient):
            return float(np.square(gradient.astype(np.float64)).sum())

        for episode in (first, second):
            episode.reset(scene, stiffness_scale=1.0, budget=1, horizon=4)
        at_start = squares(host(first.gradient))
        self.assertGreater(at_start, 0.0)
        # A tenth of the vertices is thrown far out: edges stretch more than fourfold and tetrahedra turn over.
        moved = body.points.copy()
        thrown = rng.random(count) < 0.1
        moved[thrown] += rng.normal(0.0, 0.5, (int(thrown.sum()), 3))
        x = moved.astype(np.float32).astype(np.float64)
        ratio = np.linalg.norm(x[body.edges[:, 1]] - x[body.edges[:, 0]], axis=1) / rest_length
        degenerate = (ratio > 4.0) | (ratio < 0.25)
        inverted = training._signed_volumes(x, body.tets) <= 0.0
        self.assertGreater(int(degenerate.sum()), 10)
        self.assertGreater(int(inverted.sum()), 10)
        # No edge is at its limit and no volume at zero within FP32 rounding, so the device counts the same ones.
        self.assertGreater(np.abs(np.log(ratio / 4.0)).min(), 1.0e-4)
        self.assertGreater(np.abs(np.log(ratio * 4.0)).min(), 1.0e-4)

        first.x.assign(moved)
        first.evaluate(first.x, first.gradient)
        at_end = squares(host(first.gradient))
        first.finish_time_step(4.0)
        state = host(first.end_state)
        self.assertEqual(state.shape, (6,))
        # The squares are added in float64 in groups of vertices: the sums differ from NumPy's by their rounding.
        np.testing.assert_allclose(state[:2], (at_start, at_end), rtol=1.0e-13)
        self.assertEqual(state[2], degenerate.sum() / len(body.edges))
        self.assertEqual(state[3], inverted.sum() / len(body.tets))
        self.assertEqual(state[4], np.float32(np.abs(moved).max()))
        self.assertEqual(state[5], 0.0)
        # The other slot of the pool keeps its own numbers.
        np.testing.assert_allclose(host(second.end_state), (at_start, 0.0, 0.0, 0.0, 0.0, 0.0), rtol=1.0e-13)

        # A coordinate that is not a number puts the reach beyond every region.
        for broken in (math.nan, math.inf, -math.inf):
            with self.subTest(coordinate=broken):
                moved = body.points.copy()
                moved[7, 1] = broken
                second.x.assign(moved)
                second.finish_time_step(4.0)
                self.assertEqual(host(second.end_state)[4], math.inf)


class TestInitialWeights(unittest.TestCase):
    def test_linear_layers_are_uniform_in_their_bound_norms_the_identity_and_the_last_layers_start_at_no_step(self):
        for width, depth in ((96, 1), (16, 3)):
            with self.subTest(width=width, depth=depth):
                weights = training.initial_weights(bundled(width, depth), np.random.default_rng(7))
                shapes = bundled(width, depth).shapes
                self.assertEqual(weights.declaration.stages, bundled(width, depth).stages)
                self.assertEqual({name: array.shape for name, array in weights.arrays.items()}, shapes)
                drawn = []
                for name, array in weights.arrays.items():
                    layer, kind = name.rsplit(".", 1)
                    self.assertEqual(array.dtype, np.float32)
                    if "norm" in layer:
                        self.assertTrue(np.all(array == (1.0 if kind == "weight" else 0.0)), name)
                    elif layer == "direction_head.2" or name == "scale_head.2.weight":
                        self.assertTrue(np.all(array == 0.0), name)
                    elif name == "scale_head.2.bias":
                        self.assertTrue(np.all(array == np.float32(math.log(3.0))), name)
                    else:
                        bound = 1.0 / math.sqrt(shapes[f"{layer}.weight"][1])
                        self.assertLessEqual(float(np.abs(array).max()), bound, name)
                        drawn.append(array.ravel() / bound)
                drawn = np.concatenate(drawn)
                # Uniform in (-1, 1) after the division by the bound: mean 0 and variance 1/3, here within five
                # standard errors of the tens of thousands of draws.
                error = 5.0 / math.sqrt(len(drawn))
                self.assertLess(abs(float(drawn.mean())), error * math.sqrt(1.0 / 3.0))
                self.assertLess(abs(float(np.square(drawn).mean()) - 1.0 / 3.0), error * math.sqrt(4.0 / 45.0))
                self.assertGreater(float(np.abs(drawn).max()), 0.99)
        again = training.initial_weights(bundled(96, 1), np.random.default_rng(7))
        other = training.initial_weights(bundled(96, 1), np.random.default_rng(8))
        name = "blocks.0.mlp.0.weight"
        np.testing.assert_array_equal(
            again.arrays[name], training.initial_weights(bundled(96, 1), np.random.default_rng(7)).arrays[name]
        )
        self.assertFalse(np.array_equal(again.arrays[name], other.arrays[name]))


@needs_torch
class TestTrainer(unittest.TestCase):
    def test_parameter_gradients_are_the_finite_differences_of_the_potentials_after_the_update(self):
        distribution = training.SceneDistribution(spring_probability=0.0)
        trainer = small_trainer(0, budgets=(8,), horizons=(4,), distribution=distribution)
        perturb(trainer, 0)
        trainer.step()
        trainer.step()
        episodes, pool = trainer.episodes, trainer.pool
        scenes = [episode.scene for episode in episodes]
        # At the initial step scale of 0.1 mm the float32 rounding of the positions hides the change of the
        # potential under a parameter change; at 3 cm it is resolved.
        pool.log_scale.fill_(wp.vec3(math.log(3.0e-2)))
        names = ("x", "gradient", "last_gradient", "last_update", "log_scale")
        inputs = {name: host(getattr(pool, name)) for name in names}
        weights = trainer.weights()
        record = trainer.step()
        self.assertEqual(record["valid_episodes"], 2)
        self.assertEqual([episode.scene for episode in episodes], scenes)
        self.assertEqual([episode.iteration for episode in episodes], [3, 3])
        # The optimizers took the sum over the two episodes divided by the batch size.
        gradients = {name: 2.0 * gradient for name, gradient in gradients_of(trainer).items()}

        # The step has moved the iterates and the parameters; the inputs it read are put back.
        for name, values in inputs.items():
            getattr(pool, name).assign(values)
        count = len(episodes[0].body.points)
        rows = [slice(slot * count, (slot + 1) * count) for slot in range(2)]
        free = [~episode.scene.fixed for episode in episodes]
        x = inputs["x"].astype(np.float64)

        def outputs(arrays):
            """Direction and step scale per axis of each episode with the parameters ``arrays``, in float64."""
            trainer.set_weights(NetworkWeights(weights.declaration, arrays))
            trainer._torch.propose([0, 1])
            update, new_log_scale = proposed(trainer)
            scale = np.exp(new_log_scale)
            return [update[rows[slot]] / scale[slot] for slot in range(2)], scale

        def potential(slot, update):
            """Potential [J] of episode ``slot`` at its iterate plus ``update`` [m]."""
            trial = wp.array(x[rows[slot]] + update, dtype=wp.vec3, device=DEVICE)
            energy = wp.zeros(1, dtype=wp.float64, device=DEVICE)
            episodes[slot].potential.energy(trial, energy)
            return float(host(energy)[0])

        # The backward pass divides the gradient of an episode's potential by a norm where it reaches the
        # direction and by another where it reaches the step scale. The parameter gradient is therefore that of
        # the potential after a step along the varied direction at the step scale held fixed, over the first
        # norm, plus that of the potential after a step along the direction held fixed at the varied step scale,
        # over the second.
        direction, scale = outputs(weights.arrays)
        norms = []
        for slot, episode in enumerate(episodes):
            update = direction[slot] * scale[slot]
            gradient = evaluate(episode, x[rows[slot]] + update).astype(np.float64)
            self.assertTrue(np.all(update[~free[slot]] == 0.0))
            norms.append((np.linalg.norm(gradient * scale[slot]), np.linalg.norm((gradient * update).sum(axis=0))))

        def loss(arrays):
            varied_direction, varied_scale = outputs(arrays)
            total = 0.0
            for slot, (direction_norm, scale_norm) in enumerate(norms):
                total += potential(slot, varied_direction[slot] * scale[slot]) / direction_norm
                total += potential(slot, direction[slot] * varied_scale[slot]) / scale_norm
            return total

        checked = (
            "input_encoder.0.weight",
            "blocks.0.norm1.weight",
            "blocks.0.projection.weight",
            "blocks.0.mlp.2.bias",
            "direction_head.2.weight",
            "scale_head.0.weight",
            "scale_head.2.bias",
            "output_norm.bias",
        )
        for name in checked:
            gradient = gradients[name]
            index = np.unravel_index(int(np.abs(gradient).argmax()), gradient.shape)
            value = float(weights.arrays[name][index])
            step = 0.01 * max(1.0, abs(value))
            sides = []
            for sign in (1.0, -1.0):
                arrays = dict(weights.arrays)
                arrays[name] = arrays[name].copy()
                arrays[name][index] = value + sign * step
                sides.append(loss(arrays))
            difference = (sides[0] - sides[1]) / (2.0 * step)
            # The central difference is off by its curvature term and by the float32 rounding of the update.
            # The largest deviation over six seeds was 1.4e-3 on the CPU and 2.1e-3 on CUDA; a wrong term or
            # sign, or the gradient of the other episode left out, is off by its full size.
            with self.subTest(parameter=name):
                self.assertNotEqual(float(gradient[index]), 0.0)
                self.assertAlmostEqual(difference / float(gradient[index]), 1.0, delta=1.0e-2)

    def test_one_step_changes_every_parameter_at_the_scheduled_rate(self):
        trainer = small_trainer(1, steps=6, budgets=(8,), horizons=(4,))
        config = trainer.config
        # Muon trains the hidden weight matrices and AdamW the vectors and the last layer of each head.
        trained_by = {
            kind: [parameter for group in optimizer.param_groups for parameter in group["params"]]
            for kind, optimizer in trainer.optimizers.items()
        }
        self.assertEqual(sorted(trained_by), ["adamw", "muon"])
        self.assertEqual(
            [optimizer.defaults["weight_decay"] for optimizer in trainer.optimizers.values()], [1.0e-6] * 2
        )
        adamw_names = trainer.network.adamw_names
        self.assertEqual(len(trained_by["muon"]), 7)
        self.assertEqual(len(trained_by["muon"]) + len(trained_by["adamw"]), len(parameters_of(trainer)))
        for name, parameter in trainer.network.named_parameters():
            last_layer = name in ("direction_head.2.weight", "scale_head.2.weight")
            self.assertEqual(name in adamw_names, parameter.ndim == 1 or last_layer, name)
            self.assertTrue(any(parameter is other for other in trained_by["adamw" if name in adamw_names else "muon"]))

        # The parameters a run starts with are those of its seed, drawn apart from the draws of the run.
        initial = training.initial_weights(bundled(16, 1), np.random.default_rng((1, 1)))
        same_seed = parameters_of(small_trainer(1, steps=6, budgets=(8,), horizons=(4,)))
        other_seed = parameters_of(small_trainer(2, steps=6, budgets=(8,), horizons=(4,)))
        for name, value in parameters_of(trainer).items():
            self.assertEqual(value.dtype, np.float32)
            np.testing.assert_array_equal(value, initial.arrays[name], err_msg=name)
            np.testing.assert_array_equal(value, same_seed[name], err_msg=name)
        self.assertFalse(np.array_equal(other_seed["input_encoder.0.weight"], same_seed["input_encoder.0.weight"]))

        perturb(trainer, 1)
        initial = parameters_of(trainer)
        for step in range(1, 7):
            record = trainer.step()
            rate = config.learning_rate(step)
            self.assertEqual(record["learning_rate"], rate)
            self.assertEqual(record["valid_episodes"], 2)
            self.assertEqual((trainer.step_count, optimizer_steps(trainer)), (step, step))
            if step == 1:
                trained = parameters_of(trainer)
                gradients = gradients_of(trainer)
                for name in trained:
                    muon = name not in adamw_names
                    moved = np.abs(trained[name].astype(np.float64) - initial[name])
                    with self.subTest(parameter=name, muon=muon):
                        self.assertFalse(np.array_equal(trained[name], initial[name]))
                        if not muon:
                            # The first step of AdamW moves every entry that has a gradient by the learning
                            # rate. Parameters of 0.1 carry 4e-9 of float32 rounding, 4e-5 of the rate.
                            self.assertTrue(np.all(gradients[name] != 0.0))
                            np.testing.assert_allclose(moved, rate, rtol=1.0e-3)
        self.assertAlmostEqual(config.learning_rate(6), config.final_learning_rate, delta=1.0e-18)
        with self.assertRaises(RuntimeError):
            trainer.step()

        weights = trainer.weights()
        self.assertEqual(weights.declaration.stages, bundled(16, 1).stages)
        final = raw_parameters(trainer)
        self.assertEqual(list(weights.arrays), list(final))
        for name, array in weights.arrays.items():
            np.testing.assert_array_equal(array, final[name])

    def test_budget_ends_the_time_step_at_the_last_iterate_and_the_horizon_replaces_the_episode(self):
        trainer = small_trainer(2, pool=1, batch=1, budgets=(3,), horizons=(2,))
        perturb(trainer, 2)
        episode = trainer.episodes[0]
        scene = episode.scene
        self.assertEqual((episode.budget, episode.horizon, episode.time_step, episode.iteration), (3, 2, 0, 0))
        start = host(episode.q)
        first_residual = np.linalg.norm(host(episode.gradient).astype(np.float64))
        self.assertTrue(math.isnan(trainer.step()["convergence_3"]))
        trainer.step()
        self.assertEqual((episode.time_step, episode.iteration), (0, 2))
        np.testing.assert_array_equal(host(episode.q), start)
        iterate = host(episode.x)

        last_residuals = []
        finish = training.Episode.finish_time_step

        def finish_and_note(finishing, max_edge_ratio):
            last_residuals.append(float(np.linalg.norm(host(finishing.gradient).astype(np.float64))))
            finish(finishing, max_edge_ratio)

        with mock.patch.object(training.Episode, "finish_time_step", finish_and_note):
            record = trainer.step()
        self.assertEqual(record["degenerate_episodes"], 0)
        self.assertEqual((episode.time_step, episode.iteration), (1, 0))
        self.assertIs(episode.scene, scene)
        # The third iterate ends the time step: it is the new position, and the velocity is X - x over h.
        end = host(episode.q)
        update = host(episode.last_update)
        self.assertGreater(float(np.abs(update).max()), 0.0)
        np.testing.assert_array_equal(end, iterate + update)
        # One float32 rounding of the quotient.
        np.testing.assert_allclose(host(episode.qd), (end - start).astype(np.float64) / scene.dt, rtol=1.0e-6)
        self.assertTrue(np.all(host(episode.qd)[scene.fixed] == 0.0))
        # The statistic of the budget is the logarithm of the residual at the last over that at the start iterate,
        # both summed in float64.
        self.assertEqual(len(last_residuals), 1)
        self.assertGreater(first_residual, 0.0)
        self.assertAlmostEqual(record["convergence_3"], math.log10(last_residuals[0] / first_residual), delta=1.0e-12)

        for _ in range(3):
            record = trainer.step()
        # The second time step reached the horizon: a new scene starts without history.
        self.assertIsNot(episode.scene, scene)
        self.assertEqual((episode.time_step, episode.iteration), (0, 0))
        self.assertEqual(float(np.abs(host(episode.last_update)).max()), 0.0)
        self.assertEqual(float(np.abs(host(episode.last_gradient)).max()), 0.0)
        np.testing.assert_array_equal(host(episode.log_scale), np.full((1, 3), INITIAL_LOG_SCALE, dtype=np.float32))
        self.assertEqual(record["valid_episodes"], 1)

    def test_a_non_finite_episode_is_replaced_alone_and_adds_nothing_to_the_parameter_gradients(self):
        def run(poisoned):
            trainer = small_trainer(4, budgets=(8,), horizons=(4,))
            perturb(trainer, 4)
            trainer.step()
            trainer.step()
            scenes = [episode.scene for episode in trainer.episodes]
            before = parameters_of(trainer)
            for slot, how in poisoned.items():
                episode = trainer.episodes[slot]
                if how == "positions":
                    episode.x.fill_(wp.vec3(math.nan))
                else:
                    episode.log_scale.fill_(wp.vec3(math.inf))
            record = trainer.step()
            return trainer, scenes, before, record, gradients_of(trainer)

        clean, _, _, record, both = run({})
        self.assertEqual(record["valid_episodes"], 2)
        self.assertEqual(optimizer_steps(clean), 3)
        only = {}
        for slot, how in ((0, "positions"), (1, "step scale")):
            with self.subTest(poisoned=how):
                trainer, scenes, before, record, only[1 - slot] = run({slot: how})
                self.assertEqual(record["valid_episodes"], 1)
                replaced, kept = trainer.episodes[slot], trainer.episodes[1 - slot]
                self.assertIsNot(replaced.scene, scenes[slot])
                self.assertEqual((replaced.time_step, replaced.iteration), (0, 0))
                self.assertTrue(np.isfinite(host(replaced.x)).all())
                self.assertTrue(np.isfinite(host(replaced.log_scale)).all())
                self.assertIs(kept.scene, scenes[1 - slot])
                self.assertEqual(kept.iteration, 3)
                # The sound episode still trains the network.
                after = parameters_of(trainer)
                self.assertTrue(all(np.isfinite(value).all() for value in after.values()))
                self.assertTrue(all(not np.array_equal(after[name], before[name]) for name in after))
        # Each run kept the gradient of one episode: the two add up to the gradient of the clean run. The sums
        # over the rows of one and of two episodes differ by float32 rounding, at most 2.9e-7 of the largest entry
        # of an array over six seeds on the CPU and on CUDA.
        for name, gradient in both.items():
            with self.subTest(parameter=name):
                self.assertGreater(float(np.abs(only[0][name]).max()), 0.0)
                self.assertGreater(float(np.abs(only[1][name]).max()), 0.0)
                scale = float(np.abs(gradient).max())
                np.testing.assert_allclose(only[0][name] + only[1][name], gradient, rtol=0.0, atol=3.0e-6 * scale)

        # With no sound episode the optimizers are not stepped.
        trainer, scenes, before, record, _ = run({0: "positions", 1: "step scale"})
        self.assertEqual(record["valid_episodes"], 0)
        self.assertEqual((trainer.step_count, optimizer_steps(trainer)), (3, 2))
        after = parameters_of(trainer)
        self.assertTrue(all(np.array_equal(after[name], before[name]) for name in after))
        self.assertTrue(
            all(episode.scene is not scene for episode, scene in zip(trainer.episodes, scenes, strict=True))
        )

    def test_non_finite_parameter_gradients_skip_the_optimizer_step_and_replace_the_batch(self):
        # Every episode has gravity, which gives the gradients of the potentials one sign along z.
        distribution = training.SceneDistribution(weightless_probability=0.0, tilted_probability=0.0)
        trainer = small_trainer(4, budgets=(8,), horizons=(4,), distribution=distribution)
        sound = trainer.weights()
        # The first layer of the direction head returns the largest FP32 number in every channel, and the zero
        # weights of its last layer in a new network keep the proposals at zero. The gradient of those weights
        # is the sum over the vertices of that number times the gradient that reaches the direction, which
        # overflows: the proposals and the gradients of the potentials are finite, the parameter gradients not.
        arrays = dict(sound.arrays)
        arrays["direction_head.0.bias"] = np.full_like(arrays["direction_head.0.bias"], np.finfo(np.float32).max)
        self.assertTrue(np.all(arrays["direction_head.2.weight"] == 0.0))
        trainer.set_weights(NetworkWeights(sound.declaration, arrays))
        scenes = [episode.scene for episode in trainer.episodes]
        before = parameters_of(trainer)

        record = trainer.step()
        self.assertEqual(record["valid_episodes"], 0)
        update, new_log_scale = proposed(trainer)
        self.assertEqual(float(np.abs(update).max()), 0.0)
        self.assertTrue(np.isfinite(host(trainer.pool.trial_gradient)).all())
        self.assertTrue(np.isfinite(new_log_scale).all())
        self.assertFalse(np.isfinite(gradients_of(trainer)["direction_head.2.weight"]).all())
        self.assertEqual((trainer.step_count, optimizer_steps(trainer)), (1, 0))
        after = parameters_of(trainer)
        self.assertTrue(all(np.array_equal(after[name], before[name]) for name in after))
        self.assertTrue(
            all(episode.scene is not scene for episode, scene in zip(trainer.episodes, scenes, strict=True))
        )
        trainer.set_weights(sound)
        self.assertEqual(trainer.step()["valid_episodes"], 2)
        self.assertTrue(all(np.isfinite(value).all() for value in parameters_of(trainer).values()))

    def test_a_parameter_that_is_not_finite_ends_the_run_before_an_episode_changes(self):
        # A NaN in the first layer reaches every update. An infinite bias of the last layer of the scale head
        # does not: its logit gives the increment 2 tanh(inf) - 1 = 1, and every proposal stays finite.
        for name, value, finite_updates in (
            ("input_encoder.0.weight", math.nan, False),
            ("scale_head.2.bias", math.inf, True),
        ):
            with self.subTest(parameter=name, value=value):
                trainer = small_trainer(4, budgets=(8,), horizons=(4,))
                perturb(trainer, 4)
                trainer.step()
                spoil(trainer, name, value)
                spoiled = raw_parameters(trainer)
                scenes = [episode.scene for episode in trainer.episodes]
                iterations = [episode.iteration for episode in trainer.episodes]
                x, optimizer = host(trainer.pool.x), trainer._torch.optimizer_state()
                for _ in range(2):
                    with self.assertRaisesRegex(
                        RuntimeError, "parameter of the network is not finite at training step 2"
                    ):
                        trainer.step()
                self.assertEqual(bool(np.isfinite(proposed(trainer)[0]).all()), finite_updates)
                self.assertEqual(trainer.step_count, 1)
                self.assertTrue(
                    all(episode.scene is scene for episode, scene in zip(trainer.episodes, scenes, strict=True))
                )
                self.assertEqual([episode.iteration for episode in trainer.episodes], iterations)
                np.testing.assert_array_equal(host(trainer.pool.x), x)
                for key, entry in raw_parameters(trainer).items():
                    np.testing.assert_array_equal(entry, spoiled[key], err_msg=key)
                self.assertGreater(len(optimizer), 0)
                for key, entry in trainer._torch.optimizer_state().items():
                    np.testing.assert_array_equal(entry, optimizer[key], err_msg=key)

    def test_floor_and_self_contact_stiffness_of_a_new_episode_carry_the_factor_of_the_ramp(self):
        points, tets, _ = two_cubes(0.006)
        mesh = (points, tets)
        distribution = training.SceneDistribution(floorless_probability=0.0)
        # A budget and a horizon of one replace both episodes in every step.
        config = training.TrainingConfig(
            steps=12, pool_size=2, batch_size=2, iteration_budgets=(1,), horizons=(1,), ramp_steps=8, seed=3
        )
        trainer = trainer_of([mesh, mesh], config, distribution, self_contact=[True, True])
        first, second = trainer.episodes
        self.assertIs(first.body, second.body)
        self.assertIs(first.contact.detector.surface, second.contact.detector.surface)
        self.assertIsNot(first.contact.detector, second.contact.detector)
        scales = []
        for step in range(11):
            if step > 0:
                scenes = [episode.scene for episode in trainer.episodes]
                record = trainer.step()
                self.assertEqual(record["stiffness_scale"], config.stiffness_scale(step))
                self.assertTrue(
                    all(episode.scene is not scene for episode, scene in zip(trainer.episodes, scenes, strict=True))
                )
            scale = config.stiffness_scale(step)
            scales.append(scale)
            for episode in trainer.episodes:
                scene = episode.scene
                with self.subTest(step=step):
                    self.assertEqual(episode.stiffness_scale, scale)
                    self.assertAlmostEqual(float(host(episode.contact.stiffness)[0]), scale * 1000.0, delta=1.0e-3)
                    measured = floor_stiffness_of(episode)
                    expected = scale * scene.floor_stiffness * episode.body.lumped_area
                    # Both gradients are a few newtons in float32 and differ by the floor term of 0.1 N and more.
                    np.testing.assert_allclose(
                        measured[~scene.fixed], expected[~scene.fixed], rtol=1.0e-4, atol=1.0e-4 * expected.max()
                    )
        self.assertEqual(scales[0], 1.0 / 300.0)
        self.assertAlmostEqual(scales[4], 0.5 * (1.0 + 1.0 / 300.0), delta=1.0e-15)
        self.assertEqual(scales[8:], [1.0, 1.0, 1.0])

    def contact_pool(self, budgets=(2, 3)):
        """A trainer on two blocks and on two cubes 6 mm apart, the cubes and one block with self-contact."""
        points, tets, _ = two_cubes(0.006)
        config = training.TrainingConfig(
            steps=40,
            pool_size=3,
            batch_size=2,
            iteration_budgets=budgets,
            horizons=(1, 2),
            horizon_unlock_steps=10,
            seed=5,
        )
        meshes = [small_block(5), (points, tets), small_block(6, cells=(2, 3, 2))]
        distribution = training.SceneDistribution(predeformed_probability=0.0)
        trainer = trainer_of(meshes, config, distribution, self_contact=[False, True, True])
        perturb(trainer, 5)
        return trainer

    def test_two_trainers_built_alike_take_the_same_steps_bit_for_bit(self):
        first, second = self.contact_pool(), self.contact_pool()
        pairs = 0
        for _ in range(20):
            detector = first.episodes[1].contact.detector
            pairs += int(host(detector.vt_count).sum() + host(detector.ee_count).sum())
            np.testing.assert_equal(second.step(), first.step())
        # The cubes had pairs within their query radius, whose pushes add to the gradients.
        self.assertGreater(pairs, 0)
        assert_same_state(self, second.state(), first.state())

    def press_cubes(self, trainer):
        """Put the cubes of slot 1 into a time step whose pairs at the start iterate are not those at its iterate.

        The time step starts with the upper cube 30 mm above the lower one and a step of 10 mm and 6 mm to the
        side, moving 29 mm down per time step: its start iterate has 1 mm between the cubes, off to the side.
        The iterate is then set where an iteration could have put it, 1 mm apart and face to face.
        """
        _, _, upper = two_cubes(0.006)
        episode = trainer.episodes[1]
        body = episode.body
        dt = 1.0 / 60.0
        apart = body.points + upper[:, None] * (0.010, 0.006, 0.024)
        scene = scene_at_rest(body, dt=dt, positions=apart, velocities=upper[:, None] * (0.0, 0.0, -0.029 / dt))
        episode.reset(scene, stiffness_scale=1.0, budget=3, horizon=1)
        episode.x.assign(body.points + upper[:, None] * (0.0, 0.0, -0.005))
        episode.evaluate(episode.x, episode.gradient)
        episode.iteration = 1

    def test_a_restored_trainer_continues_the_run_bit_for_bit(self):
        whole, saved = self.contact_pool(), self.contact_pool()
        for _ in range(12):
            whole.step()
            saved.step()
        # The checkpoint is taken in the middle of time steps.
        self.assertTrue(any(episode.iteration > 0 for episode in saved.episodes))
        for trainer in (whole, saved):
            self.press_cubes(trainer)

        def rows_of(detector):
            """What a detection leaves: per kind of pair the counts of the rows and their valid entries, and the
            dropped pairs. The entries behind the count of a row are left over from earlier detections."""
            found = {}
            for kind in ("vt", "ee"):
                count, pairs = host(getattr(detector, f"{kind}_count")), host(getattr(detector, f"{kind}_pairs"))
                found[f"{kind}_count"] = count
                found[f"{kind}_pairs"] = np.where(np.arange(pairs.shape[1]) < count[:, None], pairs, -1)
            found["overflow"] = host(detector.overflow)
            return found

        def same_rows(first, second):
            return all(np.array_equal(first[name], second[name]) for name in first)

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "trainer.npz"
            saved.save_checkpoint(path)
            state = saved.state()
            self.assertEqual(os.listdir(folder), ["trainer.npz"])
            arrays, identity = read_checkpoint(path)
            self.assertEqual(int(arrays["version"]), training.CHECKPOINT_VERSION)
            self.assertEqual(set(arrays) - {"version", "identity"}, set(state))
            self.assertEqual(identity["config"]["seed"], 5)

            restored = self.contact_pool(budgets=(2, 3))
            restored.reset_pool()
            # The comparison of the pairs below can fail. The running time step of the cubes holds pairs; a
            # detection at its iterate, where the pairs of a resumed time step must not be searched, finds other
            # ones; and the trainer that will load the checkpoint holds other ones before it does.
            pressed = saved.episodes[1].contact.detector
            kept = rows_of(pressed)
            self.assertGreater(int(kept["vt_count"].sum()), 0)
            self.assertGreater(int(kept["ee_count"].sum()), 0)
            probe = SurfaceContactDetector(
                pressed.surface, pressed.query_radius, vt_capacity=pressed.vt_capacity, ee_capacity=pressed.ee_capacity
            )
            probe.detect(saved.episodes[1].x)
            self.assertFalse(same_rows(rows_of(probe), kept))
            self.assertFalse(same_rows(rows_of(restored.episodes[1].contact.detector), kept))
            restored.load_checkpoint(path)
            self.assertEqual(restored.step_count, 12)
            assert_same_state(self, restored.state(), saved.state())
            for was, now in zip(saved.episodes, restored.episodes, strict=True):
                self.assertEqual(
                    (now.budget, now.horizon, now.time_step, now.iteration),
                    (was.budget, was.horizon, was.time_step, was.iteration),
                )
                if was.contact is not None:
                    # The pairs of the running time step are found again at its start iterate.
                    found, expected = rows_of(now.contact.detector), rows_of(was.contact.detector)
                    for name in expected:
                        np.testing.assert_array_equal(found[name], expected[name], err_msg=name)
            for _ in range(8):
                expected = whole.step()
                np.testing.assert_equal(restored.step(), expected)
                np.testing.assert_equal(saved.step(), expected)
            assert_same_state(self, restored.state(), whole.state())
            assert_same_state(self, saved.state(), whole.state())
            # The state taken at step 12 is a copy, which the steps since have left as it was.
            again = self.contact_pool()
            again.load_state(state)
            for _ in range(8):
                again.step()
            assert_same_state(self, again.state(), whole.state())

            other = self.contact_pool(budgets=(2, 4))
            before = other.state()
            with self.assertRaisesRegex(ValueError, r"another configuration: \['iteration_budgets'\]"):
                other.load_checkpoint(path)
            arrays["version"] = np.int64(training.CHECKPOINT_VERSION + 1)
            write_checkpoint(path, arrays)
            with self.assertRaisesRegex(ValueError, "has version 5; this trainer reads 4"):
                other.load_checkpoint(path)
            assert_same_state(self, other.state(), before)

    def test_a_state_that_no_run_leaves_is_refused_and_the_trainer_continues_as_before(self):
        whole, trainer = self.contact_pool(), self.contact_pool()
        for _ in range(5):
            whole.step()
            trainer.step()
        saved = trainer.state()
        for _ in range(3):
            whole.step()
            trainer.step()
        before = trainer.state()
        self.assertEqual((int(saved["step"]), int(saved["optimizer.adamw.output_norm.bias.step"])), (5, 5))

        def entry(name, index, value):
            """The entry ``name`` of the saved state with one of its numbers replaced."""
            array = np.array(saved[name])
            array[index] = value
            return {name: array}

        matrix, vector = "input_encoder.0.weight", "input_encoder.0.bias"
        average = saved[f"optimizer.adamw.{vector}.exp_avg"]
        budget, horizon, _, _ = saved["pool.2.schedule"].tolist()
        self.assertTrue(trainer.episodes[2].contact is not None and 7 not in trainer.config.iteration_budgets)
        other_kind = json.dumps(np.random.MT19937(1).state, default=np.ndarray.tolist)
        # The state of step 5 with one entry spoiled, handed to the trainer at step 8. The entries are checked
        # in the order of this list, so the later ones are refused after others have been taken over.
        for changes, message in (
            (entry("network.output_norm.bias", 0, math.nan), "non-finite values"),
            ({"step": np.int64(41)}, "counts 41 training steps; a run of this trainer has at most 40"),
            ({"step": np.int64(-1)}, "counts -1 training steps"),
            (entry("convergence.means", 0, math.nan), "convergence statistics"),
            (entry("convergence.samples", 1, 101), "convergence statistics"),
            ({"generator": np.array("not json")}, "no state of a PCG64 generator"),
            ({"generator": np.array(other_kind)}, "no state of a PCG64 generator"),
            (entry(f"optimizer.muon.{matrix}.momentum_buffer", 0, math.nan), f"state 'muon.{matrix}.momentum_buffer'"),
            (entry(f"optimizer.adamw.{vector}.exp_avg_sq", -1, math.nan), f"state 'adamw.{vector}.exp_avg_sq'"),
            # What no step of an optimizer leaves and what ends a run one or two steps on: a momentum or a first
            # moment that is not finite, a negative second moment, and a step count that is no count.
            (entry(f"optimizer.muon.{matrix}.momentum_buffer", 0, math.inf), f"state 'muon.{matrix}.momentum_buffer'"),
            (entry(f"optimizer.adamw.{vector}.exp_avg", 0, -math.inf), f"state 'adamw.{vector}.exp_avg'"),
            (entry(f"optimizer.adamw.{vector}.exp_avg_sq", 0, -1.0), f"state 'adamw.{vector}.exp_avg_sq'"),
            (entry(f"optimizer.adamw.{vector}.step", (), -3.0), f"state 'adamw.{vector}.step'"),
            (entry(f"optimizer.adamw.{vector}.step", (), 2.5), f"state 'adamw.{vector}.step'"),
            (entry(f"optimizer.adamw.{vector}.step", (), math.inf), f"state 'adamw.{vector}.step'"),
            ({f"optimizer.adamw.{vector}.exp_avg": average[:-1]}, "not float32 of the shape of that entry"),
            ({f"optimizer.adamw.{vector}.exp_avg": average.astype(np.float64)}, "not float32 of the shape"),
            ({f"optimizer.adamw.{vector}.step": average}, "not float32 of the shape of that entry"),
            ({f"optimizer.muon.{vector}.momentum_buffer": average}, "is no entry that its optimizer holds"),
            ({f"optimizer.adamw.{vector}.momentum_buffer": average}, "is no entry that its optimizer holds"),
            ({"optimizer.adam.exp_avg": average}, "is no entry that its optimizer holds"),
            (entry("pool.0.schedule", 1, 4), "episode of slot 0 at iteration"),
            (entry("pool.2.schedule", 0, 7), "episode of slot 2 at iteration"),
            (entry("pool.2.schedule", 2, horizon), "episode of slot 2 at iteration"),
            (entry("pool.2.schedule", 3, budget), "episode of slot 2 at iteration"),
            ({"pool.2.scalars": -saved["pool.2.scalars"]}, "step size must be finite and positive"),
            ({"pool.2.stiffness_scale": np.float64(math.nan)}, "stiffness must be finite and nonnegative"),
        ):
            with self.subTest(entries=list(changes), message=message):
                with self.assertRaisesRegex(ValueError, message):
                    trainer.load_state({**saved, **changes})
                assert_same_state(self, trainer.state(), before)
        # A second moment without its step count is no state of AdamW; a parameter without any entry starts anew.
        lacking = {name: value for name, value in saved.items() if name != f"optimizer.adamw.{vector}.step"}
        with self.assertRaisesRegex(ValueError, rf"some entries of \['{vector}'\] for 'adamw' and not all"):
            trainer.load_state(lacking)
        assert_same_state(self, trainer.state(), before)
        # The refusals left the run where it was: it goes on like the run that was handed none of them.
        for _ in range(6):
            np.testing.assert_equal(trainer.step(), whole.step())
        assert_same_state(self, trainer.state(), whole.state())
        # An infinite second moment is a state that a run leaves, behind a gradient beyond the root of the float32
        # range: it loads.
        moment = f"optimizer.adamw.{vector}.exp_avg_sq"
        trainer.load_state({**saved, **entry(moment, 0, math.inf)})
        self.assertEqual(trainer.state()[moment][0], math.inf)
        # The state without a spoiled entry loads, and three steps from it lead to the state of step 8 again.
        trainer.load_state(saved)
        for _ in range(3):
            trainer.step()
        assert_same_state(self, trainer.state(), before)

    def test_a_file_that_is_no_checkpoint_of_this_trainer_is_refused_with_its_reason(self):
        trainer = small_trainer(5, pool=1, batch=1)
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            # torch.save writes an archive with a pickle of the object and one entry per tensor.
            with zipfile.ZipFile(folder / "torch.pt", "w") as archive:
                archive.writestr("trainer/data.pkl", b"pickle")
                archive.writestr("trainer/data/0", b"tensor")
                archive.writestr("trainer/version", b"3\n")
            (folder / "bytes.npz").write_bytes(b"not an archive")
            trainer.save_checkpoint(folder / "cut.npz")
            (folder / "cut.npz").write_bytes((folder / "cut.npz").read_bytes()[:-200])
            save_weights(folder / "weights.npz", trainer.weights())
            trainer.save_checkpoint(folder / "whole.npz")
            arrays, identity = read_checkpoint(folder / "whole.npz")

            def write(name, **changed):
                write_checkpoint(folder / name, {**arrays, **changed})

            def named(**parts):
                return np.array(json.dumps({**identity, **parts}))

            moved = "network.direction_head.2.bias"
            write_checkpoint(folder / "lacking.npz", {name: array for name, array in arrays.items() if name != moved})
            write("misshapen.npz", **{moved: arrays[moved][:-1]})
            write("optimizer.npz", **{"optimizer.adamw.nothing.exp_avg": arrays[moved]})
            # A version or an identity that is not the one number or the one text of a checkpoint.
            write("versions.npz", version=np.array([3, 3]))
            write("worded.npz", version=np.array("three"))
            write("numbered.npz", identity=np.int64(3))
            write("text.npz", identity=np.array("not json"))
            write("list.npz", identity=np.array(json.dumps([1, 2])))
            without_config = {name: part for name, part in identity.items() if name != "config"}
            write("partial.npz", identity=np.array(json.dumps(without_config)))
            write("config.npz", identity=named(config=[1, 2]))
            write("network.npz", identity=named(declaration={"stages": VARIANT.stages, "units": VARIANT.units}))
            write("meshes.npz", identity=named(meshes=identity["meshes"] * 2))
            write("flags.npz", identity=named(self_contact=[]))
            # One byte lost, inserted or changed where zipfile and NumPy raise something else than ValueError.
            damaged = {}
            for index, (damage, content) in enumerate(damaged_archives((folder / "whole.npz").read_bytes()).items()):
                damaged[f"damaged{index}.npz"] = damage
                (folder / f"damaged{index}.npz").write_bytes(content)

            # The trainer moves on: every file now holds another state than the trainer's, and a part taken
            # from a refused one would show.
            trainer.step()
            before = trainer.state()
            self.assertFalse(np.array_equal(before[moved], arrays[moved]))
            headless = "without the version and the identity"
            nameless = "identity without the configuration, the scene ranges, the network, the meshes and the self"
            for name, message in (
                ("torch.pt", headless),
                ("bytes.npz", "not a complete .npz archive"),
                ("cut.npz", "not a complete .npz archive"),
                ("weights.npz", headless),
                ("lacking.npz", r"does not fit this trainer: the entries \['network.direction_head.2.bias'\]"),
                ("misshapen.npz", r"does not fit this trainer: the entries \['network.direction_head.2.bias'\]"),
                ("optimizer.npz", "optimizer state 'adamw.nothing.exp_avg' is no entry that its optimizer holds"),
                ("versions.npz", headless),
                ("worded.npz", headless),
                ("numbered.npz", headless),
                ("text.npz", "has an identity that is not JSON"),
                ("list.npz", nameless),
                ("partial.npz", nameless),
                ("config.npz", nameless),
                ("network.npz", "was written for another network than the one this trainer trains"),
                ("meshes.npz", "another pool: it names the meshes of 2 slots, and this trainer has 1"),
                ("flags.npz", "another pool: it names the self-contact flags of 0 slots, and this trainer has 1"),
                *((name, "is damaged: ") for name in damaged),
            ):
                with self.subTest(file=name, damage=damaged.get(name, "none")):
                    with self.assertRaisesRegex(ValueError, message):
                        trainer.load_checkpoint(folder / name)
                    # Nothing of a refused file was taken.
                    assert_same_state(self, trainer.state(), before)
            with self.assertRaises(FileNotFoundError):
                trainer.load_checkpoint(folder / "absent.npz")
            trainer.load_checkpoint(folder / "whole.npz")
            self.assertEqual(trainer.step_count, 0)

    def test_a_checkpoint_replaces_an_earlier_one_only_once_it_is_complete(self):
        trainer = small_trainer(5, pool=1, batch=1)
        replace = os.replace
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "trainer.npz"
            trainer.save_checkpoint(path)
            first = path.read_bytes()
            trainer.step()
            seen = []

            def replace_and_note(source, target):
                # The earlier file is whole and the new one is complete under its partial name.
                seen.append((Path(source).name, Path(target).name, sorted(os.listdir(folder))))
                self.assertEqual(path.read_bytes(), first)
                self.assertEqual(int(read_checkpoint(source)[0]["step"]), 1)
                replace(source, target)

            with mock.patch.object(os, "replace", replace_and_note):
                trainer.save_checkpoint(path)
            self.assertEqual(seen, [("trainer.npz.partial", "trainer.npz", ["trainer.npz", "trainer.npz.partial"])])
            self.assertEqual(os.listdir(folder), ["trainer.npz"])
            self.assertEqual(int(read_checkpoint(path)[0]["step"]), 1)

    def test_an_accepted_iteration_becomes_the_history_that_the_next_one_reads(self):
        trainer = small_trainer(6, pool=1, batch=1, budgets=(8,), horizons=(4,))
        episode = trainer.episodes[0]
        perturb(trainer, 6)
        for _ in range(3):
            iterate = host(episode.x)
            gradient = host(episode.gradient)
            scale = host(episode.log_scale)
            self.assertGreater(float(np.abs(gradient).max()), 0.0)
            self.assertEqual(trainer.step()["valid_episodes"], 1)
            update = host(episode.last_update)
            moved = host(episode.x)
            self.assertGreater(float(np.abs(update).max()), 0.0)
            # The gradient the network read and the step it took are the history of the next iteration, bitwise.
            np.testing.assert_array_equal(host(episode.last_gradient), gradient)
            np.testing.assert_array_equal(moved, iterate + update)
            np.testing.assert_array_equal(update, proposed(trainer)[0])
            # What the next iteration reads as the gradient is the one at the new iterate, and its step scale is
            # the one the network returned, which moved by an increment in (-3, 1) per axis.
            np.testing.assert_array_equal(host(episode.gradient), evaluate(episode, moved))
            np.testing.assert_array_equal(host(episode.log_scale), proposed(trainer)[1])
            increment = host(episode.log_scale) - scale
            self.assertTrue(np.all((increment > -3.0) & (increment < 1.0) & (increment != 0.0)))

    def test_every_step_draws_its_batch_anew_from_the_whole_pool(self):
        # No time step ends within 40 steps of budget 100: an iteration counter rises exactly when its slot is drawn.
        trainer = small_trainer(7, pool=4, batch=2, steps=40, budgets=(100,), horizons=(1,))
        batches = []
        for _ in range(40):
            before = [episode.iteration for episode in trainer.episodes]
            self.assertEqual(trainer.step()["valid_episodes"], 2)
            after = [episode.iteration for episode in trainer.episodes]
            batches.append(tuple(slot for slot in range(4) if after[slot] == before[slot] + 1))
            self.assertEqual(len(batches[-1]), 2)
            self.assertEqual(sum(after), sum(before) + 2)
        self.assertEqual({slot for batch in batches for slot in batch}, {0, 1, 2, 3})
        # Six pairs of slots can be drawn; a batch that is not drawn anew is always the same one.
        self.assertGreater(len(set(batches)), 2)

    def test_only_the_episodes_of_the_batch_move(self):
        trainer = small_trainer(7, pool=4, batch=2, steps=40, budgets=(100,), horizons=(1,))
        perturb(trainer, 7)
        names = ("q", "qd", "x", "gradient", "last_gradient", "last_update", "log_scale")
        for _ in range(6):
            before = [{name: host(getattr(episode, name)) for name in names} for episode in trainer.episodes]
            counted = [episode.iteration for episode in trainer.episodes]
            trainer.step()
            for slot, episode in enumerate(trainer.episodes):
                drawn = episode.iteration == counted[slot] + 1
                changed = [
                    name for name in names if not np.array_equal(host(getattr(episode, name)), before[slot][name])
                ]
                with self.subTest(slot=slot, drawn=drawn):
                    self.assertEqual(
                        changed, ["x", "gradient", "last_gradient", "last_update", "log_scale"] if drawn else []
                    )

    def test_a_new_episode_draws_a_horizon_unlocked_at_its_step_and_any_of_the_budgets(self):
        trainer = small_trainer(
            8,
            pool=3,
            batch=3,
            steps=60,
            budgets=(1, 2, 3),
            horizons=(1, 2, 4),
            horizon_unlock_steps=8,
            horizon_window=1,
        )
        # A window of one horizon leaves no choice: 1 before step 8, 2 before step 16 and 4 from then on.
        scenes = [episode.scene for episode in trainer.episodes]
        self.assertEqual([episode.horizon for episode in trainer.episodes], [1, 1, 1])
        drawn = []
        budgets = {episode.budget for episode in trainer.episodes}
        for step in range(1, 61):
            trainer.step()
            for slot, episode in enumerate(trainer.episodes):
                if episode.scene is not scenes[slot]:
                    scenes[slot] = episode.scene
                    drawn.append((step, episode.horizon))
                    budgets.add(episode.budget)
        self.assertEqual(drawn, [(step, 1 if step < 8 else 2 if step < 16 else 4) for step, _ in drawn])
        self.assertEqual({horizon for _, horizon in drawn}, {1, 2, 4})
        self.assertEqual(budgets, {1, 2, 3})

    def test_an_episode_is_replaced_exactly_when_its_time_step_ends_beyond_a_limit(self):
        mesh = training.tetrahedral_block((3, 3, 3), (0.3, 0.3, 0.3))
        body = training.Body(*mesh)
        rest = body.points
        rest_length = np.linalg.norm(rest[body.edges[:, 1]] - rest[body.edges[:, 0]], axis=1)
        rest_volume = training._signed_volumes(rest, body.tets)
        # Vertex id of the grid node (i, j, k); the cells are cubes of 0.1 m.
        node = np.arange(64).reshape(4, 4, 4)

        def end_state(positions):
            """Number of degenerate edges, number of inverted tetrahedra and largest coordinate [m] of a state."""
            x = positions.astype(np.float32).astype(np.float64)
            ratio = np.linalg.norm(x[body.edges[:, 1]] - x[body.edges[:, 0]], axis=1) / rest_length
            volume = training._signed_volumes(x, body.tets)
            # No edge and no tetrahedron is near its limit, so float32 on the device counts the same ones.
            self.assertGreater(np.abs(np.log(ratio / 4.0)).min(), 0.1)
            self.assertGreater(np.abs(np.log(ratio * 4.0)).min(), 0.1)
            self.assertGreater(np.abs(volume / rest_volume).min(), 0.1)
            return int(((ratio > 4.0) | (ratio < 0.25)).sum()), int((volume <= 0.0).sum()), float(np.abs(x).max())

        def goes_on(positions, **limits):
            """Whether the episode goes on after its first time step ended at ``positions`` [m]."""
            config = training.TrainingConfig(
                steps=4, pool_size=1, batch_size=1, iteration_budgets=(1,), horizons=(4,), seed=3, **limits
            )
            trainer = trainer_of([mesh], config, training.SceneDistribution())
            episode = trainer.episodes[0]
            scene = episode.scene
            episode.x.assign(positions)
            episode.evaluate(episode.x, episode.gradient)
            # A new network proposes no update, so the time step of one iteration ends where the iterate is.
            record = trainer.step()
            self.assertEqual(record["valid_episodes"], 1)
            kept = episode.scene is scene
            self.assertEqual(record["degenerate_episodes"], 0 if kept else 1)
            self.assertEqual(episode.time_step, 1 if kept else 0)
            if kept:
                np.testing.assert_array_equal(host(episode.q), positions.astype(np.float32))
            return kept

        self.assertEqual(end_state(rest)[:2], (0, 0))
        self.assertTrue(goes_on(rest))

        # Pulled 1 m outwards, the corner vertex stretches its seven edges more than fourfold. Moved four fifths
        # of the way to a neighbour, an inner vertex compresses that one edge more than fourfold. Neither turns
        # a tetrahedron over.
        stretched = rest.copy()
        stretched[node[0, 0, 0]] -= 1.0 / math.sqrt(3.0)
        compressed = rest.copy()
        compressed[node[1, 1, 1]] += 0.8 * (rest[node[2, 1, 1]] - rest[node[1, 1, 1]])
        for name, positions, count in (("stretched", stretched, 7), ("compressed", compressed, 1)):
            with self.subTest(edges=name):
                self.assertEqual(end_state(positions)[:2], (count, 0))
                # The limit lies half an edge below or above the fraction of degenerate edges.
                self.assertFalse(goes_on(positions, max_degenerate_edges=(count - 0.5) / len(body.edges)))
                self.assertTrue(goes_on(positions, max_degenerate_edges=(count + 0.5) / len(body.edges)))

        # Pushed one and a half cells along x, an inner vertex has passed through the far side of its star: the
        # tetrahedra between are turned over, while no edge changes its length fourfold.
        turned = rest.copy()
        turned[node[1, 1, 1], 0] += 0.15
        edges, count, _ = end_state(turned)
        self.assertEqual(edges, 0)
        self.assertGreater(count, 0)
        with self.subTest(inverted=count):
            self.assertFalse(goes_on(turned, max_inverted_tets=(count - 0.5) / len(body.tets)))
            self.assertTrue(goes_on(turned, max_inverted_tets=(count + 0.5) / len(body.tets)))

        # The rest shape moved along x until its farthest coordinate is 1 mm inside or outside the region of 4 m.
        for reach, kept in ((3.999, True), (4.001, False)):
            with self.subTest(reach=reach):
                moved = rest + (reach - rest[:, 0].max(), 0.0, 0.0)
                self.assertEqual(end_state(moved)[:2], (0, 0))
                self.assertAlmostEqual(end_state(moved)[2], reach, delta=1.0e-6)
                self.assertEqual(goes_on(moved), kept)

    def test_pairs_that_find_no_room_in_their_rows_are_counted_when_the_time_step_ends(self):
        # At rest the cubes are 12 mm apart, beyond the query radius of 10 mm: no row holds a pair, so rows of
        # two are not full at rest and the trainer takes them.
        points, tets, upper = two_cubes(0.012)
        config = training.TrainingConfig(
            steps=4, pool_size=1, batch_size=1, iteration_budgets=(1,), horizons=(4,), seed=3
        )

        def build(**ranges):
            distribution = training.SceneDistribution(predeformed_probability=0.0, **ranges)
            return trainer_of([(points, tets)], config, distribution, self_contact=[True])

        roomy, tight = build(), build(contact_capacity=2)
        detector = roomy.episodes[0].contact.detector
        self.assertEqual((detector.vt_capacity, detector.ee_capacity), (256, 256))
        self.assertEqual(tight.episodes[0].contact.detector.vt_capacity, 2)
        self.assertEqual(tight.episodes[0].contact.detector.ee_capacity, 2)
        # A time step that starts with the cubes 6 mm apart has pairs within the query radius.
        body = roomy.episodes[0].body
        scene = scene_at_rest(body, positions=body.points + upper[:, None] * (0.0, 0.0, -0.006))
        for trainer in (roomy, tight):
            trainer.episodes[0].reset(scene, stiffness_scale=1.0, budget=1, horizon=4)
        # The roomy rows hold every pair of the start iterate; what exceeds two per row finds no room in the tight ones.
        found = np.concatenate((host(detector.vt_count), host(detector.ee_count)))
        self.assertLess(int(found.max()), min(detector.vt_capacity, detector.ee_capacity))
        missing = int(np.maximum(found - 2, 0).sum())
        self.assertGreater(missing, 0)
        # One iteration ends the time step whose detection dropped the pairs.
        self.assertEqual(roomy.step()["dropped_contacts"], 0)
        self.assertEqual(tight.step()["dropped_contacts"], missing)
        # The detector counts vertex-triangle and edge-edge pairs in one int32 each. Their sum is not an int32:
        # three thousand million dropped pairs are reported as that many.
        counters = tight.episodes[0].contact.detector.overflow
        counters.assign(np.array([1_500_000_000, 1_500_000_000], dtype=np.int32))
        self.assertEqual(tight.step()["dropped_contacts"], 3_000_000_000)

    def test_a_fine_mesh_keeps_every_self_contact_pair_at_rest_and_under_load(self):
        # A plate of 8 x 8 x 1 cells of 1.25 mm, the element size of the phantom pad. With the lengths of Baymax,
        # a query radius of 10 mm and a rest exclusion of 2.5 mm, its rows of 256 drop 12,384 of 132,748 pairs at
        # rest, and the pairs in contact find no room.
        mesh = training.tetrahedral_block((8, 8, 1), (0.01, 0.01, 0.00125))
        config = training.TrainingConfig(
            steps=4, pool_size=1, batch_size=1, iteration_budgets=(1,), horizons=(4,), seed=3
        )
        trainer = trainer_of([mesh], config, training.SceneDistribution(), self_contact=[True])
        episode = trainer.episodes[0]
        body, detector = episode.body, episode.contact.detector
        rest = wp.array(body.points, dtype=wp.vec3, device=DEVICE)
        detector.overflow.zero_()
        detector.detect(rest)
        np.testing.assert_array_equal(host(detector.overflow), (0, 0))
        # The three lengths are those of Baymax times the median edge over the reference edge of 8 mm.
        self.assertAlmostEqual(body.median_edge, 0.00125, delta=1.0e-12)
        scale = body.median_edge / 0.008
        self.assertEqual(detector.query_radius, scale * 0.01)
        self.assertEqual(episode.contact.radius, scale * 0.0015)
        self.assertEqual(detector.surface.rest_exclusion_radius, scale * 0.0025)

        # Two such plates as one mesh, 5 mm apart at rest. A time step that starts with 0.1 mm between them, less
        # than the contact radius of 0.23 mm, pushes them apart with every pair of the facing sides: none of
        # them is dropped.
        points, tets = mesh
        count = len(points)
        upper = np.arange(2 * count) >= count
        stacked = (np.concatenate((points, points + (0.0, 0.0, 0.00625))), np.concatenate((tets, tets + count)))
        pressed, free = episodes_of(stacked, True, False)
        near = pressed.body.points + upper[:, None] * (0.0, 0.0, -0.0049)
        for episode in (pressed, free):
            episode.reset(scene_at_rest(episode.body, positions=near), stiffness_scale=1.0, budget=1, horizon=4)
        detector = pressed.contact.detector
        np.testing.assert_array_equal(host(detector.overflow), (0, 0))
        fullest = max(int(host(detector.vt_count).max()), int(host(detector.ee_count).max()))
        self.assertTrue(0 < fullest < detector.vt_capacity // 4, fullest)
        push = host(pressed.gradient) - host(free.gradient)
        self.assertLess(push[upper, 2].sum(), -1.0)
        self.assertAlmostEqual(push[:, 2].sum(), 0.0, delta=1.0e-3)
        pressed.finish_time_step(4.0)
        self.assertEqual(host(pressed.end_state)[5], 0.0)

    def test_rows_that_are_full_at_rest_are_refused_when_the_trainer_is_built(self):
        mesh = training.tetrahedral_block((8, 8, 1), (0.01, 0.01, 0.00125))
        config = training.TrainingConfig(
            steps=4, pool_size=2, batch_size=1, iteration_budgets=(1,), horizons=(4,), seed=3
        )

        def build(self_contact=(False, True), **ranges):
            distribution = training.SceneDistribution(**ranges)
            return trainer_of([mesh, mesh], config, distribution, self_contact=list(self_contact))

        # The lengths of Baymax on every mesh: the rows of the fine plate overflow before it deforms.
        message = (
            r"self-contact rows of slot 1 are full at rest: of the 132,748 pairs within the query radius of 10 mm, "
            r"12,384 find no room in rows of 256, on a mesh of 162 vertices with a median edge of 1\.25 mm"
        )
        with self.assertRaisesRegex(ValueError, message):
            build(contact_reference_edge=0.0)
        # A slot without self-contact has no rows, and rows of 512 hold every pair of the plate at rest.
        build(self_contact=(False, False), contact_reference_edge=0.0)
        roomy = build(contact_reference_edge=0.0, contact_capacity=512)
        detector = roomy.episodes[1].contact.detector
        self.assertEqual((detector.query_radius, detector.vt_capacity, detector.ee_capacity), (0.01, 512, 512))
        detector.overflow.zero_()
        detector.detect(wp.array(roomy.episodes[1].body.points, dtype=wp.vec3, device=DEVICE))
        np.testing.assert_array_equal(host(detector.overflow), (0, 0))
        fullest = max(int(host(detector.vt_count).max()), int(host(detector.ee_count).max()))
        self.assertTrue(256 < fullest < 512, fullest)
        with self.assertRaisesRegex(ValueError, "slot 1 are full at rest.*find no room in rows of 128, on a mesh"):
            build(contact_reference_edge=0.0, contact_capacity=128)
        # With the lengths that follow the mesh the plate has no pair at rest, and rows of two hold them.
        tight = build(contact_capacity=2)
        self.assertAlmostEqual(tight.episodes[1].contact.detector.query_radius, 0.0015625, delta=1.0e-12)
        # Two plates as one mesh with 1 mm between them have pairs at rest within that query radius of 1.56 mm:
        # rows of two are refused for them, rows of 256 are not.
        points, tets = mesh
        stacked = (np.concatenate((points, points + (0.0, 0.0, 0.00225))), np.concatenate((tets, tets + len(points))))

        def build_stacked(**ranges):
            distribution = training.SceneDistribution(**ranges)
            return trainer_of([mesh, stacked], config, distribution, self_contact=[False, True])

        with self.assertRaisesRegex(
            ValueError,
            r"slot 1 are full at rest.*query radius of 1\.56 mm.*find no room in rows of 2, on a mesh of 324",
        ):
            build_stacked(contact_capacity=2)
        detector = build_stacked().episodes[1].contact.detector
        detector.detect(wp.array(stacked[0], dtype=wp.vec3, device=DEVICE))
        np.testing.assert_array_equal(host(detector.overflow), (0, 0))
        fullest = max(int(host(detector.vt_count).max()), int(host(detector.ee_count).max()))
        self.assertTrue(2 < fullest < 256, fullest)

    def test_a_mesh_that_does_not_fit_the_region_is_refused_when_the_trainer_is_built(self):
        def build(side, region=4.0, pool=1, **ranges):
            config = training.TrainingConfig(
                steps=4, pool_size=pool, batch_size=1, iteration_budgets=(1,), horizons=(1,), region=region
            )
            meshes = [small_block(0)] * (pool - 1) + [training.tetrahedral_block((1, 1, 1), (side, side, side))]
            return trainer_of(meshes, config, training.SceneDistribution(**ranges), declaration=bundled(8))

        # A mesh given in millimetres: no time step of it would end inside the region of 4 m.
        with self.assertRaisesRegex(
            ValueError,
            r"mesh of slot 1 does not fit the region of 4 m .* its longest side is 100 m and its lowest vertex "
            r"starts up to 0\.5 m above the floor",
        ):
            build(100.0, pool=2)
        # The longest side and the largest floor clearance of 0.5 m together decide.
        with self.assertRaisesRegex(ValueError, "longest side is 3.6 m"):
            build(3.6)
        self.assertEqual(build(3.4).episodes[0].body.extent, 3.4)
        self.assertEqual(build(3.6, floor_clearance=(1.0e-4, 0.3)).episodes[0].body.extent, 3.6)
        self.assertEqual(build(100.0, region=200.0).episodes[0].body.extent, 100.0)

    def test_statistic_is_the_mean_of_its_first_hundred_samples_and_then_weighs_each_new_one_a_hundredth(self):
        trainer = small_trainer(9, pool=1, batch=1, steps=150, budgets=(1,), horizons=(4,))
        finish = training.Episode.finish_time_step
        ends = []

        def finish_as_given(episode, max_edge_ratio):
            """End the time step and report the given residuals and edge fraction in place of the measured ones."""
            finish(episode, max_edge_ratio)
            episode.end_state.assign(np.array((*ends[-1], 0.0, 0.0, 0.0)))

        def step(first, last, degenerate_edges=0.0):
            """One training step whose time step ends with the sums of squares ``first`` and ``last`` [N^2]."""
            ends.append((first, last, degenerate_edges))
            record = trainer.step()
            self.assertEqual(record["valid_episodes"], 1)
            self.assertEqual(record["degenerate_episodes"], int(degenerate_edges > 0.0))
            return record["convergence_1"]

        values = [-0.02 * sample for sample in range(130)]
        mean = 0.0
        with mock.patch.object(training.Episode, "finish_time_step", finish_as_given):
            for count, value in enumerate(values, start=1):
                # Sums of squares whose roots are a factor 10^value apart.
                statistic = step(4.0, 4.0 * 10.0 ** (2.0 * value))
                mean = sum(values[:count]) / count if count <= 100 else 0.99 * mean + 0.01 * value
                self.assertAlmostEqual(statistic, mean, delta=1.0e-12)
            # The first hundred values average -0.99 and all 130 average -1.29; the last thirty, each entering
            # with a hundredth, have drawn the statistic to -1.33.
            self.assertAlmostEqual(mean, -1.3323, delta=1.0e-4)

            # A residual without a logarithm is no sample, and neither is a time step that ends degenerate.
            for first, last in (
                (0.0, 4.0),
                (4.0, 0.0),
                (math.inf, 4.0),
                (4.0, math.inf),
                (math.nan, 4.0),
                (4.0, math.nan),
            ):
                with self.subTest(first=first, last=last):
                    self.assertEqual(step(first, last), statistic)
            self.assertEqual(step(4.0, 4.0e30, degenerate_edges=1.0), statistic)
            self.assertAlmostEqual(step(4.0, 4.0), 0.99 * statistic, delta=1.0e-12)

    def test_a_time_step_that_ends_blown_up_leaves_the_statistic_finite(self):
        finish = training.Episode.finish_time_step
        last_gradients = []

        def finish_and_note(finishing, max_edge_ratio):
            last_gradients.append(host(finishing.gradient))
            finish(finishing, max_edge_ratio)

        # With every limit on the end state lifted, the blown-up time step stays in the run and is a sample.
        lifted = {"max_degenerate_edges": 1.0, "max_inverted_tets": 1.0, "region": 1.0e9}
        for limits in ({}, lifted):
            with self.subTest(limits=limits):
                trainer = small_trainer(0, pool=1, batch=1, budgets=(2,), horizons=(4,), **limits)
                episode = trainer.episodes[0]
                for _ in range(4):
                    record = trainer.step()
                before = record["convergence_2"]
                self.assertTrue(math.isfinite(before))
                # Two time steps are complete, both samples; the third has its start iterate.
                self.assertEqual((episode.time_step, episode.iteration), (2, 0))
                first = np.square(host(episode.gradient).astype(np.float64)).sum()
                trainer.step()
                # Blown up ten thousand times about its centre, the block of 20 cm has elastic forces, which
                # grow with the fifth power of the factor, beyond the root of the largest float32.
                x = host(episode.x)
                centre = x.mean(axis=0)
                episode.x.assign(centre + np.float32(1.0e4) * (x - centre))
                episode.evaluate(episode.x, episode.gradient)
                last_gradients.clear()
                with mock.patch.object(training.Episode, "finish_time_step", finish_and_note):
                    record = trainer.step()
                self.assertEqual(record["valid_episodes"], 1)
                (gradient,) = last_gradients
                # Every entry of the last gradient is a finite float32, but the squares do not sum in float32.
                self.assertTrue(np.isfinite(gradient).all())
                with np.errstate(over="ignore"):
                    self.assertTrue(np.isinf(np.square(gradient).sum(dtype=np.float32)))
                value = 0.5 * math.log10(np.square(gradient.astype(np.float64)).sum() / first)
                self.assertGreater(value, 10.0)
                if limits:
                    self.assertEqual(record["degenerate_episodes"], 0)
                    self.assertAlmostEqual(record["convergence_2"], before + (value - before) / 3.0, delta=1.0e-9)
                else:
                    # The blown-up state replaces the episode and is left out of the statistic.
                    self.assertEqual(record["degenerate_episodes"], 1)
                    self.assertEqual(record["convergence_2"], before)
                for _ in range(20):
                    self.assertTrue(math.isfinite(trainer.step()["convergence_2"]))

    def test_a_checkpoint_is_refused_for_other_scene_ranges_meshes_or_self_contact_slots(self):
        points, tets, _ = two_cubes(0.006)
        cubes, block = (points, tets), small_block(0)
        config = training.TrainingConfig(
            steps=8, pool_size=2, batch_size=2, iteration_budgets=(2,), horizons=(1,), seed=1
        )

        def build(meshes=(cubes, block), self_contact=(True, False), **ranges):
            distribution = training.SceneDistribution(**ranges)
            return trainer_of(list(meshes), config, distribution, self_contact=list(self_contact))

        saved = build()
        for _ in range(3):
            saved.step()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "trainer.npz"
            saved.save_checkpoint(path)
            arrays, identity = read_checkpoint(path)
            self.assertEqual(int(arrays["version"]), training.CHECKPOINT_VERSION)
            in_json = json.loads(json.dumps(dataclasses.asdict(training.SceneDistribution())))
            self.assertEqual(identity["distribution"], in_json)
            self.assertEqual([mesh[:2] for mesh in identity["meshes"]], [[54, 96], [64, 162]])
            self.assertEqual(identity["self_contact"], [True, False])
            same = build()
            same.load_checkpoint(path)
            self.assertEqual(same.step_count, 3)
            # A block of the same cells and another jitter has the counts of the saved one and other positions.
            for other, message in (
                (
                    build(density=(100.0, 400.0), spring_probability=0.2),
                    r"other scene ranges: \['density', 'spring_probability'\]",
                ),
                (build(meshes=(cubes, small_block(0, cells=(3, 3, 4)))), r"the meshes of the slots \[1\]"),
                (build(meshes=(cubes, small_block(1))), r"the meshes of the slots \[1\]"),
                (build(self_contact=(False, False)), r"the self-contact flags of the slots \[0\]"),
                (build(self_contact=(True, True)), r"the self-contact flags of the slots \[1\]"),
                # Other rows or other lengths of self-contact give other pairs and other pushes.
                (build(contact_capacity=128), r"other scene ranges: \['contact_capacity'\]"),
                (build(contact_reference_edge=0.03), r"other scene ranges: \['contact_reference_edge'\]"),
            ):
                before = other.state()
                with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                    other.load_checkpoint(path)
                # Nothing of the refused file was taken.
                self.assertEqual(other.step_count, 0)
                assert_same_state(self, other.state(), before)
            # A checkpoint from before the scene ranges held the reference edge and the row capacity names
            # neither, and is refused for both.
            earlier = dict(identity["distribution"])
            del earlier["contact_reference_edge"], earlier["contact_capacity"]
            arrays["identity"] = np.array(json.dumps({**identity, "distribution": earlier}))
            write_checkpoint(path, arrays)
            ranges = r"other scene ranges: \['contact_capacity', 'contact_reference_edge'\]"
            with self.assertRaisesRegex(ValueError, ranges):
                same.load_checkpoint(path)
            self.assertEqual(same.step_count, 3)

    def test_pool_needs_one_mesh_and_one_self_contact_flag_per_slot(self):
        config = training.TrainingConfig(steps=4, pool_size=2, batch_size=2)
        meshes = [small_block(0), small_block(1)]
        distribution = training.SceneDistribution()
        with self.assertRaises(ValueError):
            trainer_of(meshes[:1], config, distribution)
        with self.assertRaises(ValueError):
            trainer_of(meshes, config, distribution, self_contact=[True])

    def test_training_lowers_the_residual_that_ten_iterations_leave(self):
        # Ten seeds of this run ended between -1.21 and -1.07 on the CPU and between -1.24 and -1.04 on CUDA; the
        # untrained network, whose updates are zero, stays at 0. The bound means the residual at least halves.
        steps = 1000
        distribution = training.SceneDistribution(
            time_steps=(1.0 / 240.0,),
            downward_speed=(0.0, 1.0),
            horizontal_speed=(-0.5, 0.5),
            spin=(0.0, 2.0),
            spring_probability=0.0,
            fixed_probability=0.0,
            heterogeneous_probability=0.0,
        )
        config = training.TrainingConfig(
            steps=steps,
            pool_size=4,
            batch_size=4,
            iteration_budgets=(10,),
            horizons=(1, 2, 4),
            horizon_unlock_steps=steps // 4,
            ramp_steps=steps // 5,
            initial_learning_rate=3.0e-3,
            final_learning_rate=3.0e-5,
            seed=0,
        )
        rng = np.random.default_rng(0)
        meshes = [
            training.tetrahedral_block((3, 3, 3), (0.2, 0.2, 0.2), grading=(1.0, 2.0, 1.0), jitter=0.1, rng=rng)
            for _ in range(4)
        ]
        trainer = trainer_of(meshes, config, distribution)
        valid = 0
        for _ in range(steps):
            record = trainer.step()
            valid += record["valid_episodes"]
        self.assertEqual(valid, 4 * steps)
        self.assertLess(record["convergence_10"], -0.3)

    def test_a_deeper_and_narrower_network_trains_and_the_schedule_names_no_network(self):
        config = training.TrainingConfig(
            steps=6, pool_size=2, batch_size=2, iteration_budgets=(2,), horizons=(1,), seed=2
        )
        meshes = [small_block(0), small_block(1)]
        trainer = trainer_of(meshes, config, training.SceneDistribution(), declaration=bundled(8, 3))
        perturb(trainer, 2)
        before = parameters_of(trainer)
        self.assertEqual(sum("blocks." in name and name.endswith("projection.weight") for name in before), 3)
        for _ in range(6):
            self.assertEqual(trainer.step()["valid_episodes"], 2)
        weights = trainer.weights()
        self.assertEqual(weights.declaration.stages, bundled(8, 3).stages)
        self.assertTrue(all(not np.array_equal(weights.arrays[name], before[name]) for name in before))
        # The network has one name, the declaration of the trainer: the schedule holds no size of it.
        for size in ("width", "depth"):
            with self.subTest(size=size), self.assertRaisesRegex(TypeError, f"unexpected keyword argument '{size}'"):
                training.TrainingConfig(**{size: 8})
        with self.assertRaisesRegex(ValueError, "nonnegative integer, got -1"):
            training.TrainingConfig(seed=-1)
        self.assertEqual(training.TrainingConfig().seed, 20261210)

    def test_a_trainer_given_a_declaration_trains_that_network_and_its_checkpoint_names_it(self):
        def build(declaration, **settings):
            config = training.TrainingConfig(
                steps=6, pool_size=2, batch_size=2, iteration_budgets=(2,), horizons=(1,), seed=2, **settings
            )
            meshes = [small_block(0), small_block(1)]
            return training.Trainer(
                meshes, config, training.SceneDistribution(), declaration=declaration, device=DEVICE
            )

        trainer = build(VARIANT)
        self.assertIs(trainer.declaration, VARIANT)
        self.assertEqual(list(trainer.weights().arrays), list(VARIANT.shapes))
        # The hidden matrices of this network: the encoder, the two rounds and the first layer of each head.
        muon = sorted(set(VARIANT.shapes) - set(trainer.network.adamw_names))
        expected = ["direction.0", "encoder", "rounds.0", "rounds.1", "scale_head.0"]
        self.assertEqual(muon, [f"{name}.weight" for name in expected])
        # A new network proposes no update: its last direction layer is zero, and the scale starts at ln 3.
        initial = trainer.weights().arrays
        self.assertFalse(initial["direction.1.weight"].any() or initial["direction.1.bias"].any())
        self.assertFalse(initial["scale_head.2.weight"].any())
        self.assertTrue(np.all(initial["scale_head.2.bias"] == np.float32(math.log(3.0))))
        perturb(trainer, 2)
        before = parameters_of(trainer)
        for _ in range(6):
            self.assertEqual(trainer.step()["valid_episodes"], 2)
        after = trainer.weights()
        self.assertEqual((after.declaration.stages, after.declaration.units), (VARIANT.stages, VARIANT.units))
        self.assertTrue(all(not np.array_equal(after.arrays[name], before[name]) for name in before))

        # A layer that no step leads from to the update keeps a zero gradient: without a weight decay it rests.
        first, *later = VARIANT.stages
        aside = NetworkDeclaration(((*first, ("linear", "aside"), ("store", 2)), *later), VARIANT.units | {"aside": 8})
        resting = build(aside, weight_decay=0.0)
        perturb(resting, 2)
        before = parameters_of(resting)
        for _ in range(3):
            self.assertEqual(resting.step()["valid_episodes"], 2)
        moved = [name for name, array in resting.weights().arrays.items() if not np.array_equal(array, before[name])]
        self.assertEqual(sorted(set(before) - set(moved)), ["aside.bias", "aside.weight"])

        other = build(None)
        self.assertEqual(other.declaration.stages, bundled(96, 1).stages)
        with self.assertRaisesRegex(ValueError, "declare another network than the one that is trained"):
            other.set_weights(after)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "variant.npz"
            trainer.save_checkpoint(path)
            with self.assertRaisesRegex(ValueError, "was written for another network"):
                other.load_checkpoint(path)
            again = build(VARIANT)
            again.load_checkpoint(path)
            assert_same_state(self, again.state(), trainer.state())


class TestWithoutTorch(unittest.TestCase):
    def test_the_package_runs_where_torch_cannot_be_imported_and_training_says_what_to_install(self):
        # An entry of None in sys.modules makes every import of torch fail, as on a machine without it.
        script = "\n".join(
            (
                "import sys",
                "sys.modules['torch'] = None",
                "import newton_solver_fem",
                "from newton_solver_fem import SceneDistribution, Trainer, TrainingConfig, tetrahedral_block",
                "from newton_solver_fem.examples import example_soft_baymax_neural as example",
                "from newton_solver_fem.examples import example_train_neural_soft_optimizer as train_example",
                "import newton_solver_fem._src.solvers.neural_soft_optimizer.training.training as training",
                "assert Trainer is training.Trainer",
                "config = TrainingConfig(steps=2, pool_size=1, batch_size=1, iteration_budgets=(1,), horizons=(1,))",
                "mesh = tetrahedral_block((2, 2, 2), (0.1, 0.1, 0.1))",
                "train_example.default_meshes = lambda rng: ([mesh] * 12, [False] * 12)",
                "arguments = ['--steps', '2', '--output', 'w.npz', '--checkpoint', 'c.npz', '--device', 'cpu']",
                "train = example.Example.create_parser().parse_args(['--train-steps', '2', '--device', 'cpu'])",
                "for build in (",
                "    lambda: Trainer([mesh], config, SceneDistribution(), device='cpu'),",
                "    lambda: train_example.main(arguments),",
                "    lambda: example.network_weights(train),",
                "):",
                "    try:",
                "        build()",
                "    except ImportError as error:",
                "        print(error)",
                "assert sys.modules['torch'] is None",
            )
        )
        with tempfile.TemporaryDirectory() as folder:
            result = subprocess.run(
                [sys.executable, "-c", script], capture_output=True, text=True, check=False, cwd=folder
            )
            self.assertEqual(os.listdir(folder), [])
        self.assertEqual(result.returncode, 0, result.stderr)
        sentence = (
            "Training the optimizer network needs PyTorch 2.10 or newer (torch.optim.Muon), which is not installed "
            "here: it is the extra train of this project (uv sync --locked --extra examples --extra train; ./run.sh "
            'adds it for --train-steps; a Docker image has it when built with --build-arg TRAIN="--extra train"); '
            "running a network needs none."
        )
        self.assertEqual(result.stdout.splitlines()[-3:], [sentence] * 3)


class TestTrainingExampleWithoutArguments(unittest.TestCase):
    def test_the_example_trains_the_recipe_of_the_bundled_weights_into_the_current_folder(self):
        printed = io.StringIO()
        cpu = wp.get_device("cpu")
        with (
            tempfile.TemporaryDirectory() as folder,
            contextlib.chdir(folder),
            mock.patch.object(wp, "get_preferred_device", return_value=cpu),
            mock.patch.object(train_example, "default_meshes", return_value=([], [])),
            mock.patch.object(train_example, "Trainer") as trainer,
            mock.patch.object(train_example, "run") as run,
            contextlib.redirect_stdout(printed),
        ):
            self.assertEqual(train_example.main([]), 0)
            self.assertEqual(os.listdir(folder), [])
        _, config, scenes = trainer.call_args.args
        self.assertIs(trainer.call_args.kwargs["device"], cpu)
        self.assertEqual((config.steps, config.iteration_budgets, config.seed), (140_000, (5, 10, 20), 317))
        self.assertIs(scenes, train_example.SCENES["baymax"])
        files = (run.call_args.kwargs["output"], run.call_args.kwargs["checkpoint"])
        self.assertEqual(files, (Path("trained_weights.npz"), Path("trained_checkpoint.npz")))
        # The run ends with the command that runs the Baymax example with what it wrote.
        self.assertEqual(
            printed.getvalue(),
            "Run the Baymax example with these weights: ./run.sh soft_baymax_neural --weights trained_weights.npz\n",
        )


def tiny_pool(rng):
    """Twelve slots on three small blocks, two of them with self-contact, in place of the example's default meshes."""
    blocks = [small_block(int(rng.integers(1000)), cells=(2, 2, 2)) for _ in range(3)]
    return blocks * 4, [True, True] + [False] * 10


@needs_torch
class TestTrainingExample(unittest.TestCase):
    def test_cpu_training_and_resume_do_not_query_cuda_streams(self):
        import torch

        with (
            tempfile.TemporaryDirectory() as folder,
            mock.patch.object(torch.cuda, "stream", side_effect=AssertionError("CPU used a CUDA stream")),
        ):
            self.assertEqual(self.run_example(folder, 2, "--device", "cpu")[0], 0)
            code, printed = self.run_example(folder, 2, "--device", "cpu")
            self.assertEqual(code, 0)
            self.assertIn("at step 2", printed)
            self.assert_weights_of_checkpoint(folder, 2)

    def run_example(self, folder, steps, *more, log_every=2):
        """Run the example's ``main`` on the tiny pool; returns its exit code and what it printed.

        Where ``more`` names no others, the scenes, the budgets and the seed are the defaults of the trainer and not
        those of the example, which are the recipe of the bundled weights.
        """
        arguments = ["--scenes", "broad", "--budgets", "10", "20", "30", "--seed", str(training.TrainingConfig().seed)]
        arguments += ["--steps", str(steps), "--device", DEVICE, "--checkpoint-every", "2", *more]
        arguments += ["--log-every", str(log_every)]
        for option in ("output", "checkpoint", "log"):
            arguments += [
                f"--{option}",
                str(Path(folder) / {"output": "w.npz", "checkpoint": "c.npz", "log": "l.jsonl"}[option]),
            ]
        printed = io.StringIO()
        with mock.patch.object(train_example, "default_meshes", tiny_pool), contextlib.redirect_stdout(printed):
            code = train_example.main(arguments)
        return code, printed.getvalue()

    def assert_weights_of_checkpoint(self, folder, step, same=True):
        """The checkpoint in ``folder`` is of ``step``, and the weights beside it are its parameters or not."""
        arrays, _ = read_checkpoint(Path(folder) / "c.npz")
        self.assertEqual(int(arrays["step"]), step)
        weights = load_weights(Path(folder) / "w.npz")
        equal = all(np.array_equal(array, arrays[f"network.{name}"]) for name, array in weights.arrays.items())
        self.assertEqual(equal, same)

    @unittest.skipUnless(importlib.util.find_spec("pxr") is not None, "Install the examples extra for USD assets")
    def test_default_pool_holds_baymax_five_times_five_blocks_the_sphere_and_the_box(self):
        seed = training.TrainingConfig().seed
        meshes, self_contact = train_example.default_meshes(np.random.default_rng(seed))
        self.assertEqual(len(meshes), training.TrainingConfig().pool_size)
        self.assertEqual(self_contact, [True] * 5 + [True, False, True, False, True] + [False, False])
        # The four full-size slots are one mesh, so the trainer builds its tables once.
        self.assertTrue(all(mesh is meshes[0] for mesh in meshes[:4]))
        np.testing.assert_array_equal(meshes[4][0], 0.5 * meshes[0][0])
        self.assertIs(meshes[4][1], meshes[0][1])
        sizes = []
        for points, tets in meshes[3:]:
            body = training.Body(points, tets)
            sizes.append(len(body.points))
        # Baymax stands along z after the quarter turn about x from the asset's y-up.
        source, _ = train_example.load_tets("tet_baymax")
        np.testing.assert_array_equal(meshes[0][0], np.stack((source[:, 0], -source[:, 2], source[:, 1]), axis=1))
        self.assertGreater(np.ptp(meshes[0][0][:, 2]), 1.5 * np.ptp(meshes[0][0][:, 1]))
        self.assertEqual(sizes[0], sizes[1])
        for count in sizes[2:7]:
            self.assertTrue(300 <= count <= 6000, count)
        again, _ = train_example.default_meshes(np.random.default_rng(seed))
        for (points, tets), (same_points, same_tets) in zip(meshes, again, strict=True):
            np.testing.assert_array_equal(points, same_points)
            np.testing.assert_array_equal(tets, same_tets)

    def test_random_blocks_are_sound_meshes_of_the_stated_size(self):
        rng = np.random.default_rng(1)
        for _ in range(20):
            points, tets = train_example.random_block(rng)
            # The rounding to whole cells moves the count off the drawn 500 to 4,000 vertices.
            self.assertTrue(300 <= len(points) <= 6000, len(points))
            self.assertGreater(training._signed_volumes(points, tets).min(), 0.0)
            # The jitter moves a face by at most 15 % of a cell, and a side has at least two cells.
            self.assertTrue(0.85 * 0.15 <= np.ptp(points, axis=0).max() <= 1.15 * 0.6)

    def test_a_run_logs_its_progress_and_writes_weights_that_match_its_checkpoint(self):
        with tempfile.TemporaryDirectory() as folder:
            code, printed = self.run_example(folder, 6)
            self.assertEqual(code, 0)
            self.assertEqual(sorted(os.listdir(folder)), ["c.npz", "l.jsonl", "w.npz"])
            records = [json.loads(line) for line in (Path(folder) / "l.jsonl").read_text().splitlines()]
            self.assertEqual([record["step"] for record in records], [2, 4, 6])
            self.assertEqual(sum(line.startswith("step ") for line in printed.splitlines()), 3)
            self.assertTrue(printed.endswith(f"./run.sh soft_baymax_neural --weights {Path(folder) / 'w.npz'}\n"))
            config = training.TrainingConfig(steps=6, horizon_unlock_steps=1, ramp_steps=1)
            for record in records:
                self.assertEqual(record["learning_rate"], config.learning_rate(record["step"]))
                self.assertEqual(set(record["convergence"]), {"10", "20", "30"})
                self.assertTrue(0.0 <= record["valid_fraction"] <= 1.0)
                self.assertGreater(record["steps_per_second"], 0.0)
                self.assertGreaterEqual(record["degenerate_episodes"], 0)
                self.assertGreaterEqual(record["dropped_contacts"], 0)
            _, identity = read_checkpoint(Path(folder) / "c.npz")
            # The checkpoint names the schedule, the broad scenes and the pool of the run.
            self.assertEqual(identity["config"], json.loads(json.dumps(dataclasses.asdict(config))))
            in_json = json.loads(json.dumps(dataclasses.asdict(training.SceneDistribution())))
            self.assertEqual(identity["distribution"], in_json)
            self.assertEqual([mesh[:2] for mesh in identity["meshes"]], [[27, 48]] * 12)
            self.assertEqual(identity["self_contact"], [True, True] + [False] * 10)
            weights = load_weights(Path(folder) / "w.npz")
            self.assertEqual(weights.declaration.stages, bundled(96, 1).stages)
            self.assert_weights_of_checkpoint(folder, 6)

    def test_an_interrupted_run_keeps_its_last_checkpoint_and_resumes_from_it(self):
        step = training.Trainer.step

        def interrupted(trainer):
            if trainer.step_count == 5:
                raise KeyboardInterrupt
            return step(trainer)

        with tempfile.TemporaryDirectory() as whole:
            self.assertEqual(self.run_example(whole, 8, log_every=1)[0], 0)
            uninterrupted = read_checkpoint(Path(whole) / "c.npz")[0]

        with tempfile.TemporaryDirectory() as folder:
            with mock.patch.object(training.Trainer, "step", interrupted):
                code, printed = self.run_example(folder, 8, log_every=1)
            self.assertEqual(code, 130)
            self.assertIn("Interrupted after 5 steps", printed)
            self.assertNotIn("--weights", printed)
            # The files are those of step 4, the last checkpoint before the interruption, and no partial file.
            self.assertEqual(sorted(os.listdir(folder)), ["c.npz", "l.jsonl", "w.npz"])
            self.assert_weights_of_checkpoint(folder, 4)

            code, printed = self.run_example(folder, 8, log_every=1)
            self.assertEqual(code, 0)
            self.assertIn("at step 4", printed)
            self.assert_weights_of_checkpoint(folder, 8)
            records = [json.loads(line) for line in (Path(folder) / "l.jsonl").read_text().splitlines()]
            # The interrupted run logged step 5 beyond its checkpoint; a record marks where the resumed run set in.
            self.assertEqual([record["step"] for record in records], [1, 2, 3, 4, 5, 4, 5, 6, 7, 8])
            self.assertEqual(records[5], {"step": 4, "resumed": True})
            self.assertFalse(any("resumed" in record for record in records[:5] + records[6:]))
            # The resumed run ends in the state of the run that was not interrupted, bit for bit.
            assert_same_state(self, read_checkpoint(Path(folder) / "c.npz")[0], uninterrupted)

    def test_a_parameter_that_is_not_finite_ends_the_example_with_that_error_and_keeps_its_last_checkpoint(self):
        step = training.Trainer.step

        def spoiled(trainer):
            if trainer.step_count == 5:
                spoil(trainer, "input_encoder.0.weight", math.nan)
            return step(trainer)

        with tempfile.TemporaryDirectory() as folder:
            with mock.patch.object(training.Trainer, "step", spoiled):
                with self.assertRaisesRegex(RuntimeError, "parameter of the network is not finite at training step 6"):
                    self.run_example(folder, 8, log_every=1)
            # The files are those of step 4, the last checkpoint before the error, and no partial file.
            self.assertEqual(sorted(os.listdir(folder)), ["c.npz", "l.jsonl", "w.npz"])
            self.assert_weights_of_checkpoint(folder, 4)
            records = [json.loads(line) for line in (Path(folder) / "l.jsonl").read_text().splitlines()]
            self.assertEqual([record["step"] for record in records], [1, 2, 3, 4, 5])

    def test_scene_presets_are_the_broad_default_and_ranges_around_the_baymax_example(self):
        self.assertEqual(set(train_example.SCENES), {"broad", "baymax"})
        self.assertEqual(train_example.SCENES["broad"], training.SceneDistribution())
        preset = train_example.SCENES["baymax"]
        # The Baymax example: 25 kPa, Poisson ratio 0.3, 200 kg/m^3, damping 5 1/s, floor 2e7 N/m^3, and time
        # steps of 1/120 s at its default two substeps per frame.
        for value, (low, high) in (
            (25.0e3, preset.young_modulus),
            (0.3, preset.poisson_ratio),
            (200.0, preset.density),
            (5.0, preset.mass_damping),
            (2.0e7, preset.floor_stiffness),
        ):
            self.assertTrue(low < value < high, (low, value, high))
        self.assertEqual(preset.time_steps, (1.0 / 60.0, 1.0 / 120.0, 1.0 / 240.0))

        body = training.Body(*small_block(11, cells=(3, 3, 4)))
        rng = np.random.default_rng(2027)
        draws = 1000
        tilted = springs = 0
        time_steps = dict.fromkeys(preset.time_steps, 0)
        for _ in range(draws):
            scene = preset.draw(body, rng)
            time_steps[scene.dt] += 1
            # One material for the whole body, inside the narrow ranges.
            self.assertEqual(scene.young_modulus.min(), scene.young_modulus.max())
            for value, low, high in (
                (scene.young_modulus[0], 1.0e4, 6.0e4),
                (scene.poisson_ratio, 0.25, 0.35),
                (scene.density, 100.0, 400.0),
                (scene.mass_damping, 2.0, 8.0),
                (scene.floor_stiffness, 1.0e7, 4.0e7),
            ):
                self.assertTrue(low <= value <= high, (low, value, high))
            # Gravity always acts, at most 15 degrees off -z; no vertex is held.
            self.assertAlmostEqual(np.linalg.norm(scene.gravity), 9.81, delta=1.0e-12)
            tilt = math.acos(min(-scene.gravity[2] / 9.81, 1.0))
            self.assertLessEqual(tilt, math.radians(15.0) + 1.0e-12)
            tilted += tilt > 0.0
            self.assertFalse(scene.fixed.any())
            # A start shape is sound, above the floor, and moves within the narrow speeds.
            self.assertGreater(training._signed_volumes(scene.positions, body.tets).min(), 0.0)
            self.assertTrue(1.0e-4 * (1.0 - 1.0e-9) <= scene.positions[:, 2].min() <= 0.5 * (1.0 + 1.0e-9))
            mean = scene.velocities.mean(axis=0)
            self.assertTrue(np.all(np.abs(mean[:2]) <= 1.0 + 1.0e-9))
            self.assertTrue(-3.0 - 1.0e-9 <= mean[2] <= 1.0e-9)
            arm = np.linalg.norm(scene.positions - scene.positions.mean(axis=0), axis=1)
            self.assertTrue(np.all(np.linalg.norm(scene.velocities - mean, axis=1) <= 4.0 * arm + 1.0e-9))
            if scene.spring_stiffness > 0.0:
                springs += 1
                self.assertTrue(1.0e2 <= scene.spring_stiffness <= 1.0e4)

        # Four and a half standard deviations of a binomial count, as for the default ranges.
        def assert_share(count, share):
            self.assertLessEqual(abs(count - share * draws), 4.5 * math.sqrt(share * (1.0 - share) * draws))

        assert_share(tilted, 0.1)
        # Without held vertices no spring loses its patch, so the share is the nominal one.
        assert_share(springs, 0.2)
        for dt, count in time_steps.items():
            with self.subTest(dt=dt):
                assert_share(count, 1.0 / 3.0)

    def test_the_scenes_of_a_run_are_those_of_the_named_preset_and_a_resume_needs_the_same(self):
        with tempfile.TemporaryDirectory() as folder:
            code, _ = self.run_example(folder, 4, "--scenes", "baymax")
            self.assertEqual(code, 0)
            _, identity = read_checkpoint(Path(folder) / "c.npz")
            in_json = json.loads(json.dumps(dataclasses.asdict(train_example.SCENES["baymax"])))
            self.assertEqual(identity["distribution"], in_json)
            files = {name: (Path(folder) / name).read_bytes() for name in os.listdir(folder)}
            # With the broad scenes of the helper the ranges are others, and with more steps the schedule is another:
            # the checkpoint of the narrow run refuses both, and the example ends as for an argument it cannot use.
            for arguments, reason in (
                ((4,), "error: Checkpoint .* was written for other scene ranges"),
                ((8, "--scenes", "baymax"), r"error: Checkpoint .* was written for another configuration: \['steps'\]"),
            ):
                refused = io.StringIO()
                with self.subTest(arguments=arguments):
                    with self.assertRaises(SystemExit) as ended, contextlib.redirect_stderr(refused):
                        self.run_example(folder, *arguments)
                    self.assertEqual(ended.exception.code, 2)
                    self.assertRegex(refused.getvalue(), reason)
                    present = {name: (Path(folder) / name).read_bytes() for name in os.listdir(folder)}
                    self.assertEqual(present, files)
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                self.run_example(folder, 4, "--scenes", "narrow")

    def test_the_progress_line_names_the_self_contact_pairs_that_found_no_room(self):
        step = training.Trainer.step

        def dropping(trainer):
            record = step(trainer)
            # The third and the fourth step end time steps that dropped pairs, as those of a crushed body do.
            if trainer.step_count in (3, 4):
                record["dropped_contacts"] += 1500 * trainer.step_count
            return record

        with tempfile.TemporaryDirectory() as folder:
            with mock.patch.object(training.Trainer, "step", dropping):
                code, printed = self.run_example(folder, 6)
            self.assertEqual(code, 0)
            records = [json.loads(line) for line in (Path(folder) / "l.jsonl").read_text().splitlines()]
            self.assertEqual([record["dropped_contacts"] for record in records], [0, 10500, 0])
            lines = [line for line in printed.splitlines() if line.startswith("step ")]
            self.assertEqual(["DROPPED" in line for line in lines], [False, True, False])
            self.assertTrue(lines[1].endswith("steps/s  DROPPED 10,500 self-contact pairs"), lines[1])
            self.assertTrue(lines[0].endswith("steps/s"), lines[0])

    def test_a_damaged_checkpoint_ends_the_example_with_its_reason_and_leaves_both_files(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(self.run_example(folder, 4)[0], 0)
            checkpoint, weights = Path(folder) / "c.npz", Path(folder) / "w.npz"
            whole, kept = checkpoint.read_bytes(), weights.read_bytes()
            for damage, content in damaged_archives(whole).items():
                checkpoint.write_bytes(content)
                refused = io.StringIO()
                with self.subTest(damage=damage):
                    with self.assertRaises(SystemExit) as ended, contextlib.redirect_stderr(refused):
                        self.run_example(folder, 4)
                    self.assertEqual(ended.exception.code, 2)
                    self.assertRegex(refused.getvalue(), "error: Checkpoint .* is damaged: ")
                    self.assertEqual(checkpoint.read_bytes(), content)
                    self.assertEqual(weights.read_bytes(), kept)
                    self.assertEqual(sorted(os.listdir(folder)), ["c.npz", "l.jsonl", "w.npz"])
            # The checkpoint as it was written resumes the run, which is complete.
            checkpoint.write_bytes(whole)
            code, printed = self.run_example(folder, 4)
            self.assertEqual(code, 0)
            self.assertIn("at step 4", printed)

    def test_the_network_of_a_run_has_the_named_size_and_a_size_that_cannot_be_trained_ends_the_example(self):
        with tempfile.TemporaryDirectory() as folder:
            code, _ = self.run_example(folder, 2, "--width", "16", "--depth", "2", "--seed", "3")
            self.assertEqual(code, 0)
            weights = load_weights(Path(folder) / "w.npz")
            self.assertEqual(weights.declaration.stages, bundled(16, 2).stages)
            # The checkpoint names the network once, by its declaration, and refuses a run of another size.
            _, identity = read_checkpoint(Path(folder) / "c.npz")
            self.assertEqual((identity["declaration"]["units"], identity["config"]["seed"]), (bundled(16, 2).units, 3))
            self.assertFalse({"width", "depth"} & set(identity["config"]))
            refused = io.StringIO()
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(refused):
                self.run_example(folder, 2, "--width", "16", "--seed", "3")
            self.assertRegex(refused.getvalue(), "error: Checkpoint .* was written for another network")
        for size in (("--width", "0"), ("--depth", "0")):
            refused = io.StringIO()
            with tempfile.TemporaryDirectory() as folder, self.subTest(size=size):
                with self.assertRaises(SystemExit), contextlib.redirect_stderr(refused):
                    self.run_example(folder, 2, *size)
                self.assertEqual(os.listdir(folder), [])
                self.assertIn("width and depth must be positive integers", refused.getvalue())

    def test_the_network_of_a_declaration_file_is_trained_and_a_resume_needs_the_same_network(self):
        with tempfile.TemporaryDirectory() as folder:
            code, _ = self.run_example(folder, 4, "--declaration", str(VARIANT_FILE))
            self.assertEqual(code, 0)
            weights = load_weights(Path(folder) / "w.npz")
            self.assertEqual((weights.declaration.stages, weights.declaration.units), (VARIANT.stages, VARIANT.units))
            self.assert_weights_of_checkpoint(folder, 4)
            _, identity = read_checkpoint(Path(folder) / "c.npz")
            self.assertEqual(identity["declaration"]["units"], VARIANT.units)
            # The checkpoint resumes with the file and refuses the bundled network of a run without it.
            code, printed = self.run_example(folder, 4, "--declaration", str(VARIANT_FILE))
            self.assertEqual(code, 0)
            self.assertIn("at step 4", printed)
            refused = io.StringIO()
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(refused):
                self.run_example(folder, 4)
            self.assertRegex(refused.getvalue(), "error: Checkpoint .* was written for another network")
        # A file names the whole network: a size of the bundled one beside it, or a file without one, ends the run.
        with tempfile.TemporaryDirectory() as folder:
            empty = Path(folder) / "empty.py"
            empty.write_text("DECLARATION = None\n")
            for arguments, message in (
                (("--declaration", str(VARIANT_FILE), "--width", "64"), "--width and --depth size the bundled network"),
                (("--declaration", str(VARIANT_FILE), "--depth", "1"), "--width and --depth size the bundled network"),
                (("--declaration", str(empty)), "empty.py names no NetworkDeclaration DECLARATION"),
            ):
                refused = io.StringIO()
                with self.subTest(arguments=arguments):
                    with self.assertRaises(SystemExit), contextlib.redirect_stderr(refused):
                        self.run_example(folder, 4, *arguments)
                    self.assertEqual(os.listdir(folder), ["empty.py"])
                    self.assertIn(message, refused.getvalue())

    def test_weights_and_checkpoint_are_complete_before_either_replaces_its_earlier_file(self):
        replace = os.replace
        renames = []
        with tempfile.TemporaryDirectory() as folder:

            def replace_and_note(source, target):
                # Renames elsewhere, such as those of a kernel cache, are not the run's.
                if Path(target).parent == Path(folder):
                    renames.append((Path(source).name, Path(target).name, set(os.listdir(folder))))
                replace(source, target)

            with mock.patch.object(os, "replace", replace_and_note):
                code, _ = self.run_example(folder, 4)
        self.assertEqual(code, 0)
        # Each of the two checkpoints renames its checkpoint and then, with nothing between, its weights.
        self.assertEqual([names[:2] for names in renames], [("c.npz.partial", "c.npz"), ("w.npz.partial", "w.npz")] * 2)
        # Both partial files exist when the first of the two is put in place.
        for _, _, present in renames[::2]:
            self.assertLessEqual({"c.npz.partial", "w.npz.partial"}, present)

    def test_an_interruption_between_the_two_renames_is_mended_when_the_run_resumes(self):
        replace = os.replace
        weights_renamed = []

        def interrupted(source, target):
            if Path(target).name == "w.npz":
                weights_renamed.append(source)
                if len(weights_renamed) == 2:
                    raise KeyboardInterrupt
            replace(source, target)

        with tempfile.TemporaryDirectory() as folder:
            with mock.patch.object(os, "replace", interrupted):
                code, _ = self.run_example(folder, 4)
            self.assertEqual(code, 130)
            # The checkpoint of step 4 is in place; the weights are still those of step 2, the new ones partial.
            self.assertEqual(sorted(os.listdir(folder)), ["c.npz", "l.jsonl", "w.npz", "w.npz.partial"])
            self.assert_weights_of_checkpoint(folder, 4, same=False)
            records = (Path(folder) / "l.jsonl").read_text()

            code, printed = self.run_example(folder, 4)
            self.assertEqual(code, 0)
            self.assertIn("at step 4", printed)
            self.assertEqual(sorted(os.listdir(folder)), ["c.npz", "l.jsonl", "w.npz"])
            self.assert_weights_of_checkpoint(folder, 4)
            # The schedule was complete: nothing was trained or logged.
            self.assertEqual((Path(folder) / "l.jsonl").read_text(), records)


if __name__ == "__main__":
    unittest.main()
