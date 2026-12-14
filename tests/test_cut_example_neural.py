# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""The example soft_baymax_neural steps the cut body with the neural soft optimizer.

The checks of the transaction, of the holds and of the budget run on the cube of ``test_cut_pipeline`` on any
device. The scripted scenarios run on the Baymax of the example and on CUDA only: on the CPU a frame of its
9,000 to 10,000 active particles took 5 to 7 s when it was measured, on a machine busy with other work.
"""

import gc
import importlib.util
import json
import os
import sys
import tempfile
import unittest
import weakref
from contextlib import contextmanager
from itertools import permutations, product
from pathlib import Path
from unittest.mock import PropertyMock, patch

import newton
import numpy as np
import warp as wp
from newton.viewer import ViewerNull

from newton_solver_fem import SolverFEM, SolverNeuralSoftOptimizer
from newton_solver_fem.examples import _soft_baymax
from newton_solver_fem.examples import example_soft_baymax_cg as cg
from newton_solver_fem.examples import example_soft_baymax_neural as neural

DEVICE = os.environ.get("NEWTON_TEST_DEVICE", "cpu")
ON_CUDA = wp.get_device(DEVICE).is_cuda
ACTIVE = int(newton.ParticleFlags.ACTIVE)
REPOSITORY = Path(__file__).parent.parent


def _load(path):
    """Load a module of the repository by its path, so that this file runs under discovery and as tests.<module>."""
    name = path.stem
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


def _cube():
    """A cube of edge 0.1 m in six tetrahedra around one diagonal: nodes [m], shape (8, 3), and elements (6, 4)."""
    points = np.asarray([(x, y, z) for x in (-0.05, 0.05) for y in (-0.05, 0.05) for z in (0.0, 0.1)])
    elements = []
    for first, second, _ in permutations(range(3)):
        nodes = [0, 1 << first, (1 << first) | (1 << second), 7]
        corners = points[nodes]
        if np.linalg.det((corners[1:] - corners[0]).T) < 0:
            nodes[1], nodes[2] = nodes[2], nodes[1]
        elements.append(nodes)
    return points, np.asarray(elements, dtype=np.int32)


@contextmanager
def _cube_example(*arguments, module=neural):
    """Yield the example of ``module`` on the cube, 1 m above a floor without stiffness; the neural one by default."""
    args = module.Example.create_parser().parse_args(
        ["--drop_height", "1", "--ground_stiffness", "0", "--fragment_capacity", "64", *arguments]
    )
    with wp.ScopedDevice(DEVICE), patch.object(_soft_baymax, "load_baymax", side_effect=_cube):
        viewer = ViewerNull()
        try:
            yield module.Example(viewer, args)
        finally:
            viewer.close()


@contextmanager
def _baymax_example(*arguments):
    """Yield the neural example on its Baymax."""
    args = neural.Example.create_parser().parse_args(arguments)
    with wp.ScopedDevice(DEVICE):
        viewer = ViewerNull()
        try:
            yield neural.Example(viewer, args)
        finally:
            viewer.close()


def _triangles(polygon):
    """The two triangles of a quadrilateral blade [m], shape (2, 3, 3), as ``Example.cut`` takes them."""
    return np.asarray(polygon, dtype=np.float64)[np.asarray(((0, 1, 2), (0, 2, 3)))]


def _vertical_blade(low=0.8, high=1.3):
    """A blade in the plane x = 3 mm between the heights ``low`` and ``high`` [m]: through the cube at its start."""
    return _triangles(((0.003, -0.2, low), (0.003, 0.2, low), (0.003, 0.2, high), (0.003, -0.2, high)))


def _horizontal_blade(height):
    """A blade in the plane z = ``height`` [m] through the whole cube."""
    return _triangles(((-0.2, -0.2, height), (0.2, -0.2, height), (0.2, 0.2, height), (-0.2, 0.2, height)))


def _physics(example):
    """The objects that an accepted cut replaces in the neural pipeline."""
    return example.solver, example.graph, example.surface, example.skin


def _kept(array):
    """A host copy of a Warp array that later steps do not change; on the CPU ``numpy()`` is a view of it."""
    return array.numpy().copy()


def _active(example):
    """Which particles of the pool carry the ACTIVE flag, shape (pool size,)."""
    return (example.model.particle_flags.numpy() & ACTIVE) != 0


def _centre_of_mass(example):
    """Centre of mass [m] of the physical masses at ``state_0``, in float64."""
    mass = example.model.cut_physical_mass.numpy().astype(np.float64)
    return mass @ example.state_0.particle_q.numpy().astype(np.float64) / mass.sum()


def _pieces(example):
    """The particle indices of every material piece, one array per piece."""
    labels = example.cutter.material_components.numpy()[: example.fragment_count]
    nodes = example.model.tet_indices.numpy()[: example.fragment_count]
    return [np.unique(nodes[labels == label]) for label in np.unique(labels)]


def _piece_motion(example, piece):
    """Centre of mass [m] and its velocity [m/s] of the particles ``piece`` at ``state_0``, in float64."""
    mass = example.model.cut_physical_mass.numpy().astype(np.float64)[piece]
    q = example.state_0.particle_q.numpy().astype(np.float64)[piece]
    qd = example.state_0.particle_qd.numpy().astype(np.float64)[piece]
    return mass @ q / mass.sum(), mass @ qd / mass.sum()


def _held_and_free(example):
    """The pieces of ``_pieces`` with and without an enabled anchor of the holds, as two lists."""
    anchors = np.unique(example.holds.nodes.numpy()[example.holds.enabled.numpy() != 0])
    pieces = _pieces(example)
    held = [piece for piece in pieces if np.isin(anchors, piece).any()]
    return held, [piece for piece in pieces if not np.isin(anchors, piece).any()]


def _coasted(example, motion, frames):
    """Where the equations of motion take a centre of mass in ``frames`` frames on which only gravity acts.

    ``motion`` is the centre [m] and its velocity [m/s] at the start, as ``_piece_motion`` returns them. Every
    substep of size ``h`` is the implicit step of the solver for a body without forces but its weight and the
    damping ``c`` of the example: ``v <- exp(-c h) v + h g`` and ``x <- x + h v``. Returns the centre [m].
    """
    position, velocity = motion
    h = example.sim_dt
    decay, gravity = np.exp(-example.args.linear_damping * h), np.array((0.0, 0.0, -example.args.gravity))
    for _ in range(frames * example.args.substeps):
        velocity = decay * velocity + h * gravity
        position = position + h * velocity
    return position


def _volume_ratios(example):
    """``det F`` of every fragment at ``state_0``, in float64, shape (fragment count,)."""
    count = example.fragment_count
    corners = example.state_0.particle_q.numpy().astype(np.float64)[example.model.tet_indices.numpy()[:count]]
    poses = example.model.tet_poses.numpy()[:count].astype(np.float64)
    return np.linalg.det((corners[:, 1:] - corners[:, :1]).transpose(0, 2, 1) @ poses)


def _lowest_points(example):
    """Height [m] of the lowest surface point of every material piece at ``state_0``, in the order of the labels."""
    count = example._surface_count
    points = example.skin.update_surface(example.state_0.particle_q).numpy()[: 3 * count]
    labels = np.repeat(example.surface.components.numpy()[:count], 3)
    return [float(points[labels == label, 2].min()) for label in np.unique(labels)]


def _grab_from_above(example, x, y):
    """Begin a hold where the vertical ray through (``x``, ``y``) [m] meets the body from above; the point [m]."""
    top = float(example.state_0.particle_q.numpy()[_active(example), 2].max())
    origin, down = np.array((x, y, top + 1.0), dtype=np.float32), np.array((0.0, 0.0, -1.0), dtype=np.float32)
    return example._begin_pick(origin, down)


# A cube that comes to rest on a floor. Its density is a 32nd of the default, so that a node has 0.78 g, where a
# node of the Baymax that the network was trained on has 0.84 g, and its floor has a 100th of the default
# stiffness. Measured on the CPU: placed on that floor the cube hops 4.4 mm and lies still from frame 30 on, at
# a residual of 1e-5 N. With the default density and floor, 25 g per node, it did not come to rest in 180
# frames, at residuals of 1 to 20 N.
FLOOR_CUBE = ("--drop_height", "0", "--density", "6.25", "--ground_stiffness", "2e5")
# Frames after which the tests take that cube to be at rest.
SETTLING_FRAMES = 60


class Panel:
    """Collects the lines that the example writes to its side panel; no control is used."""

    def __init__(self):
        self.lines = []

    def text(self, line):
        self.lines.append(line)

    text_wrapped = text

    def button(self, label):
        return False

    def combo(self, label, index, items):
        return False, index

    def checkbox(self, label, value):
        return False, value

    def slider_float(self, label, value, *limits):
        return False, value


class TestNeuralCutPipeline(unittest.TestCase):
    def test_each_example_takes_its_default_budget_or_the_named_one(self):
        network, linear = ("neural soft optimizer", "network iterations"), ("SolverFEM", "CG iterations")
        cases = (
            (neural, (), SolverNeuralSoftOptimizer, (2, 5), network),
            (neural, ("--substeps", "3"), SolverNeuralSoftOptimizer, (3, 5), network),
            (neural, ("--solver_iterations", "7"), SolverNeuralSoftOptimizer, (2, 7), network),
            (cg, (), SolverFEM, (4, 30), linear),
            (cg, ("--substeps", "2", "--solver_iterations", "5"), SolverFEM, (2, 5), linear),
        )
        for module, arguments, solver_class, (substeps, iterations), (name, unit) in cases:
            with self.subTest(solver=name, arguments=arguments), _cube_example(*arguments, module=module) as example:
                self.assertIsInstance(example.solver, solver_class)
                self.assertEqual((example.args.substeps, example.args.solver_iterations), (substeps, iterations))
                self.assertAlmostEqual(example.sim_dt, 1.0 / (60.0 * substeps), places=15)
                self.assertEqual(example.graph is not None, ON_CUDA)
                self.assertEqual(example.args.node_copies, 8 if module is neural else 4)
                if module is neural:
                    self.assertEqual(example.solver.iterations, iterations)
                    self.assertIsNotNone(example.solver.contact)
                else:
                    self.assertIs(example.skin, example.contact)
                panel = Panel()
                example.gui(panel)
                self.assertEqual(panel.lines[0], f"Baymax: {name}")
                self.assertIn(f"Physics: {substeps} substeps, {iterations} {unit} each", panel.lines)

    def test_arguments_that_cannot_be_stepped_are_refused_and_neither_example_has_the_options_of_the_other(self):
        refused = (
            (("--substeps", "0"), "must be positive"),
            (("--solver_iterations", "0"), "must be positive"),
            (("--node_copies", "0"), "must be positive"),
            (("--young_modulus", "nan"), "must be finite"),
            (("--gravity", "inf"), "must be finite"),
            (("--linear_damping", "nan"), "must be finite"),
            (("--ground_stiffness", "inf"), "must be finite"),
            (("--young_modulus", "0"), "must be positive"),
            (("--density", "0"), "must be positive"),
            (("--drop_height", "-0.1"), "nonnegative"),
            (("--gravity", "-9.81"), "nonnegative"),
            (("--linear_damping", "-0.5"), "nonnegative"),
            (("--ground_stiffness", "-1"), "nonnegative"),
        )
        for module in (neural, cg):
            for arguments, message in refused:
                with self.subTest(solver=module.Example.SOLVER, arguments=arguments):
                    # The example refuses them itself, before it builds a model.
                    with (
                        patch.object(_soft_baymax, "CutModel", side_effect=AssertionError("A model was built")),
                        self.assertRaisesRegex(ValueError, message),
                        _cube_example(*arguments, module=module),
                    ):
                        pass
        own = {
            neural: (("--weights", "file.npz"), ("--train-steps", "2"), ("--save-weights", "file.npz")),
            cg: (("--no-streaming_topology",), ("--material_damping", "0"), ("--contact_thickness", "0.001")),
        }
        for module, other in ((neural, cg), (cg, neural)):
            for arguments in (("--solver", "cg"), ("--solver", "neural"), *own[other]):
                with self.subTest(solver=module.Example.SOLVER, arguments=arguments):
                    with self.assertRaises(SystemExit), patch("sys.stderr"):
                        module.Example.create_parser().parse_args(arguments)
            for arguments in own[module]:
                module.Example.create_parser().parse_args(arguments)

    def test_recording_the_frame_does_not_advance_the_state(self):
        with _cube_example() as example:
            pool = np.tile(_cube()[0], (example.args.node_copies, 1)) + (0.0, 0.0, 1.0)
            np.testing.assert_array_equal(example.state_0.particle_q.numpy(), pool.astype(np.float32))
            self.assertFalse(example.state_0.particle_qd.numpy().any())

    def test_solver_and_graph_are_replaced_at_every_accepted_cut_and_only_then(self):
        with _cube_example() as example:
            physics = _physics(example)
            for _ in range(2):
                example.step()
            self.assertEqual(_physics(example), physics)

            # A blade beside the body changes nothing, and a degenerate one is rejected.
            self.assertFalse(example.cut(_horizontal_blade(3.0)))
            self.assertEqual(example.cut_error, "")
            self.assertFalse(example.cut(np.zeros((2, 3, 3))))
            self.assertTrue(example.cut_error)
            self.assertEqual(_physics(example), physics)
            self.assertEqual(example.cut_revision, 0)
            example.step()

            for revision in (1, 2):
                # A vertical cut, then a horizontal one through the falling body where it is by then, 5 mm above
                # its middle. The vertical cut crosses the diagonals of the cube 3 mm above the middle. Known defect
                # of the cutter: with self-contact or without, it refuses a blade at some heights from 3.00 to
                # 3.10 mm above the middle (in steps of 5 um: two or three on the CPU, none to two on cuda:0).
                height = float(example.state_0.particle_q.numpy()[: len(example.reference_positions), 2].mean())
                blade = _vertical_blade() if revision == 1 else _horizontal_blade(height + 0.005)
                self.assertTrue(example.cut(blade), example.cut_error)
                self.assertEqual(example.cut_revision, revision)
                replaced = _physics(example)
                for old, new in zip(physics, replaced, strict=True):
                    if old is not None:
                        self.assertIsNot(new, old)
                self.assertEqual(example.graph is not None, ON_CUDA)
                # The new solver solves the particles that the cut left active.
                np.testing.assert_array_equal(
                    example.solver.potential.active_particles.numpy(), np.flatnonzero(_active(example))
                )
                self.assertEqual(int(example.surface.count.numpy()[0]), example._surface_count)
                for _ in range(3):
                    example.step()
                self.assertEqual(_physics(example), replaced)
                physics = replaced
                example.render()
                example.test_final()
            self.assertEqual(len(_pieces(example)), 4)

    def test_a_drilled_hole_is_a_cut_like_any_other(self):
        with _cube_example() as example:
            physics = _physics(example)
            # A ray beside the cube meets no surface.
            self.assertFalse(example.cut_cylinder_ray((2.0, 2.0, 0.8), (0.0, 0.0, 1.0), 0.01))
            self.assertEqual(_physics(example), physics)
            self.assertTrue(example.cut_cylinder_ray((0.003, 0.004, 0.8), (0.0, 0.0, 1.0), 0.012), example.cut_error)
            self.assertEqual(example.cut_revision, 1)
            self.assertIsNot(example.solver, physics[0])
            self.assertIsNot(example.skin, physics[3])
            for _ in range(3):
                example.step()
            example.render()
            example.test_final()

    def test_a_failed_publication_keeps_solver_graph_state_and_model(self):
        with _cube_example() as example:
            for _ in range(2):
                example.step()
            physics = _physics(example)
            q, qd = _kept(example.state_0.particle_q), _kept(example.state_0.particle_qd)
            model_arrays = {name: _kept(getattr(example.model, name)) for name in example._model_factory._array_names()}
            history = [
                _kept(getattr(example.solver, name))
                for name in ("_last_gradient", "_last_update", "_previous_qd", "_log_scale")
            ]
            fragment_count, surface_count = example.fragment_count, example._surface_count
            rebuild = example._follow_cut
            calls = []

            def fail_after_rebuild(*arguments):
                rebuild(*arguments)
                calls.append(example._replacement)
                raise RuntimeError("injected failure after the new solver was built")

            with patch.object(example, "_follow_cut", side_effect=fail_after_rebuild):
                self.assertFalse(example.cut(_vertical_blade()))
            # The solver that was built for the cut is let go.
            self.assertEqual(len(calls), 1)
            self.assertIsNot(calls[0][3], physics[0])
            self.assertIsNone(example._replacement)
            self.assertIn("injected failure", example.cut_error)
            self.assertEqual(_physics(example), physics)
            self.assertEqual((example.fragment_count, example._surface_count), (fragment_count, surface_count))
            self.assertEqual(example.model.cut_fragment_count, fragment_count)
            self.assertEqual(example.cut_revision, 0)
            np.testing.assert_array_equal(example.state_0.particle_q.numpy(), q)
            np.testing.assert_array_equal(example.state_0.particle_qd.numpy(), qd)
            for name, expected in model_arrays.items():
                np.testing.assert_array_equal(getattr(example.model, name).numpy(), expected, err_msg=name)
            for name, expected in zip(
                ("_last_gradient", "_last_update", "_previous_qd", "_log_scale"), history, strict=True
            ):
                np.testing.assert_array_equal(getattr(example.solver, name).numpy(), expected, err_msg=name)
            # The solver in use goes on, and the same cut is accepted afterwards.
            example.step()
            example.test_final()
            self.assertTrue(example.cut(_vertical_blade()), example.cut_error)
            self.assertIsNot(example.solver, physics[0])
            example.step()
            example.test_final()

    def test_a_cut_keeps_mass_centre_and_momentum_and_steps_leave_idle_rows(self):
        with _cube_example() as example:
            pool = _kept(example.state_0.particle_q)
            velocity = pool * (0.2, 0.1, -0.3) + (1.0, 0.5, -0.1)
            example.state_0.particle_qd.assign(velocity.astype(np.float32))
            example.solver.reset(example.state_0)
            mass = example.model.cut_physical_mass.numpy().astype(np.float64)
            self.assertAlmostEqual(mass.sum(), 200.0 * 0.001, places=7)
            centre, momentum = mass @ pool, mass @ example.state_0.particle_qd.numpy()
            self.assertTrue(example.cut(_vertical_blade()), example.cut_error)
            cut_mass = example.model.cut_physical_mass.numpy().astype(np.float64)
            active = _active(example)
            self.assertGreater(np.count_nonzero(active), len(example.reference_positions))
            self.assertGreater(np.count_nonzero(~active), 0)
            np.testing.assert_array_equal(cut_mass[~active], 0.0)
            np.testing.assert_allclose(cut_mass.sum(), mass.sum(), rtol=3e-6)
            np.testing.assert_allclose(cut_mass @ example.state_0.particle_q.numpy(), centre, atol=2e-7)
            np.testing.assert_allclose(cut_mass @ example.state_0.particle_qd.numpy(), momentum, atol=2e-7)

            # Values that would show if a step read or wrote an idle row.
            idle = []
            for array, row in (
                (example.state_0.particle_q, (7.0, -0.0, 3.0e30)),
                (example.state_0.particle_qd, (1.0e-42, -3.5, 7.0e37)),
            ):
                values = array.numpy()
                values[~active] = np.float32(row)
                array.assign(values)
                idle.append(values[~active].tobytes())
            example.solver.reset(example.state_0)
            for _ in range(4):
                example.step()
            state = example.state_0
            self.assertEqual(
                [array.numpy()[~active].tobytes() for array in (state.particle_q, state.particle_qd)], idle
            )
            self.assertTrue(np.isfinite(state.particle_q.numpy()[active]).all())
            np.testing.assert_allclose(
                example.model.cut_physical_mass.numpy().astype(np.float64).sum(), mass.sum(), rtol=3e-6
            )

    def test_separated_pieces_both_fall_freely(self):
        # Without self-contact: with it the closed lips of the cut push on each other, and a piece ends 0.03 mm
        # from its fall (cuda:0).
        with _cube_example("--no-self-collision", "--linear_damping", "0") as example:
            self.assertTrue(example.cut(_vertical_blade()), example.cut_error)
            pieces = _pieces(example)
            self.assertEqual(len(pieces), 2)
            self.assertEqual(len(np.intersect1d(*pieces)), 0)
            mass = example.model.cut_physical_mass.numpy().astype(np.float64)
            start = example.state_0.particle_q.numpy().astype(np.float64)
            frames = 12
            for _ in range(frames):
                example.step()
            after = example.state_0.particle_q.numpy().astype(np.float64)
            # Backward Euler from rest: n steps of h fall g h^2 n (n + 1) / 2.
            steps, h = frames * example.args.substeps, example.sim_dt
            fall = 0.5 * example.args.gravity * h * h * steps * (steps + 1)
            total = mass @ (after - start) / mass.sum()
            # Measured on the CPU and on CUDA: the centre of the whole body ends within 3e-7 m of that fall
            # and the centre of each piece within 9e-7 m.
            np.testing.assert_allclose(total, (0.0, 0.0, -fall), atol=5.0e-6)
            for piece in pieces:
                moved = mass[piece] @ (after[piece] - start[piece]) / mass[piece].sum()
                np.testing.assert_allclose(moved, (0.0, 0.0, -fall), atol=1.0e-5)
            example.test_final()

    def test_the_cube_falls_with_the_mass_damping_of_the_example(self):
        with _cube_example() as example:
            (cube,) = _pieces(example)
            start = _piece_motion(example, cube)
            frames = 12
            fall = _coasted(example, start, frames)
            for _ in range(frames):
                example.step()
            # With the damping of 5/s the centre falls 0.153 m in the 0.2 s, without it 0.204 m. Measured on the
            # CPU and on CUDA: it ends within 5e-7 m of the damped fall.
            self.assertAlmostEqual(start[0][2] - fall[2], 0.153, delta=0.001)
            np.testing.assert_allclose(_piece_motion(example, cube)[0], fall, atol=1.0e-5)

    def test_a_hold_made_before_a_cut_holds_the_same_material_after_it_and_the_cut_piece_falls(self):
        # Without self-contact: the balance of the free pieces, which keeps the cut piece in free fall, exists
        # only then.
        with _cube_example("--no-self-collision") as example:
            holds, nodes = example.holds, slice(0, len(example.reference_positions))
            for _ in range(3):
                example.step()
            self.assertEqual(int(example.solver.balance_gate.numpy()[0]), 1)
            top = float(example.state_0.particle_q.numpy()[nodes, 2].max())
            origin, down = (
                np.array((0.01, 0.005, top + 1.0), dtype=np.float32),
                np.array((0.0, 0.0, -1.0), dtype=np.float32),
            )
            point = example._begin_pick(origin, down)
            self.assertIsNotNone(point)
            example._finish_pick()
            self.assertEqual(holds.count, 1)
            # The pick lies on the top face, which three frames of free fall leave flat to 0.02 mm.
            self.assertLess(abs(float(point[2]) - top), 1.0e-4)
            for _ in range(30):
                example.step()
            # The balance is off while the hold exists, and the hold carries the cube.
            self.assertEqual(int(example.solver.balance_gate.numpy()[0]), 0)
            held = holds.grip_position(example.state_0.particle_q)
            weight = float(example.model.cut_physical_mass.numpy().sum()) * example.args.gravity
            # Measured: the grip hangs 0.20 mm under its target, the weight over the stiffness of the hold.
            self.assertLess(abs((point[2] - held[2]) - weight / holds.stiffness), 5.0e-5)
            self.assertLess(np.abs(held - point)[:2].max(), 1.0e-4)

            # A horizontal cut through every tetrahedron: the held material is now on copies of the nodes.
            height = float(example.state_0.particle_q.numpy()[nodes, 2].mean())
            parents, weights = _kept(holds.parents), _kept(holds.weights)
            enabled, bound = _kept(holds.enabled), _kept(holds.nodes)
            self.assertGreater(np.count_nonzero(enabled), 0)
            solver = example.solver
            self.assertTrue(example.cut(_horizontal_blade(height + 0.003)), example.cut_error)
            self.assertIsNot(example.solver, solver)
            np.testing.assert_array_equal(holds.parents.numpy(), parents)
            np.testing.assert_array_equal(holds.weights.numpy(), weights)
            np.testing.assert_array_equal(holds.enabled.numpy(), enabled)
            self.assertTrue(np.any(holds.nodes.numpy()[enabled != 0] != bound[enabled != 0]))
            np.testing.assert_array_equal(holds.grip_position(example.state_0.particle_q), held)
            pieces = _pieces(example)
            self.assertEqual(len(pieces), 2)
            (_,), (cut_off,) = _held_and_free(example)
            fall = _coasted(example, _piece_motion(example, cut_off), 12)
            mass = example.model.cut_physical_mass.numpy().astype(np.float64)
            start = example.state_0.particle_q.numpy().astype(np.float64)
            for _ in range(12):
                example.step()
            # The new solver starts with the balance on; the first frame after the cut switched it off again.
            self.assertEqual(int(example.solver.balance_gate.numpy()[0]), 0)
            # The piece cut off has no hold: the balance of the free pieces of the new solver keeps its centre in
            # free fall. Measured on the CPU and on CUDA: within 2.2e-7 m; without that balance it ended 1.2 mm
            # (CPU) and 0.37 mm (CUDA) from it.
            np.testing.assert_allclose(_piece_motion(example, cut_off)[0], fall, atol=3.0e-5)
            after = example.state_0.particle_q.numpy().astype(np.float64)
            moved = sorted(
                float(mass[piece] @ (after[piece, 2] - start[piece, 2]) / mass[piece].sum()) for piece in pieces
            )
            # Measured: the piece cut off falls 0.152 m in the 0.2 s and the held one moves 0.24 mm.
            self.assertLess(moved[0], -0.12)
            self.assertLess(abs(moved[1]), 1.0e-3)
            self.assertLess(np.abs(holds.grip_position(example.state_0.particle_q) - point).max(), 5.0e-4)
            example.test_final()

            example.clear_holds()
            example.step()
            self.assertEqual(int(example.solver.balance_gate.numpy()[0]), 1)

    def check_a_dragged_piece_leaves_the_other(self, example, blade, axes, least_drag, frames_before):
        """Cut the cube in two, drag one piece 0.1 m along x for a second and follow the piece without a hold.

        The cut comes after ``frames_before`` frames. ``axes`` are the balanced axes. Along them the centre of
        the free piece must go where ``_coasted`` takes it from where and how fast it was when the hold began.
        ``least_drag`` [m] is the least that the held piece must have moved along x. Returns the distance [m]
        of the free piece from that motion, per axis.
        """
        for _ in range(frames_before):
            example.step()
        self.assertTrue(example.cut(blade), example.cut_error)
        point = _grab_from_above(example, 0.03, 0.005)
        self.assertIsNotNone(point)
        (held,), (free,) = _held_and_free(example)
        held_start = _piece_motion(example, held)[0]
        # The hold is on the piece at x > 3 mm.
        self.assertGreater(held_start[0], 0.003)
        example._move_pick(np.asarray(point) + np.float32((0.1, 0.0, 0.0)))
        frames = 60
        position = _coasted(example, _piece_motion(example, free), frames)
        for _ in range(frames):
            example.step()
        self.assertEqual(int(example.solver.balance_gate.numpy()[0]), 0)
        # The balance of the free pieces knows the two pieces and which one is held.
        labels, marked = example._free_balance.piece.numpy(), example._free_balance.held.numpy()
        np.testing.assert_array_equal(labels[~_active(example)], -1)
        self.assertEqual((len(np.unique(labels[held])), len(np.unique(labels[free]))), (1, 1))
        self.assertEqual((int(marked[labels[held][0]]), int(marked[labels[free][0]])), (1, 0))
        self.assertEqual(int(marked.sum()), 1)
        moved = _piece_motion(example, held)[0] - held_start
        self.assertGreater(moved[0], least_drag)
        self.assertLess(moved[0], 0.11)
        return (_piece_motion(example, free)[0] - position)[list(axes)]

    def test_a_dragged_hold_leaves_a_falling_piece_without_a_hold_in_free_fall(self):
        with _cube_example("--no-self-collision") as example:
            # Measured on the CPU and on CUDA: the hold, which pulls with at most 3.9 N, moves its piece 46 mm
            # in the second.
            error = self.check_a_dragged_piece_leaves_the_other(example, _vertical_blade(), (0, 1, 2), 0.03, 3)
            # Measured: the free piece ends within 3e-6 m of the free fall of its centre. Without its balance
            # it followed the held piece 11.7 mm along x on the CPU and 0.8 mm on CUDA, and ended 0.11 m and
            # 0.025 m from its free fall.
            self.assertLess(np.abs(error).max(), 3.0e-5)
            example.test_final()

    def test_a_dragged_hold_leaves_a_resting_piece_without_a_hold_on_the_floor(self):
        with _cube_example("--no-self-collision", *FLOOR_CUBE) as example:
            # Measured on the CPU and on CUDA: the hold of the light cube, which pulls with at most 0.12 N, moves
            # its piece 1.5 mm in the second.
            blade = _vertical_blade(-0.2, 0.4)
            error = self.check_a_dragged_piece_leaves_the_other(example, blade, (0, 1), 0.001, SETTLING_FRAMES)
            # Measured: the free piece ends within 3e-7 m of where its own momentum along the floor takes it,
            # 0.002 mm from its start. Without its balance it slid 252 mm along x on the CPU and 165 mm on CUDA.
            self.assertLess(np.abs(error).max(), 3.0e-5)
            self.assertGreater(min(_lowest_points(example)), -1.0e-4)
            example.test_final()

    def test_the_balance_of_the_free_pieces_moves_them_alone_and_only_while_the_solver_balances_none(self):
        with _cube_example("--no-self-collision") as example:
            self.assertTrue(example.cut(_vertical_blade()), example.cut_error)
            self.assertIsNotNone(_grab_from_above(example, 0.03, 0.005))
            # The frame switches the balance of the solver off and tells the other one which piece is held.
            example.step()
            (_,), (free,) = _held_and_free(example)
            balance, gate = example._free_balance, example.solver.balance_gate
            self.assertEqual(int(gate.numpy()[0]), 0)
            q, qd = example.state_0.particle_q, example.state_0.particle_qd
            h, active = example.sim_dt, _active(example)
            coast = h * np.exp(-example.args.linear_damping * h)
            fall = np.array((0.0, 0.0, -example.args.gravity * h * h))
            # A step that leaves every particle the same 1 to 3 mm beside its inertial target.
            miss = np.array((1.0e-3, -2.0e-3, 3.0e-3))
            for balanced_by_the_solver in (1, 0):
                with self.subTest(balance_gate=balanced_by_the_solver):
                    gate.fill_(balanced_by_the_solver)
                    start, velocity = q.numpy().astype(np.float64), qd.numpy().astype(np.float64)
                    balance.begin_step(q, qd)
                    stepped = np.where(active[:, None], start + coast * velocity + fall + miss, start)
                    q.assign(stepped.astype(np.float32))
                    qd.assign(((stepped - start) / h).astype(np.float32))
                    left_q, left_qd = _kept(q), _kept(qd)
                    balance.finish_step(q, qd)
                    kept = np.ones(len(start), dtype=bool)
                    if not balanced_by_the_solver:
                        kept[free] = False
                        # The free piece is back on its inertial targets, to the rounding of positions near 1 m.
                        np.testing.assert_allclose(q.numpy()[free], left_q[free] - miss, atol=5.0e-7)
                        np.testing.assert_allclose(qd.numpy()[free], left_qd[free] - miss / h, atol=1.0e-4)
                    # The held piece, the idle rows and, while the solver balances, every row keep their bits.
                    np.testing.assert_array_equal(q.numpy()[kept], left_q[kept])
                    np.testing.assert_array_equal(qd.numpy()[kept], left_qd[kept])

    def test_a_hold_asked_under_the_floor_presses_with_its_limited_force(self):
        # KNOWN FAILURE (2026-12-13, cuda:0 and CPU): a lone small body is not stepped well by the neural solver;
        # see "Open points of the Baymax examples" in docs/validation.md.
        with _cube_example(*FLOOR_CUBE) as example:
            holds = example.holds
            weight = 6.25 * 1.0e-3 * example.args.gravity
            self.assertAlmostEqual(holds.maximum_force, 2.0 * weight, delta=1.0e-6 * weight)
            reach = holds.maximum_force / holds.stiffness
            for _ in range(SETTLING_FRAMES):
                example.step()
            rest = _piece_motion(example, _pieces(example)[0])[0]
            point = _grab_from_above(example, 0.01, 0.005)
            self.assertIsNotNone(point)
            # One metre under the floor: the cube cannot follow.
            example._move_pick(np.asarray(point) - np.float32((0.0, 0.0, 1.0)))
            stretch = []
            for frame in range(120):
                example.step()
                if frame % 10 == 9:
                    grip = holds.grip_position(example.state_0.particle_q)
                    stretch.append(float(np.linalg.norm(holds.driven.numpy()[0] - grip)))
                    ratios = _volume_ratios(example)
                    # Measured on CUDA once the cube rests under the limit, from frame 12 on and the same in two
                    # runs: det F within 5e-4 of 1, the lowest point 0.048 mm under the floor and a residual of
                    # at most 4.3e-4 N. Without the limit the springs pushed the cube 0.05 to 0.69 m through the
                    # floor, at residuals of up to 73 N, and threw it 5.2 m (CPU) and 10.6 m (CUDA) up on release.
                    # Known defect, CPU and CUDA: no step is checked against the objective, and the network can
                    # leave the balance while the force reaches its limit; whether it does hangs on the last
                    # bit of an update (changed by one unit in the last place, five of seven runs on CUDA stay
                    # inside these bounds). From this resting state it does: on CUDA in frames 1 to 11 (up to
                    # 0.31 N; 0.109 N at frame 9 fails the last bound), on the CPU in frames 7 to 20 (up to
                    # 0.48 N, the cube lifts 0.32 mm; 0.0172 N at frame 9 fails it). Of ten resting states on
                    # the CPU four did, and one cube was thrown 15 mm up.
                    self.assertGreater(ratios.min(), 0.99)
                    self.assertLess(ratios.max(), 1.01)
                    self.assertGreater(min(_lowest_points(example)), -1.0e-4)
                    self.assertLess(example.solver.residual(), 0.01)
            # The target stays within the reach of the force limit of the grip that the last substep started
            # from, and the hold presses with that limit: measured, the spring is stretched by 0.90 of the
            # reach after ten frames and by 1.000 to 1.001 of it from frame 40 on.
            self.assertLess(max(stretch), 1.05 * reach)
            self.assertGreater(stretch[-1], 0.9 * reach)
            self.assertLess(float(holds.requested.numpy()[0][2]), -0.8)
            example.test_final()

            example._cancel_pick()
            for _ in range(60):
                example.step()
            self.assertLess(np.abs(_piece_motion(example, _pieces(example)[0])[0] - rest).max(), 1.0e-4)
            example.test_final()

    def test_the_holds_of_solverfem_keep_no_force_limit(self):
        with _cube_example(module=cg) as example:
            self.assertEqual(example.holds.maximum_force, np.inf)

    def test_the_floor_carries_the_cube_and_both_pieces_of_a_cut_at_rest(self):
        with _cube_example("--no-self-collision", *FLOOR_CUBE) as example:
            for _ in range(SETTLING_FRAMES):
                example.step()
            start = _piece_motion(example, _pieces(example)[0])[0]
            # Measured: the cube rests 0.014 mm in its floor, at a residual of 1e-5 N.
            np.testing.assert_allclose(start, (0.0, 0.0, 0.05), atol=1.0e-4)
            self.assertLess(abs(_lowest_points(example)[0]), 1.0e-4)
            self.assertLess(example.solver.residual(), 1.0e-3)

            # A horizontal cut: without self-contact the upper piece falls through the lower one, and the
            # floor has to carry it on its cut face.
            self.assertTrue(example.cut(_horizontal_blade(0.053)), example.cut_error)
            for _ in range(120):
                example.step()
            pieces = _pieces(example)
            self.assertEqual(len(pieces), 2)
            heights = sorted(float(_piece_motion(example, piece)[0][2]) for piece in pieces)
            # The pieces are 47 mm and 53 mm high and lie on the floor. Measured: their lowest points are
            # 0.009 mm under it.
            np.testing.assert_allclose(heights, (0.0235, 0.0265), atol=5.0e-4)
            for lowest in _lowest_points(example):
                self.assertLess(abs(lowest), 1.0e-4)
            example.test_final()

    def test_the_new_solver_takes_the_history_and_a_node_copy_that_of_its_source(self):
        names = ("_last_gradient", "_last_update", "_previous_qd")
        with _cube_example() as example:
            # A velocity field that strains the cube, so that the iterations leave a history.
            pool = _kept(example.state_0.particle_q)
            example.state_0.particle_qd.assign((pool * (0.2, 0.1, -0.3) + (1.0, 0.5, -0.1)).astype(np.float32))
            example.solver.reset(example.state_0)
            for _ in range(3):
                example.step()
            old = example.solver
            old_rows = {int(particle): row for row, particle in enumerate(old.potential.active_particles.numpy())}
            history = {name: _kept(getattr(old, name)) for name in names}
            for name in names:
                self.assertTrue(np.all(np.abs(history[name]).max(axis=1) > 0.0), name)
            scale = _kept(old._log_scale)

            rebuild, clones = example._follow_cut, []

            def record_clones(surface_count, clone_count):
                clones.append(_kept(example.cutter.candidate.clone_sources)[:clone_count])
                return rebuild(surface_count, clone_count)

            with patch.object(example, "_follow_cut", side_effect=record_clones):
                self.assertTrue(example.cut(_vertical_blade()), example.cut_error)
            new = example.solver
            self.assertIsNot(new, old)
            source_of = {int(target): int(source) for target, source in clones[0]}
            self.assertGreater(len(source_of), 0)
            taken = {name: getattr(new, name).numpy() for name in names}
            for row, particle in enumerate(new.potential.active_particles.numpy()):
                source = old_rows[source_of.get(int(particle), int(particle))]
                for name in names:
                    np.testing.assert_array_equal(taken[name][row], history[name][source], err_msg=name)
            np.testing.assert_array_equal(new._log_scale.numpy(), np.minimum(scale, np.float32(new._max_log_scale)))

    def test_an_edit_that_removes_material_beside_a_cut_takes_emptied_node_copies_and_is_accepted(self):
        # A blade copies the nodes on its plane. A cylinder then removes one side: the copies of that side
        # lose their material, and the cutter gives such a copy to other material of the same edit. The new
        # solver takes that copy as a clone although the solver before solved it, with the history of its
        # source. Refused, the edit left carving along an earlier slice impossible with this solver.
        names = ("_last_gradient", "_last_update", "_previous_qd")
        with _cube_example() as example:
            pool = _kept(example.state_0.particle_q)
            # A velocity field that strains the cube, so that the rows of the history differ from node to node.
            example.state_0.particle_qd.assign((pool * (0.2, 0.1, -0.3)).astype(np.float32))
            example.solver.reset(example.state_0)
            self.assertTrue(example.cut(_vertical_blade()), example.cut_error)
            for _ in range(3):
                example.step()
            old = example.solver
            old_rows = {int(particle): row for row, particle in enumerate(old.potential.active_particles.numpy())}
            history = {name: _kept(getattr(old, name)) for name in names}
            scale = _kept(old._log_scale)

            rebuild, clones = example._follow_cut, []

            def record_clones(surface_count, clone_count):
                clones.append(_kept(example.cutter.candidate.clone_sources)[:clone_count])
                return rebuild(surface_count, clone_count)

            heights = example.state_0.particle_q.numpy()[_active(example), 2]
            start = np.array((0.06, 0.0, float(heights.min()) - 0.2))
            end = np.array((0.06, 0.0, float(heights.max()) + 0.2))
            with patch.object(example, "_follow_cut", side_effect=record_clones):
                self.assertTrue(example.cut_cylinder(start, end, 0.115), example.cut_error)
            new = example.solver
            self.assertIsNot(new, old)
            source_of = {int(target): int(source) for target, source in clones[0]}
            # Copies that the solver before the edit solved are among the clones, and their sources are not.
            reused = [target for target in source_of if target in old_rows]
            self.assertGreater(len(reused), 0)
            self.assertTrue(all(source in old_rows and source not in source_of for source in source_of.values()))
            told_apart = 0
            taken = {name: getattr(new, name).numpy() for name in names}
            for row, particle in enumerate(new.potential.active_particles.numpy()):
                particle = int(particle)
                source = old_rows[source_of.get(particle, particle)]
                for name in names:
                    np.testing.assert_array_equal(taken[name][row], history[name][source], err_msg=name)
                    if particle in reused:
                        told_apart += not np.array_equal(history[name][source], history[name][old_rows[particle]])
            self.assertGreater(told_apart, 0)
            np.testing.assert_array_equal(new._log_scale.numpy(), np.minimum(scale, np.float32(new._max_log_scale)))
            self.assertEqual(example.cut_revision, 2)
            for _ in range(3):
                example.step()
            example.render()
            example.test_final()

    def test_an_edit_that_would_remove_all_material_is_refused_by_either_solver_with_a_message(self):
        for module in (neural, cg):
            with self.subTest(solver=module.Example.SOLVER), _cube_example(module=module) as example:
                for _ in range(2):
                    example.step()
                physics = _physics(example)
                q, qd = _kept(example.state_0.particle_q), _kept(example.state_0.particle_qd)
                names = example._model_factory._array_names()
                model_arrays = {name: _kept(getattr(example.model, name)) for name in names}
                centre = q[_active(example)].astype(np.float64).mean(axis=0)
                accepted = example.cut_cylinder(centre - (0.0, 0.0, 0.5), centre + (0.0, 0.0, 0.5), 0.3)
                self.assertFalse(accepted)
                self.assertIn("remove all material", example.cut_error)
                self.assertTrue(example.cut_error.startswith("Cut rejected: "))
                self.assertEqual((example.cut_revision, example.fragment_count), (0, 6))
                self.assertEqual(_physics(example), physics)
                np.testing.assert_array_equal(example.state_0.particle_q.numpy(), q)
                np.testing.assert_array_equal(example.state_0.particle_qd.numpy(), qd)
                for name, values in model_arrays.items():
                    np.testing.assert_array_equal(getattr(example.model, name).numpy(), values, err_msg=name)
                example.step()
                example.test_final()
                # The body is whole, and an edit that leaves material is taken as before.
                self.assertTrue(example.cut(_vertical_blade()), example.cut_error)
                self.assertEqual((example.cut_revision, example.cut_error), (1, ""))

    def test_a_sphere_that_crosses_more_fragments_than_its_work_list_holds_grows_the_list(self):
        for module in (neural, cg):
            with self.subTest(solver=module.Example.SOLVER), _cube_example(module=module) as example:
                # The example reserves 256 places; the list is shortened to four here so that the six
                # fragments around the centre of the cube exceed it.
                example.cutter._prepare_subtractor(4)
                self.assertEqual(len(example.cutter._sphere.work), 4)
                centre = np.array((0.0, 0.0, 1.05))
                reserve = example.cutter._prepare_subtractor

                def no_memory(capacity, **options):
                    raise MemoryError("no memory for a longer list")

                # Where the list cannot grow, the refusal names what the tool crosses and what the list holds.
                with patch.object(example.cutter, "_prepare_subtractor", side_effect=no_memory):
                    self.assertFalse(example.cut_sphere(centre, centre + (0.001, 0.0, 0.0), 0.02))
                self.assertIn("crosses 6 material fragments", example.cut_error)
                self.assertIn("work list holds 4", example.cut_error)
                self.assertIn("no memory for a longer list", example.cut_error)
                self.assertEqual((example.cut_revision, example.fragment_count), (0, 6))
                self.assertIs(example.cutter._prepare_subtractor.__func__, reserve.__func__)
                if ON_CUDA:
                    # Nor does it grow where the device has less memory free than the longer list takes.
                    free = patch.object(type(example.cutter.device), "free_memory", PropertyMock(return_value=0))
                    with free:
                        self.assertFalse(example.cut_sphere(centre, centre + (0.001, 0.0, 0.0), 0.02))
                    self.assertIn("crosses 6 material fragments", example.cut_error)
                    self.assertIn("0.0 GiB free", example.cut_error)
                    self.assertEqual(len(example.cutter._sphere.work), 4)
                    self.assertEqual((example.cut_revision, example.fragment_count), (0, 6))
                # It grows: the sphere is taken on a body that no cylinder has drilled before.
                self.assertTrue(example.cut_sphere(centre, centre + (0.001, 0.0, 0.0), 0.02), example.cut_error)
                self.assertGreaterEqual(len(example.cutter._sphere.work), 6)
                self.assertEqual(example.cut_revision, 1)
                for _ in range(2):
                    example.step()
                example.test_final()

    def test_a_tool_removes_the_fragments_that_lie_wholly_inside_it_without_the_work_list(self):
        for module in (neural, cg):
            with self.subTest(solver=module.Example.SOLVER), _cube_example(module=module) as example:
                cutter = example.cutter
                cutter._prepare_subtractor(4)
                centre = example.state_0.particle_q.numpy()[_active(example)].astype(np.float64).mean(axis=0)
                # The cylinder holds all six tetrahedra: none is clipped, and the list of four is enough.
                self.assertFalse(example.cut_cylinder(centre - (0.0, 0.0, 0.5), centre + (0.0, 0.0, 0.5), 0.3))
                self.assertIn("remove all material", example.cut_error)
                self.assertEqual(int(cutter._sphere.count.numpy()[0]), 0)
                self.assertEqual(len(cutter._sphere.work), 4)
                # A cylinder that holds the half beyond a blade whole removes it, and what stays is one piece.
                self.assertTrue(example.cut(_vertical_blade()), example.cut_error)
                mass = example.model.cut_physical_mass.numpy().sum(dtype=np.float64)
                self._remove_the_half_beyond_the_blade(example)
                left = example.model.cut_physical_mass.numpy().sum(dtype=np.float64)
                # The 16-sided cylinder has a flat side at x = 0.2 - 0.21 cos(pi/16) = -5.97 mm, 41 mm to either
                # side of y = 0; its next sides reach x = -2.23 mm at the faces y = +-50 mm of the cube.
                self.assertAlmostEqual(left / mass, 0.44368, delta=2.0e-4)
                example.step()
                example.test_final()

    def test_prepare_sphere_replaces_a_shorter_work_list_and_keeps_a_longer_one(self):
        with _cube_example() as example:
            cutter = example.cutter
            self.assertEqual(len(cutter._sphere.work), 256)
            cutter.prepare_sphere(work_capacity=300)
            longer = cutter._sphere
            self.assertGreaterEqual(len(longer.work), 300)
            cutter.prepare_sphere(work_capacity=16)
            self.assertIs(cutter._sphere, longer)
            centre = np.array((0.0, 0.0, 1.05))
            self.assertTrue(example.cut_sphere(centre, centre + (0.001, 0.0, 0.0), 0.02), example.cut_error)
            self.assertIs(cutter._sphere, longer)

    def test_a_hold_whose_material_a_cut_removes_is_released_and_the_balance_is_on_again(self):
        for module in (neural, cg):
            with self.subTest(solver=module.Example.SOLVER, holds=1), _cube_example(module=module) as example:
                self.assertTrue(example.cut(_vertical_blade()), example.cut_error)
                self.assertIsNotNone(_grab_from_above(example, 0.03, 0.005))
                example._finish_pick()
                # The marker that the window keeps for the hold.
                example.screen_pick.pins.append("gone")
                example.step()
                self.assertEqual(example.holds.count, 1)
                self.assertGreater(np.count_nonzero(example.holds.enabled.numpy()), 0)
                if module is neural:
                    self.assertEqual(int(example.solver.balance_gate.numpy()[0]), 0)
                revision = example._hold_revision
                self._remove_the_half_beyond_the_blade(example)
                # No anchor is left, and the hold is released with its marker: it is not counted.
                self.assertEqual(np.count_nonzero(example.holds.enabled.numpy()), 0)
                self.assertEqual((example.holds.count, example.holds.active), (0, None))
                self.assertEqual(example.screen_pick.pins, [])
                self.assertEqual(example._hold_revision, revision + 1)
                example.step()
                if module is neural:
                    self.assertEqual(int(example.solver.balance_gate.numpy()[0]), 1)
                    self.assertTrue(example._balanced)
                example.test_final()
            with self.subTest(solver=module.Example.SOLVER, holds=2), _cube_example(module=module) as example:
                self.assertTrue(example.cut(_vertical_blade()), example.cut_error)
                # The first hold grips the half that the cylinder removes, the second the half that stays.
                for x, marker in ((0.03, "gone"), (-0.03, "kept")):
                    self.assertIsNotNone(_grab_from_above(example, x, 0.005))
                    example._finish_pick()
                    example.screen_pick.pins.append(marker)
                example.step()
                kept_target = example.holds.requested.numpy()[1].copy()
                kept_anchors = np.count_nonzero(example.holds.enabled.numpy().reshape(-1, 64)[1])
                self.assertGreater(kept_anchors, 0)
                self._remove_the_half_beyond_the_blade(example)
                # The hold that kept material takes the freed slot, as its marker does.
                self.assertEqual(example.holds.count, 1)
                self.assertEqual(example.screen_pick.pins, ["kept"])
                np.testing.assert_array_equal(example.holds.requested.numpy()[0], kept_target)
                enabled = example.holds.enabled.numpy().reshape(-1, 64)
                self.assertGreater(np.count_nonzero(enabled[0]), 0)
                self.assertEqual(np.count_nonzero(enabled[1:]), 0)
                example.step()
                if module is neural:
                    self.assertEqual(int(example.solver.balance_gate.numpy()[0]), 0)
                example.test_final()

    def _hold(self, example, x, y, lift, marker=None):
        """Grip the body from above at (``x``, ``y``) [m] and ask the grip ``lift`` [m] higher; return its target.

        With a ``marker`` the grip is finished and the marker kept for it, as the window does at a release of
        the right button. Without one the grip stays dragged, with the state of a drag in the pick tool.
        """
        point = _grab_from_above(example, x, y)
        self.assertIsNotNone(point)
        target = np.asarray(point, dtype=np.float32) + np.float32((0.0, 0.0, lift))
        example._move_pick(target)
        if marker is None:
            example.screen_pick.target = target.astype(np.float64)
        else:
            example._finish_pick()
            example.screen_pick.pins.append(marker)
        return target

    def _check_holds(self, example, targets, markers):
        """Slot ``i`` holds the grip asked to ``targets[i]``, the counted slots alone have anchors, and the
        finished grips have the ``markers``, in the order of their slots."""
        holds = example.holds
        self.assertEqual(holds.count, len(targets))
        np.testing.assert_array_equal(holds.requested.numpy()[: len(targets)], np.reshape(targets, (-1, 3)))
        with_anchors = np.flatnonzero(holds.enabled.numpy().reshape(-1, 64).any(axis=1))
        self.assertEqual(with_anchors.tolist(), list(range(len(targets))))
        self.assertEqual(example.screen_pick.pins, markers)

    def test_of_three_holds_the_two_whose_material_a_cut_removes_are_released(self):
        for module in (neural, cg):
            with self.subTest(solver=module.Example.SOLVER), _cube_example(module=module) as example:
                self.assertTrue(example.cut(_vertical_blade()), example.cut_error)
                self._hold(example, 0.03, -0.005, 0.01, "gone")
                kept = self._hold(example, -0.034, 0.0, 0.02, "kept")
                self._hold(example, 0.038, 0.005, 0.03, "gone as well")
                self.assertEqual(example.holds.count, 3)
                self._remove_the_half_beyond_the_blade(example)
                self._check_holds(example, [kept], ["kept"])
                self.assertIsNone(example.holds.active)
                example.step()
                example.test_final()

    def test_a_cut_while_a_grip_is_dragged_keeps_the_holds_the_markers_and_the_drag_in_step(self):
        for module, x, end in product((neural, cg), (-0.042, 0.042), ("release", "escape")):
            with self.subTest(solver=module.Example.SOLVER, x=x, end=end), _cube_example(module=module) as example:
                self.assertTrue(example.cut(_vertical_blade()), example.cut_error)
                self._hold(example, 0.03, -0.005, 0.01, "gone")
                kept = self._hold(example, -0.034, 0.0, 0.02, "kept")
                dragged = self._hold(example, x, -0.02, 0.07)
                self.assertEqual((example.holds.count, example.holds.active), (3, 2))
                self._remove_the_half_beyond_the_blade(example)
                if x < 0.0:
                    # The dragged grip kept its material: it stays the last grip, behind the hold that stays.
                    self._check_holds(example, [kept, dragged], ["kept"])
                    self.assertEqual(example.holds.active, 1)
                    self.assertTrue(example.screen_pick.active)
                else:
                    # The dragged grip lost its material: its drag is over, and nothing is left of it.
                    self._check_holds(example, [kept], ["kept"])
                    self.assertIsNone(example.holds.active)
                    self.assertFalse(example.screen_pick.active)
                if end == "escape":
                    example.screen_pick.cancel()
                elif example.screen_pick.active:
                    # What a release of the right button does after its last move: on_mouse_release.
                    example._finish_pick()
                    example.screen_pick.pins.append("dragged")
                    example.screen_pick._clear_drag()
                if x < 0.0 and end == "release":
                    self._check_holds(example, [kept, dragged], ["kept", "dragged"])
                else:
                    self._check_holds(example, [kept], ["kept"])
                self.assertIsNone(example.holds.active)
                example.step()
                example.test_final()

    def _remove_the_half_beyond_the_blade(self, example):
        """Drill a cylinder along z of 0.21 m radius around x = 0.2 m: all material at x above the blade."""
        heights = example.state_0.particle_q.numpy()[_active(example), 2]
        start = np.array((0.2, 0.0, float(heights.min()) - 0.2))
        end = np.array((0.2, 0.0, float(heights.max()) + 0.2))
        self.assertTrue(example.cut_cylinder(start, end, 0.21), example.cut_error)
        self.assertEqual(len(_pieces(example)), 1)

    @staticmethod
    def _alive_when_the_new_cutter_is_built(example, names):
        """Reset ``example``; return which of its attributes ``names`` still lived when the new cutter was built."""
        old = {name: weakref.ref(getattr(example, name)) for name in names}
        alive, construct = [], _soft_baymax.LinearTetCut

        def checked(*arguments, **options):
            # The cutter is the first object of the new body, and the largest of the old one.
            alive.extend(name for name, reference in old.items() if reference() is not None)
            return construct(*arguments, **options)

        with patch.object(_soft_baymax, "LinearTetCut", side_effect=checked):
            example.reset()
        return alive

    def test_a_reset_lets_go_of_the_old_body_before_it_builds_the_new_one(self):
        for module in (neural, cg):
            with self.subTest(solver=module.Example.SOLVER), _cube_example(module=module) as example:
                self.assertTrue(example.cut(_vertical_blade()), example.cut_error)
                example.step()
                names = ("cutter", "model", "_staged_model", "_backup_model", "solver", "skin")
                self.assertEqual(self._alive_when_the_new_cutter_is_built(example, names), [])
                self.assertEqual((example.cut_revision, example.fragment_count), (0, 6))
                for _ in range(2):
                    example.step()
                example.test_final()

    def test_a_cut_that_outgrows_the_reserved_surface_takes_new_drawing_storage(self):
        with _cube_example("--surface_capacity", "13") as example, _cube_example() as roomy:
            self.assertEqual((example._surface_count, example.skin.capacity), (12, 13))
            indices = example._render_indices
            for both in (example, roomy):
                self.assertTrue(both.cut(_vertical_blade()), both.cut_error)
            count = example._surface_count
            self.assertEqual(count, roomy._surface_count)
            self.assertGreater(count, 13)
            # The reserve doubles until it holds the surface, up to the triangles that the cutter can publish.
            doubled = 13 * 2 ** int(np.ceil(np.log2(count / 13.0)))
            self.assertEqual(example.skin.capacity, min(doubled, example.cutter.surface.components.shape[0]))
            self.assertGreaterEqual(example.skin.capacity, count)
            self.assertEqual(int(example.surface.count.numpy()[0]), count)
            self.assertIsNot(example._render_indices, indices)
            np.testing.assert_array_equal(example._render_indices.numpy(), np.arange(3 * example.skin.capacity))
            self.assertEqual(example.skin.points.shape[0], 3 * example.skin.capacity)
            # The skin of the grown surface is the skin of a surface that had the room from the start: the same
            # points, in the order in which the cutter of each example published its triangles.
            drawn = [_kept(both.skin.update_surface(both.state_0.particle_q)) for both in (example, roomy)]
            grown, reference = drawn[0][: 3 * count], drawn[1][: 3 * count]
            apart = np.abs(grown[:, None] - reference[None]).max(axis=2)
            self.assertLess(apart.min(axis=1).max(), 1.0e-6)
            self.assertLess(apart.min(axis=0).max(), 1.0e-6)
            self.assertFalse(drawn[0][3 * count :].any())
            example.step()
            example.render()
            # A second cut is drawn from an index buffer that lists every reserved triangle.
            height = float(example.state_0.particle_q.numpy()[: len(example.reference_positions), 2].mean())
            self.assertTrue(example.cut(_horizontal_blade(height + 0.003)), example.cut_error)
            self.assertGreaterEqual(example.skin.capacity, example._surface_count)
            np.testing.assert_array_equal(example._render_indices.numpy(), np.arange(3 * example.skin.capacity))
            example.step()
            example.render()
            example.test_final()

    def test_reset_starts_anew_with_a_new_solver(self):
        with _cube_example() as example:
            start = _kept(example.state_0.particle_q)
            self.assertTrue(example.cut(_vertical_blade()), example.cut_error)
            for _ in range(2):
                example.step()
            solver = example.solver
            example.reset()
            self.assertIsNot(example.solver, solver)
            self.assertEqual((example.cut_revision, example.fragment_count), (0, len(example.reference_elements)))
            self.assertEqual(example.dropped_pairs, (0, 0))
            np.testing.assert_array_equal(example.state_0.particle_q.numpy(), start)
            self.assertFalse(example.state_0.particle_qd.numpy().any())
            example.step()
            example.test_final()


@unittest.skipUnless(ON_CUDA, "the scripted Baymax scenarios take seconds per frame on the CPU")
class TestNeuralCutScenarios(unittest.TestCase):
    def check_run(self, example, start_mass, start_centre, idle_rows):
        """What every scenario asks of the body at its end."""
        example.test_final()
        mass = example.model.cut_physical_mass.numpy().astype(np.float64)
        np.testing.assert_allclose(mass.sum(), start_mass, rtol=3e-6)
        active = _active(example)
        q, qd = example.state_0.particle_q.numpy(), example.state_0.particle_qd.numpy()
        np.testing.assert_array_equal(q[~active], idle_rows[~active])
        self.assertFalse(qd[~active].any())
        # No force acts along the floor. Measured in nine runs of the benchmark scenario: at most 1.8e-6 m.
        self.assertLess(np.abs(_centre_of_mass(example) - start_centre)[:2].max(), 2.0e-5)
        self.assertEqual(example.dropped_pairs, (0, 0))

    def apply_stroke(self, example, blade):
        """Apply a scripted stroke: True when it was accepted and solver, graph and surface were replaced.

        A blade that meets no material and a stroke that the cutter refuses on the moving body both return
        False, and the example then goes on with the objects it had.
        """
        physics, revision = _physics(example), example.cut_revision
        if example.cut(blade):
            self.assertEqual(example.cut_revision, revision + 1)
            for old, new in zip(physics, _physics(example), strict=True):
                self.assertIsNot(new, old)
            return True
        self.assertEqual(example.cut_revision, revision)
        self.assertEqual(_physics(example), physics)
        return False

    def test_the_benchmark_scenario_runs_to_the_end(self):
        benchmark = _load(REPOSITORY / "tests/benchmark_cut.py")
        strokes = {
            30: benchmark._stroke(2, 0.3, (-0.12, -1.0), (0.12, 1.0)),
            90: benchmark._stroke(0, -0.3, (-1.0, -0.05), (1.0, 1.0)),
            150: benchmark._stroke(0, 0.3, (-1.0, -0.05), (1.0, 1.0)),
        }
        with _baymax_example() as example:
            idle_rows = _kept(example.state_0.particle_q)
            start_mass = float(example.model.cut_physical_mass.numpy().astype(np.float64).sum())
            start_centre = _centre_of_mass(example)
            accepted = 0
            physics = _physics(example)
            for frame in range(300):
                if frame in strokes:
                    self.assertEqual(_physics(example), physics)
                    accepted += self.apply_stroke(example, strokes[frame])
                    physics = _physics(example)
                example.step()
                if frame % 30 == 29:
                    example.test_final()
            self.assertEqual(_physics(example), physics)
            self.assertGreaterEqual(accepted, len(strokes) - 1)
            self.assertGreater(example.fragment_count, len(example.reference_elements))
            self.check_run(example, start_mass, start_centre, idle_rows)
            # The floor carries the body. Measured in five runs: the lowest surface point ends 0.6 to 1.3 mm
            # under the floor; with SolverFEM at its default budget it ends 34.5 mm under it.
            lowest = float(
                example.skin.update_surface(example.state_0.particle_q).numpy()[: 3 * example._surface_count, 2].min()
            )
            self.assertGreater(lowest, -0.010)
            self.assertGreater(_centre_of_mass(example)[2], 0.05)

    @staticmethod
    def _first_frame_that_differs(arguments, frames):
        """Step two examples built alike in turn; the first frame after which their states differ, or ``None``."""
        with _baymax_example(*arguments) as first, _baymax_example(*arguments) as second:
            for frame in range(frames):
                first.step()
                second.step()
                for ours, theirs in (
                    (first.state_0.particle_q, second.state_0.particle_q),
                    (first.state_0.particle_qd, second.state_0.particle_qd),
                ):
                    if ours.numpy().tobytes() != theirs.numpy().tobytes():
                        return frame + 1
        return None

    def test_two_examples_step_to_equal_bits_while_no_cut_is_made(self):
        # Node masses and floor pushes are sums that many threads add; they are whole numbers, exact in any order.
        # After an accepted cut the cutter lists its fragments in the order of its threads, and two examples
        # then differ: see docs/method.md.
        for arguments in ((), ("--no-self-collision",)):
            with self.subTest(arguments=arguments):
                self.assertIsNone(self._first_frame_that_differs(arguments, 60))
            gc.collect()

    def test_the_readme_scenario_runs_to_the_end(self):
        scenarios = _load(REPOSITORY / "tools/video_scenarios.py")
        name = "soft_baymax_neural"
        frames = json.loads((REPOSITORY / "docs/videos.json").read_text())[name]["frames"]
        # The last stroke of this example comes 15 frames before that of soft_baymax_cg: see cut_strokes.
        strokes = scenarios.cut_strokes(name)
        self.assertEqual(sorted(strokes), [30, 75, 120, 165, 210, 240])
        self.assertEqual(sorted(scenarios.cut_strokes("soft_baymax_cg")), [30, 75, 120, 165, 210, 255])
        with _baymax_example() as example:
            idle_rows = _kept(example.state_0.particle_q)
            start_mass = float(example.model.cut_physical_mass.numpy().astype(np.float64).sum())
            start_centre = _centre_of_mass(example)
            scenarios.configure(name, example)
            accepted = []
            for frame in range(frames):
                if frame in strokes:
                    blade = scenarios.finite_incision(*strokes[frame])
                    accepted.append(self.apply_stroke(example, blade))
                else:
                    # At frame 331 the scenario raises when two pieces share a node.
                    scenarios.before_frame(name, example, frame)
                example.step()
                example.render()
            # The scenario raises when a stroke is not accepted. Measured in 20 runs: all six were, and a node took
            # up to six of its eight copies.
            self.assertEqual(accepted, [True] * len(strokes))
            self.assertEqual(example.cut_revision, len(strokes))
            # Measured in those runs: 8 pieces after the fifth stroke, and 10 or 11 after the sixth.
            self.assertGreaterEqual(len(_pieces(example)), 9)
            self.assertTrue(example.connection_debug.connections.enabled)
            self.check_run(example, start_mass, start_centre, idle_rows)

    def test_a_dragged_hold_leaves_the_cut_off_arms_where_they_lie(self):
        benchmark = _load(REPOSITORY / "tests/benchmark_cut.py")
        with _baymax_example("--no-self-collision") as example:
            # The two strokes of the benchmark that cut off an arm each, on the body before its first frame.
            for coordinate in (-0.3, 0.3):
                blade = benchmark._stroke(0, coordinate, (-1.0, -0.05), (1.0, 1.0))
                self.assertTrue(example.cut(blade), example.cut_error)
            for _ in range(150):
                example.step()
            point = _grab_from_above(example, 0.0, 0.0)
            self.assertIsNotNone(point)
            (body,), arms = _held_and_free(example)
            self.assertEqual(len(arms), 2)
            start = _piece_motion(example, body)[0]
            example._move_pick(np.asarray(point) + np.float32((0.1, 0.0, 0.0)))
            frames = 120
            coasted = [_coasted(example, _piece_motion(example, arm), frames) for arm in arms]
            for _ in range(frames):
                example.step()
            self.assertEqual(int(example.solver.balance_gate.numpy()[0]), 0)
            # The balance of the free pieces knows the three pieces and that the body is held.
            labels, marked = example._free_balance.piece.numpy(), example._free_balance.held.numpy()
            piece_labels = [np.unique(labels[piece]) for piece in (body, *arms)]
            self.assertEqual([len(found) for found in piece_labels], [1, 1, 1])
            self.assertEqual(len({int(found[0]) for found in piece_labels}), 3)
            self.assertEqual([int(marked[found[0]]) for found in piece_labels], [1, 0, 0])
            # Measured in eight runs: the body ends 104.6 to 104.8 mm along x.
            moved = _piece_motion(example, body)[0] - start
            self.assertGreater(moved[0], 0.09)
            self.assertLess(moved[0], 0.12)
            for arm, expected in zip(arms, coasted, strict=True):
                # Measured in eight runs: each arm ends within 0.006 mm of where its own momentum along the floor
                # takes it, 0.007 mm from where it lay. Without the balance of the free pieces the arms followed
                # the body 84 to 90 mm.
                self.assertLess(np.abs(_piece_motion(example, arm)[0] - expected)[:2].max(), 2.0e-4)
            example.test_final()

    def test_a_hold_asked_under_the_floor_presses_the_body_and_does_not_throw_it(self):
        with _baymax_example() as example:
            holds = example.holds
            mass = float(example.model.cut_physical_mass.numpy().astype(np.float64).sum())
            limit = mass * (example.args.gravity + neural.HOLD_ACCELERATION)
            self.assertAlmostEqual(holds.maximum_force, limit, delta=1.0e-5 * limit)
            reach = holds.maximum_force / holds.stiffness
            for _ in range(90):
                example.step()
            point = _grab_from_above(example, 0.0, 0.0)
            self.assertIsNotNone(point)
            # One metre under the floor, straight below the grip on the head: the body cannot follow.
            example._move_pick(np.array((point[0], point[1], -1.0), dtype=np.float32))
            for frame in range(120):
                example.step()
                if frame % 10 == 9:
                    grip = holds.grip_position(example.state_0.particle_q)
                    # Measured in 20 runs at these readings, every tenth frame: the spring is stretched by at
                    # most 1.08 of the reach of the force limit, the largest det F is 2.05, the residual at most
                    # 0.39 N and the lowest point at most 1.0 mm under the floor. In the frames between, the
                    # lowest point went up to 3.3 mm under it (18 runs read at every frame). Without the limit
                    # and without self-contact, in two runs: det F up to 114, residuals up to 75 N and the
                    # lowest point up to 116 mm under the floor.
                    self.assertLess(float(np.linalg.norm(holds.driven.numpy()[0] - grip)), 1.5 * reach)
                    self.assertLess(_volume_ratios(example).max(), 4.0)
                    self.assertLess(example.solver.residual(), 2.0)
                    self.assertGreater(min(_lowest_points(example)), -3.0e-3)
            example.test_final()

            example._cancel_pick()
            for _ in range(90):
                example.step()
            # Measured in 20 runs, 90 frames after the release: det F from 0.687 to 1.07, a residual of at most
            # 1e-4 N, the lowest point 0.23 mm under the floor and the centre of mass 0.13 m above it. Without
            # the limit and without self-contact one run of two threw the body 23 m up.
            # Known defect, CUDA: no step is checked against the objective, and a tetrahedron that the press
            # crushed can stay crushed. Without self-contact it was still at det F 4.8e-5 to 0.24 here in 6 of
            # 41 runs, and the first bound failed; in the 20 runs with self-contact it was not.
            ratios = _volume_ratios(example)
            self.assertGreater(ratios.min(), 0.5)
            self.assertLess(ratios.max(), 1.3)
            self.assertLess(example.solver.residual(), 0.01)
            self.assertGreater(min(_lowest_points(example)), -1.0e-3)
            self.assertLess(abs(_centre_of_mass(example)[2] - 0.13), 0.03)
            example.test_final()

    def test_the_benchmark_reports_either_solver(self):
        benchmark = _load(REPOSITORY / "tests/benchmark_cut.py")
        common = (
            "solver",
            "substeps",
            "solver_iterations",
            "cuts_at_start",
            "topology_epochs",
            "normal_frame_ms",
            "cuts",
            "samples",
        )
        matrix_keys = ("cg_iterations", "streaming_topology", "initial_matrix")
        fragments = {}
        for solver, budget in (("cg", (4, 30)), ("neural", (2, 5))):
            with self.subTest(solver), tempfile.TemporaryDirectory() as folder:
                output = Path(folder) / "report.json"
                arguments = [
                    "--solver",
                    solver,
                    "--frames",
                    "31",
                    "--warmup",
                    "2",
                    "--cuts_at_start",
                    "--interpenetration",
                ]
                with wp.ScopedDevice(DEVICE):
                    benchmark.main([*arguments, "--output", str(output)])
                report = json.loads(output.read_text())
                self.assertEqual(report["failure"], "")
                for key in common:
                    self.assertIn(key, report)
                self.assertEqual((report["solver"], report["substeps"], report["solver_iterations"]), (solver, *budget))
                self.assertEqual([key in report for key in matrix_keys], [solver == "cg"] * 3)
                # Three strokes before the first frame, each accepted.
                self.assertEqual(
                    [(cut["frame"], cut["accepted"], cut["revision"]) for cut in report["cuts"]],
                    [(0, True, 1), (0, True, 2), (0, True, 3)],
                )
                fragments[solver] = [cut["fragments"] for cut in report["cuts"]]
                self.assertEqual(fragments[solver], sorted(set(fragments[solver])))
                self.assertEqual(["matrix" in cut for cut in report["cuts"]], [solver == "cg"] * 3)
                self.assertEqual(report["physics_graph_reused"], solver == "cg")
                self.assertEqual([sample["frame"] for sample in report["samples"]], [0, 30])
                for sample in report["samples"]:
                    self.assertEqual("residual" in sample, solver == "neural")
                    self.assertEqual("contact_rows" in sample, solver == "cg")
                    self.assertAlmostEqual(sample["mass"], 7.51521, places=4)
                    self.assertEqual(len(sample["centre_of_mass"]), 3)
                    classes = sample["J_by_fraction"]
                    self.assertEqual(list(classes), ["below_0.01", "0.01_to_0.5", "above_0.5"])
                    self.assertEqual(sum(entry["count"] for entry in classes.values()), fragments[solver][-1])
                    self.assertEqual(min(entry["min_J"] for entry in classes.values()), sample["min_J"])
                    self.assertGreater(sample["min_J"], 0.0)
                    measured = sample["interpenetration"]
                    self.assertEqual((measured["fragments"], measured["pieces"]), (fragments[solver][-1], 3))
                    self.assertAlmostEqual(measured["floor"]["lowest_surface_point_mm"], 1.0e3 * sample["min_z"], 3)
                    self.assertFalse(measured["piercing"]["buffer_overflow"])
                # One frame after the cuts no surface vertex is 1 mm inside other material. Measured: none
                # deeper than 0.001 mm with SolverFEM, the deepest at 0.36 mm with the neural solver.
                first = report["samples"][0]["interpenetration"]
                self.assertEqual(first["material"]["vertices_deeper_than_1_mm"], 0)
        # The strokes meet the same undeformed body with either solver.
        self.assertEqual(fragments["cg"], fragments["neural"])


if __name__ == "__main__":
    unittest.main()
