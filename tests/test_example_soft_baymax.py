# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""The uncut Baymax of soft_baymax_neural and of soft_baymax_cg falls, lands and rests, and the mouse lifts it.

``--cutter_mode none`` leaves the cutting tools and their reserve of memory out and changes no step, and
``--train-steps`` of soft_baymax_neural trains the weights of ``--weights`` further.

No window is opened. A stand-in for the viewer's window keeps the handlers that the tools push on it, and the
tests send them the events that pyglet would dispatch. The camera is orthographic and looks along +y: the window
pixel (x, y) sees the world point (x / 1000 - 0.5, ., y / 1000) [m].
"""

import math
import os
import runpy
import sys
import tempfile
import types
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

import newton
import numpy as np
import warp as wp
from newton._src.viewer.gl.opengl import RendererGL
from newton.viewer import ViewerNull

from newton_solver_fem import load_weights, save_weights, tetrahedral_block
from newton_solver_fem._src.solvers.neural_soft_optimizer.training.training import initial_weights
from newton_solver_fem.examples import _soft_baymax
from newton_solver_fem.examples import example_soft_baymax_cg as cg
from newton_solver_fem.examples import example_soft_baymax_neural as neural
from newton_solver_fem.examples._screen_sphere_cut import project_sphere_marker

_REFERENCE = runpy.run_path(str(Path(__file__).with_name("neural_soft_reference.py")))
VARIANT, needs_torch = _REFERENCE["VARIANT"], _REFERENCE["needs_torch"]

DEVICE = os.environ.get("NEWTON_TEST_DEVICE", "cpu")
ON_CUDA = wp.get_device(DEVICE).is_cuda
ACTIVE = int(newton.ParticleFlags.ACTIVE)

# The codes of pyglet for the mouse buttons and the Esc key, and what a handler returns for a consumed event.
# The tools read them from pyglet when the viewer has a window; this stands in for it, so that building the
# tools loads no window system.
LEFT, MIDDLE, RIGHT, ESCAPE = 1, 2, 4, 65307
PYGLET = types.SimpleNamespace(
    window=types.SimpleNamespace(
        mouse=types.SimpleNamespace(LEFT=LEFT, MIDDLE=MIDDLE, RIGHT=RIGHT),
        key=types.SimpleNamespace(ESCAPE=ESCAPE),
    ),
    event=types.SimpleNamespace(EVENT_HANDLED=True),
)

# Frames of free fall, frames after which the dropped body has to lie at rest, and frames for which a lifted body
# hangs and a released one falls before each is checked.
FALL_FRAMES = 3
REST_FRAMES = 240
HANG_FRAMES = 150
# Speed [m/s] below which every vertex has to stay during the last second of a run to rest, and the height [m]
# of the lying body. Measured on cuda:0: the last frame with a faster vertex is 91 with the neural solver and
# 107 with SolverFEM, and the body lies 0.3105 m and 0.3180 m high (0.6325 m when upright).
REST_SPEED = 0.1
LYING_HEIGHT = (0.295, 0.326)
# The rectangle of the window that shows the scene, as the viewer docks it between its panels: left, bottom,
# width and height [px]. The camera counts its pixels from the bottom left of this rectangle.
SCENE = (100, 50, 800, 900)


class Window:
    """What the tools read of a window: its size [px] and the handlers pushed on it, dispatched as pyglet does."""

    def __init__(self):
        self.pushed = []

    def get_size(self):
        return (1000, 1000)

    get_framebuffer_size = get_size

    def push_handlers(self, **handlers):
        self.pushed.append(handlers)

    def dispatch(self, event, *arguments):
        """Send ``event`` to the handlers from the last pushed on; return what the one that consumed it returned."""
        for handlers in reversed(self.pushed):
            if event in handlers and (result := handlers[event](*arguments)):
                return result
        return None


class Camera:
    """An orthographic camera 2 m in front of the body, with the ray and matrix conventions of the viewer's."""

    near, far = 0.01, 100.0

    def get_world_ray(self, x, y):
        return np.array((1.0e-3 * (x + SCENE[0]) - 0.5, -2.0, 1.0e-3 * (y + SCENE[1]))), np.array((0.0, 1.0, 0.0))

    def get_front(self):
        return (0.0, 1.0, 0.0)

    def get_view_matrix(self):
        # The world point (x, y, z) is (x, z, -(y + 2)) for the camera, which looks along its own -z.
        return np.array(((1.0, 0, 0, 0), (0, 0, 1.0, 0), (0, -1.0, 0, -2.0), (0, 0, 0, 1.0))).flatten(order="F")

    def get_projection_matrix(self):
        # The pixel (x, y) of the scene's rectangle is the clip point (2 x / width - 1, 2 y / height - 1).
        left, bottom, width, height = SCENE
        x, y = (1000.0 - 2.0 * left) / width - 1.0, -2.0 * bottom / height - 1.0
        rows = ((2000.0 / width, 0, 0, x), (0, 2000.0 / height, 0, y), (0, 0, 0, 0), (0, 0, 0, 1.0))
        return np.array(rows).flatten(order="F")


class Viewer(ViewerNull):
    """A viewer that draws nothing and has what the tools read of the OpenGL viewer."""

    def __init__(self):
        super().__init__()
        # Made after Newton's renderer: a name that the tools read and Newton no longer has fails here.
        self.renderer = mock.NonCallableMock(spec=RendererGL, window=Window())
        self.renderer._get_scene_viewport.return_value = SCENE
        self.camera = Camera()
        self.ui_callbacks = []

    def register_ui_callback(self, callback, position="side"):
        self.ui_callbacks.append((callback, position))


class Panel:
    """Collects the lines and the selections that an example writes to its side panel; no control is used."""

    def __init__(self):
        self.lines, self.combos = [], []

    def text(self, line):
        self.lines.append(line)

    text_wrapped = text

    def button(self, label):
        return False

    def combo(self, label, index, items):
        self.combos.append(label)
        return False, index

    def checkbox(self, label, value):
        return False, value


@contextmanager
def soft_baymax(module, *arguments, window=False, weights=None):
    """Yield the example of ``module`` for ``arguments`` on the test device, with the stand-in window if asked.

    The body is let go when the block ends: a name of the test that still refers to the example or to one of its
    tools then holds the rest of it, and not its gigabytes.
    """
    args = module.Example.create_parser().parse_args(arguments)
    with wp.ScopedDevice(DEVICE):
        viewer = Viewer() if window else ViewerNull()
        try:
            with mock.patch.dict(sys.modules, {"pyglet": PYGLET}):
                example = module.Example(viewer, args) if weights is None else module.Example(viewer, args, weights)
                try:
                    yield example
                finally:
                    example._release_body()
        finally:
            viewer.close()


def body(example):
    """Positions [m] and velocities [m/s] of the active particles and their masses [kg], in float64."""
    active = (example.model.particle_flags.numpy() & ACTIVE) != 0
    q, qd = (
        array.numpy()[active].astype(np.float64) for array in (example.state_0.particle_q, example.state_0.particle_qd)
    )
    return q, qd, example.model.cut_physical_mass.numpy()[active].astype(np.float64)


def centre_of_mass(example):
    q, _, mass = body(example)
    return mass @ q / mass.sum()


def pixel(point):
    """The window pixel at which the camera sees the world ``point`` [m]."""
    return 1.0e3 * (point[0] + 0.5), 1.0e3 * point[2]


def state_bits(example):
    """The bits of the positions and of the velocities of every particle."""
    return [array.numpy().view(np.uint32) for array in (example.state_0.particle_q, example.state_0.particle_qd)]


def lowest_while_landing(example, frames):
    """Step ``frames`` frames with the final check after each; return the lowest height [m] a vertex reached."""
    lowest = math.inf
    for _ in range(frames):
        example.step()
        example.test_final()
        lowest = min(lowest, float(body(example)[0][:, 2].min()))
    return lowest


class TestSoftBaymaxDrop(unittest.TestCase):
    def check_free_fall(self, module, *arguments, tolerance, sideways):
        """Drop the body for ``FALL_FRAMES``: its centre of mass falls as backward Euler with mass damping does."""
        with soft_baymax(module, *arguments) as example:
            args, start = example.args, centre_of_mass(example)
            for _ in range(FALL_FRAMES):
                example.step()
            # Backward Euler of a body in free fall with mass damping c: v' = exp(-c h) v + h g, x' = x + h v'.
            velocity = drop = 0.0
            for _ in range(FALL_FRAMES * args.substeps):
                velocity = math.exp(-args.linear_damping * example.sim_dt) * velocity + example.sim_dt * args.gravity
                drop += example.sim_dt * velocity
            fallen = start - centre_of_mass(example)
            self.assertAlmostEqual(fallen[2], drop, delta=tolerance)
            self.assertLess(float(np.hypot(*fallen[:2])), sideways)

    def test_the_learned_optimizer_falls_as_backward_euler_without_and_with_self_contact(self):
        # Measured on cuda:0 and on the CPU: 0.17 mm from the 13.4 mm of backward Euler, and 4e-9 m sideways.
        self.check_free_fall(neural, tolerance=4.0e-4, sideways=1.0e-7)
        self.check_free_fall(neural, "--no-self-collision", tolerance=4.0e-4, sideways=1.0e-7)
        budget = ("--substeps", "4", "--solver_iterations", "20")
        self.check_free_fall(neural, "--self-collision", *budget, tolerance=4.0e-4, sideways=1.0e-7)

    def test_solverfem_falls_as_backward_euler_at_even_and_odd_substeps(self):
        # Measured: 0.005 mm from the 12.3 mm of backward Euler at four substeps, and 5e-7 m sideways. An odd
        # number of substeps ends in the second state, which is then copied to the first.
        self.check_free_fall(cg, tolerance=5.0e-5, sideways=5.0e-6)
        self.check_free_fall(cg, "--substeps", "3", tolerance=5.0e-5, sideways=5.0e-6)

    def test_the_options_of_the_scene_reach_the_model_of_either_example(self):
        options = ("--young_modulus", "5000", "--density", "400", "--gravity", "1.62", "--drop_height", "0.5")
        for module in (neural, cg):
            with self.subTest(module.Example.SOLVER), soft_baymax(module, "--cutter_mode", "none", *options) as example:
                q, _, mass = body(example)
                # Twice the 7.5152 kg of the default density, 0.5 m above the floor.
                self.assertAlmostEqual(float(mass.sum()), 15.0304, delta=1.0e-3)
                self.assertAlmostEqual(float(q[:, 2].min()), 0.5, delta=1.0e-6)
                # mu = E / (2 (1 + nu)) and lambda = E nu / ((1 + nu) (1 - 2 nu)) [Pa] with nu = 0.3.
                materials = example.model.tet_materials.numpy()[: example.fragment_count]
                np.testing.assert_allclose(materials[:, 0], 5000.0 / 2.6, rtol=1e-6)
                np.testing.assert_allclose(materials[:, 1], 1500.0 / 0.52, rtol=1e-6)
                # Two entries: that of world 0 and that of the particles, which are of no world.
                np.testing.assert_allclose(example.model.gravity.numpy(), [(0.0, 0.0, -1.62)] * 2, rtol=1e-6)
                # A hold of the learned optimizer pulls with at most the weight of the body plus its mass times
                # 9.81 m/s^2 [N]; a hold of SolverFEM has no limit.
                limit = 15.0304 * (1.62 + 9.81) if module is neural else math.inf
                self.assertAlmostEqual(example.holds.maximum_force, limit, delta=0.02)
        # A softer floor lets the landing body of SolverFEM sink deeper. Measured: 0.129 m at 1e5 N/m^3, and
        # 0.074 m at the default.
        with soft_baymax(cg, "--cutter_mode", "none", "--ground_stiffness", "1e5") as example:
            lowest = lowest_while_landing(example, 30)
            self.assertTrue(-0.14 < lowest < -0.115, lowest)

    def check_rest(self, module, floor):
        """Run to rest: the body lies still for the last second, on the floor, where it fell and whole."""
        with soft_baymax(module) as example:
            start = centre_of_mass(example)
            fastest = []
            for _ in range(REST_FRAMES):
                example.step()
                fastest.append(float(np.linalg.norm(body(example)[1], axis=1).max()))
            self.assertLess(max(fastest[-60:]), REST_SPEED)
            q = body(example)[0]
            lowest = float(q[:, 2].min())
            self.assertTrue(floor[0] < lowest < floor[1], lowest)
            self.assertTrue(LYING_HEIGHT[0] < float(q[:, 2].max()) - lowest < LYING_HEIGHT[1])
            # The floor has no friction and gravity is vertical: nothing pushes the body sideways. Measured:
            # 0.003 mm with the learned optimizer, which balances its momentum along the floor, 0.014 mm with
            # SolverFEM.
            self.assertLess(float(np.hypot(*(centre_of_mass(example) - start)[:2])), 1.0e-4)
            example.test_final()

    @unittest.skipUnless(ON_CUDA, "On the CPU a frame of the learned optimizer takes more than a second.")
    def test_the_learned_optimizer_lands_and_comes_to_rest_where_it_fell(self):
        # Measured: the lowest vertex ends 0.23 mm under the penalty floor.
        self.check_rest(neural, floor=(-0.002, 0.002))

    def test_solverfem_lands_and_comes_to_rest_where_it_fell(self):
        # Measured: at its default budget SolverFEM lets the body sink 32.3 mm into the penalty floor.
        self.check_rest(cg, floor=(-0.04, 0.0))


class TestSoftBaymaxFinalCheck(unittest.TestCase):
    def test_the_final_check_refuses_a_body_under_the_floor_and_a_body_that_left_the_scene(self):
        for module in (neural, cg):
            with self.subTest(module.Example.SOLVER), soft_baymax(module, "--cutter_mode", "none") as example:
                example.test_final()
                q = example.state_0.particle_q
                start = q.numpy().copy()
                # The body starts 0.2 m above the floor: moved down by 0.49 m it is 0.29 m under it, which the
                # check accepts, and moved down by 0.51 m it is 0.31 m under it.
                q.assign(start - np.float32((0.0, 0.0, 0.49)))
                example.test_final()
                q.assign(start - np.float32((0.0, 0.0, 0.51)))
                with self.assertRaisesRegex(AssertionError, "under the floor"):
                    example.test_final()
                # One vertex of the surface out of the scene is enough: the top of the head, moved sideways.
                moved = start.copy()
                moved[np.argmax(start[:, 2])] += (_soft_baymax.SCENE_RADIUS, 0.0, 0.0)
                q.assign(moved)
                with self.assertRaisesRegex(AssertionError, "left the scene"):
                    example.test_final()
            # A floor without stiffness carries nothing, and a body under it is where it has to be.
            with soft_baymax(module, "--cutter_mode", "none", "--ground_stiffness", "0") as example:
                q = example.state_0.particle_q
                q.assign(q.numpy() - np.float32((0.0, 0.0, 0.51)))
                example.test_final()

    def test_solverfem_lands_within_the_floor_depth_of_the_final_check_at_one_substep(self):
        # One substep is the smallest budget. Measured: the surface sinks 0.249 m into the penalty floor.
        with soft_baymax(cg, "--cutter_mode", "none", "--substeps", "1") as example:
            self.assertLess(lowest_while_landing(example, 45), -0.2)


class TestSoftBaymaxMouse(unittest.TestCase):
    def test_the_mouse_grabs_drags_cancels_holds_and_releases(self):
        for module in (neural, cg):
            with self.subTest(module.Example.SOLVER), soft_baymax(module, window=True) as example:
                window, tool, holds = example.viewer.renderer.window, example.screen_pick, example.holds
                graph, stepper = example.graph, example.solver
                # A press on the sky is consumed, so that the viewer's own picking stays off, and grabs nothing.
                self.assertTrue(window.dispatch("on_mouse_press", 105.0, 945.0, RIGHT, 0))
                self.assertEqual((tool.active, holds.count), (False, 0))

                # A press on the belly grabs the surface where the ray of the pixel meets it.
                belly = pixel(centre_of_mass(example))
                self.assertTrue(window.dispatch("on_mouse_press", *belly, RIGHT, 0))
                self.assertEqual((tool.active, holds.count, holds.active), (True, 1, 0))
                hit = tool.target.copy()
                np.testing.assert_allclose(pixel(hit), belly, atol=1.0e-3)
                self.assertLess(hit[1], centre_of_mass(example)[1])
                np.testing.assert_allclose(holds.requested.numpy()[0], hit, atol=1.0e-6)

                # A drag moves the request in the plane through the grabbed point that faces the camera. The
                # target that the springs pull to waits for the substeps to move it.
                self.assertTrue(
                    window.dispatch("on_mouse_drag", belly[0] + 40.0, belly[1] + 60.0, 40.0, 60.0, RIGHT, 0)
                )
                target = hit + (0.04, 0.0, 0.06)
                np.testing.assert_allclose(tool.target, target, atol=1.0e-9)
                np.testing.assert_allclose(holds.requested.numpy()[0], target, atol=1.0e-6)
                np.testing.assert_allclose(holds.driven.numpy()[0], hit, atol=1.0e-6)

                # Esc cancels the grab and leaves no marker.
                self.assertTrue(window.dispatch("on_key_press", ESCAPE, 0))
                self.assertEqual((tool.active, holds.count, len(tool.pins)), (False, 0, 0))

                # A release leaves a hold at a marker, and Clear holds releases it with its marker.
                self.assertTrue(window.dispatch("on_mouse_press", *belly, RIGHT, 0))
                self.assertTrue(window.dispatch("on_mouse_release", belly[0] + 40.0, belly[1] + 60.0, RIGHT, 0))
                self.assertEqual((tool.active, holds.count, len(tool.pins)), (False, 1, 1))
                np.testing.assert_allclose(tool.pins[0], target, atol=1.0e-9)
                example.clear_holds()
                self.assertEqual((holds.count, len(tool.pins)), (0, 0))

                # A middle click on the marker of a hold releases that hold; the click is left to the camera.
                self.assertTrue(window.dispatch("on_mouse_press", *belly, RIGHT, 0))
                self.assertTrue(window.dispatch("on_mouse_release", *belly, RIGHT, 0))
                self.assertEqual((holds.count, len(tool.pins)), (1, 1))
                self.assertIsNone(window.dispatch("on_mouse_press", *belly, MIDDLE, 0))
                self.assertIsNone(window.dispatch("on_mouse_release", *belly, MIDDLE, 0))
                self.assertEqual((holds.count, len(tool.pins)), (0, 0))
                self.assertFalse(holds.enabled.numpy().any())

                # A button that goes up outside the window, on any of its four sides, cancels the grab.
                for outside in ((belly[0], 1010.0), (belly[0], -10.0), (1010.0, belly[1]), (-10.0, belly[1])):
                    self.assertTrue(window.dispatch("on_mouse_press", *belly, RIGHT, 0))
                    self.assertTrue(window.dispatch("on_mouse_release", *outside, RIGHT, 0))
                    self.assertEqual((tool.active, holds.count, len(tool.pins)), (False, 0, 0))

                # Sixteen holds can be placed; a seventeenth press grabs nothing.
                for count in range(1, 17):
                    self.assertTrue(window.dispatch("on_mouse_press", *belly, RIGHT, 0))
                    self.assertTrue(window.dispatch("on_mouse_release", *belly, RIGHT, 0))
                    self.assertEqual((holds.count, len(tool.pins)), (count, count))
                self.assertTrue(window.dispatch("on_mouse_press", *belly, RIGHT, 0))
                self.assertEqual((tool.active, holds.count, len(tool.pins)), (False, 16, 16))
                panel = Panel()
                example.gui(panel)
                self.assertIn("Holds: 16/16", panel.lines)
                example.clear_holds()
                self.assertEqual((holds.count, len(tool.pins)), (0, 0))

                # No event built or recorded anything anew, or touched the state.
                self.assertIs(example.graph, graph)
                self.assertIs(example.solver, stepper)
                self.assertFalse(example.state_0.particle_qd.numpy().any())

    def check_lift(self, module, tolerance, floor):
        """Lift the body 0.15 m by the belly, let it hang, release it: it hangs from the hold and then lands."""
        with soft_baymax(module, window=True) as example:
            window, tool, holds = example.viewer.renderer.window, example.screen_pick, example.holds
            belly = pixel(centre_of_mass(example))
            lifted = (belly[0], belly[1] + 150.0)
            self.assertTrue(window.dispatch("on_mouse_press", *belly, RIGHT, 0))
            target = tool.target + (0.0, 0.0, 0.15)
            self.assertTrue(window.dispatch("on_mouse_drag", *lifted, 0.0, 150.0, RIGHT, 0))
            # The target does not jump to the request: a frame takes it up by 1/60 s at the speed limit of the
            # holds, 16.7 mm, which the force limit of the learned optimizer does not shorten in the first frame.
            example.step()
            risen = float(holds.driven.numpy()[0][2]) - (target[2] - 0.15)
            self.assertAlmostEqual(risen, holds.maximum_speed / 60.0, delta=1.0e-5)
            for _ in range(HANG_FRAMES - 1):
                example.step()
            # The target has arrived at the request, and the grip hangs m g / k = 7.4 mm below it.
            np.testing.assert_allclose(holds.driven.numpy()[0], target, atol=1.0e-6)
            q, qd, mass = body(example)
            sag = float(mass.sum()) * example.args.gravity / holds.stiffness
            grip = holds.grip_position(example.state_0.particle_q, 0)
            np.testing.assert_allclose(grip, target - (0.0, 0.0, sag), atol=tolerance)
            # Dropped from 0.2 m, the body hangs with its feet 0.3 m above the floor.
            self.assertGreater(float(q[:, 2].min()), 0.25)
            self.assertLess(float(np.linalg.norm(qd, axis=1).max()), REST_SPEED)

            # The button goes up and leaves the hold at its marker; a middle click there lets the body fall.
            self.assertTrue(window.dispatch("on_mouse_release", *lifted, RIGHT, 0))
            self.assertEqual((holds.count, len(tool.pins)), (1, 1))
            marker = pixel(tool.pins[0])
            window.dispatch("on_mouse_press", *marker, MIDDLE, 0)
            window.dispatch("on_mouse_release", *marker, MIDDLE, 0)
            self.assertEqual((holds.count, len(tool.pins)), (0, 0))
            for _ in range(HANG_FRAMES):
                example.step()
            q, qd, _ = body(example)
            self.assertLess(float(np.linalg.norm(qd, axis=1).max()), REST_SPEED)
            self.assertTrue(floor[0] < float(q[:, 2].min()) < floor[1])
            self.assertLess(float(q[:, 2].max()) - float(q[:, 2].min()), LYING_HEIGHT[1])
            example.test_final()

    @unittest.skipUnless(ON_CUDA, "300 frames of the learned optimizer.")
    def test_the_mouse_lifts_the_body_of_the_learned_optimizer(self):
        # Measured: the hanging body still swings, and its grip is within 1.2 mm of its place at rest.
        self.check_lift(neural, tolerance=2.5e-3, floor=(-0.002, 0.002))

    @unittest.skipUnless(ON_CUDA, "300 frames of the Baymax.")
    def test_the_mouse_lifts_the_body_of_solverfem(self):
        # Measured: the grip is within 0.03 mm of its place at rest.
        self.check_lift(cg, tolerance=2.0e-4, floor=(-0.04, 0.0))

    def test_a_hold_catches_the_falling_body_of_the_learned_optimizer_on_any_device(self):
        with soft_baymax(neural, window=True) as example:
            window, holds = example.viewer.renderer.window, example.holds
            start = centre_of_mass(example)
            self.assertTrue(window.dispatch("on_mouse_press", *pixel(start), RIGHT, 0))
            hit = example.screen_pick.target.copy()
            for _ in range(FALL_FRAMES):
                example.step()
            # The solver balances no momentum while the hold exists.
            self.assertEqual(int(example.solver.balance_gate.numpy()[0]), 0)
            # Free, the centre of mass falls 13.4 mm in three frames. Held, it fell 12.1 mm, and the grip was
            # 2.41 mm below the grabbed point, where the target has stayed, and 0.24 mm beside it; measured on
            # cuda:0 and on the CPU.
            grip = holds.grip_position(example.state_0.particle_q, 0)
            self.assertLess(float(np.hypot(*(grip - hit)[:2])), 5.0e-4)
            self.assertTrue(0.0015 < hit[2] - grip[2] < 0.0035)
            self.assertLess(float((start - centre_of_mass(example))[2]), 0.0128)
            np.testing.assert_allclose(holds.driven.numpy()[0], hit, atol=1.0e-6)
            self.assertTrue(window.dispatch("on_key_press", ESCAPE, 0))
            example.step()
            self.assertEqual((holds.count, int(example.solver.balance_gate.numpy()[0])), (0, 1))

    @unittest.skipUnless(ON_CUDA, "390 frames of the Baymax.")
    def test_solverfem_survives_a_hold_asked_under_the_floor(self):
        # The holds of SolverFEM have no force limit. Measured: the request presses the surface 0.20 to 0.24 m
        # into the penalty floor, fragments down to the smallest volume that the guard allows (det F 0.005),
        # and the released body jumps. Not asserted: in one run of four the released body keeps such fragments
        # and lies 0.280 m high in place of 0.318 m, still moving at 0.09 m/s; and without the stretch clamp of
        # the solver the press and the release give the same figures.
        with soft_baymax(cg) as example:
            for _ in range(90):
                example.step()
            q = body(example)[0]
            hit = example._begin_pick(q[np.argmax(q[:, 2])] + (0.0, 0.0, 1.0), np.array((0.0, 0.0, -1.0)))
            example._move_pick(np.array((hit[0], hit[1], -1.0)))
            for _ in range(120):
                example.step()
            # Pressed more than 0.15 m under the floor, the body passes the final check: no fragment is inverted.
            self.assertLess(float(body(example)[0][:, 2].min()), -0.15)
            example.test_final()
            example._cancel_pick()
            for _ in range(180):
                example.step()
            # Let go, the body is back on the floor, where a lying body sinks 32 mm into it.
            self.assertGreater(float(body(example)[0][:, 2].min()), -0.06)
            example.test_final()

    def test_without_a_hold_the_learned_optimizer_keeps_the_bits_of_a_solver_without_the_hold_term(self):
        solver_class = neural.SolverNeuralSoftOptimizer
        with mock.patch.object(neural, "SolverNeuralSoftOptimizer", wraps=solver_class) as built:
            with soft_baymax(neural, window=True) as example:
                arguments = dict(built.call_args.kwargs)
                # The springs of the holds and the floor.
                terms = arguments.pop("gradient_terms")
                self.assertEqual(len(terms), 2)
                # The same solver without the term of the holds, stepped eagerly beside the example.
                state = example.model.state()
                state.assign(example.state_0)
                arguments["state"] = state
                reference = solver_class(*built.call_args.args, **arguments, gradient_terms=terms[1:])
                # A grab that Esc cancels before a frame leaves nothing behind.
                window = example.viewer.renderer.window
                self.assertTrue(window.dispatch("on_mouse_press", *pixel(centre_of_mass(example)), RIGHT, 0))
                self.assertEqual(example.holds.count, 1)
                self.assertTrue(window.dispatch("on_key_press", ESCAPE, 0))
                for frame in range(60 if ON_CUDA else 2):
                    example.step()
                    for _ in range(example.args.substeps):
                        reference.step(state, state, None, None, example.sim_dt)
                    for ours, theirs in zip(state_bits(example), (state.particle_q, state.particle_qd), strict=True):
                        np.testing.assert_array_equal(ours, theirs.numpy().view(np.uint32), f"frame {frame}")
                self.assertEqual(example.solver.residual(), reference.residual())

    @unittest.skipUnless(ON_CUDA, "480 frames of the learned optimizer.")
    def test_with_self_contact_a_hold_on_a_foot_of_the_falling_body_leaves_it_whole_and_at_rest(self):
        # The pointer stays where it grabbed a foot of the falling body, and Esc lets go after five seconds.
        # Measured: the body then comes to rest 0.304 m high. With --no-self-collision tetrahedra at the hold
        # stay nearly flat and the body keeps moving, 0.45 m high (docs/validation.md).
        with soft_baymax(neural, window=True) as example:
            window = example.viewer.renderer.window
            q = body(example)[0]
            feet = q[q[:, 2] < q[:, 2].min() + 0.05]
            foot = feet[feet[:, 0] > 0.0].mean(axis=0)
            self.assertTrue(window.dispatch("on_mouse_press", *pixel(foot), RIGHT, 0))
            self.assertEqual(example.holds.count, 1)
            for _ in range(300):
                example.step()
            self.assertTrue(window.dispatch("on_key_press", ESCAPE, 0))
            fastest = []
            for _ in range(180):
                example.step()
                fastest.append(float(np.linalg.norm(body(example)[1], axis=1).max()))
            self.assertLess(max(fastest[-60:]), REST_SPEED)
            q = body(example)[0]
            self.assertTrue(LYING_HEIGHT[0] < float(np.ptp(q[:, 2])) < LYING_HEIGHT[1], float(np.ptp(q[:, 2])))
            example.test_final()

    def test_the_grip_that_the_force_limit_reads_is_the_area_weighted_grip_of_a_patch_on_the_body(self):
        with soft_baymax(neural, window=True) as example:
            window, holds, q = example.viewer.renderer.window, example.holds, example.state_0.particle_q
            positions = q.numpy().astype(np.float64)
            self.assertTrue(window.dispatch("on_mouse_press", *pixel(centre_of_mass(example)), RIGHT, 0))
            hit = example.screen_pick.target.copy()
            enabled = holds.enabled.numpy()[:64] != 0
            self.assertGreater(int(enabled.sum()), 16)
            # At the press the grip is the grabbed point: the offsets are taken from it.
            np.testing.assert_allclose(holds.grip_position(q, 0), hit, atol=1.0e-6)
            # Stretched to twice its size about the grabbed point, the body takes every anchor twice as far from
            # that point, so the anchors no longer agree on where the grip is: it is their mean weighted by area.
            stretched = wp.array(hit + 2.0 * (positions - hit), dtype=wp.vec3, device=q.device)
            fractions = holds.fractions.numpy()[:64][enabled].astype(np.float64)
            offsets = holds.offsets.numpy()[:64][enabled].astype(np.float64)
            grip = hit + fractions @ offsets / fractions.sum()
            # The plain mean of the anchors is elsewhere, by far more than the tolerances below.
            self.assertGreater(float(np.linalg.norm(grip - hit - offsets.mean(axis=0))), 1.0e-4)
            np.testing.assert_allclose(holds.grip_position(stretched, 0), grip, atol=2.0e-6)
            direction = np.array([0.0, 0.6, 0.8])
            holds.move(grip + direction)
            # No frame is stepped, so the body stays and the target stops at the reach of the grip: the weight
            # of the body plus the force that accelerates it at HOLD_ACCELERATION, over the stiffness of a hold.
            for _ in range(120):
                holds.advance_targets(example.sim_dt, stretched)
            weight = float(body(example)[2].sum()) * example.args.gravity
            self.assertAlmostEqual(holds.maximum_force, 2.0 * weight, delta=1.0e-4 * weight)
            reach = holds.maximum_force / holds.stiffness
            np.testing.assert_allclose(holds.driven.numpy()[0], grip + reach * direction, atol=2.0e-6)

    def test_the_tools_leave_the_panel_its_clicks_drop_a_gesture_with_the_window_and_keep_their_sizes(self):
        with soft_baymax(cg, window=True) as example:
            window, viewer, holds = example.viewer.renderer.window, example.viewer, example.holds
            belly = pixel(centre_of_mass(example))
            # The weights that a pick returns place its point on its triangle.
            triangle, weights, point = example._pick(*example.screen_pick._ray(*belly))
            corners = example.skin.points.numpy()[3 * triangle : 3 * triangle + 3]
            np.testing.assert_allclose(weights @ corners, point, atol=1.0e-5)

            # While the panel has the pointer, no press reaches a tool.
            viewer.gui = types.SimpleNamespace(is_mouse_capturing=lambda: True)
            for button in (LEFT, RIGHT):
                self.assertIsNone(window.dispatch("on_mouse_press", *belly, button, 0))
            self.assertEqual((holds.count, example.screen_cylinder.consume()), (0, None))
            del viewer.gui

            # A resize of the window and the loss of its focus end a grab and a line that is being drawn.
            example.set_cutter_mode("line")
            for event in (("on_resize", 800, 600), ("on_deactivate",)):
                self.assertTrue(window.dispatch("on_mouse_press", *belly, RIGHT, 0))
                self.assertEqual(holds.count, 1)
                window.dispatch(*event)
                self.assertEqual((example.screen_pick.active, holds.count), (False, 0))
                self.assertTrue(window.dispatch("on_mouse_press", *belly, LEFT, 0))
                self.assertIsNotNone(example.screen_cut.start)
                window.dispatch(*event)
                self.assertIsNone(example.screen_cut.start)

            # A drag shorter than six pixels is a click and cuts nothing; six pixels are a stroke.
            for length, stroke in ((5.99, False), (6.0, True)):
                self.assertTrue(window.dispatch("on_mouse_press", 500.0, 500.0, LEFT, 0))
                self.assertTrue(window.dispatch("on_mouse_release", 500.0 + length, 500.0, LEFT, 0))
                self.assertEqual(example.screen_cut.pending, stroke)
            # The stroke lies under the pointer: the camera sees its near edge at the two pixels of the drag.
            edge = [pixel(corner) for corner in example.screen_cut.consume()[0, :2]]
            np.testing.assert_allclose(edge, ((500.0, 500.0), (506.0, 500.0)), atol=1.0e-6)

            # The sphere keeps its configured physical radius; only its outline is projected.
            example.set_cutter_mode("sphere")
            self.assertTrue(window.dispatch("on_mouse_press", *belly, LEFT, 0))
            sphere = example.screen_sphere
            self.assertEqual(sphere.radius, example.args.sphere_radius)
            _, radius = project_sphere_marker(viewer.camera, sphere.center, sphere.radius, SCENE[2:])
            self.assertAlmostEqual(2.0 * radius, 8.0, places=3)
            sphere.cancel()

            # Resize gestures only preview, even as the example processes tool input between drag events.
            for mode in ("sphere", "cylinder"):
                example.set_cutter_mode(mode)
                tool = getattr(example, f"screen_{mode}")
                original_radius = tool.radius
                with (
                    mock.patch.object(example, "cut_sphere") as cut_sphere,
                    mock.patch.object(example, "cut_cylinder_ray") as cut_cylinder,
                    mock.patch.object(example, "_next_sphere_boundary") as boundary,
                ):
                    self.assertTrue(window.dispatch("on_mouse_press", *belly, LEFT, 0))
                    center, direction = tool.center.copy(), tool.direction.copy()
                    self.assertTrue(window.dispatch("on_mouse_drag", belly[0] + 100, belly[1], 100, 0, LEFT, 0))
                    example._advance_sphere()
                    example._consume_cylinder()
                    # A right press cannot start a material grab during the resize.
                    window.dispatch("on_mouse_press", *belly, RIGHT, 0)
                    self.assertEqual(holds.count, 0)
                    cut_sphere.assert_not_called()
                    cut_cylinder.assert_not_called()
                    boundary.assert_not_called()
                    self.assertTrue(window.dispatch("on_mouse_release", belly[0] + 100, belly[1], LEFT, 0))
                    example._apply_tools()
                    example._apply_tools()
                    if mode == "sphere":
                        cut_sphere.assert_called_once()
                        start, end, final_radius = cut_sphere.call_args.args
                        np.testing.assert_array_equal(start, center)
                        np.testing.assert_array_equal(end, center)
                        cut_cylinder.assert_not_called()
                    else:
                        cut_cylinder.assert_called_once()
                        _, ray, final_radius = cut_cylinder.call_args.args
                        np.testing.assert_array_equal(ray, direction)
                        cut_sphere.assert_not_called()
                    self.assertAlmostEqual(final_radius, 2.0 * original_radius)
                self.assertAlmostEqual(tool.radius, 2.0 * original_radius)

            # The debug view draws a line for every anchor of a live hold: at the press from the anchor to itself.
            self.assertTrue(window.dispatch("on_mouse_press", *belly, RIGHT, 0))
            example.connection_debug.connections.enabled = True
            with mock.patch.object(viewer, "log_lines") as lines:
                example.render()
            starts, ends = next(call.args[1:3] for call in lines.call_args_list if call.args[0] == "cut_debug/holds")
            anchors = holds.enabled.numpy() != 0
            self.assertGreater(int(anchors.sum()), 16)
            np.testing.assert_allclose(starts.numpy()[anchors], ends.numpy()[anchors], atol=1.0e-5)
            self.assertLess(float(np.abs(starts.numpy()[anchors] - point).max()), 0.1)


class TestSoftBaymaxWithoutTools(unittest.TestCase):
    def test_with_a_tool_the_left_button_cuts_and_without_tools_it_stays_with_the_camera(self):
        blade = np.array(
            (
                ((-1.0, -1.0, 0.5), (1.0, -1.0, 0.5), (1.0, 1.0, 0.5)),
                ((-1.0, -1.0, 0.5), (1.0, 1.0, 0.5), (-1.0, 1.0, 0.5)),
            )
        )
        for module in (neural, cg):
            with self.subTest(module.Example.SOLVER):
                with soft_baymax(module, window=True) as example:
                    window, viewer = example.viewer.renderer.window, example.viewer
                    # The line tool, the pick tool, the sphere and the cylinder, each with its overlay.
                    self.assertEqual(len(window.pushed), 4)
                    self.assertEqual(len(viewer.ui_callbacks), 4)
                    # The spare fragments of the default: a quarter of the body, and the cylinder is prepared.
                    elements = len(example.reference_elements)
                    self.assertEqual(example.cutter.capacity, elements + (elements + 3) // 4)
                    panel = Panel()
                    example.gui(panel)
                    self.assertEqual(panel.combos, ["Cutter"])
                    # A left press previews the hole; only release submits it.
                    belly = pixel(centre_of_mass(example))
                    self.assertTrue(window.dispatch("on_mouse_press", *belly, LEFT, 0))
                    self.assertIsNone(example.screen_cylinder.consume())
                    self.assertTrue(window.dispatch("on_mouse_release", *belly, LEFT, 0))
                    self.assertIsNotNone(example.screen_cylinder.consume())
                with soft_baymax(module, "--cutter_mode", "none", window=True) as example:
                    window, viewer, tool = example.viewer.renderer.window, example.viewer, example.screen_pick
                    # The pick tool alone takes input and draws.
                    self.assertEqual(window.pushed, [{name: getattr(tool, name) for name in window.pushed[0]}])
                    self.assertEqual(viewer.ui_callbacks, [(tool.draw_overlay, "free")])
                    # No fragment is kept in reserve, and the panel offers no cutter.
                    self.assertEqual(example.cutter.capacity, elements)
                    panel = Panel()
                    example.gui(panel)
                    self.assertEqual(panel.combos, [])
                    self.assertIn("Holds: 0/16", panel.lines)
                    # The left button and Esc are left to the viewer, and the right button still grabs.
                    belly = pixel(centre_of_mass(example))
                    self.assertIsNone(window.dispatch("on_mouse_press", *belly, LEFT, 0))
                    self.assertIsNone(window.dispatch("on_key_press", ESCAPE, 0))
                    self.assertIsNone(example.screen_cylinder.consume())
                    self.assertTrue(window.dispatch("on_mouse_press", *belly, RIGHT, 0))
                    self.assertEqual(example.holds.count, 1)
                    # A cut that is asked for all the same finds no reserve and leaves the body as it is.
                    self.assertFalse(example.cut(blade))
                    self.assertTrue(example.cut_error.startswith("Cut rejected"))
                    self.assertEqual((example.cut_revision, example.fragment_count), (0, elements))

    def test_without_tools_the_learned_optimizer_steps_to_the_bits_of_a_body_whose_tools_are_never_used(self):
        with soft_baymax(neural) as tools, soft_baymax(neural, "--cutter_mode", "none") as none:
            for frame in range(60 if ON_CUDA else 2):
                tools.step()
                none.step()
                for ours, theirs in zip(state_bits(none), state_bits(tools), strict=True):
                    np.testing.assert_array_equal(ours, theirs, f"frame {frame}")

    def test_the_parser_of_each_example_takes_the_arguments_of_its_menu_questions(self):
        for module in (neural, cg):
            for question, if_yes, if_no in module.MENU_QUESTIONS:
                with self.subTest(module.Example.SOLVER, question=question):
                    module.Example.create_parser().parse_args([*if_yes, *if_no])


def small_block():
    """A block of 64 nodes, 0.3 m wide, in place of the Baymax: the trainer's episodes then take milliseconds."""
    return tetrahedral_block((3, 3, 3), (0.3, 0.3, 0.3))


class TestFurtherTraining(unittest.TestCase):
    def setUp(self):
        # The body that falls and the body of the training episodes are both what load_baymax returns.
        for module in (_soft_baymax, neural):
            patcher = mock.patch.object(module, "load_baymax", side_effect=small_block)
            patcher.start()
            self.addCleanup(patcher.stop)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def weights(self, *arguments):
        """The weights that ``network_weights`` returns for ``arguments`` on the test device, without its lines."""
        args = neural.Example.create_parser().parse_args(["--device", DEVICE, *arguments])
        with mock.patch("builtins.print"):
            return neural.network_weights(args)

    def assert_same_arrays(self, first, second):
        self.assertEqual(first.arrays.keys(), second.arrays.keys())
        for name, array in first.arrays.items():
            np.testing.assert_array_equal(array, second.arrays[name], name)

    def test_without_training_no_trainer_is_built_and_the_body_steps_with_the_weights_of_the_file(self):
        bundled = load_weights(neural.WEIGHTS)
        saved = self.folder / "saved.npz"
        with mock.patch.object(neural, "Trainer", side_effect=AssertionError("A trainer was built")):
            self.assert_same_arrays(self.weights(), bundled)
            # --save-weights then writes the weights that it loaded.
            self.assert_same_arrays(self.weights("--save-weights", str(saved)), bundled)
            self.assert_same_arrays(load_weights(saved), bundled)
            with soft_baymax(neural, "--train-steps", "0") as example:
                self.assert_same_arrays(example._weights, bundled)

    @needs_torch
    def test_a_few_steps_change_the_weights_and_the_written_file_gives_the_same_body(self):
        bundled = load_weights(neural.WEIGHTS)
        saved = self.folder / "trained.npz"
        trained = self.weights("--train-steps", "3", "--save-weights", str(saved))
        self.assertEqual(trained.declaration.stages, bundled.declaration.stages)
        self.assertTrue(all(np.isfinite(array).all() for array in trained.arrays.values()))
        self.assertTrue(any((array != bundled.arrays[name]).any() for name, array in trained.arrays.items()))
        self.assert_same_arrays(load_weights(saved), trained)
        # The body that runs after the training and the body that reads the written file take the same steps.
        with soft_baymax(neural, weights=trained) as after, soft_baymax(neural, "--weights", str(saved)) as read:
            for frame in range(3):
                after.step()
                read.step()
                for ours, theirs in zip(state_bits(read), state_bits(after), strict=True):
                    np.testing.assert_array_equal(ours, theirs, f"frame {frame}")

    @needs_torch
    def test_the_same_options_give_the_same_weights_and_another_scene_gives_others(self):
        first = self.weights("--train-steps", "3")
        self.assert_same_arrays(self.weights("--train-steps", "3"), first)
        softer = self.weights("--train-steps", "3", "--young_modulus", "10000")
        self.assertTrue(any((array != first.arrays[name]).any() for name, array in softer.arrays.items()))

    @needs_torch
    def test_weights_that_declare_another_network_are_trained_as_that_network(self):
        start = initial_weights(VARIANT, np.random.default_rng(0))
        save_weights(self.folder / "variant.npz", start)
        trained = self.weights("--weights", str(self.folder / "variant.npz"), "--train-steps", "3")
        self.assertEqual((trained.declaration.stages, trained.declaration.units), (VARIANT.stages, VARIANT.units))
        self.assertTrue(all(np.isfinite(array).all() for array in trained.arrays.values()))
        self.assertTrue(any((array != start.arrays[name]).any() for name, array in trained.arrays.items()))

    def test_values_that_cannot_be_trained_read_or_written_are_refused_before_any_training(self):
        missing = self.folder / "missing"
        damaged = self.folder / "damaged.npz"
        damaged.write_bytes(b"no archive")
        refused = (
            (("--train-steps", "-1"), ValueError, "must not be negative"),
            (("--train-steps", "3", "--substeps", "0"), ValueError, "must be positive"),
            (("--train-steps", "3", "--ground_stiffness", "0"), ValueError, "'floor_stiffness' must be positive"),
            (("--weights", str(missing / "weights.npz")), OSError, "weights.npz"),
            # A file that is no archive: load_weights passes NumPy's error on, whose message this does not pin.
            (("--weights", str(damaged)), ValueError, ""),
            (("--train-steps", "3", "--save-weights", str(missing / "trained.npz")), ValueError, "existing folder"),
        )
        with mock.patch.object(neural, "Trainer", side_effect=AssertionError("A trainer was built")):
            for arguments, error, message in refused:
                with self.subTest(arguments=arguments), self.assertRaisesRegex(error, message):
                    self.weights(*arguments)
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            neural.Example.create_parser().parse_args(["--train-steps", "many"])


if __name__ == "__main__":
    unittest.main()
