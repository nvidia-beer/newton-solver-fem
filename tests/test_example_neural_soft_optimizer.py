# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""The Baymax drop example falls as backward Euler prescribes, comes to rest with both solvers and checks its input."""

import contextlib
import dataclasses
import io
import math
import os
import re
import unittest
from unittest import mock

import numpy as np
import warp as wp
from newton.viewer import ViewerNull

from newton_solver_fem import area_lumped_stiffness, boundary_faces
from newton_solver_fem.examples import example_neural_soft_optimizer as example_module

DEVICE = os.environ.get("NEWTON_TEST_DEVICE", "cpu")
ON_CUDA = wp.get_device(DEVICE).is_cuda

# Frames after which the body of the default scene has to lie at rest. Measured on CUDA with the reference
# solver: every vertex is slower than 0.1 m/s from frame 108 on and the fastest moves at 0.001 m/s at frame 180.
REST_FRAMES = 180
# Frames over which the final check of the example asks for rest: one second, as docs/usage.md says. The tests
# count them themselves, so that another window in the example fails them. Measured on CUDA, the last frame
# with a vertex above 0.1 m/s is 107 with the reference solver and 91 with the neural solver at its defaults.
REST_SECOND = 60
# Velocities [m/s] along the floor that the rest tests give the lying body as a whole before one frame each,
# before they stop it. Measured on CUDA with either solver and with the reference solver on the CPU: the fastest
# vertex moves at 0.184 to 0.185 m/s after the first of these frames, at 0.138 to 0.140 m/s after the second
# and at no more than 0.007 m/s after any of the 60 frames that follow; the centre of mass is 3.1 to 3.2 mm
# from its start after the first frame and 0.8 mm after the second, of the 10 mm that the example allows.
PUSHES = (0.2, -0.15)
FREE_FALL_FRAMES = 3
# Bounds at the end of the free fall, per solver: the difference [m] between the drop of the centre of mass and
# backward Euler, and the horizontal distance [m] of the centre of mass from its start, which no force causes.
# Measured on CUDA and on the CPU: cg 0.005 mm and 0.0005 mm at four substeps, 0.007 mm and 0.001 mm at three;
# the neural solver 0.18 mm and 0.00001 mm at its default of two substeps of five iterations, and 0.001 mm and
# 0.00003 mm at four substeps of twenty. The sideways bound of the neural solver holds through its momentum
# balance alone: without it the two budgets drift 0.02 mm and 0.0002 mm.
FREE_FALL_TOLERANCE = {"cg": 5.0e-5, "neural": 4.0e-4}
SIDEWAYS_TOLERANCE = {"cg": 5.0e-6, "neural": 1.0e-7}
# Bounds of the residual [N] in the free fall. A linear step solves the fall but for rounding and the damping
# factor, so the residual of cg is small only if it is taken between the states before and after one substep.
RESIDUAL_BOUND = {"cg": 1.0e-3, "neural": math.inf}


@contextlib.contextmanager
def running_example(*arguments):
    """Yield the example built from command line ``arguments`` on the test device with a viewer that draws nothing."""
    args = example_module.Example.create_parser().parse_args(arguments)
    with wp.ScopedDevice(DEVICE):
        viewer = ViewerNull()
        try:
            yield example_module.Example(viewer, args)
        finally:
            viewer.close()


class Panel:
    """Collects the lines and the buttons that the example writes to its side panel; no button is pressed."""

    def __init__(self):
        self.lines, self.buttons = [], []

    def text(self, line):
        self.lines.append(line)

    text_wrapped = text

    def button(self, label):
        self.buttons.append(label)
        return False


def hold_lines():
    """Return the lines about the holds that follow the solver's lines: the help of the pick tool and the count."""
    panel = Panel()
    example_module.ScreenPickTool.gui(panel)
    return [*panel.lines, "Holds: 0/16"]


class TestNeuralSoftOptimizerExample(unittest.TestCase):
    def check_free_fall(self, solver, *arguments, budget=None):
        """Drop the body for a few frames with ``budget``, substeps and iterations, or the default of ``solver``."""
        substeps, iterations = budget or example_module.DEFAULT_BUDGETS[solver]
        with running_example("--solver", solver, *arguments) as example:
            model, args = example.model, example.args
            self.assertEqual((example.substeps, example.iterations), (substeps, iterations))
            self.assertAlmostEqual(example.sim_dt, 1.0 / (60.0 * substeps), places=15)
            self.assertEqual(example.graph is not None, ON_CUDA)
            # Recording the graph, and warming the solver for it, left the start state as the model holds it.
            start = model.particle_q.numpy()
            np.testing.assert_array_equal(example.state_0.particle_q.numpy(), start)
            self.assertFalse(example.state_0.particle_qd.numpy().any())
            panel = Panel()
            example.gui(panel)
            # Before the first frame: the solver, its budget, and the help, the button and the count of the holds.
            self.assertEqual(len(hold_lines()), 4)
            self.assertEqual(panel.lines[2:], hold_lines())
            self.assertEqual(panel.buttons, ["Clear holds"])
            if solver == "neural":
                contact = "with" if args.self_collision else "without"
                self.assertEqual(panel.lines[0], f"Baymax: neural soft optimizer, {contact} self-contact")
                self.assertEqual(panel.lines[1], f"Physics: {substeps} substeps, {iterations} network iterations each")
                self.assertEqual(example.solver.contact is not None, args.self_collision)
            else:
                self.assertEqual(panel.lines[1], f"Physics: {substeps} substeps, up to {iterations} CG iterations each")

            for _ in range(FREE_FALL_FRAMES):
                example.step()
                example.render()
            self.assertAlmostEqual(example.sim_time, FREE_FALL_FRAMES / 60.0, places=12)
            self.assertGreater(example.physics_ms, 0.0)

            # Backward Euler of a body in free fall with mass damping c: v' = exp(-c h) v + h g, x' = x + h v'.
            velocity = drop = 0.0
            for _ in range(FREE_FALL_FRAMES * example.substeps):
                velocity = math.exp(-args.linear_damping * example.sim_dt) * velocity + example.sim_dt * args.gravity
                drop += example.sim_dt * velocity
            mass = model.particle_mass.numpy().astype(np.float64)
            fallen = start[:, 2].astype(np.float64) - example.state_0.particle_q.numpy()[:, 2]
            # 13.4 mm at two substeps and 12.3 mm at four; without the damping the drop is 0.9 mm more.
            self.assertAlmostEqual(float(mass @ fallen) / mass.sum(), drop, delta=FREE_FALL_TOLERANCE[solver])
            self.assertLess(example.sideways_drift(), SIDEWAYS_TOLERANCE[solver])

            panel = Panel()
            example.gui(panel)
            self.assertIn("Live physics", panel.lines[2])
            self.assertIn("CUDA graph" if ON_CUDA else "eager", panel.lines[2])
            # Both solvers show the residual of the last step in the same measure; the lines of the holds follow.
            self.assertRegex(panel.lines[3], r"Residual of the last step: \d\.\d\de[-+]\d\d N")
            self.assertEqual(panel.lines[4:], hold_lines())
            self.assertEqual(panel.buttons, ["Clear holds"])
            self.assertTrue(0.0 < example.residual < RESIDUAL_BOUND[solver])
            # The body is still in the air, which the final check of the example must notice.
            with self.assertRaisesRegex(AssertionError, "not come to rest"):
                example.test_final()

    @staticmethod
    def refusal(example):
        """Return the message with which ``test_final`` refuses the state of ``example``, or an empty string."""
        try:
            example.test_final()
        except AssertionError as error:
            return str(error)
        return ""

    @staticmethod
    def fastest_vertex(example):
        """Return the speed [m/s] of the fastest vertex of ``example``, read from its state."""
        return float(np.linalg.norm(example.state_0.particle_qd.numpy(), axis=1).max())

    @staticmethod
    def push(example, velocity):
        """Set the velocity [m/s] of the centre of mass of ``example`` along x to ``velocity``, between two frames.

        Every vertex gets the same change of velocity. The floor has no friction, so the lying body slides as
        a whole and keeps its shape, and only the damping slows it. The solver starts anew from the state, as
        both solvers ask after a state was set from outside.
        """
        mass = example.model.particle_mass.numpy().astype(np.float64)
        qd = example.state_0.particle_qd.numpy()
        qd[:, 0] += velocity - float(mass @ qd[:, 0]) / mass.sum()
        example.state_0.particle_qd.assign(qd)
        example.solver.reset(example.state_0)

    def judge(self, example, fastest):
        """Hold ``test_final`` to ``fastest``, the speeds [m/s] of the fastest vertex after every frame so far.

        ``test_final`` must ask for rest exactly when the largest of the last ``REST_SECOND`` of these speeds
        is above ``REST_SPEED``, and its message must name that speed. Returns the number of frames since the
        frame of that speed, or -1 where ``test_final`` did not ask for rest. A largest speed within 1e-6 m/s
        of the bound is not judged, and ``None`` is returned: the example takes the speeds in single precision.
        """
        window = fastest[-REST_SECOND:]
        top = max(window)
        ago = len(window) - 1 - window.index(top)
        if abs(top - example_module.REST_SPEED) <= 1.0e-6:
            return None
        message = self.refusal(example)
        state = f"frame {len(fastest)}, {top:.4f} m/s {ago} frames ago: {message!r}"
        if top < example_module.REST_SPEED:
            self.assertNotIn("not come to rest", message, state)
            return -1
        found = re.fullmatch(
            rf"Baymax has not come to rest: its fastest vertex moved at (\d+\.\d{{3}}) m/s in the last {len(window)} "
            "frames",
            message,
        )
        self.assertIsNotNone(found, state)
        # The message rounds the speed to a millimetre per second.
        self.assertAlmostEqual(float(found.group(1)), top, delta=6.0e-4, msg=state)
        return ago

    def check_rest(self, *arguments):
        """Run to rest and push the lying body; ``test_final`` must ask for rest for one second after motion.

        The fastest vertex after every frame is read from the state, and ``judge`` holds ``test_final`` to
        these speeds, in two parts.

        The drop: every frame is judged after which no vertex is faster than ``REST_SPEED``, which is every
        state that a check of the last frame alone accepts. The run has a last frame with a faster vertex.
        When that frame is the oldest of the last second, ``test_final`` must still refuse the state and name
        its speed; one frame later the motion lies before the window, and ``test_final`` must not ask for
        rest any more.

        The pushes: the body that lies at rest is given the two velocities of ``PUSHES`` along the floor, each
        before one frame, and is stopped after the second. These two frames are then the only ones of their
        second with motion, the first the faster one. ``test_final`` must name the speed of the first while
        it is the newest frame of the window, the oldest, and at each of the 58 places between; then the
        speed of the second, for one frame; and after one more frame it must pass. A check that reads the
        last frame alone or a part of the window, a window of another length, and a record that leaves
        frames out each fail one of these.
        """
        rest_speed = example_module.REST_SPEED
        with running_example(*arguments) as example:
            fastest, dropped = [], []
            for _ in range(REST_FRAMES):
                example.step()
                fastest.append(self.fastest_vertex(example))
                if fastest[-1] < rest_speed - 1.0e-6:
                    dropped.append(self.judge(example, fastest))
            # The last frame with a faster vertex was judged as the oldest of the window, and the body lay
            # at rest for a second before the run ended.
            self.assertIn(REST_SECOND - 1, dropped)
            self.assertEqual(dropped[-1], -1)
            example.render()
            example.test_final()

            pushed = []
            for velocity in PUSHES:
                self.push(example, velocity)
                example.step()
                fastest.append(self.fastest_vertex(example))
                pushed.append(self.judge(example, fastest))
            self.push(example, 0.0)
            for _ in range(REST_SECOND):
                example.step()
                fastest.append(self.fastest_vertex(example))
                pushed.append(self.judge(example, fastest))
            # Both pushed frames are above the bound, and further apart than the message rounds.
            first, second = fastest[REST_FRAMES : REST_FRAMES + 2]
            self.assertGreater(second, rest_speed + 0.01)
            self.assertGreater(first, second + 0.01)
            # The first pushed frame was named at every place of the window, the second at the last, and the
            # frame after that was accepted: nothing else moved faster than the bound.
            self.assertEqual(pushed, [*range(REST_SECOND), REST_SECOND - 1, -1])
            example.test_final()

    def pinned_scene(self, example):
        """Check the numbers of the default scene and return its model arrays and nodal floor stiffness [N/m]."""
        model, args = example.model, example.args
        arrays = {
            name: getattr(model, name).numpy()
            for name in ("particle_q", "particle_mass", "particle_flags", "tet_indices", "tet_poses", "tet_materials")
        }
        self.assertAlmostEqual(float(arrays["particle_mass"].astype(np.float64).sum()), 7.5152, delta=1.0e-4)  # [kg]
        np.testing.assert_allclose(arrays["tet_materials"][:, 0], 9615.38, rtol=1.0e-6)  # mu [Pa]
        np.testing.assert_allclose(arrays["tet_materials"][:, 1], 14423.08, rtol=1.0e-6)  # lambda [Pa]
        surface = boundary_faces(arrays["tet_indices"])[0]
        floor = area_lumped_stiffness(arrays["particle_q"].astype(np.float64), surface, args.ground_stiffness)
        self.assertAlmostEqual(float(floor.sum()), 1.6182e7, delta=1.0e3)
        np.testing.assert_allclose(model.gravity.numpy(), [[0.0, 0.0, -9.81]], rtol=1.0e-6)
        self.assertEqual((example.frame_dt, args.linear_damping), (1.0 / 60.0, 5.0))
        arrays["floor"] = floor.astype(np.float32)
        return arrays

    def test_reference_solver_falls_as_backward_euler(self):
        self.check_free_fall("cg")

    def test_reference_solver_falls_as_backward_euler_at_odd_substeps(self):
        # An odd number of substeps starts from a copy in the second state, so that the last one ends in the first.
        self.check_free_fall("cg", "--substeps", "3", "--iterations", "20", budget=(3, 20))

    def test_neural_solver_falls_as_backward_euler(self):
        self.check_free_fall("neural")

    def test_neural_solver_falls_without_self_contact_at_a_named_budget(self):
        self.check_free_fall("neural", "--no-self-collision", "--substeps", "4", "--iterations", "20", budget=(4, 20))

    def test_the_scene_of_the_reference_solver_is_pinned(self):
        with running_example("--solver", "cg") as example:
            arrays = self.pinned_scene(example)
            np.testing.assert_array_equal(example.floor.stiffness.numpy(), arrays["floor"])

    def test_both_solvers_get_the_same_scene(self):
        solver_class = example_module.SolverNeuralSoftOptimizer
        with running_example("--solver", "cg") as reference:
            expected = self.pinned_scene(reference)
            np.testing.assert_array_equal(reference.floor.stiffness.numpy(), expected["floor"])
        with mock.patch.object(example_module, "SolverNeuralSoftOptimizer", wraps=solver_class) as built:
            with running_example() as example:
                arrays = self.pinned_scene(example)
        for name, array in expected.items():
            np.testing.assert_array_equal(arrays[name], array, err_msg=name)
        given = built.call_args.kwargs
        np.testing.assert_array_equal(np.asarray(given["floor_stiffness"], dtype=np.float32), expected["floor"])
        self.assertEqual((given["dt"], given["mass_damping"]), (example.sim_dt, 5.0))

    def test_reference_solver_comes_to_rest(self):
        self.check_rest("--solver", "cg")

    @unittest.skipUnless(ON_CUDA, "On the CPU the float32 network takes 1.8 s per frame; see the free fall.")
    def test_neural_solver_comes_to_rest(self):
        self.check_rest()

    def test_detections_beyond_the_pair_list_are_shown_in_the_panel(self):
        short = dataclasses.replace(example_module.SELF_CONTACT, pair_capacity=1)
        with mock.patch.object(example_module, "SELF_CONTACT", short), running_example() as example:
            self.assertEqual(example.solver.contact.detector.pair_capacity, 1)
            example.step()
            panel = Panel()
            example.gui(panel)
            # The detection at construction found more than one pair on the standing body. None is dropped.
            self.assertGreaterEqual(example.pair_list_overflow, 1)
            self.assertEqual(example.dropped_pairs, (0, 0))
            self.assertIn(
                f"Detections beyond the pair list: {example.pair_list_overflow}. No pair is dropped; the contact "
                "kernels read the rows and take longer.",
                panel.lines,
            )
        with running_example() as example:
            example.step()
            panel = Panel()
            example.gui(panel)
            # The default list holds every pair, and the panel has no such line.
            self.assertEqual(example.pair_list_overflow, 0)
            self.assertFalse([line for line in panel.lines if "pair list" in line])

    @unittest.skipUnless(ON_CUDA, "On the CPU the float32 network takes 1.8 s per frame; see the free fall.")
    def test_a_short_pair_list_changes_no_frame_and_fails_no_check(self):
        finals, printed = {}, {}
        # The default list holds every pair of the run; one of 1,500 entries is too short once the body folds.
        for name, contact in (
            ("default", example_module.SELF_CONTACT),
            ("short", dataclasses.replace(example_module.SELF_CONTACT, pair_capacity=1500)),
        ):
            with mock.patch.object(example_module, "SELF_CONTACT", contact), running_example() as example:
                for _ in range(REST_FRAMES):
                    example.step()
                output = io.StringIO()
                with contextlib.redirect_stdout(output):
                    example.test_final()
                finals[name] = (example.state_0.particle_q.numpy(), example.state_0.particle_qd.numpy())
                printed[name] = (output.getvalue(), example.pair_list_overflow)
        self.assertEqual(printed["default"], ("", 0))
        text, detections = printed["short"]
        self.assertGreater(detections, 0)
        self.assertEqual(text, f"Detections beyond the pair list: {detections}; no pair was dropped.\n")
        # The rows hold the pairs that the list could not, and the contact kernels give the same bits from them.
        for ours, theirs in zip(finals["short"], finals["default"], strict=True):
            np.testing.assert_array_equal(ours, theirs)

    def test_arguments_are_validated(self):
        refused = (
            (("--substeps", "-1"), "Substeps and iterations"),
            (("--iterations", "-1"), "Substeps and iterations"),
            (("--young_modulus", "nan"), "finite"),
            (("--ground_stiffness", "inf"), "finite"),
            (("--young_modulus", "0"), "positive"),
            (("--density", "0"), "positive"),
            (("--linear_damping", "-1"), "nonnegative"),
            (("--drop_height", "-0.1"), "nonnegative"),
            (("--gravity", "-9.81"), "nonnegative"),
            (("--ground_stiffness", "-1"), "nonnegative"),
        )
        parser = example_module.Example.create_parser()
        self.assertTrue(parser.parse_args([]).self_collision)
        self.assertFalse(parser.parse_args(["--no-self-collision"]).self_collision)
        for arguments, message in refused:
            for solver in ("neural", "cg"):
                with self.subTest(arguments=arguments, solver=solver):
                    with self.assertRaisesRegex(ValueError, message), running_example("--solver", solver, *arguments):
                        pass
        args = example_module.Example.create_parser().parse_args([])
        args.solver = "newton"
        with self.assertRaisesRegex(ValueError, "neural or cg"):
            example_module.Example(ViewerNull(), args)
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            example_module.Example.create_parser().parse_args(["--solver", "newton"])


if __name__ == "__main__":
    unittest.main()
