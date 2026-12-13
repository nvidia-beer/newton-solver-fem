# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""The perceptron example follows its analytic force field, repeats its bits and its two kernel sets agree."""

import contextlib
import io
import os
import re
import subprocess
import sys
import unittest
from unittest import mock

import numpy as np
import warp as wp
from newton.viewer import ViewerNull

from newton_solver_fem import Float32MLP, TensorCoreMLP
from newton_solver_fem.examples import example_tensor_core_mlp as example_module

DEVICE = os.environ.get("NEWTON_TEST_DEVICE", "cpu")
ON_CUDA = wp.get_device(DEVICE).is_cuda
TENSOR_CORES = TensorCoreMLP.is_available(DEVICE)

# Particles of the tests that also run on the CPU, where a frame of the float32 kernels takes 0.3 s with them.
FEW = "4096"
# Frames of the runs that are compared with the analytic field: 0.25 s, in which the particles move up to 0.24 m.
FIELD_FRAMES = 15
# The fit error of the last layer, a NumPy computation in float64 from a fixed seed: 3.3 % on this machine.
FIT_ERROR_BOUND = 0.04
# Root mean square of the distance of the particles from the path of the analytic field, as a fraction of the
# root mean square of the distance they moved and in units of the fit error. Measured after 1 to 30 frames
# with either kernel set on cuda:0 and with the float32 kernels on the CPU: 0.029 to 0.032 at a fit error of
# 0.033, a factor of 0.88 to 0.96.
PATH_FACTOR = 1.5
# Frames of the runs that compare the two kernel sets.
AGREEMENT_FRAMES = 10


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


def final_check(example):
    """Run the final check of ``example`` and return what it prints."""
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        example.test_final()
    return output.getvalue()


def force_difference(line):
    """The largest difference of the forces [N] and what is allowed [N], from the last line of the final check."""
    found = re.fullmatch(
        r"Largest difference of the forces of the two: (\d+\.\d{4}) N; float16 rounding allows (\d+\.\d{4}) N", line
    )
    if found is None:
        raise AssertionError(f"Not the line of the force difference: {line!r}")
    return float(found[1]), float(found[2])


class Panel:
    """Collects the lines that the example writes to its side panel."""

    def __init__(self):
        self.lines = []

    def text(self, line):
        self.lines.append(line)


class TestTensorCoreMLPExample(unittest.TestCase):
    def test_the_particles_follow_the_analytic_field_within_the_fit_error(self):
        with running_example("--particles", FEW) as example:
            model = example.model
            self.assertEqual(model.particle_count, int(FEW))
            self.assertIsNone(model.particle_grid)
            self.assertFalse(model.gravity.numpy().any())
            self.assertIsInstance(example.mlp, TensorCoreMLP if TENSOR_CORES else Float32MLP)
            self.assertEqual(example.mlp.sizes, (6, example_module.HIDDEN, example_module.HIDDEN, 3))
            self.assertEqual(example.mlp.activation, "silu")
            self.assertEqual(example.graph is not None, ON_CUDA)
            self.assertTrue(0.0 < example.fit_error < FIT_ERROR_BOUND)
            # Recording the graph left the particles where the model has them.
            start = model.particle_q.numpy()
            np.testing.assert_array_equal(example.state_0.particle_q.numpy(), start)
            self.assertFalse(example.state_0.particle_qd.numpy().any())
            distance = np.hypot(start[:, 0], start[:, 1])
            self.assertTrue((distance >= example_module.START_RADII[0] - 1.0e-6).all())
            self.assertTrue((distance <= example_module.START_RADII[1] + 1.0e-6).all())
            self.assertLessEqual(np.abs(start[:, 2]).max(), example_module.START_HEIGHT)

            first = example.state_0
            for _ in range(FIELD_FRAMES):
                example.step()
                example.render()
            # An even number of substeps ends every frame in the state it began in, which the graph relies on.
            self.assertIs(example.state_0, first)
            self.assertEqual(example.frames, FIELD_FRAMES)
            self.assertAlmostEqual(example.sim_time, FIELD_FRAMES / 60.0, places=12)
            self.assertGreater(example.physics_ms, 0.0)

            # The integrator of SolverSemiImplicit in float64 with the analytic force: v' = v + h f / m, x' = x + h v'.
            x, v = start.astype(np.float64), np.zeros(start.shape)
            for _ in range(FIELD_FRAMES * example_module.SUBSTEPS):
                v = v + example.sim_dt * example_module.ring_force(x, v) / example_module.MASS
                x = x + example.sim_dt * v
            q = example.state_0.particle_q.numpy().astype(np.float64)
            self.assertTrue(np.isfinite(q).all())
            moved = np.sqrt(np.mean(np.sum((x - start) ** 2, axis=1)))
            apart = np.sqrt(np.mean(np.sum((q - x) ** 2, axis=1)))
            self.assertGreater(moved, 0.1)
            self.assertLess(apart, PATH_FACTOR * example.fit_error * moved)
            # The field draws the particles towards the ring: the tube is narrower than at the start.
            self.assertLess(np.hypot(q[:, 0], q[:, 1]).std(), 0.9 * distance.std())
            self.assertLess(np.abs(q[:, 2]).max(), 0.95 * example_module.START_HEIGHT)

    def test_the_panel_names_the_kernels_and_the_time_of_a_frame(self):
        with running_example("--particles", FEW) as example:
            name = "TensorCoreMLP" if TENSOR_CORES else "Float32MLP"
            hidden = example_module.HIDDEN
            head = [
                f"4,096 particles, {example_module.SUBSTEPS} network evaluations per frame",
                f"Network: {name} 6-{hidden}-{hidden}-3 with SiLU",
                f"Relative error of the fit of the last layer: {100.0 * example.fit_error:.1f} %",
            ]
            panel = Panel()
            example.gui(panel)
            self.assertEqual(panel.lines, head)
            example.step()
            panel = Panel()
            example.gui(panel)
            self.assertEqual(panel.lines[:3], head)
            launch = "one CUDA graph" if ON_CUDA else "eager steps"
            self.assertRegex(
                panel.lines[3], rf"^Live physics: \d+\.\d\d ms per 1/60 s frame \({launch}, synchronised\)$"
            )
            self.assertEqual(len(panel.lines), 4)

    def test_a_step_is_one_replay_of_the_graph_between_two_synchronisations(self):
        with running_example("--particles", FEW) as example:
            with (
                mock.patch.object(wp, "launch", wraps=wp.launch) as launch,
                mock.patch.object(wp, "capture_launch", wraps=wp.capture_launch) as replay,
                mock.patch.object(wp, "synchronize_device", wraps=wp.synchronize_device) as synchronise,
            ):
                example.step()
            if ON_CUDA:
                # The frame is the graph: no kernel is launched one by one.
                replay.assert_called_once_with(example.graph)
                launch.assert_not_called()
            else:
                replay.assert_not_called()
                self.assertGreater(launch.call_count, example_module.SUBSTEPS)
            # The time of the frame runs from an idle device to an idle device.
            self.assertEqual(synchronise.call_args_list, [mock.call(example.device)] * 2)
            self.assertGreater(np.abs(example.state_0.particle_qd.numpy()).max(), 0.01)

    def test_a_restart_repeats_the_frames_bit_for_bit(self):
        for kernels in ("tensor_core", "float32") if TENSOR_CORES else ("float32",):
            with self.subTest(kernels=kernels), running_example("--particles", FEW, "--kernels", kernels) as example:
                runs = []
                for _ in range(2):
                    for _ in range(5):
                        example.step()
                    # Copies: on the CPU the NumPy array of a state is its memory, which the restart overwrites.
                    state = example.state_0
                    runs.append((state.particle_q.numpy().copy(), state.particle_qd.numpy().copy()))
                    self.assertEqual(example.frames, 5)
                    example.restart()
                    self.assertEqual((example.frames, example.sim_time), (0, 0.0))
                    np.testing.assert_array_equal(example.state_0.particle_q.numpy(), example.model.particle_q.numpy())
                    self.assertFalse(example.state_0.particle_qd.numpy().any())
                self.assertTrue(np.abs(runs[0][1]).max() > 0.1)
                for first, second in zip(*runs, strict=True):
                    np.testing.assert_array_equal(first, second)

    def test_the_kernels_can_be_chosen(self):
        parser = example_module.Example.create_parser()
        self.assertEqual(parser.parse_args([]).kernels, "auto")
        self.assertEqual(parser.parse_args([]).particles, 262144)
        with running_example("--particles", "33", "--kernels", "float32") as example:
            self.assertIsInstance(example.mlp, Float32MLP)
            self.assertEqual(example.network, f"Float32MLP 6-{example_module.HIDDEN}-{example_module.HIDDEN}-3")
        if TENSOR_CORES:
            with running_example("--particles", "33", "--kernels", "tensor_core") as example:
                self.assertIsInstance(example.mlp, TensorCoreMLP)
        else:
            # The refusal is the one of the class, which names the kernels that run here.
            with self.assertRaisesRegex(
                ValueError, "TensorCoreMLP needs a CUDA device .* Float32MLP runs on every device"
            ):
                with running_example("--particles", "33", "--kernels", "tensor_core"):
                    pass
        with self.assertRaisesRegex(ValueError, "number of particles"), running_example("--particles", "0"):
            pass
        with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
            parser.parse_args(["--kernels", "float16"])

    @unittest.skipUnless(TENSOR_CORES, "The two kernel sets are compared where the tensor-core kernels run.")
    def test_the_forces_of_the_two_kernel_sets_agree_within_the_float16_allowance_of_the_example(self):
        with running_example() as example:
            self.assertEqual(example.model.particle_count, 262144)
            for _ in range(AGREEMENT_FRAMES):
                example.step()
            # The largest force of the analytic field on the particles of the start, at the outer rim.
            self.assertAlmostEqual(example.largest_force, 8.95, delta=0.05)
            apart, allowed = force_difference(final_check(example).splitlines()[-1])
            # The allowance of the example, written out: 32 float16 roundings of that force, 0.140 N. Measured on
            # an NVIDIA GB10: the forces differ by up to 0.045 N after these frames.
            self.assertAlmostEqual(allowed, 32.0 * 2.0**-11 * example.largest_force, delta=1.0e-4)
            self.assertTrue(0.0 < apart < allowed)

    @unittest.skipUnless(TENSOR_CORES, "The two kernel sets are compared where the tensor-core kernels run.")
    def test_the_final_check_steps_both_kernel_sets_and_reports_them(self):
        hidden = example_module.HIDDEN
        for kernels, order in (("auto", ("TensorCoreMLP", "Float32MLP")), ("float32", ("Float32MLP", "TensorCoreMLP"))):
            with (
                self.subTest(kernels=kernels),
                running_example("--particles", "20000", "--kernels", kernels) as example,
            ):
                for _ in range(AGREEMENT_FRAMES):
                    example.step()
                lines = final_check(example).splitlines()
                # The second example announces its fit, then one line of time per kernel set, the ratio, the forces.
                self.assertEqual(len(lines), 5)
                self.assertRegex(
                    lines[0], rf"^{order[1]} 6-{hidden}-{hidden}-3 on {DEVICE}: relative error of the fit \d\.\d %$"
                )
                times = {}
                for line, name in zip(lines[1:3], order, strict=True):
                    found = re.fullmatch(
                        rf"{name} 6-{hidden}-{hidden}-3: (\d+\.\d{{3}}) ms of physics per frame "
                        rf"\(minimum of {AGREEMENT_FRAMES} frames; median (\d+\.\d{{3}}) ms\)",
                        line,
                    )
                    self.assertIsNotNone(found, line)
                    times[name] = tuple(map(float, found.groups()))
                # Each line holds the times of its own kernel set, and the ratio is that of the two lines.
                slow, fast = times["Float32MLP"], times["TensorCoreMLP"]
                self.assertGreater(slow[0], 2.0 * fast[0])
                found = re.fullmatch(r"Ratio of the two: (\d+) by minimum, (\d+) by median", lines[3])
                self.assertIsNotNone(found, lines[3])
                for printed, quotient in zip(found.groups(), (slow[0] / fast[0], slow[1] / fast[1]), strict=True):
                    self.assertAlmostEqual(int(printed), quotient, delta=0.02 * quotient + 0.5)
                apart, allowed = force_difference(lines[4])
                self.assertAlmostEqual(allowed, 32.0 * 2.0**-11 * example.largest_force, delta=1.0e-4)
                self.assertTrue(0.0 < apart < allowed)
                # The check stepped the frames of the run again and no more.
                self.assertEqual(example.frames, AGREEMENT_FRAMES)

    @unittest.skipUnless(TENSOR_CORES, "The two kernel sets are compared where the tensor-core kernels run.")
    def test_the_final_check_fails_for_forces_that_rounding_does_not_explain(self):
        with running_example("--particles", "20000") as example:
            for _ in range(AGREEMENT_FRAMES):
                example.step()
            # A hundredth of one float16 rounding of the largest force: less than the kernels differ by.
            with mock.patch.object(example_module, "FORCE_ROUNDING", 0.01 * 2.0**-11):
                with self.assertRaisesRegex(AssertionError, "float16 rounding explains"):
                    final_check(example)
            self.assertIn("Largest difference of the forces", final_check(example))

    @unittest.skipUnless(TENSOR_CORES, "The two kernel sets are compared where the tensor-core kernels run.")
    def test_the_final_check_fails_for_another_network_after_any_number_of_frames(self):
        fitted_layers = example_module.fitted_layers

        def other_layers(rng):
            """Layers from another seed, which fit the same force as well; ``rng`` advances as it would."""
            fitted_layers(rng)
            return fitted_layers(np.random.default_rng(1))

        # 300 frames are the default run, in which the cloud has reached the ring.
        for frames in (0, 1, 300):
            with self.subTest(frames=frames), running_example("--particles", "20000") as example:
                for _ in range(frames):
                    example.step()
                # The example that the check builds for the float32 kernels gets the other network.
                with mock.patch.object(example_module, "fitted_layers", other_layers):
                    with self.assertRaisesRegex(AssertionError, "forces of the two kernel sets .* differ by"):
                        final_check(example)

    def test_the_final_check_fails_for_a_position_or_a_velocity_that_is_not_finite(self):
        # A step turns a velocity that is not finite into such a position, so the velocity is checked unstepped.
        for name, frames in (("particle_q", 1), ("particle_qd", 0)):
            with self.subTest(array=name), running_example("--particles", FEW) as example:
                for _ in range(frames):
                    example.step()
                final_check(example)
                start = getattr(example.model, name).numpy()
                start[7, 1] = np.nan
                getattr(example.model, name).assign(start)
                with self.assertRaisesRegex(AssertionError, "left a state that is not finite"):
                    final_check(example)

    @unittest.skipUnless(TENSOR_CORES, "The second kernel set is stepped where the tensor-core kernels run.")
    def test_the_final_check_fails_for_a_state_of_the_second_kernel_set_that_is_not_finite(self):
        evaluate = Float32MLP.evaluate

        def not_a_number(mlp, inputs, outputs):
            evaluate(mlp, inputs, outputs)
            outputs.fill_(np.nan)

        hidden = example_module.HIDDEN
        with running_example("--particles", FEW) as example:
            example.step()
            self.assertIsInstance(example.mlp, TensorCoreMLP)
            with mock.patch.object(Float32MLP, "evaluate", not_a_number):
                message = f"^Float32MLP 6-{hidden}-{hidden}-3 left a state that is not finite$"
                with self.assertRaisesRegex(AssertionError, message):
                    final_check(example)

    @unittest.skipUnless(TENSOR_CORES, "The two kernel sets are compared where the tensor-core kernels run.")
    def test_the_final_check_fails_for_forces_that_are_not_a_number(self):
        evaluate = Float32MLP.evaluate

        def not_a_number(mlp, inputs, outputs):
            evaluate(mlp, inputs, outputs)
            outputs.fill_(np.nan)

        # No frame is stepped, so every state is finite and only the forces of the comparison are not.
        with running_example("--particles", FEW) as example:
            with mock.patch.object(Float32MLP, "evaluate", not_a_number):
                with self.assertRaisesRegex(AssertionError, "forces of the two kernel sets .* differ by up to nan N"):
                    final_check(example)
            self.assertIn("Largest difference of the forces", final_check(example))

    @unittest.skipIf(TENSOR_CORES, "Where the tensor-core kernels run the final check steps both sets.")
    def test_the_final_check_steps_the_float32_kernels_alone_where_tensor_cores_are_missing(self):
        with running_example("--particles", FEW) as example:
            for _ in range(2):
                example.step()
            lines = final_check(example).splitlines()
            self.assertEqual(len(lines), 1)
            self.assertRegex(lines[0], r"^Float32MLP \S+: \d+\.\d{3} ms of physics per frame \(minimum of 2 frames; ")

    def test_the_launcher_runs_the_example_with_the_null_viewer_and_its_test(self):
        command = [sys.executable, "-m", "newton_solver_fem.examples", "tensor_core_mlp"]
        command += ["--viewer", "null", "--device", DEVICE, "--num-frames", "3", "--particles", FEW, "--test"]
        result = subprocess.run(command, capture_output=True, text=True, timeout=600, check=False)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("relative error of the fit", result.stdout)
        self.assertIn("ms of physics per frame (minimum of 3 frames", result.stdout)
        self.assertEqual("Largest difference of the forces of the two" in result.stdout, TENSOR_CORES)


if __name__ == "__main__":
    unittest.main()
