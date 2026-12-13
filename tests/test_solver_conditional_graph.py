# SPDX-License-Identifier: Apache-2.0
"""Conditional linear solves preserve the physical update under graph replay."""

import ast
import importlib.resources
import math
import os
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import newton
import numpy as np
import warp as wp

import newton_solver_fem
from newton_solver_fem import SolverFEM
from newton_solver_fem._src.solvers.fem import solver as solver_module


class Observed(list):
    """The public result of the last solve; ``request`` holds the public keywords its functor was made with."""

    request = None


@contextmanager
def observe_result(solver_type):
    """Retain the public Warp solver result without synchronizing the solve."""
    factory = getattr(solver_module, solver_type)
    result = Observed()

    def make_solver(*args, **request):
        solve = factory(*args, **request)

        def run(*args, **kwargs):
            result[:] = solve(*args, **kwargs)
            result.request = request
            return tuple(result)

        return run

    with patch.object(solver_module, solver_type, side_effect=make_solver):
        yield result


@contextmanager
def count_captures():
    """Count the graph captures Warp opens, the conditional loops it runs and the graphs it launches."""
    counts = {"ScopedCapture": 0, "capture_while": 0, "capture_launch": 0}

    def counted(name, original):
        def call(*args, **kwargs):
            counts[name] += 1
            return original(*args, **kwargs)

        return call

    patches = [patch.object(wp, name, side_effect=counted(name, getattr(wp, name))) for name in counts]
    for item in patches:
        item.start()
    try:
        yield counts
    finally:
        for item in patches:
            item.stop()


class TestConditionalLinearGraph(unittest.TestCase):
    device = os.environ.get("NEWTON_TEST_DEVICE", "cpu")
    dt = 0.002

    def model(self, *, device=None, elastic=False):
        builder = newton.ModelBuilder(gravity=(0, 0, 0))
        for point in ((0, 0, 0), (0.1, 0, 0), (0, 0.1, 0), (0, 0, 0.1)):
            builder.add_particle(pos=point, vel=(0, 0, 0), mass=0.001)
        if elastic:
            builder.add_tetrahedron(0, 1, 2, 3, k_mu=5000, k_lambda=10000, k_damp=0)
        return builder.finalize(device=device or self.device)

    def solver(self, model, **kwargs):
        options = dict(
            dt=self.dt,
            fixed_particle_indices=(0, 1),
            self_contact_ke=0,
            preconditioner_type="block_diag",
            solver_type="cg",
            linear_solver_maxiter=80,
            linear_solver_tolerance=1e-5,
        )
        options.update(kwargs)
        return SolverFEM(model, **options)

    def require_conditional_cuda(self):
        if not wp.get_device(self.device).is_cuda or not wp.is_conditional_graph_supported():
            self.skipTest("conditional CUDA graphs are unavailable on the selected device")

    def test_cpu_and_host_checks_retain_existing_paths(self):
        model = self.model(device="cpu")
        solver = self.solver(model)
        current, following = model.state(), model.state()
        with observe_result("cg") as result, count_captures() as captures:
            with patch.object(wp, "is_conditional_graph_supported", side_effect=AssertionError("CUDA query on CPU")):
                solver.step(current, following, None, None, self.dt)
            self.assertTrue(solver.linear_solver_use_cuda_graph)
            # No graph is asked of Warp on the CPU (True would capture there too), none is captured and
            # none is launched. Warp's own CPU loop reads the residual on the host and stops at once:
            # nothing loads the model.
            request = result.request
            self.assertIs(request["use_graph"], False)
            self.assertNotIn("use_cuda_graph", request)
            self.assertEqual(request["check_every"], 0)
            self.assertEqual((captures["ScopedCapture"], captures["capture_launch"]), (0, 0))
            self.assertEqual(int(result[0].numpy()[0]), 0)
            solver.linear_solver_check_every = 1
            solver.step(current, following, None, None, self.dt)
            # Another functor ran, made for the host check.
            self.assertIsNot(result.request, request)
            request = result.request
            self.assertIs(request["use_graph"], False)
            self.assertEqual(request["check_every"], 1)
            self.assertEqual((captures["ScopedCapture"], captures["capture_launch"]), (0, 0))
            # The host check gives numbers back, not device arrays.
            self.assertEqual(result[0], 0)
        self.assertEqual(solver.last_cg_iters, 0)

    def test_unsupported_cuda_and_public_flag_fall_back(self):
        self.require_conditional_cuda()
        model = self.model()
        solver = self.solver(model)
        current, following = model.state(), model.state()
        budget = solver.linear_solver_maxiter
        names = ("ScopedCapture", "capture_while", "capture_launch")
        none, once = dict.fromkeys(names, 0), dict.fromkeys(names, 1)

        def iterations(result):
            return int(result[0].numpy()[0])

        with observe_result("cg") as result, count_captures() as captures:
            # Nothing loads the model, so the residual target is met before the first iteration. The
            # conditional graph stops there on the device. The fixed-budget loop it falls back to
            # launches every cycle, and Warp's count of them comes back as the whole budget.
            with patch.object(wp, "is_conditional_graph_supported", return_value=False):
                solver.step(current, following, None, None, self.dt)
            fixed = result.request
            self.assertIs(fixed["use_graph"], False)
            self.assertNotIn("use_cuda_graph", fixed)
            self.assertEqual(iterations(result), budget)
            self.assertEqual(captures, none)
            solver.step(current, following, None, None, self.dt)
            self.assertIsNot(result.request, fixed)
            self.assertIs(result.request["use_graph"], True)
            self.assertEqual(iterations(result), 0)
            self.assertEqual(captures, once)
            solver.linear_solver_use_cuda_graph = False
            solver.step(current, following, None, None, self.dt)
            self.assertIs(result.request["use_graph"], False)
            self.assertEqual(iterations(result), budget)
            self.assertEqual(captures, once)
            solver.linear_solver_use_cuda_graph = True
            solver.linear_solver_check_every = 1
            solver.step(current, following, None, None, self.dt)
            self.assertIs(result.request["use_graph"], False)
            self.assertEqual(result.request["check_every"], 1)
            self.assertEqual(captures, once)
            self.assertEqual(result[0], 0)
        self.assertEqual(solver.last_cg_iters, 0)

    def test_zero_first_capture_replays_changed_loads_and_warm_starts(self):
        self.require_conditional_cuda()
        for solver_type in ("cg", "cr", "bicgstab", "gmres"):
            with self.subTest(solver_type=solver_type):
                model = self.model()
                actual = self.solver(model, solver_type=solver_type)
                reference = self.solver(model, solver_type=solver_type, linear_solver_use_cuda_graph=False)
                current, following = model.state(), model.state()
                reference_in, reference_out = model.state(), model.state()
                external = wp.zeros(4, dtype=wp.vec3, device=self.device)
                with observe_result(solver_type) as result:
                    actual.step(current, following, None, None, self.dt, external_forces=external)
                    self.assertEqual(int(result[0].numpy()[0]), 0)
                    with wp.ScopedCapture(device=self.device) as capture:
                        actual.step(current, following, None, None, self.dt, external_forces=external)
                for scale, warm_scale in ((0.0, 0.0), (1.0, 0.0), (-2.0, 0.5), (0.1, -3.0), (0.0, 1.0)):
                    force = scale * np.array(
                        ((20, 30, 40), (10, -30, 60), (0.02, 0.04, 0.03), (-0.01, 0.03, 0.02)), np.float32
                    )
                    warm = warm_scale * np.full((4, 3), 0.01, dtype=np.float32)
                    # A previous constrained physical update has zero fixed-node
                    # increments; vary the free warm start without violating it.
                    warm[:2] = 0
                    external.assign(force)
                    actual.velocity_increment.assign(warm)
                    reference.velocity_increment.assign(warm)
                    wp.capture_launch(capture.graph)
                    reference.step(reference_in, reference_out, None, None, self.dt, external_forces=external)
                    np.testing.assert_allclose(
                        actual.velocity_increment.numpy(), reference.velocity_increment.numpy(), atol=2e-8, rtol=2e-6
                    )
                    np.testing.assert_allclose(
                        following.particle_qd.numpy(), reference_out.particle_qd.numpy(), atol=2e-8, rtol=2e-6
                    )
                    np.testing.assert_array_equal(current.particle_f.numpy(), reference_in.particle_f.numpy())
                    np.testing.assert_array_equal(following.particle_q.numpy()[:2], model.particle_q.numpy()[:2])
                    np.testing.assert_array_equal(following.particle_qd.numpy()[:2], np.zeros((2, 3)))
                    iterations = int(result[0].numpy()[0])
                    self.assertLess(iterations, actual.linear_solver_maxiter)
                    self.assertLessEqual(float(result[1].numpy()[0]), float(result[2].numpy()[0]))
                    if scale:
                        self.assertGreater(iterations, 0)
                    else:
                        self.assertEqual(iterations, 0)

    def test_replay_reads_the_warm_start_and_stops_where_a_host_check_stops(self):
        # Solvers that start from any guess reach the same answer, so equal results do not show that a replay
        # reads the increment it is given. The iterations do: none are left from the converged increment.
        # They also show where the device stops: after the iteration at which a check on the host stops, and
        # below the threshold that check reads. (This small system converges within one iteration from far
        # above the threshold, so the count alone would not notice a looser one.)
        self.require_conditional_cuda()
        model = self.model(elastic=True)
        actual, reference = self.solver(model), self.solver(model)
        # The reference reads the residual on the host after every iteration.
        reference.linear_solver_check_every = 1
        current, following = model.state(), model.state()
        reference_in, reference_out = model.state(), model.state()
        external = wp.zeros(4, dtype=wp.vec3, device=self.device)
        q = model.particle_q.numpy().copy()
        q[2] += np.array((0.002, 0.001, -0.001), np.float32)
        velocity = np.array(((0, 0, 0), (0, 0, 0), (0.02, -0.03, 0.01), (-0.01, 0.01, 0.02)), np.float32)
        force = np.array(((20, 30, 40), (10, -30, 60), (0.02, 0.04, 0.03), (-0.01, 0.03, 0.02)), np.float32)
        replayed, checked, increments = [], [], []
        actual.refresh_tangent(current.particle_q)
        with observe_result("cg") as result:
            actual.step(current, following, None, None, self.dt, external_forces=external)
            with wp.ScopedCapture(device=self.device) as capture:
                actual.refresh_tangent(current.particle_q)
                actual.step(current, following, None, None, self.dt, external_forces=external)
            # The arrays the recorded solve writes at every replay: iterations and the squares of the residual
            # and of its threshold. The reference's solves replace ``result`` by the numbers of the host check.
            recorded = tuple(result)
            self.assertIs(result.request["use_graph"], True)
            for start in ("zero", "converged", "zero"):
                warm = increments[0] if start == "converged" else np.zeros((4, 3), np.float32)
                external.assign(force)
                for state, solver in ((current, actual), (reference_in, reference)):
                    state.particle_q.assign(q)
                    state.particle_qd.assign(velocity)
                    solver.velocity_increment.assign(warm)
                wp.capture_launch(capture.graph)
                reference.refresh_tangent(reference_in.particle_q)
                reference.step(reference_in, reference_out, None, None, self.dt, external_forces=external)
                self.assertEqual((result.request["use_graph"], result.request["check_every"]), (False, 1))
                iterations, _, threshold = result
                self.assertEqual(iterations, reference.last_cg_iters)
                self.assertGreater(threshold, 0.0)
                replayed.append(int(recorded[0].numpy()[0]))
                checked.append(int(iterations))
                increments.append(actual.velocity_increment.numpy().copy())
                # The device compared with the threshold of the host check and stopped below it.
                np.testing.assert_allclose(math.sqrt(float(recorded[2].numpy()[0])), threshold, rtol=1e-5)
                self.assertLessEqual(float(recorded[1].numpy()[0]), float(recorded[2].numpy()[0]))
                np.testing.assert_allclose(increments[-1], reference.velocity_increment.numpy(), rtol=2e-5, atol=2e-8)
        self.assertGreater(replayed[0], 1)
        self.assertEqual(replayed[2], replayed[0])
        self.assertLess(replayed[1], replayed[0])
        self.assertEqual(replayed, checked)
        np.testing.assert_allclose(increments[1], increments[0], rtol=2e-5, atol=2e-8)

    def test_captured_elastic_update_matches_fixed_budget_with_live_tangent(self):
        self.require_conditional_cuda()
        model = self.model(elastic=True)
        actual, reference = self.solver(model), self.solver(model, linear_solver_use_cuda_graph=False)
        current, following = model.state(), model.state()
        reference_in, reference_out = model.state(), model.state()
        external = wp.zeros(4, dtype=wp.vec3, device=self.device)
        actual.refresh_tangent(current.particle_q)
        with observe_result("cg") as result:
            actual.step(current, following, None, None, self.dt, external_forces=external)
            with wp.ScopedCapture(device=self.device) as capture:
                actual.refresh_tangent(current.particle_q)
                actual.step(current, following, None, None, self.dt, external_forces=external)
        rest = model.particle_q.numpy().copy()
        for scale in (1.0, -0.5, 2.0):
            q = rest.copy()
            q[2] += scale * np.array((0.002, 0.001, -0.001), np.float32)
            velocity = scale * np.array(((0, 0, 0), (0, 0, 0), (0.02, -0.03, 0.01), (-0.01, 0.01, 0.02)), np.float32)
            force = scale * np.array(((20, 30, 40), (10, -30, 60), (0.02, 0.04, 0.03), (-0.01, 0.03, 0.02)), np.float32)
            external.assign(force)
            for state, solver in ((current, actual), (reference_in, reference)):
                state.particle_q.assign(q)
                state.particle_qd.assign(velocity)
                solver.velocity_increment.assign(0.25 * velocity)
            wp.capture_launch(capture.graph)
            reference.refresh_tangent(reference_in.particle_q)
            reference.step(reference_in, reference_out, None, None, self.dt, external_forces=external)
            np.testing.assert_allclose(
                actual.velocity_increment.numpy(), reference.velocity_increment.numpy(), rtol=2e-6, atol=2e-8
            )
            np.testing.assert_allclose(
                following.particle_q.numpy(), reference_out.particle_q.numpy(), atol=2e-8, rtol=2e-6
            )
            np.testing.assert_allclose(
                following.particle_qd.numpy(), reference_out.particle_qd.numpy(), atol=2e-8, rtol=2e-6
            )
            np.testing.assert_array_equal(current.particle_f.numpy(), reference_in.particle_f.numpy())
            np.testing.assert_array_equal(following.particle_q.numpy()[:2], rest[:2])
            np.testing.assert_array_equal(following.particle_qd.numpy()[:2], np.zeros((2, 3)))
            self.assertLess(int(result[0].numpy()[0]), actual.linear_solver_maxiter)
            self.assertLessEqual(float(result[1].numpy()[0]), float(result[2].numpy()[0]))


class TestGraphKeyword(unittest.TestCase):
    def test_no_call_passes_the_keyword_warp_deprecates(self):
        # Warp 1.20 renamed use_cuda_graph of cg, cr, bicgstab and gmres to use_graph; the old name prints a
        # DeprecationWarning once per process and leaves with Warp 1.24. The package, its tests and its tools
        # pass the new one. (SolverFEM's own option linear_solver_use_cuda_graph is another name and stays.)
        repository = Path(__file__).resolve().parents[1]
        package = Path(importlib.resources.files(newton_solver_fem)).resolve()
        files = [*package.rglob("*.py"), *Path(__file__).resolve().parent.glob("*.py")]
        files += [path for folder in ("tools", "nsys") for path in (repository / folder).glob("*.py")]
        self.assertGreater(len(files), 100)
        found = []
        for path in sorted(set(files)):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"), filename=str(path))):
                if isinstance(node, ast.Call):
                    found += [f"{path}:{item.value.lineno}" for item in node.keywords if item.arg == "use_cuda_graph"]
        self.assertEqual(found, [])


if __name__ == "__main__":
    unittest.main()
