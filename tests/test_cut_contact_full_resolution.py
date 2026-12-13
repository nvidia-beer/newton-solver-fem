# SPDX-License-Identifier: Apache-2.0

"""Opt-in full-resolution slicing and contact regression using the bundled asset."""

import os
import unittest

import numpy as np
import warp as wp
from newton.viewer import ViewerNull

from newton_solver_fem.examples.example_linear_fem_baymax_cut import Example


@unittest.skipUnless(os.environ.get("NEWTON_TEST_FULL_RESOLUTION") == "1", "opt-in full-resolution contact test")
class TestFullResolutionCutContact(unittest.TestCase):
    def test_slice_graph_replay_and_tangential_motion(self):
        with wp.ScopedDevice(os.environ.get("NEWTON_TEST_DEVICE", "cpu")):
            viewer = ViewerNull()
            try:
                example = Example(viewer, Example.create_parser().parse_args(["--self-collision"]))
                for _ in range(10):
                    example.step()
                example.test_final()
                example.contact.update_surface(example.state_0.particle_q)
                points = example.contact.points.numpy()[: 3 * example._surface_count]
                lower, upper = points.min(axis=0), points.max(axis=0)
                x = float((lower[0] + upper[0]) / 2)
                margin = float(np.max(upper - lower))
                polygon = np.array(
                    [
                        (x, lower[1] - margin, lower[2] - margin),
                        (x, upper[1] + margin, lower[2] - margin),
                        (x, upper[1] + margin, upper[2] + margin),
                        (x, lower[1] - margin, upper[2] + margin),
                    ]
                )
                self.assertTrue(example.cut(polygon[np.array(((0, 1, 2), (0, 2, 3)))]), example.cut_error)
                for frame in range(20):
                    example.step()
                    self.assertEqual(int(example.contact.collision_counters.numpy()[2]), 0, f"frame {frame}")
                example.test_final()

                # A common horizontal impulse must remain possible even after
                # sustained contact. Internal frictionless contacts cannot
                # legitimately stop this motion of the entire free body.
                mass = example.model.cut_physical_mass.numpy()
                velocity = example.state_0.particle_qd.numpy()
                velocity[mass > 0, 0] += 0.1
                example.state_0.particle_qd.assign(velocity)
                initial_center = mass @ example.state_0.particle_q.numpy() / mass.sum()
                for frame in range(10):
                    example.step()
                    self.assertEqual(int(example.contact.collision_counters.numpy()[2]), 0, f"impulse frame {frame}")
                example.test_final()
                center = mass @ example.state_0.particle_q.numpy() / mass.sum()
                self.assertGreater(
                    float(center[0] - initial_center[0]),
                    0.002,
                    f"Tangential motion stalled: alpha={example.contact.collision_alpha.numpy()}, "
                    f"projection residual={example.contact.projection.maximum_violation.numpy()}",
                )
            finally:
                viewer.close()


if __name__ == "__main__":
    unittest.main()
