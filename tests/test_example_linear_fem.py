# SPDX-License-Identifier: Apache-2.0
"""Newton's example loop steps, renders and checks every mode of the linear FEM example."""

import os
import unittest

import newton.examples
import warp as wp
from newton.viewer import ViewerNull

from newton_solver_fem.examples.example_linear_fem import Example


class TestLinearFEMExample(unittest.TestCase):
    def test_newton_runs_a_frame_of_every_mode(self):
        for mode in ("tet", "hex", "showcase"):
            with self.subTest(mode=mode), wp.ScopedDevice(os.environ.get("NEWTON_TEST_DEVICE", "cpu")):
                args = Example.create_parser().parse_args(["--mode", mode, "--test"])
                viewer = ViewerNull(num_frames=1)
                newton.examples.run(Example(viewer, args), args)
                self.assertEqual(viewer.frame_count, 1)


if __name__ == "__main__":
    unittest.main()
