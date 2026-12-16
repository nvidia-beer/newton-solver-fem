# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Mouse previews leave physical material intact until the final release."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from test_cut_surface_growth import _growth_example


class TestCutRelease(unittest.TestCase):
    def tool(self, example, kind):
        example.set_cutter_mode(kind)
        tool = getattr(example, f"screen_{kind}")
        tool.radius = 0.012
        tool.window = SimpleNamespace(get_size=lambda: (640, 480), get_framebuffer_size=lambda: (640, 480))
        return tool

    def material(self, example):
        geometry = example.cutter.geometry
        arrays = {
            name: getattr(geometry, name).numpy().copy()
            for name in ("parent", "nodeindices", "vertices", "faces", "vertex_count", "face_count", "count")
        }
        arrays["mass"] = example.model.cut_physical_mass.numpy().copy()
        arrays["volume_fractions"] = example.model.cut_volume_fractions.numpy().copy()
        return arrays

    def assert_material_equal(self, example, expected):
        for name, actual in self.material(example).items():
            np.testing.assert_array_equal(actual, expected[name], err_msg=name)

    def preview(self, example, tool, before):
        self.assertTrue(tool.on_mouse_press(320, 240, 1, 0))
        self.assertTrue(tool.active)
        np.testing.assert_allclose(tool.center, (0.003, 0.004, 1.0), atol=1.0e-7)
        for offset in (0, 25, 50, 100):
            if offset:
                self.assertTrue(tool.on_mouse_drag(320 + offset, 240, 25, 0, 1, 0))
            for _ in range(3):
                example._apply_tools()
            self.assertEqual(example.cut_revision, 0)
            self.assert_material_equal(example, before)
        self.assertAlmostEqual(tool.radius, 0.024)

    def test_sphere_and_cylinder_cut_once_on_release_using_the_previewed_radius(self):
        origin, direction = np.array((0.003, 0.004, 0.8)), np.array((0.0, 0.0, 1.0))
        for kind in ("sphere", "cylinder"):
            with self.subTest(kind=kind), _growth_example() as example:
                tool = self.tool(example, kind)
                before = self.material(example)
                method = f"cut_{kind}"
                with (
                    patch.object(tool, "_ray", return_value=(origin, direction)),
                    patch.object(example, method, wraps=getattr(example, method)) as cut,
                ):
                    self.preview(example, tool, before)
                    cut.assert_not_called()
                    self.assertTrue(tool.on_mouse_release(420, 240, 1, 0))
                    example._apply_tools()
                    cut.assert_called_once()
                    self.assertEqual(example.cut_revision, 1, example.cut_error)
                    start, end, radius = cut.call_args.args
                    self.assertAlmostEqual(radius, 0.024)
                    if kind == "sphere":
                        # Centre at the hit, so release actually carves a cavity
                        # instead of placing a sphere tangent outside the body.
                        np.testing.assert_allclose(start, (0.003, 0.004, 1.0), atol=1.0e-7)
                        np.testing.assert_array_equal(end, start)
                    self.assertLess(
                        example.model.cut_physical_mass.numpy().sum(dtype=np.float64),
                        before["mass"].sum(dtype=np.float64),
                    )
                    after = self.material(example)
                    self.assertIsNone(tool.on_mouse_release(420, 240, 1, 0))
                    for _ in range(3):
                        example._apply_tools()
                    cut.assert_called_once()
                    self.assertEqual(example.cut_revision, 1)
                    self.assert_material_equal(example, after)

    def test_escape_cancels_a_resized_preview_without_changing_material(self):
        origin, direction = np.array((0.003, 0.004, 0.8)), np.array((0.0, 0.0, 1.0))
        for kind in ("sphere", "cylinder"):
            with self.subTest(kind=kind), _growth_example() as example:
                tool = self.tool(example, kind)
                before = self.material(example)
                with patch.object(tool, "_ray", return_value=(origin, direction)):
                    self.preview(example, tool, before)
                    self.assertTrue(tool.on_key_press(65307, 0))
                    self.assertIsNone(tool.on_mouse_release(420, 240, 1, 0))
                    for _ in range(3):
                        example._apply_tools()
                    self.assertEqual(example.cut_revision, 0)
                    self.assert_material_equal(example, before)


if __name__ == "__main__":
    unittest.main()
