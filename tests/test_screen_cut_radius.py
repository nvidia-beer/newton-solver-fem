# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Cutting radii follow an explicit mouse drag, independently of camera depth."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from newton_solver_fem.examples._screen_cylinder_cut import ScreenCylinderCutTool, project_cylinder_marker
from newton_solver_fem.examples._screen_sphere_cut import ScreenSphereCutTool

LEFT, SHIFT = 1, 1
SIZE = (640, 480)
PRESS = (320.0, 240.0)


class Camera:
    """Perspective camera with framebuffer coordinates and a movable eye."""

    def __init__(self, scale=1):
        self.size = np.asarray(SIZE) * scale
        self.eye = np.zeros(3)
        near, far = 0.01, 100.0
        self.projection = np.array(
            (
                (1.0, 0.0, 0.0, 0.0),
                (0.0, 4.0 / 3.0, 0.0, 0.0),
                (0.0, 0.0, -(far + near) / (far - near), -2.0 * far * near / (far - near)),
                (0.0, 0.0, -1.0, 0.0),
            )
        )

    def get_world_ray(self, x, y):
        ndc = 2.0 * np.asarray((x, y)) / self.size - 1.0
        direction = np.array((ndc[0] / self.projection[0, 0], ndc[1] / self.projection[1, 1], -1.0))
        return self.eye.copy(), direction / np.linalg.norm(direction)

    def get_view_matrix(self):
        view = np.eye(4)
        view[:3, 3] = -self.eye
        return view.ravel(order="F")

    def get_projection_matrix(self):
        return self.projection.ravel(order="F")


def make_tool(kind, *, depth=1.0, scale=1, radius=0.004):
    """Construct without a real window so these event tests need no GUI context."""
    model = object()
    camera = Camera(scale)
    renderer = SimpleNamespace(window=None, _get_scene_viewport=lambda: (0, 0, *camera.size))
    viewer = SimpleNamespace(model=model, camera=camera, renderer=renderer)
    begin = Mock(side_effect=lambda origin, direction: origin + depth * direction)
    finish = Mock()
    kwargs = dict(begin=begin, can_start=lambda: True, enabled=True, radius=radius)
    if kind == "sphere":
        tool = ScreenSphereCutTool(viewer, model, finish=finish, speed=2.0, **kwargs)
    else:
        tool = ScreenCylinderCutTool(viewer, model, **kwargs)
    tool.window = SimpleNamespace(get_size=lambda: SIZE, get_framebuffer_size=lambda: tuple(camera.size))
    return tool, begin, finish


class TestScreenCutRadius(unittest.TestCase):
    def assert_no_cut(self, tool, finish, kind):
        finish.assert_not_called()
        if kind == "sphere":
            self.assertIsNone(tool.advance(0.25))
        else:
            self.assertIsNone(tool.consume())

    def test_drag_previews_at_the_picked_surface_and_release_commits_the_final_radius_once(self):
        for kind in ("sphere", "cylinder"):
            for modifiers in (0, SHIFT):
                with self.subTest(kind=kind, modifiers=modifiers):
                    tool, begin, finish = make_tool(kind)
                    released = []
                    if kind == "sphere":
                        finish.side_effect = lambda tool=tool, released=released: released.append(
                            (tool.center.copy(), tool.direction.copy(), tool.radius, tool.active, tool.resizing)
                        )
                    self.assertTrue(tool.on_mouse_press(*PRESS, LEFT, modifiers))
                    self.assertTrue(tool.active)
                    self.assertTrue(tool.resizing)
                    hit, direction = np.array((0.0, 0.0, -1.0)), tool.direction.copy()
                    np.testing.assert_allclose(tool.center, hit)
                    self.assert_no_cut(tool, finish, kind)
                    for offset, expected in ((25, 0.004 * 2.0**0.25), (50, 0.004 * 2.0**0.5)):
                        self.assertTrue(tool.on_mouse_drag(PRESS[0] + offset, PRESS[1] + 30, 25, 0, LEFT, 0))
                        self.assertAlmostEqual(tool.radius, expected)
                        np.testing.assert_allclose(tool.center, hit)
                        np.testing.assert_array_equal(tool.direction, direction)
                        self.assert_no_cut(tool, finish, kind)
                    # The release may carry movement after the last drag event.
                    self.assertTrue(tool.on_mouse_release(PRESS[0] + 100, PRESS[1], LEFT, 0))
                    self.assertFalse(tool.active)
                    self.assertFalse(tool.resizing)
                    self.assertAlmostEqual(tool.radius, 0.008)
                    begin.assert_called_once()
                    if kind == "sphere":
                        finish.assert_called_once_with()
                        self.assertEqual(len(released), 1)
                        center, requested_direction, radius, active, resizing = released[0]
                        np.testing.assert_array_equal(center, hit)
                        np.testing.assert_array_equal(requested_direction, direction)
                        self.assertAlmostEqual(radius, 0.008)
                        self.assertTrue(active)
                        self.assertTrue(resizing)
                    else:
                        origin, requested_direction, radius = tool.consume()
                        np.testing.assert_array_equal(origin, np.zeros(3))
                        np.testing.assert_array_equal(requested_direction, direction)
                        self.assertAlmostEqual(radius, 0.008)
                        self.assertIsNone(tool.consume())
                    self.assertIsNone(tool.on_mouse_release(PRESS[0] + 100, PRESS[1], LEFT, 0))
                    if kind == "sphere":
                        finish.assert_called_once_with()
                    else:
                        self.assertIsNone(tool.consume())

    def test_drag_grows_and_shrinks_from_the_initial_radius_without_cutting(self):
        for kind in ("sphere", "cylinder"):
            with self.subTest(kind=kind):
                tool, begin, finish = make_tool(kind)
                self.assertTrue(tool.on_mouse_press(*PRESS, LEFT, 0))
                for delta, expected in ((0, 0.004), (100, 0.008), (-100, 0.002), (0, 0.004)):
                    self.assertTrue(tool.on_mouse_drag(PRESS[0] + delta, PRESS[1] + 30, delta, 30, LEFT, SHIFT))
                    self.assertAlmostEqual(tool.radius, expected)
                    np.testing.assert_allclose(tool.center, (0.0, 0.0, -1.0))
                    self.assert_no_cut(tool, finish, kind)
                begin.assert_called_once()

    def test_drag_result_is_independent_of_event_segmentation_depth_and_dpi(self):
        for kind in ("sphere", "cylinder"):
            for depth, scale, offsets in ((0.5, 1, (100,)), (3.0, 2, (25, 70, 100))):
                with self.subTest(kind=kind, depth=depth, scale=scale, offsets=offsets):
                    tool, _, finish = make_tool(kind, depth=depth, scale=scale)
                    tool.on_mouse_press(*PRESS, LEFT, 0)
                    previous = 0
                    for offset in offsets:
                        tool.on_mouse_drag(PRESS[0] + offset, PRESS[1], offset - previous, 0, LEFT, 0)
                        previous = offset
                    self.assert_no_cut(tool, finish, kind)
                    tool.on_mouse_release(PRESS[0] + 100, PRESS[1], LEFT, 0)
                    self.assertAlmostEqual(tool.radius, 0.008)
                    if kind == "sphere":
                        finish.assert_called_once_with()
                    else:
                        self.assertAlmostEqual(tool.consume()[2], 0.008)

    def test_click_without_drag_waits_until_release_and_keeps_the_physical_radius(self):
        for kind in ("sphere", "cylinder"):
            for depth, scale in ((0.5, 1), (3.0, 2)):
                with self.subTest(kind=kind, depth=depth, scale=scale):
                    tool, _, finish = make_tool(kind, depth=depth, scale=scale)
                    tool.on_mouse_press(*PRESS, LEFT, 0)
                    self.assert_no_cut(tool, finish, kind)
                    self.assertAlmostEqual(tool.radius, 0.004)
                    tool.on_mouse_release(*PRESS, LEFT, 0)
                    self.assertAlmostEqual(tool.radius, 0.004)
                    if kind == "sphere":
                        finish.assert_called_once_with()
                    else:
                        self.assertAlmostEqual(tool.consume()[2], 0.004)

    def test_cancel_keeps_the_resized_radius_without_publishing_a_cut(self):
        for kind in ("sphere", "cylinder"):
            for cancel in ("cancel", "on_deactivate", "on_resize", "escape", "disable", "scene"):
                with self.subTest(kind=kind, cancel=cancel):
                    tool, _, finish = make_tool(kind)
                    tool.on_mouse_press(*PRESS, LEFT, 0)
                    tool.on_mouse_drag(PRESS[0] + 100, PRESS[1], 100, 0, LEFT, 0)
                    self.assert_no_cut(tool, finish, kind)
                    if cancel == "on_resize":
                        tool.on_resize(*SIZE)
                    elif cancel == "escape":
                        tool.on_key_press(65307, 0)
                    elif cancel == "disable":
                        tool.enabled = False
                    elif cancel == "scene":
                        tool.viewer.model = object()
                    else:
                        getattr(tool, cancel)()
                    tool.on_mouse_release(PRESS[0] + 100, PRESS[1], LEFT, 0)
                    self.assertFalse(tool.active)
                    self.assertFalse(tool.resizing)
                    self.assertAlmostEqual(tool.radius, 0.008)
                    self.assert_no_cut(tool, finish, kind)

    def test_wrong_button_cannot_start_resize_or_publish_the_left_button_gesture(self):
        for kind in ("sphere", "cylinder"):
            with self.subTest(kind=kind):
                tool, begin, finish = make_tool(kind)
                self.assertIsNone(tool.on_mouse_press(*PRESS, 4, 0))
                self.assertIsNone(tool.on_mouse_release(*PRESS, 4, 0))
                begin.assert_not_called()
                self.assert_no_cut(tool, finish, kind)
                tool.on_mouse_press(*PRESS, LEFT, 0)
                self.assertIsNone(tool.on_mouse_drag(PRESS[0] + 100, PRESS[1], 100, 0, 4, 0))
                self.assertIsNone(tool.on_mouse_release(PRESS[0] + 100, PRESS[1], 4, 0))
                self.assertTrue(tool.active)
                self.assertAlmostEqual(tool.radius, 0.004)
                self.assert_no_cut(tool, finish, kind)
                tool.on_mouse_release(*PRESS, LEFT, 0)
                if kind == "sphere":
                    finish.assert_called_once_with()
                else:
                    self.assertAlmostEqual(tool.consume()[2], 0.004)

    def test_missed_or_blocked_press_cannot_cut_on_drag_or_release(self):
        for kind in ("sphere", "cylinder"):
            for block in ("miss", "behind_camera", "gui", "busy", "disabled", "scene"):
                with self.subTest(kind=kind, block=block):
                    tool, begin, finish = make_tool(kind)
                    if block == "miss":
                        begin.side_effect = None
                        begin.return_value = None
                    elif block == "behind_camera":
                        begin.side_effect = lambda origin, direction: origin - direction
                    elif block == "gui":
                        tool.viewer.gui = SimpleNamespace(is_mouse_capturing=lambda: True)
                    elif block == "busy":
                        tool._can_start = lambda: False
                    elif block == "disabled":
                        tool.enabled = False
                    elif block == "scene":
                        tool.viewer.model = object()
                    tool.on_mouse_press(*PRESS, LEFT, 0)
                    tool.on_mouse_drag(PRESS[0] + 100, PRESS[1], 100, 0, LEFT, 0)
                    self.assert_no_cut(tool, finish, kind)
                    tool.on_mouse_release(PRESS[0] + 100, PRESS[1], LEFT, 0)
                    self.assertFalse(tool.active)
                    self.assertFalse(tool.resizing)
                    self.assertAlmostEqual(tool.radius, 0.004)
                    self.assert_no_cut(tool, finish, kind)

    def test_extreme_drags_clamp_without_overflow_and_can_return_to_the_initial_size(self):
        for kind in ("sphere", "cylinder"):
            with self.subTest(kind=kind):
                tool, _, finish = make_tool(kind)
                tool.on_mouse_press(*PRESS, LEFT, 0)
                for offset, expected in ((1.0e6, 1.0), (-1.0e6, 1.0e-5), (0, 0.004)):
                    tool.on_mouse_drag(PRESS[0] + offset, PRESS[1], offset, 0, LEFT, 0)
                    self.assertAlmostEqual(tool.radius, expected)
                    self.assert_no_cut(tool, finish, kind)

    def test_a_resized_radius_is_used_by_the_next_cut(self):
        for kind in ("sphere", "cylinder"):
            with self.subTest(kind=kind):
                tool, _, finish = make_tool(kind)
                tool.on_mouse_press(*PRESS, LEFT, 0)
                tool.on_mouse_drag(PRESS[0] + 100, PRESS[1], 100, 0, LEFT, 0)
                tool.on_mouse_release(PRESS[0] + 100, PRESS[1], LEFT, 0)
                if kind == "cylinder":
                    self.assertAlmostEqual(tool.consume()[2], 0.008)
                finish.reset_mock()
                tool.on_mouse_press(*PRESS, LEFT, 0)
                self.assertAlmostEqual(tool.radius, 0.008)
                self.assert_no_cut(tool, finish, kind)
                tool.on_mouse_release(*PRESS, LEFT, 0)
                if kind == "sphere":
                    finish.assert_called_once_with()
                else:
                    self.assertAlmostEqual(tool.consume()[2], 0.008)

    def test_programmatically_initialized_sphere_still_advances(self):
        tool, _, finish = make_tool("sphere")
        tool.center = np.array((0.0, 0.0, -1.0))
        tool.direction = np.array((0.0, 0.0, -1.0))
        start, end, radius = tool.advance(0.25)
        self.assertAlmostEqual(radius, 0.004)
        np.testing.assert_allclose(start, (0.0, 0.0, -1.0))
        np.testing.assert_allclose(end - start, 0.004 * tool.direction)
        finish.assert_not_called()

    def test_cylinder_marker_projects_the_world_disk_again_after_camera_motion(self):
        camera = Camera()
        center, direction, radius = np.array((0.0, 0.0, -2.0)), np.array((0.0, 0.0, -1.0)), 0.1
        near = project_cylinder_marker(camera, center, direction, radius, SIZE)
        self.assertEqual(near.shape, (64, 2))
        np.testing.assert_allclose(near.mean(axis=0), np.asarray(SIZE) / 2.0, atol=1.0e-12)
        np.testing.assert_allclose(np.ptp(near, axis=0), (32.0, 32.0), atol=1.0e-10)
        camera.eye[2] = 2.0
        far = project_cylinder_marker(camera, center, direction, radius, SIZE)
        np.testing.assert_allclose(np.ptp(far, axis=0), np.ptp(near, axis=0) / 2.0, atol=1.0e-10)
        camera.eye[0] = 0.5
        moved = project_cylinder_marker(camera, center, direction, radius, SIZE)
        self.assertLess(moved[:, 0].mean(), far[:, 0].mean())
        np.testing.assert_allclose(np.ptp(moved, axis=0), np.ptp(far, axis=0), atol=1.0e-10)
        self.assertIsNone(project_cylinder_marker(camera, -center, direction, radius, SIZE))


if __name__ == "__main__":
    unittest.main()
