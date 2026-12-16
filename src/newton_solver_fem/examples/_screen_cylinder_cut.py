# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Press to place a cylinder, drag to scale it, and release to drill through."""

from collections import deque
from collections.abc import Callable

import numpy as np

from ._screen_radius import ScreenRadiusTool


def project_cylinder_marker(camera, center, direction, radius, scene_size):
    """Project the entry disk's world-space rim to scene pixels, including camera changes."""
    axis = np.eye(3)[np.argmin(np.abs(direction))]
    u = np.cross(direction, axis)
    u /= np.linalg.norm(u)
    v = np.cross(direction, u)
    angles = np.arange(64) * (2.0 * np.pi / 64)
    points = center + radius * (np.cos(angles)[:, None] * u + np.sin(angles)[:, None] * v)
    view = camera.get_view_matrix().reshape((4, 4), order="F")
    projection = camera.get_projection_matrix().reshape((4, 4), order="F")
    clip = np.column_stack((points, np.ones(len(points)))) @ view.T @ projection.T
    if np.any(clip[:, 3] <= 0.0) or np.any(np.abs(clip[:, 2]) > clip[:, 3]):
        return None
    return (clip[:, :2] / clip[:, 3, None] + 1.0) * np.asarray(scene_size) / 2.0


class ScreenCylinderCutTool(ScreenRadiusTool):
    """Preview a cylinder during a left drag and submit one cut on release.

    ``begin(origin, direction)`` returns the first visible surface point [m], or
    ``None``. The world radius persists across camera movements and picks.
    Left-drag changes it from horizontal mouse movement without cutting.
    The caller consumes ``(origin, direction, radius)``
    and removes material through the object's full depth along that ray.

    Press fixes the ray and starts the preview. Release submits one request
    with the final radius and clears the marker. Cancellation clears both
    markers and requests. Hover only previews the next click.
    """

    def __init__(
        self,
        viewer,
        model,
        *,
        begin: Callable[[np.ndarray, np.ndarray], np.ndarray | None],
        can_start: Callable[[], bool],
        enabled: bool,
        radius: float = 0.004,
    ):
        super().__init__(radius)
        self.viewer, self.model = viewer, model
        self.window = getattr(getattr(viewer, "renderer", None), "window", None)
        self._begin, self._can_start = begin, can_start
        self.center = self.origin = self.direction = None
        self._pending = deque()
        self._pressed = False
        self._enabled = bool(enabled)
        self._left, self._escape, self._handled = 1, 65307, True
        if self.window is not None:
            import pyglet  # noqa: PLC0415

            self._left, self._escape = pyglet.window.mouse.LEFT, pyglet.window.key.ESCAPE
            self._handled = pyglet.event.EVENT_HANDLED
            self.window.push_handlers(
                on_mouse_motion=self.on_mouse_motion,
                on_mouse_press=self.on_mouse_press,
                on_mouse_drag=self.on_mouse_drag,
                on_mouse_release=self.on_mouse_release,
                on_key_press=self.on_key_press,
                on_deactivate=self.on_deactivate,
                on_resize=self.on_resize,
            )
            viewer.register_ui_callback(self.draw_overlay, position="free")

    @property
    def enabled(self):
        return self._enabled

    @enabled.setter
    def enabled(self, value):
        self._enabled = bool(value)
        if not self._enabled:
            self.cancel()

    @property
    def active(self):
        return self._pressed and self.center is not None

    def _clear_marker(self):
        self.center = self.origin = self.direction = None

    def cancel(self):
        self._clear_marker()
        self._end_radius_drag()
        self._pending.clear()
        self._pressed = False

    def consume(self):
        """Return one clicked ray and radius [m], or ``None`` when idle."""
        if not self._owns_scene() or not self.enabled:
            self.cancel()
            return None
        return self._pending.popleft() if self._pending else None

    def _pick(self, x, y):
        self._clear_marker()
        window_size = self.window.get_size()
        if not 0 <= x <= window_size[0] or not 0 <= y <= window_size[1]:
            return
        try:
            origin, direction = self._ray(x, y)
        except ValueError:
            return
        hit = self._begin(origin, direction)
        if hit is None:
            return
        hit = np.asarray(hit, dtype=np.float64)
        if hit.shape != (3,) or not np.isfinite(hit).all():
            self.cancel()
            raise ValueError("The cylinder picking backend must return a finite world point or None")
        if np.dot(hit - origin, direction) <= 0.0:
            return
        self.origin, self.direction, self.center = origin.copy(), direction.copy(), hit.copy()

    def on_mouse_motion(self, x, y, dx, dy):
        if not self._owns_scene():
            self.cancel()
            return None
        if not self.enabled or self._pressed:
            return None
        if self._gui_capturing() or not self._can_start():
            self._clear_marker()
            return None
        self._pick(x, y)
        return None

    def on_mouse_press(self, x, y, button, modifiers):
        if not self._owns_scene():
            self.cancel()
            return None
        if not self.enabled or button != self._left or self._gui_capturing():
            return None
        if self._pressed:
            return self._handled
        self._pressed = True
        self._pointer(x, y)
        if not self._can_start():
            self._clear_marker()
            return self._handled
        self._pick(x, y)
        if self.center is not None:
            self._begin_radius_drag(x)
        return self._handled

    def on_mouse_drag(self, x, y, dx, dy, buttons, modifiers):
        if not self._owns_scene():
            self.cancel()
            return None
        if not self._pressed and not buttons & self._left:
            self._clear_marker()
            return None
        if not self._pressed or not buttons & self._left:
            return None
        self._pointer(x, y)
        self._resize_radius(x)
        return self._handled

    def on_mouse_release(self, x, y, button, modifiers):
        if not self._owns_scene():
            self.cancel()
            return None
        if not self._pressed or button != self._left:
            return None
        self._pointer(x, y)
        self._resize_radius(x)
        if self.active:
            self._pending.append((self.origin.copy(), self.direction.copy(), self.radius))
        self._end_radius_drag()
        self._pressed = False
        self._clear_marker()
        return self._handled

    def on_key_press(self, symbol, modifiers):
        if not self._owns_scene():
            self.cancel()
            return None
        if self.enabled and symbol == self._escape:
            other_gesture = not self._can_start()
            self.cancel()
            # Let a lower attachment handler cancel its active grab. The line
            # helper below it still reserves Escape when every tool is idle.
            return None if other_gesture else self._handled
        return None

    def draw_overlay(self, imgui):
        if not self._owns_scene():
            self.cancel()
            return
        if self.center is None or not self.enabled:
            return
        if not self._pressed and self._gui_capturing():
            self._clear_marker()
            return
        origin, size = self._scene()
        pixels = project_cylinder_marker(self.viewer.camera, self.center, self.direction, self.radius, size)
        if pixels is None:
            return
        pixels += origin
        pixels[:, 1] = self.window.get_framebuffer_size()[1] - pixels[:, 1]
        viewport = imgui.get_main_viewport()
        pixels += (viewport.pos.x, viewport.pos.y)
        rim = [imgui.ImVec2(*point) for point in pixels]
        draw = imgui.get_foreground_draw_list()
        outline = imgui.color_convert_float4_to_u32(imgui.ImVec4(0.05, 0.05, 0.05, 0.95))
        blue = imgui.color_convert_float4_to_u32(imgui.ImVec4(0.15, 0.5, 1.0, 1.0))
        draw.add_polyline(rim, outline, thickness=4.0, flags=imgui.ImDrawFlags_.closed)
        draw.add_polyline(rim, blue, thickness=2.0, flags=imgui.ImDrawFlags_.closed)

    def gui(self, imgui):
        imgui.text_wrapped("Press on the body to place a cylindrical hole along the viewing direction.")
        imgui.text_wrapped("The blue outline previews its size. Only releasing the mouse drills through the body.")
        self.radius_gui(imgui)
