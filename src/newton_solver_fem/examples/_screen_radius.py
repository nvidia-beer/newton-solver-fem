# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""World-space tool radius adjusted by horizontal mouse movement."""

import numpy as np

from ._screen_pick import ScreenTool


class ScreenRadiusTool(ScreenTool):
    """Share radius dragging between the sphere and cylinder cutting tools.

    A hundred logical window pixels doubles/halves the starting radius. Camera
    distance, projection and framebuffer scale do not enter this calculation.
    """

    def __init__(self, radius):
        self.radius = float(radius)
        if not np.isfinite(self.radius) or not 1.0e-5 <= self.radius <= 1.0:
            raise ValueError("The tool radius must be finite and between 0.00001 and 1 metre")
        self._radius_drag = None

    @property
    def resizing(self):
        return self._radius_drag is not None

    def _begin_radius_drag(self, x):
        self._radius_drag = (float(x), self.radius)

    def _resize_radius(self, x):
        if self.resizing and np.isfinite(x):
            start_x, start_radius = self._radius_drag
            # Clamp before exponentiation so very long drags cannot overflow.
            exponent = np.clip(np.log2(start_radius) + (x - start_x) / 100.0, np.log2(1.0e-5), 0.0)
            self.radius = float(np.exp2(exponent))

    def _end_radius_drag(self):
        self._radius_drag = None

    def radius_gui(self, imgui):
        imgui.text_wrapped("Left-drag on the body to resize: right grows, left shrinks. Release to cut. Esc cancels.")
        imgui.text(f"Tool radius: {1000.0 * self.radius:.2f} mm")
