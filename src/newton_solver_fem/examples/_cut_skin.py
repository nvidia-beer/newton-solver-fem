# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Place the vertices of an embedded cut surface for drawing and picking, without any contact."""

import warp as wp


@wp.kernel(enable_backward=False)
def _place_vertices(
    q: wp.array[wp.vec3],
    nodes: wp.array2d[int],
    weights: wp.array[wp.vec4],
    count: wp.array[int],
    points: wp.array[wp.vec3],
):
    vertex = wp.tid()
    point = wp.vec3(0.0)
    if vertex < 3 * count[0]:
        for corner in range(4):
            point += weights[vertex][corner] * q[nodes[vertex, corner]]
    points[vertex] = point


class CutSkin:
    """Vertex positions of a reserved cut surface, with the surface interface of ``CutSurfaceContact``.

    A surface vertex is the point ``sum_k w_k q[node_k]`` of the four basis nodes of its fragment. The three
    vertices of every triangle beyond ``surface.count`` are placed at the origin, so that an index buffer that
    lists all reserved triangles draws nothing for them.

    Args:
        surface: Triangles as ``CutSurfaceContact.reserve_surface`` returns them, with T reserved triangles:
            ``vertex_nodes`` int, shape (3 T, 4), ``weights`` vec4, shape (3 T,), ``components``, shape (T,),
            and ``count`` int, shape (1,), the number of triangles in use.

    Attributes:
        capacity: Number T of reserved triangles.
        points: Vertex positions [m], vec3, shape (3 T,), on the device of the surface; valid after
            :meth:`update_surface`.
    """

    def __init__(self, surface):
        self.surface = surface
        self.device = surface.vertex_nodes.device
        self.capacity = surface.components.shape[0]
        self.points = wp.zeros(3 * self.capacity, dtype=wp.vec3, device=self.device)

    def update_surface(self, q: wp.array) -> wp.array:
        """Place the vertices at the node positions ``q`` [m], vec3, one per model particle; return ``points``."""
        if self.capacity:
            surface = self.surface
            wp.launch(
                _place_vertices,
                dim=3 * self.capacity,
                inputs=[q, surface.vertex_nodes, surface.weights, surface.count],
                outputs=[self.points],
                device=self.device,
            )
        return self.points
