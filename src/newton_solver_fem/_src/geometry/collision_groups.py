# SPDX-FileCopyrightText: Copyright (c) 2026 FastCollision Contributors
# SPDX-License-Identifier: MIT
# Adapted from fast-collision-detection/core/src/collision_mesh.cpp (06f98e3).
# See THIRD_PARTY_NOTICES for the license and scope of the adaptation.
"""Connected surface groups keep separating pieces in distinct BVH subtrees."""

import numpy as np


def vertex_groups(vertex_count, edges):
    """Label every vertex by an edge-connected component, including isolated vertices.

    This is the component-first construction used by FastCollision's BVH8,
    expressed as a host BFS over compressed adjacency. Groups only influence
    tree construction and query scheduling, never contact filtering.
    """
    edges = np.asarray(edges, dtype=np.int32).reshape(-1, 2)
    sources = np.concatenate((edges[:, 0], edges[:, 1]))
    targets = np.concatenate((edges[:, 1], edges[:, 0]))
    order = np.argsort(sources, kind="stable")
    targets = targets[order]
    offsets = np.searchsorted(sources[order], np.arange(vertex_count + 1))
    groups = np.full(vertex_count, -1, dtype=np.int32)
    queue = np.empty(vertex_count, dtype=np.int32)
    component = 0
    for vertex in range(vertex_count):
        if groups[vertex] >= 0:
            continue
        groups[vertex] = component
        queue[0] = vertex
        head, tail = 0, 1
        while head < tail:
            current = queue[head]
            head += 1
            for neighbor in targets[offsets[current] : offsets[current + 1]]:
                if groups[neighbor] < 0:
                    groups[neighbor] = component
                    queue[tail] = neighbor
                    tail += 1
        component += 1
    return groups
