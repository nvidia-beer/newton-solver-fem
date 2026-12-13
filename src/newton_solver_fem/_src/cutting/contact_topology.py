# SPDX-License-Identifier: Apache-2.0

"""Identify shared embedded surface vertices without welding cut lips."""

from itertools import product

import numpy as np


def build_surface_vertex_ids(surface, count):
    """Return host int32 IDs for triangle-local vertices; inactive slots are -1.

    Vertices are identified by their affine binding to the actual mechanical
    node IDs, not by world or reference positions or connected-component labels.
    Thus copies of a shared mesh vertex match across parent tetrahedra, while
    coincident vertices with independently duplicated cut-side nodes remain
    distinct. Repeated binding nodes are combined and weights within 1e-6 are
    treated as equal, including tiny coefficients at a parent-face boundary.

    This is a host topology operation for construction and accepted topology
    changes, outside capture. Assign its result into persistent device storage.
    The IDs describe shared endpoints, not all local surface adjacency: equal
    mechanical support alone does not make two distinct surface points adjacent.
    """
    capacity = surface.components.shape[0]
    if not isinstance(count, (int, np.integer)) or count < 0 or count > capacity:
        raise ValueError("triangle count must fit the surface capacity")
    result = np.full(3 * capacity, -1, dtype=np.int32)
    if count == 0:
        return result
    nodes = surface.vertex_nodes.numpy()
    weights = surface.weights.numpy()
    if nodes.shape != (3 * capacity, 4) or weights.shape != (3 * capacity, 4):
        raise ValueError("surface bindings must have four nodes and weights per triangle vertex")
    if not np.issubdtype(nodes.dtype, np.integer):
        raise ValueError("surface binding node IDs must be integers")
    tolerance = 1.0e-6
    buckets = {}
    representatives = []
    neighbors = {size: tuple(product((-1, 0, 1), repeat=size - 1)) for size in range(1, 5)}
    for vertex in range(3 * count):
        combined = {}
        for node, weight in zip(nodes[vertex], weights[vertex], strict=True):
            weight = float(weight)
            if not np.isfinite(weight) or weight < -tolerance:
                raise ValueError("surface binding weights must be finite and nonnegative")
            node = int(node)
            if node < 0:
                if abs(weight) > tolerance:
                    raise ValueError("active surface binding node IDs must be nonnegative")
            else:
                combined[node] = combined.get(node, 0.0) + weight
        if any(weight < -tolerance for weight in combined.values()):
            raise ValueError("surface binding weights must be nonnegative")
        combined = {node: weight for node, weight in combined.items() if weight > tolerance}
        support = tuple(sorted(combined))
        binding = np.array([combined[node] for node in support], dtype=np.float64)
        total = binding.sum()
        if not support or abs(total - 1.0) > 4.0 * tolerance:
            raise ValueError("surface binding weights must sum to one")
        binding /= total
        # The final weight follows from partition of unity. Probe neighboring
        # bins so equal weights on opposite rounding boundaries still match.
        cell = tuple(np.floor(binding[:-1] / tolerance).astype(np.int64))
        identifier = None
        for offset in neighbors[len(support)]:
            key = (support, tuple(index + shift for index, shift in zip(cell, offset, strict=True)))
            for candidate in buckets.get(key, ()):
                if np.max(np.abs(binding - representatives[candidate])) <= tolerance:
                    identifier = candidate if identifier is None else min(identifier, candidate)
        if identifier is None:
            identifier = len(representatives)
            representatives.append(binding)
            buckets.setdefault((support, cell), []).append(identifier)
        result[vertex] = identifier
    return result
