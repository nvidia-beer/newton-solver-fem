# SPDX-License-Identifier: Apache-2.0
"""Embedded floor and material grips for the Metal time step."""

import mlx.core as mx
import numpy as np

from ....cutting import EmbeddedPlaneContact

_transpose = mx.fast.metal_kernel(
    name="newton_fem_load_transpose",
    input_names=["values", "weights", "offsets", "entries", "gradient"],
    output_names=["result"],
    source="""
    #pragma clang fp reassociate(off)
    uint node = thread_position_in_grid.x;
    if (node >= gradient_shape[0]) return;
    // One writer per node. Accumulate samples in their original order, without float atomics.
    float3 sum = 0, correction = 0;
    for (int k = offsets[node]; k < offsets[node+1]; ++k) {
        int entry = entries[k], sample = entry / 4;
        float3 push;
        if (FLOOR) push = float3(0, 0, values[sample]);
        else push = float3(((device const packed_float3*)values)[sample]);
        float3 term = weights[entry] * push - correction;
        float3 next = sum + term;
        correction = (next - sum) - term;
        sum = next;
    }
    ((device packed_float3*)result)[node] = float3(((device const packed_float3*)gradient)[node]) + sum;
    """,
)


class _Samples:
    """Four-node basis and its transpose, with the particle pool remapped to active rows."""

    def __init__(self, nodes, weights, rows, count):
        if np.any((nodes < 0) | (nodes >= len(rows))):
            raise ValueError("Metal surface loads reference a particle outside the model.")
        bound = rows[nodes]
        if np.any((bound < 0) & (weights != 0)):
            raise ValueError("Metal surface loads cannot reference inactive particles with nonzero weights.")
        used = np.flatnonzero(weights)
        ids = bound.ravel()[used]
        offsets = np.zeros(count + 1, dtype=np.int32)
        offsets[1:] = np.cumsum(np.bincount(ids, minlength=count))
        self.nodes = mx.array(np.maximum(bound, 0))
        self.weights = mx.array(weights)
        self.offsets = mx.array(offsets)
        self.entries = mx.array(used[np.argsort(ids, kind="stable")], dtype=mx.int32)

    def add(self, gradient, values):
        return _transpose(
            inputs=[values, self.weights, self.offsets, self.entries, gradient],
            template=[("FLOOR", values.ndim == 1)],
            grid=(len(gradient), 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[gradient.shape],
            output_dtypes=[mx.float32],
        )[0]


class Floor:
    def __init__(self, floor, model, rows, count):
        if not isinstance(floor, EmbeddedPlaneContact):
            raise ValueError("MetalPhysics.floor must be an EmbeddedPlaneContact.")
        floor.check_topology(model)
        self.samples = _Samples(floor.nodes.numpy(), floor.weights.numpy(), rows, count)
        self.height = floor.height
        self.stiffness = mx.array(floor.sample_stiffness.numpy().astype(np.float32))

    def add_gradient(self, x, gradient):
        samples = self.samples
        gap = mx.sum(x[:, 2][samples.nodes] * samples.weights, axis=1) - self.height
        return samples.add(gradient, self.stiffness * mx.minimum(gap, 0.0))


def _limit(delta, reach):
    distance = mx.linalg.norm(delta, axis=1, keepdims=True)
    return delta * mx.where(distance > reach, reach / mx.where(distance > 0, distance, 1.0), 1.0)


class Grips:
    """Snapshot mutable anchors once per substep, including after a cut remaps a grip."""

    def __init__(self, holds, rows, count):
        enabled = holds.enabled.numpy() != 0
        weights = holds.weights.numpy().copy()
        weights[~enabled] = 0
        nodes = np.where(enabled[:, None], holds.nodes.numpy(), 0)
        self.samples = _Samples(nodes, weights, rows, count)
        self.fractions = mx.array(np.where(enabled, holds.fractions.numpy(), np.float32(0)))[:, None]
        self.offsets = mx.array(holds.offsets.numpy())
        self.driven = mx.array(holds.driven.numpy())
        self.slots = holds.samples_per_grip
        self.stiffness = holds.stiffness

    def _centers(self, x):
        samples = self.samples
        return mx.sum(x[samples.nodes] * samples.weights[:, :, None], axis=1) - self.offsets

    def advance(self, holds, start, dt):
        delta = mx.array(holds.requested.numpy()) - self.driven
        target = self.driven + _limit(delta, holds.maximum_speed * dt)
        if np.isfinite(holds.maximum_force):
            share = mx.sum(self.fractions.reshape(-1, self.slots, 1), axis=1)
            centers = (self.fractions * self._centers(start)).reshape(-1, self.slots, 3)
            center = mx.sum(centers, axis=1) / mx.where(share > 0, share, 1.0)
            limited = center + _limit(target - center, holds.maximum_force / self.stiffness)
            target = mx.where(share > 0, limited, target)
        self.driven = target

    def add_gradient(self, x, gradient):
        error = self._centers(x) - mx.repeat(self.driven, self.slots, axis=0)
        return self.samples.add(gradient, self.stiffness * self.fractions * error)
