# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# The contact potential is adapted and modified from NeDO (https://github.com/zhojyu/nedo).
"""Frictionless cubic penalty on embedded contact pairs, evaluated on the Apple GPU."""

import mlx.core as mx
import numpy as np

from ..contact.embedded_contact import EmbeddedSelfContactPenalty
from .distances import DISTANCES

_pushes = mx.fast.metal_kernel(
    name="newton_fem_contact_pushes",
    input_names=["points", "pairs", "faces", "edges", "radius", "stiffness", "units_per_load"],
    output_names=["sums"],
    atomic_outputs=True,
    header=DISTANCES
    + r"""
    inline void add_push(device atomic_uint* sums, uint proxy, float3 push, float per_load, float units_per_load) {
        float3 units = round((push * per_load) * units_per_load);
        for (uint i = 0; i < 3; ++i) {
            ulong bits = ulong(long(units[i]));
            if (bits == 0) continue;
            device atomic_uint* words = sums + 6 * proxy + 2 * i;
            uint lo = uint(bits), hi = uint(bits >> 32);
            // Every wrap of the low word contributes one carry, whatever the order
            // of the threads. No thread reads the combined sum until the next kernel.
            uint old = atomic_fetch_add_explicit(words, lo, memory_order_relaxed);
            atomic_fetch_add_explicit(words + 1, hi + uint(old + lo < old), memory_order_relaxed);
        }
    }
    """,
    source=r"""
    uint slot = thread_position_in_grid.x;
    int first = pairs[2 * slot], second = pairs[2 * slot + 1];
    device const packed_float3* x = (device const packed_float3*)points;
    int4 ids;
    float4 factors;
    float3 delta;
    if (first >= 0) {
        ids = int4(first, faces[3 * second], faces[3 * second + 1], faces[3 * second + 2]);
        float3 weights;
        delta = vt_separation(x[ids.x], x[ids.y], x[ids.z], x[ids.w], weights);
        factors = float4(-1.0f, weights);
    } else {
        int edge = -1 - first;
        ids = int4(edges[2 * edge], edges[2 * edge + 1], edges[2 * second], edges[2 * second + 1]);
        float s, t;
        delta = ee_separation(x[ids.x], x[ids.y], x[ids.z], x[ids.w], s, t);
        factors = float4(s - 1.0f, -s, 1.0f - t, t);
    }
    float distance = precise::sqrt(dot(delta, delta));
    if (distance <= 0.0f || distance >= radius || stiffness == 0.0f) return;
    float penetration = radius - distance;
    float load = stiffness * penetration * penetration / radius;
    float per_load = 1.0f / (stiffness * radius);
    if (load <= 0.0f || !isfinite(per_load)) return;
    float3 push = (load / distance) * delta;
    for (uint j = 0; j < 4; ++j)
        add_push(sums, ids[j], factors[j] * push, per_load, units_per_load);
    """,
)

_transpose = mx.fast.metal_kernel(
    name="newton_fem_contact_transpose",
    input_names=["gradient", "offsets", "proxies", "weights", "sums", "radius", "stiffness", "units_per_load"],
    output_names=["result"],
    source=r"""
    uint row = thread_position_in_grid.x;
    float3 value = ((device const packed_float3*)gradient)[row];
    float per_load = 1.0f / (stiffness * radius);
    if (offsets[row] < offsets[row + 1] && isfinite(per_load) && per_load > 0.0f) {
        float3 total = 0.0f;
        for (int k = offsets[row]; k < offsets[row + 1]; ++k) {
            float3 load;
            for (uint i = 0; i < 3; ++i) {
                uint pos = 6 * proxies[k] + 2 * i;
                ulong bits = (ulong(sums[pos + 1]) << 32) | ulong(sums[pos]);
                load[i] = float(as_type<long>(bits)) / units_per_load / per_load;
            }
            total += weights[k] * load;
        }
        value += total;
    }
    ((device packed_float3*)result)[row] = value;
    """,
)


class MetalPenalty:
    """Evaluate a Warp embedded penalty from compact detector pairs and already embedded positions.

    Topology and transpose rows are copied once; the CPU Warp stiffness is read at each call. Both kernels
    run on Metal. As in SelfContactPenalty, the detector's row capacities bound the fixed-point sum. Metal
    has no FP64: conversion to and from the integer units uses FP32, and closest-point rounding can also
    differ from Warp. Integer addition is exact and each node gathers proxies in Warp's fixed order.
    """

    def __init__(self, contact: EmbeddedSelfContactPenalty):
        if not isinstance(contact, EmbeddedSelfContactPenalty):
            raise ValueError("Metal contact requires an EmbeddedSelfContactPenalty.")
        if not contact.device.is_cpu or not mx.metal.is_available():
            raise ValueError("Metal contact requires a CPU Warp model and an available Apple Metal GPU.")
        embedding = contact.embedding
        self._rows = embedding.row_count
        self._points = embedding.proxy_count
        self._radius = contact.radius
        self._stiffness = contact.stiffness.numpy()
        self._units_per_load = contact._penalty._units_of_load
        # Include empty transpose rows so each thread can copy or update its own gradient.
        offsets = np.zeros(self._rows + 1, dtype=np.int32)
        offsets[1:] = np.cumsum(embedding.supports.numpy(), dtype=np.int32)
        self._offsets = mx.array(embedding._support_offsets.numpy()[offsets])
        self._proxies = mx.array(embedding._support_proxies.numpy())
        self._weights = mx.array(embedding._support_weights.numpy())
        self._faces = mx.array(embedding.surface.faces.numpy())
        self._edges = mx.array(embedding.surface.edges.numpy())

    def add_gradient(self, gradient: mx.array, points: mx.array, pairs: mx.array) -> mx.array:
        """Return gradient + dE/dq [N] for (vertex, face) and (-1-edge, other) detector entries."""
        if not all(isinstance(x, mx.array) for x in (gradient, points, pairs)):
            raise TypeError("Metal contact requires MLX arrays.")
        if gradient.shape != (self._rows, 3) or gradient.dtype != mx.float32:
            raise ValueError("Metal contact requires a float32 gradient per active node.")
        if points.shape != (self._points, 3) or points.dtype != mx.float32:
            raise ValueError("Metal contact requires a float32 position per proxy.")
        if pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype != mx.int32:
            raise ValueError("Metal contact requires compact int32 pairs of shape (count, 2).")
        if len(pairs) == 0:
            return mx.array(gradient)
        params = [self._radius, float(self._stiffness[0]), self._units_per_load]
        sums = _pushes(
            inputs=[points, pairs, self._faces, self._edges, *params],
            grid=(len(pairs), 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(self._points, 3, 2)],
            output_dtypes=[mx.uint32],
            init_value=0,
            stream=mx.gpu,
        )[0]
        return _transpose(
            inputs=[gradient, self._offsets, self._proxies, self._weights, sums, *params],
            grid=(self._rows, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[gradient.shape],
            output_dtypes=[mx.float32],
            stream=mx.gpu,
        )[0]
