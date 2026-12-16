# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""All unfiltered vertex-triangle and edge-edge contacts on the Apple GPU."""

import mlx.core as mx
import numpy as np

from ..contact.detection import _morton_order
from .distances import DISTANCES

# A complete binary heap, root 1, leaves in rest Morton order. Each dispatch
# refits up to six levels: a lane starts with one primitive (or two roots from
# the preceding dispatch) and each shuffle combines sibling subtrees. Empty
# leaves are the identity for union. Store levels in increasing heap order.
_refit = mx.fast.metal_kernel(
    name="newton_fem_contact_refit",
    input_names=["points", "indices", "order", "previous", "width"],
    output_names=["boxes"],
    source="""
    uint i = thread_position_in_grid.x, n = width;
    uint first = max(n / 32, 1u);
    float3 lo = INFINITY, hi = -INFINITY;
    if (LEAVES) {
        if (i < order_shape[0]) {
            device const packed_float3* x = (device const packed_float3*)points;
            int base = order[i] * indices_shape[1];
            for (int k = 0; k < indices_shape[1]; ++k) {
                float3 p = x[indices[base+k]];
                lo = min(lo, p);
                hi = max(hi, p);
            }
        }
    } else if (i < n) {
        device const float4* b = (device const float4*)previous + 4*i;
        lo = min(b[0].xyz, b[2].xyz);
        hi = max(b[1].xyz, b[3].xyz);
    }
    for (uint step = 1; step <= min(n, 32u); step *= 2) {
        if (step > 1) {
            lo = min(lo, simd_shuffle_xor(lo, ushort(step/2)));
            hi = max(hi, simd_shuffle_xor(hi, ushort(step/2)));
        }
        if (i < n && (i & (step - 1)) == 0) {
            uint node = (n + i) / step;
            device float4* b = (device float4*)boxes + 2*(node-first);
            b[0] = float4(lo, 0);
            b[1] = float4(hi, 0);
        }
    }
    """,
)

_query = mx.fast.metal_kernel(
    name="newton_fem_contact_query",
    input_names=["points", "vertices", "indices", "order", "rows", "offsets", "excluded", "boxes", "radius"],
    output_names=["hits", "counts", "dropped"],
    header=DISTANCES,
    source="""
    #pragma clang fp contract(off) reassociate(off)
    int row = rows[thread_position_in_grid.x];
    device const packed_float3* x = (device const packed_float3*)points;
    float3 a = x[EE ? indices[2*row] : vertices[row]];
    float3 b = EE ? float3(x[indices[2*row+1]]) : a;
    float3 lo = min(a,b), hi = max(a,b);
    float3 mag = max(abs(lo), abs(hi));
    float reach = radius + 4.f * FLT_EPSILON * (max(mag.x, max(mag.y, mag.z)) + radius);
    lo -= reach;
    hi += reach;

    device int* list = hits + row*CAPACITY;
    int found = 0;
    uint leaf = boxes_shape[0]/2;
    uint node = 1;
    do {
        device const float4* box = (device const float4*)boxes + 2*node;
        bool overlap = all(lo <= box[1].xyz) && all(hi >= box[0].xyz);
        if (overlap && node < leaf) {
            node *= 2;
            continue;
        }
        uint slot = node - leaf;
        // Depth-first successor: climb past all right children and visit
        // the next right sibling. Past the rightmost node we get 1 again.
        node = (node + 1) >> ctz(node + 1);
        if (!overlap || slot >= order_shape[0]) continue;
        int id = order[slot];
        if (EE && id <= row) continue;
        int left = offsets[row], end = offsets[row+1], right = end;
        while (left < right) {
            int middle = left + (right-left)/2;
            if (excluded[middle] < id) left = middle+1;
            else right = middle;
        }
        if (left < end && excluded[left] == id) continue;

        float3 separation;
        if (EE) {
            float s, t;
            separation = ee_separation(a, b, x[indices[2*id]], x[indices[2*id+1]], s, t);
        } else {
            float3 w;
            separation = vt_separation(a, x[indices[3*id]], x[indices[3*id+1]], x[indices[3*id+2]], w);
        }
        if (precise::sqrt(dot(separation, separation)) < radius) {
            // Keep the lowest ids even after overflow, and keep counting.
            int j = min(found++, CAPACITY);
            if (j == CAPACITY && id > list[j-1]) continue;
            j = min(j, CAPACITY-1);
            while (j > 0 && list[j-1] > id) {
                list[j] = list[j-1];
                --j;
            }
            list[j] = id;
        }
    } while (node != 1);
    counts[row] = min(found, CAPACITY);
    dropped[row] = max(found-CAPACITY, 0);
    """,
)

_pack = mx.fast.metal_kernel(
    name="newton_fem_contact_pack",
    input_names=["vertices", "vt", "ee", "ends", "limit"],
    output_names=["pairs", "slots"],
    source="""
    int i = thread_position_in_grid.x, edge = i - vertices_shape[0];
    int start = i ? ends[i-1] : 0, end = ends[i];
    if (start >= end) return;
    int key = edge < 0 ? vertices[i] : -1-edge;
    int base = edge < 0 ? i*vt_shape[1] : edge*ee_shape[1];
    device const int* row = (edge < 0 ? vt : ee) + base;
    for (int k = start; k < end; ++k) {
        slots[k] = base + k-start;
        if (k < limit) {
            pairs[2*k] = key;
            pairs[2*k+1] = row[k-start];
        }
    }
    """,
)


class _Tree:
    """One fixed topology and its query rows, ordered for SIMD coherence."""

    def __init__(self, rest, indices, vertices, offsets, excluded, capacity):
        self.ee = indices.shape[1] == 2
        self.capacity = capacity
        order = _morton_order(rest[indices].mean(axis=1))
        self.order = mx.array(order, dtype=mx.int32)
        self.indices = mx.array(indices)
        self.rows = self.order if self.ee else mx.array(_morton_order(rest[vertices]), dtype=mx.int32)
        self.filters = mx.array(offsets.numpy()), mx.array(excluded.numpy())
        self.width = 1 << (len(order) - 1).bit_length()

    def query(self, points, vertices, radius):
        parts = []
        n = self.width
        while n:
            first = max(n // 32, 1)
            boxes = _refit(
                inputs=[points, self.indices, self.order, parts[-1] if parts else points, n],
                template=[("LEAVES", not parts)],
                grid=(max(n, 32), 1, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[(2 * n - first, 8)],
                output_dtypes=[mx.float32],
            )[0]
            parts.append(boxes)
            n = first // 2
        heap = mx.concatenate([mx.zeros((1, 8)), *reversed(parts)])
        count = len(self.rows)
        return _query(
            inputs=[points, vertices, self.indices, self.order, self.rows, *self.filters, heap, radius],
            template=[("EE", self.ee), ("CAPACITY", self.capacity)],
            grid=(count, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(count, self.capacity), (count,), (count,)],
            output_dtypes=[mx.int32] * 3,
        )


class MetalDetector:
    """Refit and query on Metal; publish the latest detection to Warp on request."""

    def __init__(self, detector):
        if not detector.device.is_cpu or not mx.metal.is_available():
            raise ValueError("Metal contact detection needs CPU Warp buffers and an available Apple GPU.")
        self.detector = detector
        self._pending = None
        s = detector.surface
        rest, vertices = s.rest_positions.numpy(), s.vertices.numpy()
        with mx.stream(mx.gpu):
            self._vertices = mx.array(vertices)
            self._vt = _Tree(rest, s.faces.numpy(), vertices, s.vt_filter_offsets, s.vt_filter, detector.vt_capacity)
            self._ee = _Tree(rest, s.edges.numpy(), vertices, s.ee_filter_offsets, s.ee_filter, detector.ee_capacity)

    def detect(self, points):
        """Return compact int32 pairs in row order, or raise after publishing overflow diagnostics."""
        d = self.detector
        if points.dtype != mx.float32 or points.shape != (d.surface.vertex_count, 3):
            raise ValueError("Metal detection requires a float32 position for every proxy.")
        with mx.stream(mx.gpu):
            vt, nv, dv = self._vt.query(points, self._vertices, d.query_radius)
            ee, ne, de = self._ee.query(points, self._vertices, d.query_radius)
            ends = mx.cumsum(mx.concatenate([nv, ne]))
            total, lost_vt, lost_ee = mx.stack([ends[-1], mx.sum(dv), mx.sum(de)]).tolist()
            size = min(total, d.pair_capacity)
            if size:
                pairs, slots = _pack(
                    inputs=[self._vertices, vt, ee, ends, size],
                    grid=(len(ends), 1, 1),
                    threadgroup=(128, 1, 1),
                    output_shapes=[(size, 2), (total,)],
                    output_dtypes=[mx.int32, mx.int32],
                )
            else:
                pairs = mx.zeros((0, 2), dtype=mx.int32)
                slots = mx.zeros((0,), dtype=mx.int32)
        # A complete list and its destinations suffice to publish the rows,
        # freeing both large row tables as soon as the pack kernel finishes.
        self._pending = points, nv, ne, pairs, slots, (vt, ee) if size < total else None
        if lost_vt or lost_ee or size < total:
            self.publish()
            d.overflow.numpy()[:] += (lost_vt, lost_ee)
            d.list_overflow.numpy()[0] += int(size < total)
            raise RuntimeError(
                f"Metal contact overflow: dropped {lost_vt} vertex-triangle and {lost_ee} edge-edge pairs; "
                f"{total} stored pairs for list capacity {d.pair_capacity}."
            )
        return pairs

    def publish(self):
        """Copy valid rows and the pair list only once, after the last detection."""
        if self._pending is None:
            return
        points, nv, ne, pairs, slots, incomplete = self._pending
        d = self.detector
        d.reference.numpy()[:] = np.asarray(points)
        d.vt_count.numpy()[:] = np.asarray(nv)
        d.ee_count.numpy()[:] = np.asarray(ne)
        pairs, slots = np.asarray(pairs), np.asarray(slots)
        d.pair_count.numpy()[0] = len(slots)
        d.pairs.numpy()[: len(pairs)] = pairs
        boundary = int(np.asarray(nv).sum())
        for kind, (rows, part) in enumerate(((d.vt_pairs, slice(None, boundary)), (d.ee_pairs, slice(boundary, None)))):
            # Only occupied slots; Baymax reserves hundreds per row.
            index = slots[part]
            values = pairs[part, 1] if incomplete is None else np.asarray(incomplete[kind]).ravel()[index]
            rows.numpy().ravel()[index] = values
        self._pending = None
