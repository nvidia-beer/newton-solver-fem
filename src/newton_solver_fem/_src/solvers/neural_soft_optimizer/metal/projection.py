# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# Adapted and modified from Newton (https://github.com/newton-physics/newton) by way of NeDO (https://github.com/zhojyu/nedo).
"""Divide and Truncate on the Apple GPU, using compact surface pairs and active node indices."""

import mlx.core as mx

from ..contact.embedded_contact import EmbeddedDivideAndTruncate
from .distances import DISTANCES
from .planes import PLANES

_VECTORS = r"""
// MLX uses constant pointers for very small inputs and device pointers otherwise.
template <typename T>
inline float3 read3(T values, int i) {
    return float3(values[3*i], values[3*i+1], values[3*i+2]);
}

inline void write3(device float* values, int i, float3 v) {
    values[3*i] = v.x;
    values[3*i+1] = v.y;
    values[3*i+2] = v.z;
}
"""

# Metal has no double. Carry the rounding residual of every FP32 sum to the
# next level (TwoSum), then correct the quotient before rounding the mean.
_sum = mx.fast.metal_kernel(
    name="newton_dat_sum",
    input_names=["terms", "count"],
    output_names=["sums"],
    header=_VECTORS
    + r"""
    inline void add_term(thread float3& hi, thread float3& lo, float3 x) {
        #pragma clang fp reassociate(off)
        float3 s = hi + x;
        float3 b = s - hi;
        lo += (hi - (s - b)) + (x - b);
        hi = s;
    }
    """,
    source=r"""
    uint lane = thread_index_in_simdgroup;
    uint group = thread_position_in_grid.x / 32;
    float3 hi = 0.f, lo = 0.f;
    for (uint i = group * 128 + lane; i < min((group + 1) * 128, uint(terms_shape[0])); i += 32) {
        if (terms_shape[1] == 3) add_term(hi, lo, read3(terms, i));
        else {
            add_term(hi, lo, read3(terms, 2*i));
            lo += read3(terms, 2*i+1);
        }
    }
    for (ushort step = 16; step > 0; step >>= 1) {
        float3 other = simd_shuffle_xor(hi, step);
        lo += simd_shuffle_xor(lo, step);
        add_term(hi, lo, other);
    }
    if (lane == 0) {
        if (terms_shape[0] <= 128) {
            float n = count[0];
            float3 q = hi / n;
            write3(sums, 0, q + (fma(-q, float3(n), hi) + lo) / n);
        } else {
            write3(sums, 2*group, hi);
            write3(sums, 2*group+1, lo);
        }
    }
    """,
)


def _mean(terms, count):
    while True:
        groups = (len(terms) + 127) // 128
        terms = _sum(
            inputs=[terms, count],
            grid=(32 * groups, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(groups, 3 if groups == 1 else 6)],
            output_dtypes=[mx.float32],
        )[0]
        if groups == 1:
            return terms


_LIMITS = r"""
// Positive FP32 fractions have the same ordering as their unsigned bits.
inline void limit_node(device atomic_uint* fractions, int node, float t) {
    if (t < 1.f)
        atomic_fetch_min_explicit(fractions + node, as_type<uint>(abs(t)), memory_order_relaxed);
}

inline bool skip_tet(DatVertex a, DatVertex b, DatVertex c, DatVertex d, float eps) {
    float3 ab = b.x - a.x, ac = c.x - a.x, ad = d.x - a.x;
    float3 bc = c.x - b.x, bd = d.x - b.x, cd = d.x - c.x;
    float volume6 = dot(ab, cross(ac, ad));
    if (volume6 <= 0.f) return false;
    // The smallest of the four heights and three opposite-edge line distances.
    float widest = max(dat_sq(cross(bc, bd)), dat_sq(cross(ac, ad)));
    widest = max(widest, max(dat_sq(cross(ab, ad)), dat_sq(cross(ab, ac))));
    widest = max(widest, max(dat_sq(cross(ab, cd)), dat_sq(cross(ac, bd))));
    widest = max(widest, dat_sq(cross(ad, bc)));
    float distance = volume6 / precise::sqrt(widest);
    float longest = max(max(dat_sq(ab), dat_sq(ac)), max(dat_sq(ad), dat_sq(bc)));
    longest = precise::sqrt(max(longest, max(dat_sq(bd), dat_sq(cd))));
    float lost = 32.f * eps + 32.f * longest * (eps + FLT_EPSILON * longest) / distance;
    float reach = max(max(dat_sq(a.r), dat_sq(b.r)), max(dat_sq(c.r), dat_sq(d.r)));
    return 2.f * precise::sqrt(reach) < 0.9f * (distance - lost);
}

// The four vertex-face and three opposite-edge pairs in contact.truncation order.
constant int4 tet_pairs[7] = {
    {0,1,2,3}, {1,0,2,3}, {2,0,1,3}, {3,0,1,2},
    {0,1,2,3}, {0,2,1,3}, {0,3,1,2}
};

inline void limit_tet(int4 nodes, thread const DatVertex* v, float gamma, bool early_out,
                      device atomic_uint* fractions) {
    float eps = pair_eps(v[0].x, v[1].x, v[2].x, v[3].x);
    if (early_out && skip_tet(v[0], v[1], v[2], v[3], eps)) return;
    float4 kept = 1.f;
    for (int i = 0; i < 7; ++i) {
        int4 p = tet_pairs[i];
        bool ee = i >= 4;
        float3 n, point;
        if (!divide(ee, v[p.x], v[p.y], v[p.z], v[p.w], eps, n, point)) continue;
        for (int j = 0; j < 4; ++j) {
            int k = p[j];
            float3 normal = j < (ee ? 2 : 1) ? n : -n;
            float room = dot(normal, v[k].x - point) - eps;
            kept[k] = min(kept[k], plane_fraction(room, -dot(normal, v[k].r), gamma));
        }
    }
    for (int k = 0; k < 4; ++k) limit_node(fractions, nodes[k], kept[k]);
}

template <typename R, typename N, typename W>
inline float3 embed_move(int proxy, R relative, N nodes, W weights) {
    int base = 4 * proxy;
    float3 first = read3(relative, nodes[base]);
    if (weights[base+1] == 0.f) return first;
    float3 offset = 0.f;
    for (int k = 1; k < 4; ++k)
        if (weights[base+k] > 0.f)
            offset += weights[base+k] * (read3(relative, nodes[base+k]) - first);
    return first + offset;
}

template <typename R, typename N, typename W>
inline void limit_proxy(int proxy, DatVertex v, float3 normal, float3 point, float eps, float gamma,
                        R relative, N nodes, W weights, device atomic_uint* fractions) {
    int base = 4 * proxy;
    float room = dot(normal, v.x - point) - eps;
    if (weights[base+1] == 0.f) {
        limit_node(fractions, nodes[base], plane_fraction(room, -dot(normal, v.r), gamma));
        return;
    }
    // A receding node may be stopped independently. Only the positive parts
    // of the weighted approaches may be used to bound the proxy's motion.
    float4 approaches = 0.f;
    float total = 0.f;
    for (int k = 0; k < 4; ++k) {
        float w = weights[base+k];
        if (w > 0.f) {
            approaches[k] = w * max(0.f, -dot(normal, read3(relative, nodes[base+k])));
            total += approaches[k];
        }
    }
    if (total <= room) return;
    float t = room < 0.f ? 0.f : saturate(gamma * room / total);
    for (int k = 0; k < 4; ++k)
        if (approaches[k] > 0.f) limit_node(fractions, nodes[base+k], t);
}
"""

# Both sets of planes lower the same array, initialized to the bits of 1.0.
_truncate = mx.fast.metal_kernel(
    name="newton_dat_truncate",
    input_names=["current", "relative", "points", "pairs", "tets", "nodes", "weights", "faces", "edges", "params"],
    output_names=["fractions"],
    atomic_outputs=True,
    header=_VECTORS + DISTANCES + PLANES + _LIMITS,
    source=r"""
    int i = thread_position_in_grid.x;
    DatVertex v[4];
    float gamma = params[0];
    if (i < tets_shape[0]) {
        int4 ids;
        for (int j = 0; j < 4; ++j) {
            ids[j] = tets[4*i+j];
            v[j] = {read3(current, ids[j]), read3(relative, ids[j])};
        }
        limit_tet(ids, v, gamma, params[2] != 0.f, fractions);
        return;
    }
    i -= tets_shape[0];
    int first = pairs[2*i], second = pairs[2*i+1];
    bool ee = first < 0;
    int4 ids;
    if (ee) {
        int edge = -1 - first;
        ids = int4(edges[2*edge], edges[2*edge+1], edges[2*second], edges[2*second+1]);
    } else {
        ids = int4(first, faces[3*second], faces[3*second+1], faces[3*second+2]);
    }
    for (int j = 0; j < 4; ++j)
        v[j] = {read3(points, ids[j]), embed_move(ids[j], relative, nodes, weights)};
    float eps = pair_eps(v[0].x, v[1].x, v[2].x, v[3].x);
    float3 n, point;
    if (!divide(ee, v[0], v[1], v[2], v[3], eps, n, point)) return;
    for (int j = 0; j < 4; ++j) {
        float3 normal = j < (ee ? 2 : 1) ? n : -n;
        limit_proxy(ids[j], v[j], normal, point, eps, gamma, relative, nodes, weights, fractions);
    }
    """,
)

_apply = mx.fast.metal_kernel(
    name="newton_dat_apply",
    input_names=["current", "relative", "fractions", "mean", "travel", "supports", "fixed", "params"],
    output_names=["out", "moved", "refresh"],
    header=_VECTORS,
    source=r"""
    int i = thread_position_in_grid.x;
    float3 offset = read3(travel, i);
    float3 step = as_type<float>(fractions[i]) * read3(relative, i);
    refresh[i] = false;
    if (supports[i] && !fixed[i]) {
        float radius = params[1];
        float a = dot(step, step);
        float budget = 1.f;
        if (length(offset + step) > radius && a > 0.f) {
            float b = 2.f * dot(offset, step);
            float c = dot(offset, offset) - radius * radius;
            float disc = precise::sqrt(max(b*b - 4.f*a*c, 0.f));
            // Choose the quadratic root form without subtractive cancellation.
            float root = b >= 0.f ? -2.f*c / max(b + disc, 1.e-30f) : (-b + disc) / max(2.f*a, 1.e-30f);
            budget = saturate(root);
        }
        step *= budget;
        offset += step;
        refresh[i] = budget < 1.f || length(offset) >= (1.f - 1.e-6f) * radius;
    }
    write3(moved, i, offset);
    float3 x = read3(current, i);
    write3(out, i, fixed[i] ? x : x + (read3(mean, 0) + step));
    """,
)


class MetalProjection:
    """Upload one topology from a Warp guard; all per-step operands and results stay in MLX."""

    def __init__(self, guard: EmbeddedDivideAndTruncate):
        if not mx.metal.is_available():
            raise ValueError("DAT projection requires an available Apple Metal GPU.")
        embedding = guard.embedding
        surface = embedding.surface
        self._has_fixed = guard._has_fixed
        self._rows = embedding.row_count
        self._proxies = embedding.proxy_count
        with mx.stream(mx.gpu):
            self._count = mx.array([self._rows], dtype=mx.float32)
            self._params = mx.array([guard.gamma, guard.travel_radius, guard._tet_early_out], dtype=mx.float32)
            self._fixed = mx.array(guard._fixed.numpy())
            self._supports = mx.array(embedding.supports.numpy())
            self._tets = mx.array(guard._tets.numpy()) if guard.prevent_inversion else mx.zeros((0, 4), mx.int32)
            self._surface = [
                mx.array(a.numpy()) for a in (embedding.nodes, embedding.weights, surface.faces, surface.edges)
            ]

    def project(self, current, proposed, points, pairs, travel):
        """Return projected nodes, new relative travel and a scalar refresh flag for this step.

        ``points`` embeds ``current``; compact pairs are (proxy, face) or (-1 - edge, other edge).
        The caller resets travel after each detection.
        """
        for a, rows in ((current, self._rows), (proposed, self._rows), (points, self._proxies), (travel, self._rows)):
            if a.shape != (rows, 3) or a.dtype != mx.float32:
                raise ValueError(f"DAT projection requires float32 vectors of shape ({rows}, 3).")
        if pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype != mx.int32:
            raise ValueError("DAT projection requires a compact int32 pair list of shape (count, 2).")
        with mx.stream(mx.gpu):
            delta = proposed - current
            if self._has_fixed:
                mean = mx.zeros((1, 3), mx.float32)
                relative = mx.where(self._fixed[:, None] != 0, 0.0, delta)
            else:
                mean = _mean(delta, self._count)
                relative = delta - mean
            count = len(self._tets) + len(pairs)
            if count:
                fractions = _truncate(
                    inputs=[current, relative, points, pairs, self._tets, *self._surface, self._params],
                    grid=(count, 1, 1),
                    threadgroup=(128, 1, 1),
                    output_shapes=[(self._rows,)],
                    output_dtypes=[mx.uint32],
                    init_value=0x3F800000,
                )[0]
            else:
                fractions = mx.full((self._rows,), 0x3F800000, dtype=mx.uint32)
            out, moved, refresh = _apply(
                inputs=[current, relative, fractions, mean, travel, self._supports, self._fixed, self._params],
                grid=(self._rows, 1, 1),
                threadgroup=(128, 1, 1),
                output_shapes=[current.shape, travel.shape, (self._rows,)],
                output_dtypes=[mx.float32, mx.float32, mx.bool_],
            )
            self.mean = mean
            return out, moved, mx.any(refresh)
