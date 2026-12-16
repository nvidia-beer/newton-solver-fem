# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The Newton Developers
# SPDX-FileCopyrightText: Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Adapted and modified from Newton (https://github.com/newton-physics/newton)
# and Warp's native/intersect.h (https://github.com/NVIDIA/warp).
"""Shared Metal closest-point routines matching contact.detection and Warp's closest_point_edge_edge."""

DISTANCES = r"""
inline float vt_segment_parameter(float3 p, float3 a, float3 b) {
    float3 side = b - a;
    float length_sq = dot(side, side);
    return length_sq > 0.0f ? clamp(dot(p - a, side) / length_sq, 0.0f, 1.0f) : 0.0f;
}

inline float3 vt_separation(float3 p, float3 a, float3 b, float3 c, thread float3& weights) {
    float3 ab = b - a, ac = c - a, ap = p - a;
    float3 normal = cross(ab, ac);
    float area = dot(normal, normal);
    if (area > 0.0f) {
        float v = dot(cross(ap, ac), normal) / area;
        float w = dot(cross(ab, ap), normal) / area;
        float u = 1.0f - v - w;
        if (u >= 0.0f && v >= 0.0f && w >= 0.0f) {
            weights = float3(u, v, w);
            return ap - v * ab - w * ac;
        }
    }

    // Outside or zero area: break ties in AB, BC, CA order, including collapsed sides.
    float tab = vt_segment_parameter(p, a, b);
    float tbc = vt_segment_parameter(p, b, c);
    float tca = vt_segment_parameter(p, c, a);
    float3 rab = ap - tab * ab, rbc = p - b - tbc * (c - b), rca = p - c - tca * (a - c);
    float dab = dot(rab, rab), dbc = dot(rbc, rbc), dca = dot(rca, rca);
    if (dab <= dbc && dab <= dca)
        weights = float3(1.0f - tab, tab, 0.0f);
    else if (dbc <= dca)
        weights = float3(0.0f, 1.0f - tbc, tbc);
    else
        weights = float3(tca, 0.0f, 1.0f - tca);
    return ap - weights.y * ab - weights.z * ac;
}

// Warp uses a compensated difference of products for nearly parallel edges.
inline float ee_diff_product(float a, float b, float c, float d) {
    float cd = c * d;
    return fma(a, b, -cd) + fma(-c, d, cd);
}

inline float3 ee_separation(float3 a, float3 b, float3 c, float3 d, thread float& s, thread float& t) {
    float3 u = b - a, v = d - c, r = a - c;
    float uu = dot(u, u), vv = dot(v, v), ur = dot(u, r), vr = dot(v, r);
    s = t = 0.0f;
    if (uu <= 1.0e-18f) {
        if (vv > 1.0e-18f)
            t = clamp(vr / vv, 0.0f, 1.0f);
    } else if (vv <= 1.0e-18f) {
        s = clamp(-ur / uu, 0.0f, 1.0f);
    } else {
        float uv = dot(u, v);
        float denom = ee_diff_product(uu, vv, uv, uv);
        if (denom > 0.0f)
            s = clamp(ee_diff_product(uv, vr, ur, vv) / denom, 0.0f, 1.0f);
        t = (uv * s + vr) / vv;
        if (t < 0.0f) {
            t = 0.0f;
            s = clamp(-ur / uu, 0.0f, 1.0f);
        } else if (t > 1.0f) {
            t = 1.0f;
            s = clamp((uv - ur) / uu, 0.0f, 1.0f);
        }
    }
    return r + s * u - t * v;
}
"""
