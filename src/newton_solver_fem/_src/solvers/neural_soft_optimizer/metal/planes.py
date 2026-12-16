# SPDX-FileCopyrightText: Copyright (c) 2025-2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# Adapted and modified from Newton (https://github.com/newton-physics/newton) by way of NeDO (https://github.com/zhojyu/nedo).
"""Metal counterparts of contact.separators for proxy and tetrahedron division planes."""

PLANES = r"""
struct DatVertex {
    float3 x, r;
};

struct Separator {
    float3 n, support;
    float gap;
};

inline float dat_sq(float3 v) { return dot(v, v); }

inline float pair_eps(float3 a, float3 b, float3 c, float3 d) {
    float3 m = max(max(abs(a), abs(b)), max(abs(c), abs(d)));
    return max(1.e-6f, 4.f * FLT_EPSILON * max(m.x, max(m.y, m.z)));
}

// Keep only a positive gap certified by the rounded axis at *all* endpoints.
// a,b versus c,d for EE; a versus b,c,d for VT. Try either orientation.
inline void certify(float3 axis, bool ee, float3 a, float3 b, float3 c, float3 d,
                    thread Separator& best) {
    float len = precise::sqrt(dat_sq(axis));
    if (len <= 1.e-9f) return;
    float3 n = axis / len;
    float3 origin = ee ? c : b;
    for (int side = 0; side < 2; ++side) {
        float low = dot(n, a - origin);
        if (ee) low = min(low, dot(n, b - origin));
        float high = 0.f;
        float3 support = origin;
        if (!ee) {
            float h = dot(n, c - origin);
            if (h > high) { high = h; support = c; }
        }
        float h = dot(n, d - origin);
        if (h > high) { high = h; support = d; }
        float gap = low - high;
        if (gap > best.gap) best = {n, support, gap};
        if (gap > 0.f) return;
        n = -n;
    }
}

inline float3 unit_cross(float3 u, float3 v, float sine_sq) {
    float u2 = dat_sq(u), v2 = dat_sq(v);
    if (u2 <= 1.e-18f || v2 <= 1.e-18f) return 0.f;
    float3 n = cross(u, v);
    float n2 = dat_sq(n);
    if (n2 <= sine_sq * u2 * v2) return 0.f;
    return n / precise::sqrt(n2);
}

// Unlike detection, DAT constructs a rounded point in world coordinates.
inline float3 triangle_closest_point(float3 v, float3 a, float3 b, float3 c) {
    float3 ab = b - a, ac = c - a, n = cross(ab, ac);
    float area_sq = dat_sq(n);
    if (area_sq > 0.f) {
        float s = dot(cross(v - a, ac), n) / area_sq;
        float t = dot(cross(ab, v - a), n) / area_sq;
        if (min(1.f - s - t, min(s, t)) >= 0.f) return a + s * ab + t * ac;
    }
    float3 closest = a;
    float best = dat_sq(v - a);
    float3 corners[4] = {a, b, c, a};
    for (int i = 0; i < 3; ++i) {
        float3 edge = corners[i+1] - corners[i];
        float l2 = dat_sq(edge);
        if (l2 > 0.f) {
            float t = saturate(dot(v - corners[i], edge) / l2);
            float3 p = corners[i] + t * edge;
            float dist = dat_sq(v - p);
            if (dist < best) { closest = p; best = dist; }
        }
    }
    return closest;
}

// Work from the nearer end and remove the parallel component twice to
// eliminate its first rounding error, even when the triangle has no area.
inline float3 segment_axis(float3 v, float3 p, float3 q) {
    bool reverse = dat_sq(v - q) < dat_sq(v - p);
    float3 edge = reverse ? p - q : q - p;
    float3 axis = v - (reverse ? q : p);
    float l2 = dat_sq(edge);
    if (l2 > 1.e-18f) {
        float along = dot(axis, edge) / l2;
        if (along > 0.f) {
            axis -= along * edge;
            axis -= (dot(axis, edge) / l2) * edge;
        }
    }
    return axis;
}

inline Separator vt_separator(float3 v, float3 a, float3 b, float3 c, float eps) {
    Separator best = {};
    certify(v - triangle_closest_point(v, a, b, c), false, v, a, b, c, best);
    if (best.gap >= 2.f * eps) return best;

    float3 n = unit_cross(b - a, c - a, 1.e-2f);
    bool needle = dat_sq(n) == 0.f;
    float3 p = b, q = c, o = a;
    if (needle) {
        // At an ill-conditioned first corner build the normal from the
        // longest edge and the residual height, not two near-parallel edges.
        if (dat_sq(a - c) > dat_sq(q - p)) { p = c; q = a; o = b; }
        if (dat_sq(b - a) > dat_sq(q - p)) { p = a; q = b; o = c; }
        float3 edge = q - p;
        float l2 = dat_sq(edge);
        if (l2 > 1.e-18f) {
            float3 side = dat_sq(o - q) < dat_sq(o - p) ? o - q : o - p;
            n = unit_cross(edge, side - (dot(side, edge) / l2) * edge, 1.e-8f);
        }
    }
    certify(n, false, v, a, b, c, best);
    certify(cross(n, b - a), false, v, a, b, c, best);
    certify(cross(n, c - a), false, v, a, b, c, best);
    certify(cross(n, c - b), false, v, a, b, c, best);
    if (needle) certify(segment_axis(v, p, q), false, v, a, b, c, best);
    return best;
}

inline float3 dat_closest_on_segment(float3 p, float3 a, float3 b) {
    float3 d = b - a;
    float d2 = dat_sq(d);
    if (d2 <= 1.e-18f) return a;
    if (dat_sq(p - a) <= dat_sq(p - b)) return a + saturate(dot(p - a, d) / d2) * d;
    return b - saturate(dot(p - b, -d) / d2) * d;
}

inline Separator ee_separator(float3 a, float3 b, float3 c, float3 d, float eps) {
    Separator best = {};
    float s, t;
    ee_separation(a, b, c, d, s, t);
    float3 da = b - a, db = d - c;
    float3 axis = a + s * da - c - t * db;
    certify(axis, true, a, b, c, d, best);
    if (best.gap >= 2.f * eps) return best;

    certify(unit_cross(db, da, 1.e-8f), true, a, b, c, d, best);
    certify(a - dat_closest_on_segment(a, c, d), true, a, b, c, d, best);
    certify(b - dat_closest_on_segment(b, c, d), true, a, b, c, d, best);
    certify(dat_closest_on_segment(c, a, b) - c, true, a, b, c, d, best);
    certify(dat_closest_on_segment(d, a, b) - d, true, a, b, c, d, best);
    if (dat_sq(da) > 1.e-18f)
        certify(axis - (dot(axis, da) / dat_sq(da)) * da, true, a, b, c, d, best);
    if (dat_sq(db) > 1.e-18f)
        certify(axis - (dot(axis, db) / dat_sq(db)) * db, true, a, b, c, d, best);
    return best;
}

inline bool divide(bool ee, DatVertex a, DatVertex b, DatVertex c, DatVertex d, float eps,
                   thread float3& n, thread float3& point) {
    Separator sep = ee ? ee_separator(a.x, b.x, c.x, d.x, eps)
                       : vt_separator(a.x, b.x, c.x, d.x, eps);
    if (sep.gap <= 0.f) return false;
    n = sep.n;
    float share = 0.5f;
    if (sep.gap >= 2.f * eps) {
        float pos = max(0.f, -dot(n, a.r));
        float neg = max(0.f, max(dot(n, c.r), dot(n, d.r)));
        if (ee) pos = max(pos, -dot(n, b.r));
        else neg = max(neg, dot(n, b.r));
        if (pos + neg > 0.f) share = neg / (pos + neg);
        float lo = max(0.05f, eps / sep.gap);
        share = clamp(share, lo, 1.f - lo);
    }
    point = sep.support + (share * sep.gap) * n;
    return true;
}

inline float plane_fraction(float room, float approach, float gamma) {
    float end = room - approach;
    if (room < 0.f) return end >= room ? 1.f : 0.f;
    if (end >= 0.f) return 1.f;
    return saturate(room / (room - end) * gamma);
}
"""
