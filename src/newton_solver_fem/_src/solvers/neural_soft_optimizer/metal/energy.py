# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
#
# Metal translation of ../energy.py. The smooth stable Neo-Hookean density comes from Newton's tetrahedra
# (Apache-2.0); the incremental potential and cofactor gradient follow NeDO (nedo/energy, Apache-2.0).
"""Apple GPU incremental-potential gradient, soft-node Newton steps and cut volume projection."""

import mlx.core as mx

from ..energy import _VOLUME_FLOOR, IncrementalPotential

# MLX passes small arrays in constant memory and larger ones in device memory. Deduce the address space
# at each load. Metal matrices are column major: B below holds the rows of Warp's Dm^-1 as columns.
_GEOMETRY = """
template <typename P>
inline float3 row3(P p, int i) {
    return float3(p[3*i], p[3*i+1], p[3*i+2]);
}

template <typename P>
inline float3x3 rest_rows(P poses, int e) {
    return float3x3(row3(poses, 3*e), row3(poses, 3*e+1), row3(poses, 3*e+2));
}

template <typename P, typename I>
inline float3x3 edges(P x, I tets, int e) {
    float3 p = row3(x, tets[4*e]);
    return float3x3(row3(x, tets[4*e+1]) - p, row3(x, tets[4*e+2]) - p, row3(x, tets[4*e+3]) - p);
}

inline float3x3 cofactors(float3x3 A) {
    return float3x3(cross(A[1], A[2]), cross(A[2], A[0]), cross(A[0], A[1]));
}

inline float3x3 inverse3(float3x3 A) {
    float3x3 C = cofactors(A);
    float det = dot(A[0], C[0]);
    return transpose(C) * (det != 0.0f ? 1.0f / det : 0.0f);
}

inline float3 first_corner(float3x3 A) {
    return -(A[0] + A[1] + A[2]);
}

inline float longest_edge(float3x3 D) {
    float3 a = D[0], b = D[1], c = D[2];
    float s = max(max(dot(a, a), dot(b, b)), dot(c, c));
    s = max(s, dot(a-b, a-b));
    s = max(s, dot(a-c, a-c));
    return sqrt(max(s, dot(b-c, b-c)));
}
"""

_ELASTIC = (
    _GEOMETRY
    + """
struct Element {
    float3x3 B, F, C;
    float muV, lambdaV, inv_det, gap, invariant, shear;
};

template <typename P, typename I, typename R, typename M>
inline Element element(P x, I tets, R poses, M material, int e) {
    Element t;
    float3x3 D = edges(x, tets, e);
    t.B = rest_rows(poses, e);
    t.F = D * transpose(t.B);
    t.C = cofactors(D);
    t.muV = material[4*e];
    t.lambdaV = material[4*e+1];
    t.inv_det = material[4*e+3];
    t.gap = t.inv_det * dot(D[0], t.C[0]) - material[4*e+2];
    float3x3 rows = transpose(t.F);
    t.invariant = dot(rows[0], rows[0]) + dot(rows[1], rows[1]) + dot(rows[2], rows[2]);
    t.shear = t.muV * (1.0f - 1.0f / (t.invariant + 1.0f));
    return t;
}
"""
)

_corner_gradients = mx.fast.metal_kernel(
    name="newton_fem_corner_gradients",
    input_names=["x", "tets", "poses", "material"],
    output_names=["corners"],
    header=_ELASTIC,
    source="""
    int e = thread_position_in_grid.x, count = tets_shape[0];
    Element t = element(x, tets, poses, material, e);
    float3x3 G = (t.shear * t.F) * t.B + (t.lambdaV * t.inv_det * t.gap) * t.C;
    device packed_float3* out = (device packed_float3*)corners;
    out[e] = first_corner(G);
    for (int c = 0; c < 3; ++c) out[(c+1)*count + e] = G[c];
    """,
)

_nodal_gradient = mx.fast.metal_kernel(
    name="newton_fem_nodal_gradient",
    input_names=["x", "start", "displacement", "inertia", "offsets", "ids", "corners"],
    output_names=["gradient"],
    header=_GEOMETRY,
    source="""
    int i = thread_position_in_grid.x;
    float3 g = inertia[i] * ((row3(x, i) - row3(start, i)) - row3(displacement, i));
    for (int s = offsets[i]; s < offsets[i+1]; ++s) g += row3(corners, ids[s]);
    ((device packed_float3*)gradient)[i] = g;
    """,
)

_soft_node_steps = mx.fast.metal_kernel(
    name="newton_fem_soft_node_steps",
    input_names=[
        "x",
        "start",
        "displacement",
        "inertia",
        "offsets",
        "ids",
        "tets",
        "poses",
        "material",
        "nodes",
        "relaxation",
    ],
    output_names=["steps"],
    header=_ELASTIC
    + """
    inline float3x3 square_outer(float3 a) {
        return float3x3(a * a.x, a * a.y, a * a.z);
    }
    """,
    source="""
    int k = thread_position_in_grid.x, i = nodes[k], count = tets_shape[0];
    float3 g = inertia[i] * ((row3(x, i) - row3(start, i)) - row3(displacement, i));
    float3x3 H = float3x3(inertia[i]);
    for (int s = offsets[i]; s < offsets[i+1]; ++s) {
        int c = ids[s] / count, e = ids[s] - c * count;
        Element t = element(x, tets, poses, material, e);
        float3 b = c == 0 ? first_corner(t.B) : t.B[c-1];
        float3 n = c == 0 ? first_corner(t.C) : t.C[c-1];
        float3 stretch = t.F * b, volume = t.inv_det * n;
        g += t.shear * stretch + (t.lambdaV * t.gap) * volume;
        float r = t.invariant + 1.0f;
        H += float3x3(t.shear * dot(b, b));
        H += (2.0f * t.muV / (r * r)) * square_outer(stretch);
        H += t.lambdaV * square_outer(volume);
    }
    // Normalize before taking the determinant: slivers can have arbitrarily small stiffness.
    float scale = 3.0f / (H[0].x + H[1].y + H[2].z);
    ((device packed_float3*)steps)[k] = -relaxation[k] * (inverse3(scale * H) * (scale * g));
    """,
)

_volume_requests = mx.fast.metal_kernel(
    name="newton_fem_volume_requests",
    input_names=["x", "fragments", "tets", "poses", "inverse_mass", "floor_j"],
    output_names=["requests", "asks"],
    header=_GEOMETRY,
    source="""
    int k = thread_position_in_grid.x, e = fragments[k], count = fragments_shape[0];
    float3x3 D = edges(x, tets, e), B = rest_rows(poses, e);
    float inv_det = determinant(B);
    float3x3 C = cofactors(D);
    float J = dot(D[0], C[0]) * inv_det;
    float3x3 G = C * inv_det;
    float3 g[4] = {first_corner(G), G[0], G[1], G[2]};
    float denom = 0.0f, furthest = 0.0f;
    float w[4];
    for (int c = 0; c < 4; ++c) {
        w[c] = inverse_mass[tets[4*e+c]];
        denom += w[c] * dot(g[c], g[c]);
        furthest = max(furthest, w[c] * length(g[c]));
    }
    float multiplier = 0.0f;
    bool asking = J < floor_j[0] && denom > 0.0f;
    if (asking) {
        float radius = 0.25f * min(longest_edge(D), longest_edge(transpose(inverse3(B))));
        multiplier = min((floor_j[0] - J) / denom, radius / furthest);
    }
    for (int c = 0; c < 4; ++c)
        ((device packed_float3*)requests)[c*count+k] = (w[c] * multiplier) * g[c];
    asks[k] = int(asking);
    """,
)

_sum_volume_requests = mx.fast.metal_kernel(
    name="newton_fem_sum_volume_requests",
    input_names=["requests", "asks", "offsets", "ids"],
    output_names=["correction", "counts"],
    header=_GEOMETRY,
    source="""
    int i = thread_position_in_grid.x;
    float3 total = 0.0f;
    int asking = 0;
    for (int s = offsets[i]; s < offsets[i+1]; ++s) {
        total += row3(requests, ids[s]);
        asking += asks[ids[s] % asks_shape[0]];
    }
    ((device packed_float3*)correction)[i] = total;
    counts[i] = asking;
    """,
)


def _launch(kernel, inputs, count, rows, *, with_counts=False):
    return kernel(
        inputs=inputs,
        grid=(count, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(rows, 3), (count,)] if with_counts else [(rows, 3)],
        output_dtypes=[mx.float32, mx.int32] if with_counts else [mx.float32],
        stream=mx.gpu,
    )


class MetalEnergy:
    """Snapshot an IncrementalPotential's static data; all step arrays are float32 (active rows, 3).

    Call gradient before soft_node_steps to supply that step's start and inertial displacement.
    The embedded floor and holds are external to this potential and do not enter the soft-node solve.
    """

    def __init__(self, potential: IncrementalPotential):
        if not mx.metal.is_available():
            raise ValueError("Metal energy needs an available Apple Metal GPU.")
        if potential._host_fixed.any() or potential._floor_stiffness.numpy().any():
            raise ValueError("Metal energy requires free nodes and no built-in floor.")
        self._step = None
        self._soft_nodes = self._fragments = None
        with mx.stream(mx.gpu):
            self._inertia = mx.array(potential._inertia_stiffness.numpy())
            self._tets = mx.array(potential._tet_indices.numpy())
            self._poses = mx.array(potential._tet_poses.numpy())
            self._material = mx.array(potential._tet_constants.numpy())
            self._offsets = mx.array(potential._corner_offsets.numpy())
            self._ids = mx.array(potential._corner_ids.numpy())
            if potential.soft_nodes is not None:
                self._soft_nodes = mx.array(potential.soft_nodes.numpy())
                self._relaxation = mx.array(potential._soft_relaxation.numpy())
            if potential._cut_fragments is not None:
                self._fragments = mx.array(potential._cut_fragments.numpy())
                self._inverse_mass = mx.array(potential._inverse_mass.numpy())
                self._cut_nodes = mx.array(potential._cut_nodes.numpy())
                self._cut_offsets = mx.array(potential._cut_corner_offsets.numpy())
                self._cut_ids = mx.array(potential._cut_corner_ids.numpy())
                self._floor_j = mx.array([_VOLUME_FLOOR], dtype=mx.float32)

    def gradient(self, x, start, inertial_displacement):
        """Return dG/dX [N], summing corners in the same order as the Warp potential."""
        if self._soft_nodes is not None:
            self._step = start, inertial_displacement
        count = len(self._tets)
        if not count:
            with mx.stream(mx.gpu):
                return self._inertia[:, None] * ((x - start) - inertial_displacement)
        corners = _launch(_corner_gradients, [x, self._tets, self._poses, self._material], count, 4 * count)[0]
        inputs = [x, start, inertial_displacement, self._inertia, self._offsets, self._ids, corners]
        return _launch(_nodal_gradient, inputs, len(x), len(x))[0]

    def soft_node_steps(self, x, update):
        """Return the update [m] with only soft rows replaced by relaxed Newton steps."""
        if self._soft_nodes is None:
            return update
        if self._step is None:
            raise RuntimeError("Call gradient before soft_node_steps to supply the inertial predictor.")
        count = len(self._soft_nodes)
        inputs = [x, *self._step, self._inertia, self._offsets, self._ids]
        inputs += [self._tets, self._poses, self._material, self._soft_nodes, self._relaxation]
        steps = _launch(_soft_node_steps, inputs, count, count)[0]
        return mx.put_along_axis(update, self._soft_nodes[:, None], steps, axis=0, stream=mx.gpu)

    def raise_volumes(self, proposed):
        """Return one mass-weighted projection sweep over cut fragments below the volume floor."""
        if self._fragments is None:
            return proposed
        count = len(self._fragments)
        inputs = [proposed, self._fragments, self._tets, self._poses, self._inverse_mass, self._floor_j]
        requests, asks = _launch(_volume_requests, inputs, count, 4 * count, with_counts=True)
        nodes = len(self._cut_nodes)
        inputs = [requests, asks, self._cut_offsets, self._cut_ids]
        correction, counts = _launch(_sum_volume_requests, inputs, nodes, nodes, with_counts=True)
        with mx.stream(mx.gpu):
            # One divisor for the whole mesh preserves the ratios of a fragment's four requests.
            return proposed.at[self._cut_nodes].add(correction / mx.maximum(mx.max(counts), 1))
