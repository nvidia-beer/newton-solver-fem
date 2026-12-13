# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# The contact potential is adapted and modified from NeDO (https://github.com/zhojyu/nedo).
"""Frictionless cubic penalty between the surface pairs recorded by a contact detector."""

import math

import warp as wp

from .detection import SurfaceContactDetector, edge_edge_separation, pair_threads, vertex_triangle_separation

# The pushes of the pairs on a vertex are added as 64-bit integers and turned into a force once, so that the sum
# does not depend on the order in which the threads of a launch reach the vertex. One unit is the largest load
# k r of a pair divided by 2^bits; see SelfContactPenalty.
_UNIT_BITS = 40
_vec3l = wp.types.vector(length=3, dtype=wp.int64)


@wp.func
def _normal_load(distance: float, radius: float, stiffness: float) -> float:
    """Return N = k (r - d)_+^2 / r [N]; coincident closest points have no direction, so N is 0 at d = 0."""
    if distance <= 0.0 or distance >= radius:
        return 0.0
    penetration = radius - distance
    return stiffness * penetration * penetration / radius


@wp.func
def _pair_energy(distance: float, radius: float, stiffness: float) -> wp.float64:
    """Return k (r - d)_+^3 / (3 r) [J]."""
    # Most recorded pairs lie beyond the contact radius; they skip the double-precision arithmetic.
    if distance >= radius:
        return wp.float64(0.0)
    penetration = wp.float64(radius - distance)
    return wp.float64(stiffness) * penetration * penetration * penetration / (wp.float64(3.0) * wp.float64(radius))


@wp.func
def _units(radius: float, stiffness: float, units_of_load: float) -> wp.float64:
    """Return the number of units in 1 N [1/N]: ``units_of_load`` of them make the largest load k r of a pair.

    The quotient is taken in FP32: a double-precision division in the launch over the pairs cost it 15 us on
    the GPU it was measured on, against 5 us for all the rest of it. A largest load below the smallest normal
    FP32 number has no FP32 reciprocal; it gets no units, so that every push rounds to nothing.
    """
    per_load = 1.0 / (stiffness * radius)
    if not wp.isfinite(per_load):
        return wp.float64(0.0)
    return wp.float64(per_load) * wp.float64(units_of_load)


@wp.func
def _add_push(pushes: wp.array[_vec3l], vertex: int, push: wp.vec3, units: wp.float64):
    """Add ``push`` [N], rounded to whole units, to the sum of a vertex."""
    wp.atomic_add(
        pushes,
        vertex,
        _vec3l(
            wp.int64(wp.round(wp.float64(push[0]) * units)),
            wp.int64(wp.round(wp.float64(push[1]) * units)),
            wp.int64(wp.round(wp.float64(push[2]) * units)),
        ),
    )


@wp.func
def _push_vertex_triangle(
    vertex: int,
    corners: wp.vec3i,
    x: wp.array[wp.vec3],
    radius: float,
    stiffness: float,
    units_of_load: float,
    pushes: wp.array[_vec3l],
):
    """Add the gradient of one vertex-triangle pair to the sums of its four vertices."""
    separation, weights = vertex_triangle_separation(x[vertex], x[corners[0]], x[corners[1]], x[corners[2]])
    distance = wp.length(separation)
    load = _normal_load(distance, radius, stiffness)
    if load > 0.0:
        # Most recorded pairs lie beyond the contact radius; they skip the double-precision arithmetic.
        units = _units(radius, stiffness, units_of_load)
        push = (load / distance) * separation
        _add_push(pushes, vertex, -push, units)
        _add_push(pushes, corners[0], weights[0] * push, units)
        _add_push(pushes, corners[1], weights[1] * push, units)
        _add_push(pushes, corners[2], weights[2] * push, units)


@wp.func
def _push_edge_edge(
    ends: wp.vec2i,
    other: wp.vec2i,
    x: wp.array[wp.vec3],
    radius: float,
    stiffness: float,
    units_of_load: float,
    pushes: wp.array[_vec3l],
):
    """Add the gradient of one edge-edge pair to the sums of its four vertices."""
    separation, s, t = edge_edge_separation(x[ends[0]], x[ends[1]], x[other[0]], x[other[1]])
    distance = wp.length(separation)
    load = _normal_load(distance, radius, stiffness)
    if load > 0.0:
        units = _units(radius, stiffness, units_of_load)
        push = (load / distance) * separation
        _add_push(pushes, ends[0], -(1.0 - s) * push, units)
        _add_push(pushes, ends[1], -s * push, units)
        _add_push(pushes, other[0], (1.0 - t) * push, units)
        _add_push(pushes, other[1], t * push, units)


@wp.func
def _vertex_triangle_energy(vertex: int, corners: wp.vec3i, x: wp.array[wp.vec3], radius: float, stiffness: float):
    separation, _weights = vertex_triangle_separation(x[vertex], x[corners[0]], x[corners[1]], x[corners[2]])
    return _pair_energy(wp.length(separation), radius, stiffness)


@wp.func
def _edge_edge_energy(ends: wp.vec2i, other: wp.vec2i, x: wp.array[wp.vec3], radius: float, stiffness: float):
    separation, _s, _t = edge_edge_separation(x[ends[0]], x[ends[1]], x[other[0]], x[other[1]])
    return _pair_energy(wp.length(separation), radius, stiffness)


# The kernels over the pairs read them as ``truncation._truncate_pairs`` does: thread k of ``threads`` takes the
# entries k, k + threads, ... of the detector's pair list, or the rows k, k + threads, ... when the list is
# incomplete.


@wp.kernel(enable_backward=False)
def _add_pushes(
    x: wp.array[wp.vec3],
    vertices: wp.array[wp.int32],
    faces: wp.array[wp.vec3i],
    edges: wp.array[wp.vec2i],
    vt_pairs: wp.array2d[wp.int32],
    vt_count: wp.array[wp.int32],
    ee_pairs: wp.array2d[wp.int32],
    ee_count: wp.array[wp.int32],
    pairs: wp.array[wp.vec2i],
    pair_count: wp.array[wp.int32],
    threads: int,
    radius: float,
    stiffness: wp.array[float],
    units_of_load: float,
    pushes: wp.array[_vec3l],
):
    thread = wp.tid()
    listed = pair_count[0]
    k = stiffness[0]
    if listed <= pairs.shape[0]:
        for slot in range(thread, listed, threads):
            pair = pairs[slot]
            if pair[0] >= 0:
                _push_vertex_triangle(pair[0], faces[pair[1]], x, radius, k, units_of_load, pushes)
            else:
                _push_edge_edge(edges[-1 - pair[0]], edges[pair[1]], x, radius, k, units_of_load, pushes)
        return

    vertex_rows = vertices.shape[0]
    for row in range(thread, vertex_rows + edges.shape[0], threads):
        if row < vertex_rows:
            vertex = vertices[row]
            for slot in range(vt_count[row]):
                _push_vertex_triangle(vertex, faces[vt_pairs[row, slot]], x, radius, k, units_of_load, pushes)
        else:
            edge = row - vertex_rows
            for slot in range(ee_count[edge]):
                _push_edge_edge(edges[edge], edges[ee_pairs[edge, slot]], x, radius, k, units_of_load, pushes)


@wp.kernel(enable_backward=False)
def _add_gradient(
    pushes: wp.array[_vec3l],
    radius: float,
    stiffness: wp.array[float],
    units_of_load: float,
    gradient: wp.array[wp.vec3],
):
    vertex = wp.tid()
    total = pushes[vertex]
    if total[0] != wp.int64(0) or total[1] != wp.int64(0) or total[2] != wp.int64(0):
        # The same number of units in 1 N that the pushes were rounded with.
        units = _units(radius, stiffness[0], units_of_load)
        push = wp.vec3d(wp.float64(total[0]), wp.float64(total[1]), wp.float64(total[2])) / units
        gradient[vertex] = gradient[vertex] + wp.vec3(push)
        # The sums are empty again for the next evaluation.
        pushes[vertex] = _vec3l()


@wp.kernel(enable_backward=False)
def _add_energy(
    x: wp.array[wp.vec3],
    vertices: wp.array[wp.int32],
    faces: wp.array[wp.vec3i],
    edges: wp.array[wp.vec2i],
    vt_pairs: wp.array2d[wp.int32],
    vt_count: wp.array[wp.int32],
    ee_pairs: wp.array2d[wp.int32],
    ee_count: wp.array[wp.int32],
    pairs: wp.array[wp.vec2i],
    pair_count: wp.array[wp.int32],
    threads: int,
    radius: float,
    stiffness: wp.array[float],
    energy: wp.array[wp.float64],
):
    thread = wp.tid()
    listed = pair_count[0]
    k = stiffness[0]
    total = wp.float64(0.0)
    if listed <= pairs.shape[0]:
        for slot in range(thread, listed, threads):
            pair = pairs[slot]
            if pair[0] >= 0:
                total += _vertex_triangle_energy(pair[0], faces[pair[1]], x, radius, k)
            else:
                total += _edge_edge_energy(edges[-1 - pair[0]], edges[pair[1]], x, radius, k)
    else:
        vertex_rows = vertices.shape[0]
        for row in range(thread, vertex_rows + edges.shape[0], threads):
            if row < vertex_rows:
                vertex = vertices[row]
                for slot in range(vt_count[row]):
                    total += _vertex_triangle_energy(vertex, faces[vt_pairs[row, slot]], x, radius, k)
            else:
                edge = row - vertex_rows
                for slot in range(ee_count[edge]):
                    total += _edge_edge_energy(edges[edge], edges[ee_pairs[edge, slot]], x, radius, k)
    if total > wp.float64(0.0):
        wp.atomic_add(energy, 0, total)


class SelfContactPenalty:
    """E = sum over the detector's pairs of k (r - d)_+^3 / (3 r); frictionless.

    d [m] is the current distance of a pair, recomputed at every evaluation
    from its current closest points: the barycentric weights b of the nearest
    triangle point for a vertex-triangle pair, the segment parameters (s, t)
    for an edge-edge pair. With the normal load N = k (r - d)_+^2 / r [N] and
    the unit separation direction n, the gradient with respect to the four
    vertices of a pair is dE/dx_i = -w_i N n, with w = (1, -b0, -b1, -b2) or
    w = (1 - s, s, t - 1, -t). The weights sum to zero and sum(w_i x_i) is
    parallel to n, so a pair exerts neither net force nor net torque. The
    largest load is k r; N is 0 at d = 0, where no direction exists. The
    direction is resolved only while d exceeds the FP32 rounding of the closest
    points, about 1e-7 times the coordinate magnitude; the truncation of the
    updates keeps recorded pairs farther apart than that.

    Only the pairs recorded by the detector's last detection contribute. A pair
    that was not recorded and comes closer than ``radius`` afterwards exerts no
    force until the next detection, where the energy then jumps. The rows are
    therefore complete only for a radius up to the distance that an unrecorded
    pair is certain to keep between two detections: with the truncation of
    :class:`DivideAndTruncate` and its factor gamma that is (1 - gamma) times
    the query radius. The penalty knows neither gamma nor the detection
    schedule, so the constructor refuses only a radius above the query radius
    and the tighter bound is the caller's to check;
    :class:`SolverNeuralSoftOptimizer` does.

    The pairs are read from the detector's pair list, and from its rows when
    the list had no room for all of them. :func:`pair_threads` sizes the
    launch for the longer of the two, so that on CUDA every pair of the list
    and every row has a thread of its own up to the largest launch. Many
    threads push on one vertex, in an order that changes between runs. The
    gradient does not depend on it: each push on a vertex is rounded to a
    whole number of units of k r / 2^bits, the largest load of a pair being
    k r, the integers are added, which is exact in any order, and the sum of a
    vertex is turned into FP32 and added to the gradient once. ``bits`` is 40,
    or less where the rows could hold 2^21 pairs or more, so that not even
    full rows of pairs at the largest load on one vertex overflow 64 bits. The
    rounding moves a push by at most half a unit, 5e-13 of the largest load at
    40 bits, where one FP32 addition is off by up to 6e-8 of the sum it adds
    to. The energy is a float64 sum whose last bits do depend on the order.

    Attributes:
        detector: The detector whose pairs are evaluated.
        device: Warp device of the detector, on which every array passed in must live.
        radius: Contact radius r [m].
        stiffness: Stiffness k [N/m] in a device array of shape (1,), read at every evaluation so
            that a recorded CUDA graph follows ``set_stiffness``.
    """

    def __init__(self, detector: SurfaceContactDetector, *, radius: float, stiffness: float):
        if not math.isfinite(radius) or radius <= 0.0 or radius > detector.query_radius:
            raise ValueError("The contact radius must be finite, positive and at most the detector's query radius.")
        if not math.isfinite(stiffness) or stiffness < 0.0:
            raise ValueError("The contact stiffness must be finite and nonnegative.")
        self.detector = detector
        self.device = detector.device
        self.radius = float(radius)
        self.stiffness = wp.array([stiffness], dtype=float, device=self.device)
        # Launch dimension of the kernels over the pairs: for the entries of the pair list or for the rows,
        # whichever are more, because the rows are read whenever the list had no room for the pairs of a detection.
        rows = detector.vt_count.shape[0] + detector.ee_count.shape[0]
        self._threads = pair_threads(max(detector.pair_capacity, rows), self.device)
        # Integer sums of the pushes on every vertex, empty between two evaluations, and the number of units in
        # the largest load of a pair. A vertex takes at most two pushes from a pair, each of at most 2^bits
        # units up to FP32 rounding, and the rows hold fewer than 2^bit_length pairs: a sum stays below 2^63.
        row_entries = detector.vt_pairs.size + detector.ee_pairs.size
        self._units_of_load = 2.0 ** min(_UNIT_BITS, 61 - row_entries.bit_length())
        self._pushes = wp.zeros(detector.reference.shape[0], dtype=_vec3l, device=self.device)

    def set_stiffness(self, stiffness: float) -> None:
        """Set the stiffness k [N/m]; call it between graph launches, not while a graph is recorded."""
        if not math.isfinite(stiffness) or stiffness < 0.0:
            raise ValueError("The contact stiffness must be finite and nonnegative.")
        self.stiffness.fill_(stiffness)

    def _launch(self, kernel, x, output, trailing):
        """Launch a kernel over the pairs; ``output`` is the caller's array, ``trailing`` the last arguments."""
        detector = self.detector
        surface = detector.surface
        if x.dtype != wp.vec3 or x.shape != detector.reference.shape:
            raise ValueError("The contact penalty requires one vec3 position for every vertex of the mesh.")
        # A launch with an array of another device is not always refused: a CUDA array on the CPU crashes.
        if x.device != self.device or output.device != self.device:
            raise ValueError("The contact penalty requires its arrays on the device of its detector.")
        wp.launch(
            kernel,
            self._threads,
            [
                x,
                surface.vertices,
                surface.faces,
                surface.edges,
                detector.vt_pairs,
                detector.vt_count,
                detector.ee_pairs,
                detector.ee_count,
                detector.pairs,
                detector.pair_count,
                self._threads,
                self.radius,
                self.stiffness,
                *trailing,
            ],
            device=self.device,
        )

    def add_gradient(self, x: wp.array[wp.vec3], gradient: wp.array[wp.vec3]) -> None:
        """Add dE/dx [N] at positions ``x`` [m] to ``gradient``; both have shape (V,) and live on ``device``.

        The result is the same bit for bit in every run, whatever the order of the pairs and of the threads.
        """
        if gradient.dtype != wp.vec3 or gradient.shape != x.shape:
            raise ValueError("The contact gradient requires one vec3 entry for every vertex of the mesh.")
        self._launch(_add_pushes, x, gradient, [self._units_of_load, self._pushes])
        wp.launch(
            _add_gradient,
            gradient.shape[0],
            [self._pushes, self.radius, self.stiffness, self._units_of_load, gradient],
            device=self.device,
        )

    def add_energy(self, x: wp.array[wp.vec3], energy: wp.array[wp.float64]) -> None:
        """Add E [J] at positions ``x`` [m], shape (V,), to ``energy``, shape (1,); both live on ``device``."""
        if energy.dtype != wp.float64 or energy.shape != (1,):
            raise ValueError("The contact energy accumulates into one float64 entry.")
        self._launch(_add_energy, x, energy, [energy])
