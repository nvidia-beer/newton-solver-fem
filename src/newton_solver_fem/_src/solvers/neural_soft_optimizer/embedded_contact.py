# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Self-contact of a cut body in node space: Divide and Truncate and the contact penalty on embedded points.

The contact surface of a cut body is a set of proxies, points ``s_j = sum_k w_jk q_k`` bound to up to four nodes
with nonnegative weights that sum to one (:class:`EmbeddedContactSurface`). The detector, the division planes and
the penalty work on the proxy positions; the solver moves nodes. This module carries one to the other:

- :class:`ProxyEmbedding` evaluates the proxies from the rows of the solver and applies the transpose.
- :class:`EmbeddedDivideAndTruncate` places the division planes between proxies and shortens node updates so that
  no proxy passes its plane and no proxy leaves its travel ball.
- :class:`EmbeddedSelfContactPenalty` evaluates the penalty at the proxies and carries its gradient to the nodes.

A proxy bound to one node is that node, and for it every rule here is the rule of the uncut solver.
"""

import types

import numpy as np
import warp as wp

from .detection import SurfaceContactDetector, pair_threads
from .embedded_surface import EmbeddedContactSurface
from .self_contact import SelfContactPenalty
from .separators import ee_division_plane, plane_truncation_t, vt_division_plane
from .truncation import DivideAndTruncate


@wp.kernel(enable_backward=False)
def _embed(
    values: wp.array[wp.vec3],
    nodes: wp.array2d[wp.int32],
    weights: wp.array[wp.vec4],
    embedded: wp.array[wp.vec3],
):
    proxy = wp.tid()
    weight = weights[proxy]
    value = values[nodes[proxy, 0]]
    if weight[1] > 0.0:
        # The small terms are added first, so that the value of the first node is rounded once.
        offset = weight[1] * (values[nodes[proxy, 1]] - value)
        for k in range(2, 4):
            if weight[k] > 0.0:
                offset += weight[k] * (values[nodes[proxy, k]] - value)
        value += offset
    embedded[proxy] = value


@wp.kernel(enable_backward=False)
def _add_transposed(
    rows: wp.array[wp.int32],
    offsets: wp.array[wp.int32],
    proxies: wp.array[wp.int32],
    weights: wp.array[float],
    embedded: wp.array[wp.vec3],
    values: wp.array[wp.vec3],
):
    entry = wp.tid()
    first = offsets[entry]
    total = weights[first] * embedded[proxies[first]]
    for slot in range(first + 1, offsets[entry + 1]):
        total += weights[slot] * embedded[proxies[slot]]
    row = rows[entry]
    values[row] = values[row] + total


@wp.func
def _limit_proxy(
    proxy: int,
    x: wp.vec3,
    normal: wp.vec3,
    point: wp.vec3,
    eps: float,
    gamma: float,
    relative: wp.array[wp.vec3],
    nodes: wp.array2d[wp.int32],
    weights: wp.array[wp.vec4],
    fraction: wp.array[float],
):
    """Lower the fractions of the nodes of ``proxy`` so that it stays ``eps`` [m] in front of a plane.

    The plane passes through ``point`` with the unit ``normal`` towards the proxy at ``x``. With the approach
    ``a_k = max(0, -normal . r_k)`` of node k and ``A = sum_k w_k a_k``, the proxy cannot come closer than
    ``A`` whatever fractions in [0, 1] its nodes end with. If ``A`` exceeds the room of the proxy, every node
    with ``w_k a_k > 0`` keeps at most ``gamma room / A``; a proxy without room lets no node approach.
    """
    weight = weights[proxy]
    if weight[1] == 0.0:
        # Bound to one node: the proxy is the node, and this is the rule of an ordinary vertex bit for bit.
        node = nodes[proxy, 0]
        t = plane_truncation_t(x, relative[node], normal, point, gamma, eps)
        if t < 1.0:
            wp.atomic_min(fraction, node, t)
        return
    room = wp.dot(normal, x - point) - eps
    approaches = wp.vec4(0.0)
    total = float(0.0)
    for k in range(4):
        if weight[k] > 0.0:
            approach = weight[k] * wp.max(-wp.dot(normal, relative[nodes[proxy, k]]), 0.0)
            approaches[k] = approach
            total += approach
    t = float(1.0)
    if room < 0.0:
        t = 0.0
    elif total > room:
        t = wp.clamp(gamma * room / total, 0.0, 1.0)
    if t < 1.0:
        for k in range(4):
            if approaches[k] > 0.0:
                wp.atomic_min(fraction, nodes[proxy, k], t)


@wp.func
def _truncate_vertex_triangle(
    v: int,
    face: wp.vec3i,
    points: wp.array[wp.vec3],
    moves: wp.array[wp.vec3],
    relative: wp.array[wp.vec3],
    nodes: wp.array2d[wp.int32],
    weights: wp.array[wp.vec4],
    gamma: float,
    fraction: wp.array[float],
):
    a, b, c = face[0], face[1], face[2]
    xv, xa, xb, xc = points[v], points[a], points[b], points[c]
    valid, normal, point, eps = vt_division_plane(xv, moves[v], xa, moves[a], xb, moves[b], xc, moves[c])
    if valid:
        _limit_proxy(v, xv, normal, point, eps, gamma, relative, nodes, weights, fraction)
        _limit_proxy(a, xa, -normal, point, eps, gamma, relative, nodes, weights, fraction)
        _limit_proxy(b, xb, -normal, point, eps, gamma, relative, nodes, weights, fraction)
        _limit_proxy(c, xc, -normal, point, eps, gamma, relative, nodes, weights, fraction)


@wp.func
def _truncate_edge_edge(
    first: wp.vec2i,
    second: wp.vec2i,
    points: wp.array[wp.vec3],
    moves: wp.array[wp.vec3],
    relative: wp.array[wp.vec3],
    nodes: wp.array2d[wp.int32],
    weights: wp.array[wp.vec4],
    gamma: float,
    fraction: wp.array[float],
):
    a0, a1, b0, b1 = first[0], first[1], second[0], second[1]
    xa0, xa1, xb0, xb1 = points[a0], points[a1], points[b0], points[b1]
    valid, normal, point, eps = ee_division_plane(xa0, moves[a0], xa1, moves[a1], xb0, moves[b0], xb1, moves[b1])
    if valid:
        _limit_proxy(a0, xa0, normal, point, eps, gamma, relative, nodes, weights, fraction)
        _limit_proxy(a1, xa1, normal, point, eps, gamma, relative, nodes, weights, fraction)
        _limit_proxy(b0, xb0, -normal, point, eps, gamma, relative, nodes, weights, fraction)
        _limit_proxy(b1, xb1, -normal, point, eps, gamma, relative, nodes, weights, fraction)


@wp.kernel(enable_backward=False)
def _truncate_proxy_pairs(
    points: wp.array[wp.vec3],
    moves: wp.array[wp.vec3],
    relative: wp.array[wp.vec3],
    nodes: wp.array2d[wp.int32],
    weights: wp.array[wp.vec4],
    faces: wp.array[wp.vec3i],
    edges: wp.array[wp.vec2i],
    vt_pairs: wp.array2d[wp.int32],
    vt_count: wp.array[wp.int32],
    ee_pairs: wp.array2d[wp.int32],
    ee_count: wp.array[wp.int32],
    pairs: wp.array[wp.vec2i],
    pair_count: wp.array[wp.int32],
    threads: int,
    gamma: float,
    fraction: wp.array[float],
):
    # The pairs are read as ``truncation._truncate_pairs`` reads them: thread k of ``threads`` takes the entries
    # k, k + threads, ... of the detector's pair list, or the rows k, k + threads, ... when the list is
    # incomplete. A vertex row is the proxy of its index.
    thread = wp.tid()
    listed = pair_count[0]
    if listed <= pairs.shape[0]:
        for slot in range(thread, listed, threads):
            pair = pairs[slot]
            if pair[0] >= 0:
                _truncate_vertex_triangle(
                    pair[0], faces[pair[1]], points, moves, relative, nodes, weights, gamma, fraction
                )
            else:
                _truncate_edge_edge(
                    edges[-1 - pair[0]], edges[pair[1]], points, moves, relative, nodes, weights, gamma, fraction
                )
        return

    vertex_rows = vt_count.shape[0]
    for row in range(thread, vertex_rows + edges.shape[0], threads):
        if row < vertex_rows:
            for k in range(wp.min(vt_count[row], vt_pairs.shape[1])):
                _truncate_vertex_triangle(
                    row, faces[vt_pairs[row, k]], points, moves, relative, nodes, weights, gamma, fraction
                )
        else:
            edge = row - vertex_rows
            for k in range(wp.min(ee_count[edge], ee_pairs.shape[1])):
                _truncate_edge_edge(
                    edges[edge], edges[ee_pairs[edge, k]], points, moves, relative, nodes, weights, gamma, fraction
                )


class ProxyEmbedding:
    """The proxies of an embedded contact surface as functions of the rows of a solver, with the transpose.

    A proxy is ``s = q_0 + sum_{k>=1} w_k (q_k - q_0)`` over its nodes in the order of decreasing weight. This
    is the convex combination with ``w_0 = 1 - sum_{k>=1} w_k``; written so, a translation of the nodes
    translates the proxy by the same vector whatever the rounding of the weights, the differences are rounded
    at the size of an element instead of the distance from the origin, and a proxy bound to one node is a copy
    of it bit for bit. The same map takes node displacements to proxy displacements.

    The surface binds proxies to particles of the model; a solver that keeps one row per active particle names
    them by ``particles``. A proxy with weight on a particle that has no row is refused.

    Both methods launch one kernel on arrays allocated by the caller or here and read nothing back, so they may
    be recorded in a CUDA graph.

    Args:
        surface: The embedded contact surface.
        row_count: Number R of rows of the solver.
        particles: Model index of the particle of every row, integer NumPy or Warp array of shape (R,), or
            ``None`` where row i is particle i.

    Attributes:
        surface: The embedded contact surface.
        device: Warp device of the surface, on which every array passed in must live.
        row_count: Number R of rows.
        proxy_count: Number S of proxies.
        nodes: Rows of the nodes of every proxy, ``wp.int32`` of shape (S, 4), the largest weight first; an
            unused entry repeats the first.
        weights: Weights of every proxy, ``wp.vec4`` of shape (S,), nonnegative; the first is one minus the
            others rounded to FP32, an unused entry is zero.
        supports: 1 for a row with weight in a proxy and 0 for the others, ``wp.int32`` of shape (R,).
    """

    def __init__(self, surface: EmbeddedContactSurface, row_count: int, particles=None):
        if not isinstance(surface, EmbeddedContactSurface):
            raise ValueError("The embedding needs an EmbeddedContactSurface.")
        if isinstance(row_count, bool) or not isinstance(row_count, int) or row_count < 1:
            raise ValueError("The number of rows of the embedding must be a positive integer.")
        nodes = surface.proxy_nodes.numpy().astype(np.int64)
        weights = surface.proxy_weights.numpy().astype(np.float64)
        if particles is not None:
            rows = np.asarray(particles.numpy() if isinstance(particles, wp.array) else particles)
            if rows.shape != (row_count,) or not np.issubdtype(rows.dtype, np.integer):
                raise ValueError("The embedding needs the model index of the particle of every row.")
            if rows.min() < 0 or len(np.unique(rows)) != row_count:
                raise ValueError("The rows of the embedding are different particles of the model.")
            row_of_particle = np.full(max(int(rows.max()), int(nodes.max())) + 1, -1, dtype=np.int64)
            row_of_particle[rows] = np.arange(row_count)
            nodes = row_of_particle[nodes]
        used = weights > 0.0
        if np.any(used & ((nodes < 0) | (nodes >= row_count))):
            raise ValueError("A proxy of the contact surface is bound to a particle that the solver has no row for.")

        # The largest weight first; the first weight closes the sum, and an unused entry repeats the first node.
        order = np.argsort(-weights, axis=1, kind="stable")
        nodes = np.take_along_axis(nodes, order, axis=1)
        weights = np.take_along_axis(weights, order, axis=1).astype(np.float32)
        nodes = np.where(weights > 0.0, nodes, nodes[:, :1])
        weights[:, 0] = 1.0 - weights[:, 1:].astype(np.float64).sum(axis=1)

        # Rows of the transpose: for every row with weight in a proxy, its proxies in ascending order.
        proxy, slot = np.nonzero(weights > 0.0)
        keys = nodes[proxy, slot] * len(nodes) + proxy
        entries = np.argsort(keys, kind="stable")
        entry_rows = nodes[proxy, slot][entries]
        support_rows, starts = np.unique(entry_rows, return_index=True)
        supports = np.zeros(row_count, dtype=np.int32)
        supports[support_rows] = 1

        self.surface = surface
        self.device = surface.device
        self.row_count = row_count
        self.proxy_count = len(nodes)
        on = {"device": self.device}
        self.nodes = wp.array(nodes, dtype=wp.int32, **on)
        self.weights = wp.array(weights, dtype=wp.vec4, **on)
        self.supports = wp.array(supports, dtype=wp.int32, **on)
        self._support_rows = wp.array(support_rows, dtype=wp.int32, **on)
        self._support_offsets = wp.array(np.append(starts, len(entries)), dtype=wp.int32, **on)
        self._support_proxies = wp.array(proxy[entries], dtype=wp.int32, **on)
        self._support_weights = wp.array(weights[proxy, slot][entries], dtype=wp.float32, **on)

    def _check(self, values, embedded):
        for array, count in ((values, self.row_count), (embedded, self.proxy_count)):
            if array.dtype != wp.vec3 or array.shape != (count,):
                raise ValueError("The embedding takes one vec3 per row of the solver and one per proxy.")
            # A launch with an array of another device is not always refused: a CUDA array on the CPU crashes.
            if array.device != self.device:
                raise ValueError("The embedding requires its arrays on the device of its contact surface.")

    def embed(self, values: wp.array[wp.vec3], embedded: wp.array[wp.vec3]) -> None:
        """Write to ``embedded``, shape (S,), the proxies of the node ``values``, shape (R,).

        ``values`` are positions [m] or displacements [m]; the result has the same unit.
        """
        self._check(values, embedded)
        wp.launch(_embed, self.proxy_count, [values, self.nodes, self.weights], [embedded], device=self.device)

    def add_transposed(self, embedded: wp.array[wp.vec3], values: wp.array[wp.vec3]) -> None:
        """Add to the node ``values``, shape (R,), the transpose of the embedding applied to ``embedded``, shape (S,).

        Row k receives ``sum_j w_jk embedded_j``, the gradient with respect to the nodes of a function whose
        gradient with respect to the proxies is ``embedded``. The proxies of a row are added in ascending
        order by one thread, so the result has the same bits in every run.
        """
        self._check(values, embedded)
        wp.launch(
            _add_transposed,
            self._support_rows.shape[0],
            [self._support_rows, self._support_offsets, self._support_proxies, self._support_weights, embedded],
            [values],
            device=self.device,
        )


class EmbeddedDivideAndTruncate(DivideAndTruncate):
    """Divide and Truncate for a surface of proxies: node updates shortened so that no proxy passes its plane.

    ``project`` is that of :class:`DivideAndTruncate` on the rows of the solver, ``out = current + a + tau t r``
    with the common translation ``a``, the relative displacement ``r`` of a node, its plane fraction ``t`` and
    its travel fraction ``tau``, with two differences:

    1. The division plane of a pair of the detector is placed between proxies, at the proxies of ``current``,
       and shares the gap by the approaches of the proxy displacements ``sum_k w_jk r_k``. For proxy j on the
       side of the unit normal ``n``, with room ``rho_j`` [m] between it and the plane less ``eps``, let
       ``a_k = max(0, -n . r_k)`` and ``A_j = sum_k w_jk a_k``. If ``A_j <= rho_j`` the plane limits no node of
       the proxy. Otherwise every node with ``w_jk a_k > 0`` keeps at most ``gamma rho_j / A_j``, and nothing
       if ``rho_j < 0``. A node keeps the smallest fraction over the planes of all proxies it supports and the
       seven planes of each of its tetrahedra.
    2. The travel ball of radius ``travel_radius`` bounds every node with weight in a proxy.

    Why this keeps the proxies apart, in exact arithmetic. Every node ends with a factor ``f_k = tau_k t_k`` in
    [0, 1] on its ``r_k``, and the weights of a proxy sum to one, so proxy j moves by ``a + sum_k w_jk f_k r_k``.
    Its approach to the plane, moved by ``a``, is ``sum_k w_jk f_k (-n . r_k) <= sum_k w_jk f_k a_k``. That is at
    most ``A_j <= rho_j`` in the first case, at most ``gamma rho_j`` in the second, and at most zero without
    room, whatever further shortening the other planes, the tetrahedra and the travel ball apply: the bound
    only falls when a factor falls. So both primitives of a listed pair, convex hulls of their proxies, end
    ``eps`` from the plane on their own sides, as along the whole straight path. The travel of proxy j since
    the last detection is ``sum_k w_jk travel_k``, no longer than the longest travel of its nodes, so an
    unlisted pair keeps ``(1 - gamma) query_radius`` as in :class:`DivideAndTruncate`. The sum ``A_j`` of
    positive parts is needed: the net approach ``-n . sum_k w_jk r_k`` can vanish while one node approaches
    and another recedes, and a plane of another pair may then stop the receding node alone.

    For a proxy bound to one node, ``A_j`` is the approach of the node and the rule is
    ``separators.plane_truncation_t``, evaluated by that function. A pair is listed, certified or left
    unconstrained as in :class:`DivideAndTruncate`, with the proxies in place of the vertices.

    The guarantee is for the proxy surface. In FP32 a proxy is evaluated from rounded node positions with an
    error of about one ulp of its coordinates on top of what :class:`DivideAndTruncate` lists; at coordinates
    below 1 m that is 6e-8 m per proxy and stays inside ``eps / 2``. Pairs that the filters of the surface
    exclude are not guarded: within its filter rings the proxy surface can fold through itself, and it does
    where fragments are pressed nearly flat. The published surface of a cut body lies outside the proxy surface
    by the image of the proxy depth under the deformation: it may overlap itself by twice that depth where the
    fragments at the cut have their rest shape, and by more where they are stretched along the recess.

    The rule keeps the proxies apart, not moving. A plane stands where its pair is at the start of a projection,
    so a pair that travels as one, relative to ``a``, advances along its normal by less than its gap per
    projection: the primitive in front leaves, and the one behind keeps ``gamma`` of its room. A pair closer than
    ``2 eps``, 2e-6 m, has no room, and a node keeps the smallest fraction of all its planes. The nodes of pairs
    that lie micrometres apart therefore stay where they are relative to ``a`` while their piece moves, and ``a``
    is the mean over all rows: where two pieces move differently, such nodes of either piece travel with the
    mean of both and stretch their fragments. A cut leaves such pairs. Measured on Baymax sliced through its
    middle, of 371,000 listed pairs 3 lay closer than 2e-6 m and 182 closer than 1e-5 m, in clumps within one
    piece; when a hold then lifted the upper piece, the nodes at those clumps kept 0 to 6 % of their updates,
    the piece without a hold was carried 17 to 113 mm up, and in 5 of 13 runs the body left the scene. The rest
    exclusion of the surface leaves such pairs out, ``EmbeddedContactSurface(rest_exclusion_radius=...)``: with
    5e-4 m none of 48 runs with a hold showed either. A pair that it leaves out is not guarded.

    Both methods allocate nothing and read nothing back, so they may be recorded in a CUDA graph.

    Args:
        embedding: The proxies as functions of the rows of the solver.
        detector: Pair detector of ``embedding.surface``.
        tet_indices: Rows of the nodes of positively oriented tetrahedra, NumPy or Warp integer array of shape
            (T, 4).
        gamma: Fraction of the room in front of a plane, and of half the query radius, that may be used; in (0, 1).
        prevent_inversion: Add the seven pairs of every tetrahedron.
        fixed: Optional mask of shape (R,), NumPy or Warp; a nonzero entry marks a row that never moves.

    Attributes:
        embedding: The proxies as functions of the rows.
        detector: The pair detector of the proxy surface.
    """

    def __init__(
        self,
        embedding: ProxyEmbedding,
        detector: SurfaceContactDetector,
        tet_indices,
        *,
        gamma: float = 0.85,
        prevent_inversion: bool = True,
        fixed=None,
    ):
        if not isinstance(embedding, ProxyEmbedding):
            raise ValueError("The truncation of an embedded surface needs a ProxyEmbedding.")
        if not isinstance(detector, SurfaceContactDetector) or detector.surface is not embedding.surface:
            raise ValueError("The detector of the truncation must be a SurfaceContactDetector of the embedded surface.")
        device = embedding.device

        def empty(dtype, *shape):
            return wp.zeros(shape or 0, dtype=dtype, device=device)

        # The base class works on the rows: it has no surface pairs of its own, bounds the travel of the rows
        # that support a proxy and guards the tetrahedra.
        rows = types.SimpleNamespace(
            vertex_count=embedding.row_count,
            faces=empty(wp.vec3i),
            edges=empty(wp.vec2i),
            vertices=empty(wp.int32),
            is_surface=embedding.supports,
        )
        no_pairs = types.SimpleNamespace(
            query_radius=detector.query_radius,
            vt_pairs=empty(wp.int32, 0, 1),
            vt_count=empty(wp.int32),
            ee_pairs=empty(wp.int32, 0, 1),
            ee_count=empty(wp.int32),
        )
        super().__init__(rows, no_pairs, tet_indices, gamma=gamma, prevent_inversion=prevent_inversion, fixed=fixed)
        self.embedding = embedding
        self.detector = detector
        surface = embedding.surface
        # Launch dimension over the pairs, as in the base class: for the list or for the rows, whichever are more.
        primitives = surface.vertex_count + surface.edges.shape[0]
        self._proxy_threads = pair_threads(max(detector.pair_capacity, primitives), device)
        self._points = wp.zeros(embedding.proxy_count, dtype=wp.vec3, device=device)
        self._moves = wp.zeros(embedding.proxy_count, dtype=wp.vec3, device=device)

    def detect(self, x: wp.array[wp.vec3]) -> None:
        """Detect the pairs of the proxies of the node positions ``x`` [m], shape (R,), and restart the travel."""
        self.embedding.embed(x, self._points)
        self.detector.detect(self._points)
        self._travel.zero_()
        self.refresh.zero_()

    def _truncate_surface_pairs(self, current: wp.array[wp.vec3]) -> None:
        """Lower ``_fraction`` by the planes of the proxy pairs at the node positions ``current`` [m], shape (R,)."""
        embedding, detector = self.embedding, self.detector
        surface = embedding.surface
        embedding.embed(current, self._points)
        embedding.embed(self._relative, self._moves)
        wp.launch(
            _truncate_proxy_pairs,
            self._proxy_threads,
            [
                self._points,
                self._moves,
                self._relative,
                embedding.nodes,
                embedding.weights,
                surface.faces,
                surface.edges,
                detector.vt_pairs,
                detector.vt_count,
                detector.ee_pairs,
                detector.ee_count,
                detector.pairs,
                detector.pair_count,
                self._proxy_threads,
                self.gamma,
                self._fraction,
            ],
            device=self.device,
        )


class EmbeddedSelfContactPenalty:
    """The self-contact penalty of a surface of proxies as an energy of the rows of the solver.

    ``E(q) = E_c(s(q))`` with the :class:`SelfContactPenalty` ``E_c`` of the detector's pairs and the proxies
    ``s`` of :class:`ProxyEmbedding`. The gradient is ``dE/dq_k = sum_j w_jk dE_c/ds_j``: the penalty gradient
    at the proxies carried to the nodes with the weights of the embedding. The weights of a proxy sum to one, so
    a pair still exerts no net force; its torque vanishes about the proxies, as before.

    The gradient has the same bits in every run: that of the penalty at the proxies does, and every row adds
    its proxies in one fixed order. For a proxy bound to one node the gradient of the node is the gradient of
    :class:`SelfContactPenalty` at the proxy.

    Both methods allocate nothing and read nothing back, so they may be recorded in a CUDA graph.

    Args:
        embedding: The proxies as functions of the rows of the solver.
        detector: Pair detector of ``embedding.surface``.
        radius: Contact radius r [m], at most the detector's query radius.
        stiffness: Stiffness k [N/m] of the pair energy ``k (r - d)^3 / (3 r)``.

    Attributes:
        embedding: The proxies as functions of the rows.
        detector: The detector whose pairs are evaluated.
        device: Warp device of the detector, on which every array passed in must live.
        radius: Contact radius r [m].
        stiffness: Stiffness k [N/m] in a device array of shape (1,), read at every evaluation.
    """

    def __init__(self, embedding: ProxyEmbedding, detector: SurfaceContactDetector, *, radius: float, stiffness: float):
        if not isinstance(embedding, ProxyEmbedding):
            raise ValueError("The penalty of an embedded surface needs a ProxyEmbedding.")
        if not isinstance(detector, SurfaceContactDetector) or detector.surface is not embedding.surface:
            raise ValueError("The detector of the penalty must be a SurfaceContactDetector of the embedded surface.")
        self._penalty = SelfContactPenalty(detector, radius=radius, stiffness=stiffness)
        self.embedding = embedding
        self.detector = detector
        self.device = detector.device
        self.radius = self._penalty.radius
        self.stiffness = self._penalty.stiffness
        self._points = wp.zeros(embedding.proxy_count, dtype=wp.vec3, device=self.device)
        self._gradient = wp.zeros(embedding.proxy_count, dtype=wp.vec3, device=self.device)

    def set_stiffness(self, stiffness: float) -> None:
        """Set the stiffness k [N/m]; call it between graph launches, not while a graph is recorded."""
        self._penalty.set_stiffness(stiffness)

    def add_gradient(self, x: wp.array[wp.vec3], gradient: wp.array[wp.vec3]) -> None:
        """Add dE/dq [N] at the node positions ``x`` [m] to ``gradient``; both have shape (R,) and live on ``device``."""
        self.embedding.embed(x, self._points)
        self._gradient.zero_()
        self._penalty.add_gradient(self._points, self._gradient)
        self.embedding.add_transposed(self._gradient, gradient)

    def add_energy(self, x: wp.array[wp.vec3], energy: wp.array[wp.float64]) -> None:
        """Add E [J] at the node positions ``x`` [m], shape (R,), to ``energy``, shape (1,); both live on ``device``."""
        self.embedding.embed(x, self._points)
        self._penalty.add_energy(self._points, energy)
