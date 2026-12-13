# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""A small body with the cutter, the cut model, the proxy surface and the solver of the cutting example.

Shared by the tests of self-contact on cut bodies. The body is built with the public cutting API as the cutting
example builds it: node copies in a pool, spare fragment slots, ``LinearTetCut`` and ``CutModel``. The solver's
floor is ``EmbeddedPlaneContact`` on the embedded surface, a gradient term, and its momentum is balanced along
the floor.
"""

import math
import os

import newton
import numpy as np
import warp as wp

from newton_solver_fem import (
    CutModel,
    EmbeddedContactSurface,
    EmbeddedPlaneContact,
    LinearTetCut,
    NetworkWeights,
    SelfContact,
    SolverNeuralSoftOptimizer,
)
from newton_solver_fem._src.solvers.neural_soft_optimizer.declaration import bundled

DEVICE = os.environ.get("NEWTON_TEST_DEVICE", "cpu")
ON_CUDA = wp.get_device(DEVICE).is_cuda
NODE_COPIES = 4
YOUNG, POISSON, DENSITY = 25000.0, 0.3, 200.0
GRAVITY = 9.81
FLOOR_STIFFNESS = 2.0e7
CONTACT_RADIUS = 0.0015
QUERY_RADIUS = 0.010
ACTIVE = int(newton.ParticleFlags.ACTIVE)
FAR = 10.0

# Self-contact of the cut block: the solver's defaults with the rest exclusion off, which a surface with cut
# faces accepts only below the proxy depth, and the hierarchy constructor of a solver that is rebuilt at every cut.
SETTINGS = SelfContact(rest_exclusion_radius=0.0, bvh_constructor="lbvh")


def block(cells=(4, 3, 3), size=(0.2, 0.15, 0.15), jitter=0.12, seed=3):
    """Return a box of cells of six tetrahedra each: nodes [m], shape (N, 3), and positive tetrahedra, shape (T, 4).

    The nodes are moved by ``jitter`` cell sizes at random, so that no cut passes exactly through one.
    """
    rng = np.random.default_rng(seed)
    counts = np.asarray(cells)
    grid = np.stack(np.meshgrid(*(np.arange(n + 1) for n in counts), indexing="ij"), axis=-1).reshape(-1, 3)
    points = (grid + jitter * rng.uniform(-1.0, 1.0, grid.shape)) * (np.asarray(size) / counts)
    walks = ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))
    elements = []
    for cell in np.ndindex(*cells):
        for walk in walks:
            corner = np.array(cell)
            nodes = [np.ravel_multi_index(corner, counts + 1)]
            for axis in walk:
                corner[axis] += 1
                nodes.append(np.ravel_multi_index(corner, counts + 1))
            elements.append(nodes)
    elements = np.asarray(elements, dtype=np.int32)
    corners = points[elements]
    negative = np.linalg.det(corners[:, 1:] - corners[:, :1]) < 0.0
    elements[negative, 1], elements[negative, 2] = elements[negative, 2].copy(), elements[negative, 1].copy()
    return points, elements


def quad(axis, coordinate, lower=(-FAR, -FAR), upper=(FAR, FAR)):
    """Return a rectangular blade [m], shape (4, 3), in the plane ``x[axis] = coordinate``.

    ``lower`` and ``upper`` are its corners along the two other axes; the default reaches through every body.
    """
    other = [a for a in range(3) if a != axis]
    polygon = np.empty((4, 3))
    polygon[:, axis] = coordinate
    polygon[:, other] = np.asarray((lower, (upper[0], lower[1]), upper, (lower[0], upper[1])))
    return polygon


def random_weights(seed, *, direction_gain=1.0, scale_increment=None, width=96, depth=1):
    """Weights in the range of PyTorch's default initialisation, as ``test_neural_soft_solver`` draws them.

    ``direction_gain`` multiplies the last layer of the direction head: a large gain drives every component of
    the direction to plus or minus one, whatever the gradient. With ``scale_increment`` the scale head ignores
    its input and adds that constant, in (-3, 1), to the logarithm of the step scale in every iteration.
    """
    rng = np.random.default_rng(seed)
    arrays = {}
    for name, shape in bundled(width, depth).shapes.items():
        if "norm" in name:
            values = rng.uniform(0.5, 1.5, shape) if name.endswith("weight") else rng.normal(0.0, 0.2, shape)
        else:
            bound = 1.0 / math.sqrt(shape[-1] if len(shape) == 2 else width)
            values = rng.uniform(-bound, bound, shape)
        arrays[name] = values.astype(np.float32)
    arrays["direction_head.2.weight"] *= np.float32(direction_gain)
    arrays["direction_head.2.bias"] *= np.float32(direction_gain)
    if scale_increment is not None:
        arrays["scale_head.2.weight"][:] = 0.0
        arrays["scale_head.2.bias"][:] = 2.0 * math.atanh(0.5 * (scale_increment + 1.0))
    return NetworkWeights(bundled(width, depth), arrays)


class CutBody:
    """A tetrahedral body in the pool of the cutter; copy c of node v is particle ``v + c N``.

    Args:
        points: Rest positions of the nodes [m], shape (N, 3).
        elements: Positively oriented tetrahedra, shape (T, 4).
        gravity: Magnitude of the gravity along -z [m/s^2].
        lift: Height [m] by which the body starts above its rest positions.
    """

    def __init__(self, points, elements, *, gravity=GRAVITY, lift=0.0):
        self.points, self.elements = points, elements
        # Rest positions of all node copies [m]: a copy rests where its node does.
        self.rest = np.tile(points, (NODE_COPIES, 1))
        builder = newton.ModelBuilder()
        builder.add_particles(
            self.rest.tolist(), np.zeros_like(self.rest).tolist(), [1.0] * len(self.rest), radius=[0.0] * len(self.rest)
        )
        base = builder.finalize(device=DEVICE)
        base.set_gravity((0.0, 0.0, -gravity))
        count = len(elements)
        self.cutter = LinearTetCut(
            points,
            elements,
            fragment_capacity=count + max(4096, (count + 3) // 4),
            node_copies=NODE_COPIES,
            vertex_capacity=32,
            face_capacity=24,
            device=DEVICE,
        )
        self.cutter.prepare(patch_counts=(1,))
        self.factory = CutModel(
            base, points, elements, density=DENSITY, young_modulus=YOUNG, poisson_ratio=POISSON, damping=0.0
        )
        q = wp.array(self.rest + (0.0, 0.0, lift), dtype=wp.vec3, device=DEVICE)
        self.model, self.state = self.factory.build(
            self.cutter.geometry.parent,
            self.cutter.geometry.nodeindices,
            self.cutter.volume_fractions,
            self.cutter.mass_integrals,
            count,
            q,
            wp.zeros_like(q),
            capacity=self.cutter.capacity,
        )
        self._energy = wp.zeros(1, dtype=wp.float64, device=DEVICE)
        # The contact surface of the body as it is, and the node copies made since it was built.
        self.contact_surface = None
        self._clones = np.empty((0, 2), dtype=np.int64)

    def cut(self, blade):
        """Cut along a planar polygon [m], shape (4, 3), where the body is now; return the clones.

        The clones are the particles the cut activated, as pairs ``(target, source)``, shape (C, 2). They take
        the position and the velocity of their sources, and the model is updated in place.
        """
        diagnostics = self.cutter.propose(self.state.particle_q, [np.asarray(blade, dtype=np.float64)])
        for key in ("geometry_error", "connectivity_error", "integration_error", "surface_error"):
            if diagnostics[key]:
                raise RuntimeError(f"The cut was rejected: {diagnostics}")
        count = int(self.cutter.candidate.clone_count.numpy()[0])
        clones = self.cutter.candidate.clone_sources.numpy()[:count].astype(np.int64)
        for array in (self.state.particle_q, self.state.particle_qd):
            values = array.numpy()
            values[clones[:, 0]] = values[clones[:, 1]]
            array.assign(values)
        self.factory.update(
            self.model,
            self.cutter.pending_geometry.parent,
            self.cutter.candidate.nodes,
            self.cutter.volume_fractions,
            self.cutter.mass_integrals,
            diagnostics["fragment_count"],
        )
        self.cutter.commit()
        self._clones = np.concatenate((self._clones, clones))
        return clones

    def surface(self, settings=SETTINGS, **options):
        """Build the contact surface of the body as it is now; proxies of the surface before are carried."""
        published = self.cutter.surface
        self.contact_surface = EmbeddedContactSurface(
            published.vertex_nodes,
            published.weights,
            published.kind,
            published.fragments,
            int(published.count.numpy()[0]),
            self.model.tet_indices,
            self.model.cut_volume_fractions,
            int(self.model.cut_fragment_count),
            self.rest,
            contact_radius=settings.contact_radius,
            filter_rings=settings.filter_rings,
            rest_exclusion_radius=settings.rest_exclusion_radius,
            previous=self.contact_surface,
            clone_sources=self._clones if self.contact_surface is not None else None,
            device=DEVICE,
            **options,
        )
        self._clones = np.empty((0, 2), dtype=np.int64)
        return self.contact_surface

    def solver(self, weights, *, self_contact=SETTINGS, floor=True, **options):
        """Build the solver of the body as it is now, with self-contact on a new contact surface.

        ``self_contact=None`` builds it without. ``floor`` adds the plane z = 0 as a gradient term on the
        embedded surface and balances the momentum along it.
        """
        settings = dict(dt=1.0 / 120.0, iterations=5, mass_damping=5.0, self_contact=self_contact)
        if self_contact is not None:
            settings["contact_surface"] = self.surface(self_contact)
        if floor:
            plane = EmbeddedPlaneContact(
                self.state.particle_q, self.cutter.surface, height=0.0, stiffness=FLOOR_STIFFNESS, model=self.model
            )

            def floor_term(x, gradient):
                plane.add_energy_gradient(x, self._energy, gradient)

            settings.update(gradient_terms=(floor_term,), balance_momentum=True, balance_axes=(True, True, False))
        solver = SolverNeuralSoftOptimizer(self.model, weights, **dict(settings, **options))
        solver.reset(self.state)
        return solver

    @property
    def active(self):
        """Which particles carry the ACTIVE flag, shape (NODE_COPIES N,)."""
        return (self.model.particle_flags.numpy() & ACTIVE) != 0

    @property
    def fragments(self):
        """Particles of the four nodes of every fragment, shape (C, 4)."""
        return self.model.tet_indices.numpy()[: int(self.model.cut_fragment_count)]

    def pieces(self):
        """Return the piece of every particle, shape (NODE_COPIES N,): 0, 1, ... by descending rest height, -1 if idle.

        Two particles are of one piece when a chain of fragments joins them.
        """
        fragments = self.fragments
        label = np.arange(len(self.rest))
        while True:
            lowest = label[fragments].min(axis=1)
            before = label.copy()
            np.minimum.at(label, fragments.ravel(), np.repeat(lowest, 4))
            label = label[label]
            if np.array_equal(before, label):
                break
        used = np.zeros(len(self.rest), dtype=bool)
        used[fragments] = True
        names = np.unique(label[used])
        height = [self.rest[used & (label == name), 2].mean() for name in names]
        piece = np.full(len(self.rest), -1)
        for rank, name in enumerate(names[np.argsort(height)[::-1]]):
            piece[used & (label == name)] = rank
        return piece

    def volumes(self, q):
        """Six times the signed volume [m^3] of every fragment's tetrahedron at positions ``q`` [m], float64."""
        corners = np.asarray(q, dtype=np.float64)[self.fragments]
        return np.linalg.det(corners[:, 1:] - corners[:, :1])
