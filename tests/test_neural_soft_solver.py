# SPDX-License-Identifier: Apache-2.0
"""The neural soft optimizer steps as documented, keeps the tested solids valid and replays from a graph.

Validity is tested for the scenes, weights and step counts used here, not for every network: the truncation
guarantees it in exact arithmetic, while tracked pairs stay well above the rounding of their coordinates, while
no detector row overflows, and for pairs outside the rest-neighbourhood filter.
"""

import dataclasses
import inspect
import math
import os
import subprocess
import sys
import types
import unittest
from itertools import permutations, product
from pathlib import Path
from unittest import mock

import newton
import numpy as np
import warp as wp

import newton_solver_fem
from newton_solver_fem import NetworkDeclaration, boundary_faces, load_weights
from newton_solver_fem._src.solvers.neural_soft_optimizer.contact.detection import SurfaceContactDetector
from newton_solver_fem._src.solvers.neural_soft_optimizer.contact.self_contact import SelfContactPenalty
from newton_solver_fem._src.solvers.neural_soft_optimizer.contact.surface import ContactSurface
from newton_solver_fem._src.solvers.neural_soft_optimizer.contact.truncation import DivideAndTruncate
from newton_solver_fem._src.solvers.neural_soft_optimizer.energy import IncrementalPotential, area_lumped_stiffness
from newton_solver_fem._src.solvers.neural_soft_optimizer.inference import solver as solver_module
from newton_solver_fem._src.solvers.neural_soft_optimizer.inference.network import ReferenceNetwork
from newton_solver_fem._src.solvers.neural_soft_optimizer.inference.solver import SelfContact, SolverNeuralSoftOptimizer
from newton_solver_fem._src.solvers.neural_soft_optimizer.weights import (
    INITIAL_LOG_SCALE,
    MIN_LOG_SCALE,
    NetworkWeights,
)

DEVICE = os.environ.get("NEWTON_TEST_DEVICE", "cpu")
ON_CUDA = wp.get_device(DEVICE).is_cuda
BUNDLED_WEIGHTS = Path(newton_solver_fem.__file__).parent / "examples/assets/neural_soft_optimizer.npz"
DT = 1.0 / 240.0
GRAVITY = 9.81
TET_EDGES = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))


def dot(a, b):
    return np.einsum("...i,...i", a, b)


def signed_volumes(x, tets):
    """Six times the signed volume of every tetrahedron, in float64."""
    x = np.asarray(x, dtype=np.float64)
    corner = x[tets[:, 0]]
    return dot(x[tets[:, 1]] - corner, np.cross(x[tets[:, 2]] - corner, x[tets[:, 3]] - corner))


def box_mesh(cells, spacing, origin=(0.0, 0.0, 0.0)):
    """Return vertices [m], shape (V, 3), exact in single precision, and positive tetrahedra, shape (T, 4).

    Every cube is split into the six tetrahedra that walk from its low corner to its high corner along one
    ordering of the axes, which conforms between cubes.
    """
    counts = np.asarray(cells) + 1
    grid = np.stack(np.meshgrid(*(np.arange(count) for count in counts), indexing="ij"), axis=-1).reshape(-1, 3)
    vertices = (np.asarray(origin) + spacing * grid).astype(np.float32).astype(np.float64)
    tets = []
    for cell in product(*(range(count) for count in cells)):
        for order in permutations(range(3)):
            corner = list(cell)
            path = [np.ravel_multi_index(corner, counts)]
            for axis in order:
                corner[axis] += 1
                path.append(np.ravel_multi_index(corner, counts))
            tets.append(path)
    tets = np.array(tets, dtype=np.int32)
    mirrored = signed_volumes(vertices, tets) < 0.0
    tets[mirrored, 2], tets[mirrored, 3] = tets[mirrored, 3].copy(), tets[mirrored, 2].copy()
    return vertices, tets


def bent_beam(cells, spacing, opening, height=0.0):
    """Return a beam of ``cells`` cubes bent around the z axis into a ring that stays open by ``opening`` [rad].

    The beam is one cube thick and two cubes deep; its two end faces look at each other across the opening, so
    the solid can touch itself there. Vertices [m], shape (V, 3), exact in single precision, with the lowest at
    ``height``, and positive tetrahedra, shape (T, 4).
    """
    straight, tets = box_mesh((cells, 1, 2), spacing)
    length = cells * spacing
    radius = length / (2.0 * math.pi - opening)
    angle = straight[:, 0] / radius + 0.5 * opening
    reach = radius + straight[:, 1] - 0.5 * spacing
    vertices = np.stack((reach * np.cos(angle), reach * np.sin(angle), straight[:, 2] + height), axis=1)
    vertices = vertices.astype(np.float32).astype(np.float64)
    # The bend mirrors the beam: its length runs counter-clockwise while its thickness points outward.
    tets[:, 2], tets[:, 3] = tets[:, 3].copy(), tets[:, 2].copy()
    assert signed_volumes(vertices, tets).min() > 0.0
    return vertices, tets


def build_model(vertices, tets, *, velocities=None, fixed=(), gravity=(0.0, 0.0, -GRAVITY), young=25.0e3):
    """Build a Z-up tetrahedral model of density 200 kg/m^3 and Poisson ratio 0.3 with lumped masses."""
    volume = signed_volumes(vertices, tets) / 6.0
    mass = np.zeros(len(vertices))
    np.add.at(mass, tets.reshape(-1), np.repeat(200.0 * volume / 4.0, 4))
    mu, lam = young / 2.6, young * 0.3 / (1.3 * 0.4)
    velocities = np.zeros_like(vertices) if velocities is None else velocities
    builder = newton.ModelBuilder()
    for index, (point, velocity) in enumerate(zip(vertices, velocities, strict=True)):
        builder.add_particle(
            pos=tuple(map(float, point)),
            vel=tuple(map(float, velocity)),
            mass=0.0 if index in fixed else float(mass[index]),
            radius=0.0,
        )
    for tet in tets:
        builder.add_tetrahedron(*map(int, tet), k_mu=mu, k_lambda=lam, k_damp=0.0)
    model = builder.finalize(device=DEVICE)
    model.set_gravity(gravity)
    return model


def zero_update_weights(width=96, depth=1):
    """Weights of a network before training: its direction head ends in zeros, so every update is exactly zero.

    Its scale head ends in zero weights and the bias ``ln 3``, which adds nothing to the logarithm of the step scale.
    """
    weights = random_weights(0, width, depth, scale_increment=0.0)
    for name in ("direction_head.2.weight", "direction_head.2.bias"):
        weights.arrays[name][:] = 0.0
    return weights


def random_weights(seed, width=96, depth=1, *, direction_gain=1.0, scale_increment=None):
    """Weights in the range of PyTorch's default initialisation, with non-trivial LayerNorms and last layers.

    ``direction_gain`` multiplies the last layer of the direction head: a large gain drives every component of
    the direction to plus or minus one. With ``scale_increment`` the last layer of the scale head ignores its
    input and adds that constant, in (-3, 1), to the logarithm of the step scale in every iteration.
    """
    rng = np.random.default_rng(seed)
    arrays = {}
    for name, shape in NetworkDeclaration.bundled(width, depth).shapes.items():
        if "norm" in name:
            values = rng.uniform(0.5, 1.5, shape) if name.endswith("weight") else rng.normal(0.0, 0.2, shape)
        else:
            bound = 1.0 / math.sqrt(shape[-1] if len(shape) == 2 else width)
            values = rng.uniform(-bound, bound, shape)
        arrays[name] = values.astype(np.float32)
    arrays["direction_head.2.weight"] *= np.float32(direction_gain)
    arrays["direction_head.2.bias"] *= np.float32(direction_gain)
    if scale_increment is not None:
        # The increment is 2 tanh(z / 2) - 1 for the output z of the scale head.
        arrays["scale_head.2.weight"][:] = 0.0
        arrays["scale_head.2.bias"][:] = 2.0 * math.atanh(0.5 * (scale_increment + 1.0))
    return NetworkWeights(NetworkDeclaration.bundled(width, depth), arrays)


def network_name(device, width, depth):
    """Name of the class that evaluates weights of this size on ``device``, as the solver documents its choice."""
    device = wp.get_device(device)
    if device.is_cuda and width % 32 == 0 and width <= 256:
        from newton_solver_fem._src.solvers.neural_soft_optimizer.inference import tensor_core_network

        if tensor_core_network.is_available(device):
            return "TensorCoreNetwork"
    return "ReferenceNetwork"


# A program for a new interpreter: it imports the package, steps the solver with weights of two sizes on every
# device named on its command line and prints, per solver, the class of the network and which of torch and triton
# have been imported by then. Two tetrahedra of 0.1 m share a face; the particles weigh 10 g.
STEPS_IN_A_NEW_INTERPRETER = """
import sys

import newton
import numpy as np

import newton_solver_fem

rng = np.random.default_rng(0)
points = ((0.0, 0.0, 0.0), (0.1, 0.0, 0.0), (0.0, 0.1, 0.0), (0.0, 0.0, 0.1), (0.1, 0.1, 0.1))
for device in sys.argv[1:]:
    builder = newton.ModelBuilder()
    for point in points:
        builder.add_particle(pos=point, vel=(0.0, 0.0, 0.0), mass=0.01, radius=0.0)
    for tetrahedron in ((0, 1, 2, 3), (1, 2, 3, 4)):
        builder.add_tetrahedron(*tetrahedron, k_mu=1.0e4, k_lambda=1.0e4, k_damp=0.0)
    model = builder.finalize(device=device)
    for width, depth in ((96, 1), (16, 2)):
        arrays = {
            name: rng.uniform(-0.1, 0.1, shape).astype(np.float32)
            for name, shape in newton_solver_fem.NetworkDeclaration.bundled(width, depth).shapes.items()
        }
        weights = newton_solver_fem.NetworkWeights(newton_solver_fem.NetworkDeclaration.bundled(width, depth), arrays)
        solver = newton_solver_fem.SolverNeuralSoftOptimizer(model, weights, dt=1.0 / 240.0, iterations=2)
        state = model.state()
        solver.step(state, state, None, None, 1.0 / 240.0)
        moved = state.particle_q.numpy() - model.particle_q.numpy()
        assert np.isfinite(moved).all() and np.abs(moved).max() > 0.0
        imported = sorted({name.partition(".")[0] for name in sys.modules} & {"torch", "triton"})
        print("stepped", device, width, depth, type(solver._network).__name__, "imported", imported)
"""


def bounding_diagonal(model):
    """Diagonal [m] of the bounding box of the model's particle positions, in float64."""
    q = model.particle_q.numpy().astype(np.float64)
    return math.sqrt(sum((q[:, axis].max() - q[:, axis].min()) ** 2 for axis in range(3)))


def vec3_array(values):
    return wp.array(np.asarray(values, dtype=np.float32), dtype=wp.vec3, device=DEVICE)


def set_state(state, q, qd):
    state.particle_q.assign(np.asarray(q, dtype=np.float32))
    state.particle_qd.assign(np.asarray(qd, dtype=np.float32))


@wp.kernel(enable_backward=False)
def _add_forces(forces: wp.array[wp.vec3], gradient: wp.array[wp.vec3]):
    i = wp.tid()
    gradient[i] = gradient[i] + forces[i]


class NodalForces:
    """Gradient term of the energy ``sum_i forces_i . X_i`` [J]: adds ``forces`` [N], shape (N, 3), and counts its calls."""

    def __init__(self, forces):
        self.forces = vec3_array(forces)
        self.calls = 0

    def __call__(self, x, gradient):
        self.calls += 1
        wp.launch(_add_forces, self.forces.shape[0], [self.forces], [gradient], device=DEVICE)


class Composition:
    """The documented step, written out with the public pieces; the solver's own arithmetic is NumPy in float32.

    The sums and differences of the acceptance are single IEEE operations, which NumPy and a kernel round alike.
    The predictor multiplies and adds, which a compiler may contract into one fused operation with one rounding
    less; see ``predict``.
    """

    def __init__(
        self,
        model,
        weights,
        *,
        iterations,
        mass_damping=0.0,
        floor_stiffness=None,
        self_contact=None,
        prevent_inversion=False,
        gradient_terms=(),
    ):
        self.model = model
        self.iterations = iterations
        self.terms = gradient_terms
        self.damped_dt = np.float32(DT * math.exp(-mass_damping * DT))
        self.potential = IncrementalPotential(model, DT, mass_damping=mass_damping, floor_stiffness=floor_stiffness)
        count = self.count = model.particle_count
        tets = model.tet_indices.numpy().reshape(-1, 4)
        self.fixed = self.potential.fixed.numpy() != 0
        edges = np.concatenate([tets[:, pair] for pair in TET_EDGES])
        network_class = solver_module._network_class(wp.get_device(DEVICE), weights)
        self.network = network_class(weights, edges, self.fixed, device=DEVICE)
        names = ("gradient", "last_gradient", "last_update", "update")
        self.arrays = {name: wp.zeros(count, dtype=wp.vec3, device=DEVICE) for name in names}
        self.arrays["log_scale"] = wp.zeros(3, dtype=wp.float32, device=DEVICE)
        self.arrays["new_log_scale"] = wp.zeros(3, dtype=wp.float32, device=DEVICE)
        self.network.bind(**self.arrays)

        self.truncation = self.penalty = self.detector = None
        self.max_log_scale = np.float32(math.log(bounding_diagonal(model)))
        if self_contact is not None:
            surface = ContactSurface(
                tets,
                model.particle_q.numpy(),
                filter_rings=self_contact.filter_rings,
                rest_exclusion_radius=self_contact.rest_exclusion_radius,
                device=DEVICE,
            )
            self.detector = SurfaceContactDetector(
                surface,
                self_contact.query_radius,
                vt_capacity=self_contact.vt_capacity,
                ee_capacity=self_contact.ee_capacity,
            )
            self.truncation = DivideAndTruncate(
                surface,
                self.detector,
                tets,
                gamma=self_contact.gamma,
                prevent_inversion=prevent_inversion,
                fixed=self.fixed,
            )
            self.penalty = SelfContactPenalty(
                self.detector, radius=self_contact.contact_radius, stiffness=self_contact.stiffness
            )
            self.max_log_scale = np.float32(math.log(self.truncation.travel_radius))
        elif prevent_inversion:
            self.truncation = DivideAndTruncate(*no_surface(count), tets, fixed=self.fixed)
        # What the steps exercised: vertices whose predictor took a gravity drop, iterations whose update the
        # truncation shortened by more than a micrometre, detections it asked for, predictors continued after
        # one, detections after an iteration, step scales cut at their cap, and iterations in which the contact
        # penalty pushed.
        self.dropped = 0
        self.shortened = 0
        self.detections = 0
        self.continued = 0
        self.refreshed = 0
        self.clamped = 0
        self.pushed = 0
        self.reset(model.particle_q.numpy(), model.particle_qd.numpy())

    def reset(self, q, qd):
        self.arrays["last_gradient"].zero_()
        self.arrays["last_update"].zero_()
        self.arrays["log_scale"].fill_(INITIAL_LOG_SCALE)
        self.previous_qd = np.array(qd, dtype=np.float32)
        if self.truncation is not None:
            self.truncation.detect(vec3_array(q))

    def predict(self, q, qd):
        """The adaptive predictor in float32, operation by operation as documented for the solver's kernel.

        With zero gravity, or where the clamp leaves no drop, every result is one product followed by one sum
        with nothing to contract, and equals the kernel's bit for bit.
        """
        gravity = self.model.gravity.numpy()[0].astype(np.float32)
        strength = np.sqrt(gravity[0] * gravity[0] + gravity[1] * gravity[1] + gravity[2] * gravity[2])
        drop = np.zeros_like(q)
        if strength > 0.0:
            down = gravity / strength
            change = qd - self.previous_qd
            along = change[:, 0] * down[0] + change[:, 1] * down[1] + change[:, 2] * down[2]
            limit = np.float32(DT) * strength
            gain = np.clip(along, np.float32(0.0), limit)
            # The share of h |g| that the previous step added to its damped inertia fades the drop below 0.5.
            beyond = qd - (self.damped_dt / np.float32(DT)) * self.previous_qd
            realised = beyond[:, 0] * down[0] + beyond[:, 1] * down[1] + beyond[:, 2] * down[2]
            share = np.maximum(realised, np.float32(0.0)) / (np.float32(0.5) * np.float32(DT) * strength)
            drop = (np.float32(DT) * (gain * np.minimum(np.float32(1.0), share)))[:, None] * down
        predicted = q + (self.damped_dt * qd + drop)
        predicted[self.fixed] = q[self.fixed]
        self.dropped += int(np.count_nonzero(np.any(drop != 0.0, axis=1) & ~self.fixed))
        self.previous_qd = qd.copy()
        return predicted.astype(np.float32)

    def project(self, current, proposed):
        out = wp.zeros(self.count, dtype=wp.vec3, device=DEVICE)
        self.truncation.project(vec3_array(current), vec3_array(proposed), out)
        return out.numpy()

    def detect_if_asked(self, x):
        if self.penalty is not None and self.truncation.refresh.numpy()[0]:
            self.truncation.detect(vec3_array(x))
            self.detections += 1
            return True
        return False

    def step(self, q, qd):
        """Advance the float32 positions [m] and velocities [m/s], shape (N, 3); returns the new ones."""
        self.potential.begin_step(vec3_array(q), vec3_array(qd))
        predicted = self.predict(q, qd)
        x = predicted
        if self.truncation is not None:
            x = self.project(q, predicted)
            if self.detect_if_asked(x):
                self.continued += 1
                x = self.project(x, predicted)
                self.detect_if_asked(x)
        for _ in range(self.iterations):
            positions = vec3_array(x)
            self.potential.gradient(positions, self.arrays["gradient"])
            if self.penalty is not None:
                without = self.arrays["gradient"].numpy().copy()
                self.penalty.add_gradient(positions, self.arrays["gradient"])
                self.pushed += int(not np.array_equal(without, self.arrays["gradient"].numpy()))
            for term in self.terms:
                term(positions, self.arrays["gradient"])
            self.network.evaluate()
            proposal = x + self.arrays["update"].numpy()
            if self.truncation is not None:
                projected = self.project(x, proposal)
                self.shortened += int(np.abs(projected - proposal).max() > 1.0e-6)
                proposal = projected
            self.arrays["last_update"].assign(proposal - x)
            wp.copy(self.arrays["last_gradient"], self.arrays["gradient"])
            x = proposal
            new_log_scale = self.arrays["new_log_scale"].numpy()
            self.clamped += int(np.count_nonzero(new_log_scale > self.max_log_scale))
            # The network has applied the floor MIN_LOG_SCALE; the step adds the cap.
            self.arrays["log_scale"].assign(np.minimum(new_log_scale, self.max_log_scale))
            self.refreshed += int(self.detect_if_asked(x))
        velocities = wp.zeros(self.count, dtype=wp.vec3, device=DEVICE)
        self.potential.finish_step(vec3_array(x), velocities)
        return x, velocities.numpy()

    def residual(self, x):
        """Root mean square over the free vertices of the gradient [N] at ``x``, after ``step`` returned ``x``."""
        positions = vec3_array(x)
        gradient = wp.zeros(self.count, dtype=wp.vec3, device=DEVICE)
        self.potential.gradient(positions, gradient)
        if self.penalty is not None:
            self.penalty.add_gradient(positions, gradient)
        for term in self.terms:
            term(positions, gradient)
        free = gradient.numpy()[~self.fixed].astype(np.float64)
        return math.sqrt(np.sum(free * free) / len(free))


def no_surface(vertex_count):
    """A contact surface and a detector without primitives: truncation then guards the tetrahedra only."""

    def empty(dtype, *shape):
        return wp.zeros(shape or 0, dtype=dtype, device=DEVICE)

    surface = types.SimpleNamespace(
        vertex_count=vertex_count,
        faces=empty(wp.vec3i),
        edges=empty(wp.vec2i),
        vertices=empty(wp.int32),
        is_surface=empty(wp.int32, vertex_count),
    )
    detector = types.SimpleNamespace(
        query_radius=1.0,
        vt_pairs=empty(wp.int32, 0, 1),
        vt_count=empty(wp.int32),
        ee_pairs=empty(wp.int32, 0, 1),
        ee_count=empty(wp.int32),
        detect=lambda x: None,
    )
    return surface, detector


def closing_ring(rate, opening=20.0):
    """Return a ring of twelve 2 cm cubes that is open by ``opening`` [deg], its tetrahedra and closing velocities.

    The velocity [m/s], shape (V, 3), of a vertex points along the ring towards the opening and grows with its
    angle from the middle of the beam: ``rate`` [m/s per rad] times that angle, so the end faces meet.
    """
    vertices, tets = bent_beam(12, 0.02, math.radians(opening), height=0.05)
    angle = np.arctan2(vertices[:, 1], vertices[:, 0]) % (2.0 * math.pi)
    tangent = np.stack((-np.sin(angle), np.cos(angle), np.zeros_like(angle)), axis=1)
    return vertices, tets, tangent * ((angle - math.pi) * rate)[:, None]


def soft_landing():
    """Return the model, the weights and the solver options of a ring that comes to rest in self-contact.

    The mass damping stops the approach of the end faces inside the contact radius, before the truncation has
    to squeeze the pairs towards zero distance, and the direction head of the random weights is turned down to
    a fifth, which leaves updates of up to 2e-5 m per iteration. The step scale stays at its initial value.
    """
    vertices, tets, velocities = closing_ring(0.115)
    model = build_model(vertices, tets, velocities=velocities, gravity=(0.0, 0.0, 0.0))
    weights = random_weights(3, direction_gain=0.2, scale_increment=0.0)
    return model, weights, {"iterations": 4, "mass_damping": 60.0}


def host(state):
    """Copies of the positions [m] and velocities [m/s] of a state, shape (N, 3) each, in float32."""
    return state.particle_q.numpy().copy(), state.particle_qd.numpy().copy()


def residual_of(solver, state, terms=()):
    """Root mean square over the free vertices of the gradient [N] at ``state``, from the solver's public pieces."""
    gradient = wp.zeros(solver.potential.particle_count, dtype=wp.vec3, device=DEVICE)
    solver.potential.gradient(state.particle_q, gradient)
    if solver.contact is not None:
        solver.contact.add_gradient(state.particle_q, gradient)
    for term in terms:
        term(state.particle_q, gradient)
    free = gradient.numpy()[solver.potential.fixed.numpy() == 0].astype(np.float64)
    return math.sqrt(np.sum(free * free) / len(free))


def penalty_push(solver, state):
    """Largest entry [N] of the gradient of the solver's self-contact penalty at ``state``, pairs of its last detection."""
    gradient = wp.zeros(solver.potential.particle_count, dtype=wp.vec3, device=DEVICE)
    solver.contact.add_gradient(state.particle_q, gradient)
    return float(np.abs(gradient.numpy()).max())


def tracked_pairs(solver):
    detector = solver.contact.detector
    return int(detector.vt_count.numpy().sum()) + int(detector.ee_count.numpy().sum())


def guarded_pairs(surface):
    """Return the mask, shape (E, F), of the edge-triangle pairs that self-contact keeps apart, the edges and the faces.

    An edge gets through a triangle only after one of its two vertices met the triangle or it met one of the
    triangle's three edges. A pair counts when it shares no vertex and the surface filters none of these five
    primitive pairs, so that every way through is a pair that the truncation can track.
    """
    vertices, faces, edges = surface.vertices.numpy(), surface.faces.numpy(), surface.edges.numpy()

    def filtered(offsets, entries, rows, columns):
        table = np.zeros((rows, columns), dtype=bool)
        offsets, entries = offsets.numpy(), entries.numpy()
        for row in range(rows):
            table[row, entries[offsets[row] : offsets[row + 1]]] = True
        return table

    vertex_face = filtered(surface.vt_filter_offsets, surface.vt_filter, len(vertices), len(faces))
    edge_edge = filtered(surface.ee_filter_offsets, surface.ee_filter, len(edges), len(edges))
    edge_edge |= edge_edge.T
    row = np.full(surface.vertex_count, -1)
    row[vertices] = np.arange(len(vertices))
    edge_id = {tuple(edge): index for index, edge in enumerate(edges)}
    sides = np.array([[edge_id[tuple(sorted((face[k], face[(k + 1) % 3])))] for k in range(3)] for face in faces])
    excluded = (edges[:, None, :, None] == faces[None, :, None, :]).any(axis=(2, 3))
    excluded |= vertex_face[row[edges[:, 0]]] | vertex_face[row[edges[:, 1]]]
    for k in range(3):
        excluded |= edge_edge[:, sides[:, k]]
    return ~excluded, edges, faces


def crossings(x, edges, faces, mask):
    """Number of masked edge-triangle pairs in which the edge passes through the triangle, in float64."""
    x = np.asarray(x, dtype=np.float64)
    p, q = x[edges[:, 0]][:, None], x[edges[:, 1]][:, None]
    a, b, c = (x[faces[:, k]][None] for k in range(3))

    def volume(u, v, w, z):
        return dot(np.cross(v - u, w - u), z - u)

    side_p, side_q = volume(a, b, c, p), volume(a, b, c, q)
    around = np.stack([volume(p, q, a, b), volume(p, q, b, c), volume(p, q, c, a)])
    through = (side_p * side_q <= 0.0) & ((side_p != 0.0) | (side_q != 0.0))
    inside = np.all(around >= 0.0, axis=0) | np.all(around <= 0.0, axis=0)
    return int(np.count_nonzero(through & inside & mask))


# Two runs that must agree are compared bit for bit, with two exceptions on CUDA. Each is a tolerance for the
# positions [m], for the velocities [m/s] and for the residual relative to its value.
#
# Warp compiles CUDA kernels with fused multiply-adds, which round the gravity drop of the predictor once less
# than NumPy does. A predicted coordinate can then end one FP32 grid step away, 1.5e-8 m at the 0.18 m of the box
# used here and 3.6e-6 m/s in its velocity, and the following steps carry the difference on. Over eight steps and
# five sets of weights the solver and the composition stayed within 3e-8 m, 1.9e-6 m/s and 4e-8 of the residual.
# The tolerances allow one grid step for each of the five compared steps, two grid steps over h, and 1e-6.
FUSED_TOLERANCES = (7.5e-8, 7.2e-6, 1.0e-6)
# The self-contact penalty scatters its pushes with atomic FP32 additions. Their order, and with it the last bit
# of a gradient entry that takes several pushes, may change from run to run on CUDA. In the soft landing a change
# of every gradient component by one ulp in every iteration, which is more than a reordering does, grew within
# 18 steps to 2.8e-7 m and 9.8e-6 m/s, the largest of five perturbations; the tolerances are about four times
# that. Positions that far apart change a push by at most 2 k times the distance, 2e-3 N, and the elastic and
# inertial gradient by a quarter of that, below 2 % of the residuals of 0.3 N and more. Random weights at full
# gain squeeze the pairs towards zero distance and then amplify one ulp to 1e-4 m within a few steps of contact,
# which leaves nothing to compare.
SCATTER_TOLERANCES = (1.0e-6, 4.0e-5, 2.0e-2)


def assert_same_detection(ours, theirs, message):
    """Compare two detectors bit for bit: the positions of the last detection and the valid entries of every row."""
    np.testing.assert_array_equal(ours.reference.numpy(), theirs.reference.numpy(), f"reference, {message}")
    for rows, counts in (("vt_pairs", "vt_count"), ("ee_pairs", "ee_count")):
        count = getattr(ours, counts).numpy()
        np.testing.assert_array_equal(count, getattr(theirs, counts).numpy(), f"{counts}, {message}")
        valid = np.arange(getattr(ours, rows).shape[1])[None, :] < count[:, None]
        np.testing.assert_array_equal(
            getattr(ours, rows).numpy()[valid], getattr(theirs, rows).numpy()[valid], f"{rows}, {message}"
        )


def assert_states_agree(case, actual, expected, tolerances, message):
    """Compare (positions, velocities) of two runs: bit for bit, or within ``tolerances`` if they are given."""
    for name, ours, theirs, index in zip(("positions", "velocities"), actual, expected, (0, 1), strict=True):
        if tolerances is None:
            np.testing.assert_array_equal(ours, theirs, err_msg=f"{name}, {message}")
        else:
            np.testing.assert_allclose(ours, theirs, rtol=0.0, atol=tolerances[index], err_msg=f"{name}, {message}")


class TestPredictor(unittest.TestCase):
    def test_zero_updates_leave_the_adaptive_predictor_for_any_gravity_direction(self):
        vertices, tets = box_mesh((2, 2, 2), 0.05, origin=(0.05, -0.05, 0.1))
        count = len(vertices)
        rng = np.random.default_rng(5)
        fixed = (0, 13)
        free = np.ones(count, dtype=bool)
        free[list(fixed)] = False
        down = np.array([2.0, -3.0, -6.0]) / 7.0
        damping = 3.0
        decay = math.exp(-damping * DT)
        model = build_model(
            vertices, tets, velocities=rng.normal(scale=0.5, size=(count, 3)), fixed=fixed, gravity=GRAVITY * down
        )
        solver = SolverNeuralSoftOptimizer(
            model,
            zero_update_weights(),
            dt=DT,
            iterations=2,
            mass_damping=damping,
            self_contact=None,
            prevent_inversion=False,
        )
        state = model.state()

        def step_and_check(drop):
            """Step once; the free vertices must end at ``x + h exp(-c h) v + drop`` and the fixed ones at ``x``."""
            q, qd = (values.astype(np.float64) for values in host(state))
            solver.step(state, state, None, None, DT)
            new_q, new_qd = (values.astype(np.float64) for values in host(state))
            expected = np.where(free[:, None], q + DT * decay * qd + drop, q)
            # One rounding to the FP32 grid, which is 1.5e-8 m wide at the largest coordinate of 0.2 m, and the
            # rounding of the displacement of a few millimetres, below 1e-9 m.
            np.testing.assert_allclose(new_q, expected, rtol=0.0, atol=1.0e-8)
            np.testing.assert_array_equal(new_q[~free], q[~free])
            # (X - x) / h takes one rounding for the difference and one for the product with 1 / h.
            np.testing.assert_allclose(new_qd, (new_q - q) / DT, rtol=2.5e-7, atol=1.0e-12)
            np.testing.assert_array_equal(new_qd[~free], 0.0)
            return q, qd, new_q

        # Right after construction the previous velocities are the model's: no acceleration, no drop.
        previous = host(state)[1].astype(np.float64)
        step_and_check(0.0)

        # The solver remembers the velocities at the start of the last step. Velocities that differ from them by
        # h |g| f along gravity, and by anything across it, describe a step that accelerated with f |g|: the
        # predictor then drops by h^2 |g| clip(f, 0, 1) min(1, s / 0.5), where s h |g| is what the velocity
        # along gravity gained beyond the damped velocity exp(-c h) v_previous, or zero if it gained nothing.
        # They are set without reset on purpose, and twice, so that the second time the remembered velocities
        # are the ones set the first time.
        faded = []
        for pattern in ([-1.0, 0.0, 0.4, 1.0, 3.0], [0.7, 2.0, -0.5, 0.1]):
            fraction = np.resize(pattern, count)
            across = rng.normal(scale=0.2, size=(count, 3))
            across -= dot(across, down)[:, None] * down
            velocities = previous + DT * GRAVITY * fraction[:, None] * down + across
            set_state(state, host(state)[0], velocities)
            share = np.maximum(dot(host(state)[1].astype(np.float64) - decay * previous, down), 0.0) / (DT * GRAVITY)
            fade = np.minimum(1.0, share / 0.5)
            drop = DT * DT * GRAVITY * (np.clip(fraction, 0.0, 1.0) * fade)[:, None] * down
            self.assertGreater(np.abs(drop).max(), 1.0e-4)
            faded.append(fade[free & (fraction > 0.0)])
            previous = host(state)[1].astype(np.float64)
            step_and_check(drop)
        # Among the free vertices that gained along gravity, the damping of the remembered velocity left some
        # with the whole drop, some with a part of it and some with none.
        faded = np.concatenate(faded)
        self.assertTrue(np.any(faded == 1.0) and np.any(faded == 0.0) and np.any((faded > 0.1) & (faded < 0.9)))

        # Gravity is read in every step: without it the same velocity change gives no drop, and the predictor
        # is one product and one sum per component, which NumPy rounds like the kernel.
        model.set_gravity((0.0, 0.0, 0.0))
        velocities = previous + DT * GRAVITY * fraction[:, None] * down
        set_state(state, host(state)[0], velocities)
        q, qd = host(state)
        step_and_check(0.0)
        expected = q + np.float32(DT * decay) * qd
        np.testing.assert_array_equal(host(state)[0][free], expected[free])

    def test_what_a_step_added_along_gravity_is_not_repeated_by_the_predictors_after_it(self):
        # The acceleration that a predictor reads contains the drop of the predictor before it and whatever the
        # iterations moved the vertex. A drop that followed it down to zero would hand both on from step to
        # step: a solid that one step moved along gravity by a quarter of the gravity drop would go on falling
        # with a quarter of gravity under a network that proposes nothing. Below half of gravity the drop
        # fades with the share s of h |g| that the previous step gained, s -> s min(1, s / 0.5).
        vertices, tets = box_mesh((2, 2, 2), 0.02)
        down = np.array([2.0, -3.0, -6.0]) / 7.0
        model = build_model(vertices, tets, gravity=GRAVITY * down)
        solver = SolverNeuralSoftOptimizer(
            model, zero_update_weights(), dt=DT, iterations=2, self_contact=None, prevent_inversion=False
        )
        state = model.state()
        unit = DT * GRAVITY
        # The remembered velocities are the zeros of the model. These are set without reset, as the velocities
        # that a step from rest leaves which moved every vertex by a quarter of h^2 |g| along gravity.
        set_state(state, host(state)[0], np.tile(0.25 * unit * down, (len(vertices), 1)))
        share = expected = 0.25
        for _ in range(6):
            solver.step(state, state, None, None, DT)
            share *= min(1.0, share / 0.5)
            expected += share
            # In units of h |g|. The positions stay within 0.05 m of the origin, where FP32 is 3.7e-9 m wide:
            # a velocity (X - x) / h carries up to 2e-5 of h |g| per step, and the next share inherits it.
            along = dot(host(state)[1].astype(np.float64), down) / unit
            np.testing.assert_allclose(along, expected, rtol=0.0, atol=1.0e-3)
        # 1/4 + 1/8 + 1/32 + 1/512 + ... = 0.4082. Without the fade every step adds another quarter: 1.75.
        self.assertLess(along.max(), 0.42)

    def test_a_velocity_against_gravity_that_only_decays_takes_no_drop(self):
        # Mass damping shortens a velocity against gravity, so its difference to the remembered velocity points
        # along gravity. That is no share of gravity: the velocity gained nothing beyond exp(-c h) v_previous.
        # Read as an acceleration it would start a fall, 2 % of the rise in the second step and growing, under
        # a network that proposes nothing.
        vertices, tets = box_mesh((2, 2, 2), 0.02)
        down = np.array([2.0, -3.0, -6.0]) / 7.0
        damping, rise = 5.0, 0.2
        model = build_model(
            vertices, tets, velocities=np.tile(-rise * down, (len(vertices), 1)), gravity=GRAVITY * down
        )
        solver = SolverNeuralSoftOptimizer(
            model,
            zero_update_weights(),
            dt=DT,
            iterations=2,
            mass_damping=damping,
            self_contact=None,
            prevent_inversion=False,
        )
        state = model.state()
        for step in range(1, 9):
            solver.step(state, state, None, None, DT)
            against = -dot(host(state)[1].astype(np.float64), down)
            # The rounding of (X - x) / h, below 1e-6 m/s, can pass for a share of 5e-5: a drop of 2e-7 m/s.
            np.testing.assert_allclose(against, rise * math.exp(-damping * DT * step), rtol=0.0, atol=2.0e-5)

    def test_the_drop_and_its_share_are_measured_in_the_gravity_of_the_model(self):
        # In units of h |g|, let f be the velocity change (v - v_previous) . g_hat and d the damped part
        # (1 - exp(-c h)) v_previous . g_hat of the remembered velocity. The share is s = max(f + d, 0) and the
        # drop is clip(f, 0, 1) min(1, s / 0.5) h^2 |g|: the same number of h^2 |g| for any size and direction
        # of gravity. Every other test of the predictor has |g| = 9.81 m/s^2, where a share or a clamp measured
        # in that constant gives the same drops; the gravity of the moon and twice that of the earth tell them
        # apart.
        cases = np.array(
            [
                # d, f and the drop in h^2 |g|.
                (0.0, 1.0, 1.0),  # Free fall, v = exp(-c h) v_previous + h g, with nothing damped: the whole drop.
                (0.3, 0.7, 0.7),  # Free fall with damping: s = 1, and the drop is smaller by d.
                (-0.4, 1.4, 1.0),  # Free fall of a rising vertex: the clamp at |g|.
                (1.5, -0.5, 0.0),  # Free fall beyond the terminal speed, where d = 1: the vertex slows down.
                (-0.4, 0.4, 0.0),  # A rise that only decayed: s = 0.
                (0.0, 0.25, 0.125),  # s = 0.25: half of what the clamp leaves.
                (0.1, 0.2, 0.12),  # s = 0.3.
                (-0.1, 0.3, 0.12),  # s = 0.2.
                (0.0, 0.5, 0.5),  # At the knee.
                (0.0, 0.8, 0.8),  # Above the knee: the rule of VBD.
                (0.6, 0.2, 0.2),  # A small gain beside a large damped part: s = 0.8, nothing fades.
                (0.0, 0.0, 0.0),  # Supported.
                (0.2, -1.0, 0.0),  # Slowed down.
                (0.0, 3.0, 1.0),  # Accelerated beyond gravity: the clamp at |g|.
            ]
        )
        vertices, tets = box_mesh((2, 2, 2), 0.05, origin=(0.05, -0.05, 0.1))
        count = len(vertices)
        damped, change, table = np.resize(cases, (count, 3)).T
        damping = 30.0
        decay = math.exp(-damping * DT)
        rng = np.random.default_rng(6)
        for strength, down in ((1.62, np.array([0.0, 0.0, -1.0])), (20.0, np.array([2.0, -3.0, -6.0]) / 7.0)):
            with self.subTest(strength=strength):
                unit = DT * strength
                # Velocities across gravity, remembered and current, count for nothing.
                across = rng.normal(scale=0.05, size=(2, count, 3))
                across -= dot(across, down)[..., None] * down
                remembered = (damped * unit / (1.0 - decay))[:, None] * down + across[0]
                model = build_model(vertices, tets, velocities=remembered, gravity=strength * down)
                solver = SolverNeuralSoftOptimizer(
                    model,
                    zero_update_weights(),
                    dt=DT,
                    iterations=2,
                    mass_damping=damping,
                    self_contact=None,
                    prevent_inversion=False,
                )
                state = model.state()
                # The solver remembers the velocities of the model; the current ones are set without reset.
                remembered = host(state)[1].astype(np.float64)
                set_state(state, host(state)[0], remembered + (change * unit)[:, None] * down + across[1])
                q, qd = (values.astype(np.float64) for values in host(state))
                # The closed form of the solver's docstring, from the velocities as single precision holds them.
                gain = np.clip(dot(qd - remembered, down), 0.0, unit)
                share = np.maximum(dot(qd - decay * remembered, down), 0.0) / unit
                fade = np.minimum(1.0, share / 0.5)
                drop = DT * gain * fade
                # It gives the drops of the table; the rounding of the velocities is below 1e-5 of h |g|.
                np.testing.assert_allclose(drop / (DT * unit), table, rtol=0.0, atol=5.0e-4)
                solver.step(state, state, None, None, DT)
                new_q = host(state)[0].astype(np.float64)
                # One rounding to the FP32 grid, 1.5e-8 m wide at these coordinates below 0.25 m.
                np.testing.assert_allclose(new_q, q + DT * decay * qd + drop[:, None] * down, rtol=0.0, atol=1.0e-8)
                # Six vertices take a drop that the share fades, and the smallest of them, 0.12 h^2 |g| or 3.4 um
                # on the moon, is three hundred times the tolerance.
                faded = (gain > 0.0) & (fade > 0.1) & (fade < 0.9)
                self.assertEqual(np.count_nonzero(faded), 6)
                self.assertGreater(drop[faded].min(), 3.0e-6)

    def test_the_drop_follows_the_gravity_of_the_world_of_the_particle(self):
        # The model holds the gravity of world 0 in row 0 and the global gravity in its last row. A free cube of
        # no world falls under the global gravity, which is what the inertia of the potential reads; the one
        # particle of world 0 carries no ACTIVE flag and is left out of the solve. The drop of the predictor is
        # that of the cube's own gravity whatever the gravity of the world it is not in: none there, or one
        # across. Read from row 0, the cube took no drop in the first model and dropped along x in the second.
        vertices, tets = box_mesh((2, 2, 2), 0.05, origin=(0.05, -0.05, 0.1))
        count = len(vertices)
        volume = signed_volumes(vertices, tets) / 6.0
        mass = np.zeros(count)
        np.add.at(mass, tets.reshape(-1), np.repeat(200.0 * volume / 4.0, 4))
        down = np.array([0.0, 0.0, -1.0])
        unit = DT * GRAVITY
        remembered = np.tile(0.4 * unit * down, (count, 1))
        for elsewhere in ((0.0, 0.0, 0.0), (3.0 * GRAVITY, 0.0, 0.0), (0.0, 0.0, -GRAVITY)):
            with self.subTest(gravity_of_world_0=elsewhere):
                builder = newton.ModelBuilder()
                for point, velocity, m in zip(vertices, remembered, mass, strict=True):
                    builder.add_particle(
                        pos=tuple(map(float, point)), vel=tuple(map(float, velocity)), mass=float(m), radius=0.0
                    )
                for tet in tets:
                    builder.add_tetrahedron(*map(int, tet), k_mu=25.0e3 / 2.6, k_lambda=25.0e3 * 0.3 / 0.52, k_damp=0.0)
                builder.begin_world()
                builder.add_particle(pos=(5.0, 0.0, 1.0), vel=(0.0, 0.0, 0.0), mass=1.0, radius=0.0, flags=0)
                builder.end_world()
                model = builder.finalize(device=DEVICE)
                model.set_gravity(tuple(GRAVITY * down))
                model.set_gravity(elsewhere, world=0)
                self.assertEqual(model.gravity.shape, (2,))
                np.testing.assert_array_equal(model.particle_world.numpy(), [-1] * count + [0])
                np.testing.assert_allclose(model.gravity.numpy(), [elsewhere, GRAVITY * down], rtol=1.0e-6)
                solver = SolverNeuralSoftOptimizer(
                    model, zero_update_weights(), dt=DT, iterations=2, self_contact=None, prevent_inversion=False
                )
                state = model.state()
                # The solver remembers the velocities of the model; a free fall since then added h g.
                q, qd = host(state)
                qd[:count] += np.float32(unit * down)
                set_state(state, q, qd)
                q, qd = (values.astype(np.float64) for values in host(state))
                solver.step(state, state, None, None, DT)
                new_q = host(state)[0].astype(np.float64)
                # v = v_previous + h g without damping: the whole drop h^2 |g|, 0.17 mm, along the cube's gravity.
                expected = q[:count] + DT * qd[:count] + DT * unit * down
                np.testing.assert_allclose(new_q[:count], expected, rtol=0.0, atol=1.0e-8)
                np.testing.assert_array_equal(new_q[count], q[count])

    def test_a_falling_solid_passes_the_truncation_whole_and_asks_for_no_detection(self):
        vertices, tets = box_mesh((2, 2, 2), 0.05, origin=(0.0, 0.0, 0.3))
        model = build_model(vertices, tets)
        solver = SolverNeuralSoftOptimizer(model, zero_update_weights(), dt=DT, iterations=2)
        self.assertIsNotNone(solver.contact)
        self.assertTrue(solver.truncation.prevent_inversion)
        detected_at = solver.contact.detector.reference.numpy().copy()
        state = model.state()

        # A solid at rest that never accelerated gets no drop: the network has to start the fall, and this one
        # proposes nothing.
        solver.step(state, state, None, None, DT)
        np.testing.assert_array_equal(state.particle_q.numpy(), model.particle_q.numpy())
        np.testing.assert_array_equal(state.particle_qd.numpy(), 0.0)

        # After one step of free fall the predictor is the free fall itself, step after step.
        gravity = np.array([0.0, 0.0, -GRAVITY])
        set_state(state, host(state)[0], np.tile(DT * gravity, (len(vertices), 1)))
        # Positions up to 0.4 m lie on a grid of 3e-8 m. The sum is rounded once, the truncation returns the
        # part relative to the common translation with another rounding, and the velocity (X - x) / h, which
        # carries both, feeds the next drop: four ulps, and four ulps over h for the velocities.
        ulp = float(np.spacing(np.float32(0.4)))
        for _ in range(6):
            q, qd = (values.astype(np.float64) for values in host(state))
            solver.step(state, state, None, None, DT)
            new_q, new_qd = host(state)
            np.testing.assert_allclose(new_q, q + DT * qd + DT * DT * gravity, rtol=0.0, atol=4.0 * ulp)
            np.testing.assert_allclose(new_qd, qd + DT * gravity, rtol=0.0, atol=4.0 * ulp / DT)
        self.assertLess(host(state)[0][:, 2].max(), 0.4 - 6 * 7 / 2 * DT * DT * GRAVITY + 1.0e-6)
        # A translation uses none of the travel that is measured relative to the common frame.
        self.assertEqual(int(solver.truncation.refresh.numpy()[0]), 0)
        np.testing.assert_array_equal(solver.contact.detector.reference.numpy(), detected_at)


class TestDocumentedStep(unittest.TestCase):
    def follow(self, model, weights, steps, *, sensitive=False, **options):
        """Step the solver and the composition side by side, compare every state and return the composition.

        The comparison is bit for bit. On CUDA it uses the fused tolerances once a predictor took a gravity
        drop, and the scatter tolerances once the contact penalty pushed, or it ends there if ``sensitive``
        marks a run that amplifies a changed bit beyond them. While it is bit for bit, the detectors are
        compared as well: where the last detection took place and the pairs it found. The solver is returned
        as ``composition.solver``.
        """
        solver = SolverNeuralSoftOptimizer(model, weights, dt=DT, **options)
        composition = Composition(model, weights, **options)
        composition.solver = solver
        state, other = model.state(), model.state()
        q, qd = host(state)
        for step in range(steps):
            # From one state into another; the incoming state is only read.
            solver.step(state, other, None, None, DT)
            for values, before in zip(host(state), (q, qd), strict=True):
                np.testing.assert_array_equal(values, before)
            state, other = other, state
            q, qd = composition.step(q, qd)
            tolerances = None
            if ON_CUDA and composition.pushed > 0:
                if sensitive:
                    break
                tolerances = SCATTER_TOLERANCES
            elif ON_CUDA and composition.dropped > 0:
                tolerances = FUSED_TOLERANCES
            assert_states_agree(self, host(state), (q, qd), tolerances, f"step {step}")
            if tolerances is None and composition.detector is not None:
                assert_same_detection(solver.contact.detector, composition.detector, f"step {step}")
            residual, expected = solver.residual(), composition.residual(q)
            if tolerances is None:
                self.assertEqual(residual, expected)
            else:
                self.assertAlmostEqual(residual, expected, delta=tolerances[2] * expected)
                # The next step starts from the solver's state, as its incoming state shows.
                q, qd = host(state)
        return composition

    def box_on_the_floor(self, gravity, fixed=()):
        """A box of 8 cm that starts half a millimetre above the floor with random velocities of 0.3 m/s."""
        vertices, tets = box_mesh((2, 2, 2), 0.04, origin=(0.1, -0.04, 0.0005))
        rng = np.random.default_rng(7)
        velocities = rng.normal(scale=0.3, size=vertices.shape)
        model = build_model(vertices, tets, velocities=velocities, fixed=fixed, gravity=(0.0, 0.0, -gravity))
        floor = area_lumped_stiffness(vertices, boundary_faces(tets)[0], 2.0e7)
        return model, floor, NodalForces(rng.normal(scale=0.05, size=vertices.shape))

    def test_without_truncation_the_updates_are_applied_whole(self):
        # Without gravity the predictor has no drop and nothing to fuse: bit for bit on every device.
        for name, gravity in (("weightless", 0.0), ("falling", GRAVITY)):
            with self.subTest(name):
                model, floor, forces = self.box_on_the_floor(gravity, fixed=(26,))
                composition = self.follow(
                    model,
                    random_weights(1, scale_increment=0.1),
                    5,
                    iterations=3,
                    mass_damping=2.0,
                    floor_stiffness=floor,
                    self_contact=None,
                    prevent_inversion=False,
                    gradient_terms=(forces,),
                )
                self.assertEqual(composition.dropped > 0, gravity > 0.0)
                # Fifteen iterations raised the logarithm of the scale by 0.1 each, to -7.7: far below the cap at
                # the diagonal of the box, ln(0.139) = -1.97.
                self.assertGreater(composition.arrays["log_scale"].numpy().min(), INITIAL_LOG_SCALE + 1.4)
                self.assertEqual(composition.clamped, 0)

    def test_both_networks_apply_the_floor_of_the_scale(self):
        model, floor, _ = self.box_on_the_floor(0.0)
        # Width 16 and depth 2 run the float32 kernels on every device, width 96 and depth 1 the tensor-core
        # kernels on CUDA. Neither the solver nor the composition has a floor of its own.
        for size in ((16, 2), (96, 1)):
            with self.subTest(size=size):
                composition = self.follow(
                    model,
                    random_weights(4, *size, scale_increment=-2.5),
                    3,
                    iterations=3,
                    floor_stiffness=floor,
                    self_contact=None,
                    prevent_inversion=False,
                )
                # Nine iterations lowered the logarithm of the scale by 2.5 each, from -9.2 down to its floor.
                for log_scale in (composition.arrays["log_scale"], composition.solver._log_scale):
                    np.testing.assert_array_equal(log_scale.numpy(), np.float32(MIN_LOG_SCALE))

    def test_tetrahedra_are_guarded_without_a_contact_surface(self):
        vertices, tets = box_mesh((2, 2, 2), 0.04, origin=(0.1, -0.04, 0.2))
        velocities = np.random.default_rng(8).normal(scale=0.3, size=vertices.shape)
        for name, fixed in (("free", ()), ("held", (0, 5))):
            with self.subTest(name):
                model = build_model(vertices, tets, velocities=velocities, fixed=fixed, gravity=(0.0, 0.0, 0.0))
                composition = self.follow(
                    model,
                    random_weights(2, scale_increment=0.6),
                    4,
                    iterations=4,
                    self_contact=None,
                    prevent_inversion=True,
                )
                self.assertGreater(composition.shortened, 0)
                # Sixteen iterations would take the scale from 1e-4 m to more than a metre: without a travel
                # radius it stops at the diagonal of the box, 0.139 m.
                cap = np.float32(math.log(bounding_diagonal(model)))
                self.assertAlmostEqual(float(cap), math.log(0.08 * math.sqrt(3.0)), delta=1.0e-6)
                self.assertGreater(composition.clamped, 0)
                for log_scale in (composition.arrays["log_scale"], composition.solver._log_scale):
                    np.testing.assert_array_equal(log_scale.numpy(), cap)
                self.assertEqual(composition.detections, 0)

    def test_with_self_contact_the_step_detects_continues_the_predictor_and_caps_the_scale(self):
        vertices, tets, velocities = closing_ring(0.15)
        # Free, the truncation works relative to the common translation, and the end faces meet in the third
        # step. With the middle cross-section of the ring held there is no such translation, and the five steps
        # end before the penalty pushes, so that CUDA compares all of them bit for bit.
        for name, fixed in (("free", ()), ("held", tuple(range(36, 42)))):
            with self.subTest(name):
                model = build_model(vertices, tets, velocities=velocities, fixed=fixed, gravity=(0.0, 0.0, 0.0))
                composition = self.follow(
                    model,
                    random_weights(3, scale_increment=0.5),
                    5,
                    sensitive=True,
                    iterations=4,
                    self_contact=SelfContact(),
                    prevent_inversion=True,
                )
                for exercised in ("detections", "continued", "refreshed", "clamped", "shortened"):
                    self.assertGreater(getattr(composition, exercised), 0, exercised)
                self.assertEqual(composition.pushed > 0, name == "free")
                cap = np.float32(math.log(composition.truncation.travel_radius))
                np.testing.assert_array_equal(composition.arrays["log_scale"].numpy(), cap)
                np.testing.assert_array_equal(composition.solver._log_scale.numpy(), cap)

    def test_without_truncation_the_scale_stops_at_the_size_of_the_solid_and_positions_stay_finite(self):
        vertices, tets = box_mesh((2, 2, 2), 0.04, origin=(0.1, -0.04, 0.2))
        model = build_model(vertices, tets, gravity=(0.0, 0.0, 0.0))
        cap = np.float32(math.log(bounding_diagonal(model)))
        self.assertAlmostEqual(float(cap), math.log(0.08 * math.sqrt(3.0)), delta=1.0e-6)
        # The scale grows by 0.9 per iteration. Without the cap the positions stop being finite after about ten
        # steps; with it the box drifts about a hundred metres in the thirty steps and stays finite.
        solver = SolverNeuralSoftOptimizer(
            model,
            random_weights(2, scale_increment=0.9),
            dt=DT,
            iterations=3,
            self_contact=None,
            prevent_inversion=False,
        )
        state = model.state()
        for step in range(30):
            solver.step(state, state, None, None, DT)
            self.assertTrue(all(np.isfinite(values).all() for values in host(state)), f"step {step}")
        np.testing.assert_array_equal(solver._log_scale.numpy(), cap)

    def test_the_scale_starts_at_its_cap_where_that_lies_below_the_starting_scale(self):
        # The carried scale starts at 1e-4 m. A travel radius, or a solid, smaller than that has its cap below
        # the start: there the scale starts at the cap, after construction and after a reset, so that no
        # component of the first update exceeds e times the travel radius.
        start = np.float32(INITIAL_LOG_SCALE)
        vertices, tets = box_mesh((2, 2, 2), 0.005, origin=(0.1, -0.04, 0.2))
        tiny_vertices, tiny_tets = box_mesh((1, 1, 1), 2.0e-5)
        thin = SelfContact(query_radius=2.0e-4, contact_radius=2.0e-5, rest_exclusion_radius=5.0e-5)
        cases = (
            ("a travel radius below the start", vertices, tets, dict(self_contact=thin), True),
            ("a solid below the start", tiny_vertices, tiny_tets, dict(self_contact=None), True),
            ("the default radius", vertices, tets, dict(self_contact=SelfContact()), False),
            ("a solid above the start", vertices, tets, dict(self_contact=None), False),
        )
        for name, points, elements, options, capped in cases:
            with self.subTest(name):
                model = build_model(points, elements, gravity=(0.0, 0.0, 0.0))
                solver = SolverNeuralSoftOptimizer(
                    model, random_weights(4, scale_increment=0.9), dt=DT, iterations=1, **options
                )
                cap = np.float32(solver._max_log_scale)
                if options["self_contact"] is None:
                    self.assertEqual(cap, np.float32(math.log(bounding_diagonal(model))))
                else:
                    self.assertEqual(cap, np.float32(math.log(solver.truncation.travel_radius)))
                self.assertEqual(bool(cap < start), capped)
                expected = min(start, cap)
                np.testing.assert_array_equal(solver._log_scale.numpy(), expected)
                state = model.state()
                solver.step(state, state, None, None, DT)
                if options["self_contact"] is not None:
                    # The increment of the network, 0.9, is added to the carried scale before the cap applies.
                    bound = math.exp(float(expected) + 1.0)
                    self.assertLessEqual(float(np.abs(solver._last_update.numpy()).max()), bound)
                solver.reset(state)
                np.testing.assert_array_equal(solver._log_scale.numpy(), expected)

    def test_a_soft_landing_in_self_contact_is_followed_through_the_penalty(self):
        model, weights, options = soft_landing()
        composition = self.follow(model, weights, 14, self_contact=SelfContact(), prevent_inversion=True, **options)
        for exercised in ("detections", "continued", "pushed"):
            self.assertGreater(getattr(composition, exercised), 0, exercised)


class TestValidity(unittest.TestCase):
    """Runs that stay valid: these weights, four iterations and these step counts, with no row overflowing.

    They are no proof for every network. In the review of the solver the same ring with the weights of seed 14
    and ten iterations inverted a tetrahedron at step 683 through FP32 rounding, with no guarded crossing and
    no overflow.
    """

    def torment(self, weights, steps, *, mass_damping, gravity=(0.0, 0.0, 0.0), **options):
        """Step a free ring with ``weights`` and return what its states were like.

        The mass damping only bounds the speed that the common drift of the updates builds up, so that the
        ring stays within metres of the origin, where FP32 resolves its 2 cm elements. Under ``gravity``
        [m/s^2] the drops of the predictors are counted by the documented rule from the velocities before
        every step, those of at least a hundredth of ``h^2 |g|``: ``faded`` where the share of the vertex is
        below 0.5 and ``whole`` from there on.
        """
        vertices, tets, _ = closing_ring(0.0)
        model = build_model(vertices, tets, gravity=gravity)
        strength = float(np.linalg.norm(gravity))
        decay = math.exp(-mass_damping * DT)
        solver = SolverNeuralSoftOptimizer(model, weights, dt=DT, iterations=4, mass_damping=mass_damping, **options)
        settings = SelfContact()
        surface = ContactSurface(
            tets,
            model.particle_q.numpy(),
            filter_rings=settings.filter_rings,
            rest_exclusion_radius=settings.rest_exclusion_radius,
            device=DEVICE,
        )
        mask, edges, faces = guarded_pairs(surface)
        self.assertGreater(np.count_nonzero(mask), mask.size // 2)
        state = model.state()
        seen = types.SimpleNamespace(smallest_volume=np.inf, crossings=0, tracked=0, touching=0, detections=0)
        seen.faded = seen.whole = 0
        detected_at = None if solver.contact is None else solver.contact.detector.reference.numpy().copy()
        # The solver remembers the velocities at the start of the step before, and the model's at first.
        remembered = host(state)[1].astype(np.float64)
        for step in range(steps):
            if strength > 0.0:
                velocity = host(state)[1].astype(np.float64)
                down, unit = np.asarray(gravity) / strength, DT * strength
                share = np.maximum(dot(velocity - decay * remembered, down), 0.0) / unit
                gain = np.clip(dot(velocity - remembered, down), 0.0, unit) * np.minimum(1.0, share / 0.5)
                seen.faded += int(np.count_nonzero((gain > 0.01 * unit) & (share < 0.5)))
                seen.whole += int(np.count_nonzero((gain > 0.01 * unit) & (share >= 0.5)))
                remembered = velocity
            solver.step(state, state, None, None, DT)
            q, qd = host(state)
            self.assertTrue(np.isfinite(q).all() and np.isfinite(qd).all(), f"step {step}")
            seen.smallest_volume = min(seen.smallest_volume, signed_volumes(q, tets).min())
            seen.crossings += crossings(q, edges, faces, mask)
            if solver.contact is not None:
                seen.tracked += tracked_pairs(solver)
                seen.touching += int(penalty_push(solver, state) > 0.0)
                now = solver.contact.detector.reference.numpy()
                seen.detections += int(not np.array_equal(now, detected_at))
                detected_at = now.copy()
        seen.extent = float(np.abs(host(state)[0]).max())
        if solver.contact is not None:
            self.assertEqual(solver.contact_overflow(), (0, 0))
        return seen

    def test_this_ring_stays_valid_under_a_network_that_ignores_the_gradient(self):
        # A hundredfold direction head saturates every component of the direction: each vertex is pushed by the
        # full step scale of 1e-4 m in every iteration, whatever the gradient says.
        seen = self.torment(random_weights(11, direction_gain=50.0, scale_increment=0.0), 300, mass_damping=60.0)
        self.assertGreater(seen.smallest_volume, 0.0)
        self.assertEqual(seen.crossings, 0)
        # The run did press the surface against itself and moved enough to need new detections.
        self.assertGreater(seen.tracked, 0)
        self.assertGreater(seen.touching, 100)
        self.assertGreater(seen.detections, 10)
        self.assertLess(seen.extent, 2.0)

    def test_this_ring_stays_valid_under_gravity_with_faded_and_whole_drops_in_the_predictor(self):
        # The other runs have no gravity, and a predictor without gravity takes no drop. Under gravity the
        # same kind of network leaves velocities from which the next predictor drops by a different amount at
        # every vertex, and the truncation projects that predictor from the positions of the step.
        down = np.array([2.0, -3.0, -6.0]) / 7.0
        counts = dict(faded=0, whole=0, touching=0, detections=0)
        for seed in (13, 17):
            weights = random_weights(seed, direction_gain=50.0, scale_increment=0.0)
            seen = self.torment(weights, 200, mass_damping=60.0, gravity=GRAVITY * down)
            self.assertGreater(seen.smallest_volume, 0.0, f"seed {seed}")
            self.assertEqual(seen.crossings, 0, f"seed {seed}")
            for name in counts:
                counts[name] += getattr(seen, name)
        # Of the 15,600 predictors of a vertex in a run, seed 13 took 1,026 faded and 2,922 whole drops on the
        # CPU and 932 and 2,892 on CUDA, seed 17 1,970 and 1,870 on the CPU and 2,544 and 3,309 on CUDA. The
        # surface touched itself after 190 of the 200 steps with seed 13 and after 173 and 175 with seed 17,
        # and was detected anew 78 and 71 times with seed 13 and 70 and 73 times with seed 17.
        #
        # These counts belong to a trajectory and change with its rounding. With the direction gain changed by
        # up to 2 %, or the size of gravity or the damping by up to 20 parts in a million, 163 runs on CUDA
        # and 122 on the CPU stayed valid, and one run took 130 to 3,439 faded and 1,675 to 7,445 whole drops,
        # touched itself after 72 to 190 steps and was detected anew 56 to 112 times; with seed 17, 22 of 105
        # such runs took fewer than 500 faded drops, and one touched itself after fewer than 100 steps. The
        # bounds are therefore asked of the two runs together. Under the same change the two together took at
        # least 335 faded and 4,492 whole drops, touched themselves after at least 262 steps and were detected
        # anew at least 129 times, in 74 pairs of runs on CUDA and 33 on the CPU, these two runs among them.
        self.assertGreater(counts["faded"], 100)
        self.assertGreater(counts["whole"], 500)
        self.assertGreater(counts["touching"], 100)
        self.assertGreater(counts["detections"], 30)

    def test_this_ring_stays_valid_under_updates_as_long_as_the_travel_radius(self):
        # The scale grows by 0.3 per iteration until the cap at the travel radius of 4.25 mm, a fifth of an
        # element per iteration; the common drift then carries the ring several metres away.
        seen = self.torment(random_weights(12, direction_gain=50.0, scale_increment=0.3), 120, mass_damping=240.0)
        self.assertGreater(seen.smallest_volume, 0.0)
        self.assertEqual(seen.crossings, 0)
        self.assertGreater(seen.touching, 50)
        self.assertGreater(seen.detections, 100)

    def test_the_same_network_ruins_the_solid_without_the_truncation(self):
        weights = random_weights(11, direction_gain=50.0, scale_increment=0.0)
        whole = self.torment(weights, 40, mass_damping=60.0, self_contact=None, prevent_inversion=False)
        self.assertLess(whole.smallest_volume, 0.0)
        self.assertGreater(whole.crossings, 0)
        # Guarding the tetrahedra alone keeps the volumes and lets the surface through itself.
        guarded = self.torment(weights, 40, mass_damping=60.0, self_contact=None, prevent_inversion=True)
        self.assertGreater(guarded.smallest_volume, 0.0)
        self.assertGreater(guarded.crossings, 0)


class TestGradientTerms(unittest.TestCase):
    def test_a_constant_force_shifts_the_residual_by_exactly_that_force(self):
        vertices, tets = box_mesh((2, 2, 2), 0.05)
        fixed = (0, 1, 2)
        model = build_model(vertices, tets, fixed=fixed, gravity=(0.0, 0.0, 0.0))
        forces = np.tile([0.3, -0.4, 1.2], (len(vertices), 1))
        # Fixed vertices are not part of the residual, whatever is added to their rows.
        forces[list(fixed)] = 1.0e6
        term = NodalForces(forces)
        options = {"dt": DT, "iterations": 3, "self_contact": None, "prevent_inversion": False}
        plain = SolverNeuralSoftOptimizer(model, zero_update_weights(), **options)
        loaded = SolverNeuralSoftOptimizer(model, zero_update_weights(), gradient_terms=[term], **options)
        states = model.state(), model.state()
        plain.step(states[0], states[0], None, None, DT)
        loaded.step(states[1], states[1], None, None, DT)
        self.assertEqual(term.calls, 3)
        # Nothing moves under zero updates: both solvers sit in the rest shape.
        np.testing.assert_array_equal(states[1].particle_q.numpy(), model.particle_q.numpy())

        at_rest = plain.residual()
        shifted = loaded.residual()
        self.assertEqual(term.calls, 4)
        # The root mean square over the free vertices is a norm, the force has the length 1.3 N in every free
        # row, and each FP32 sum g + c is rounded by at most 6e-8 of it: | |g + c| - |c| | <= |g| + 1e-7 |c|.
        self.assertLessEqual(abs(shifted - 1.3), at_rest + 1.3e-7)
        # The bound is sharp only if the rest shape carries nothing but rounding.
        self.assertLess(at_rest, 1.3e-3)
        self.assertEqual(shifted, residual_of(loaded, states[1], [term]))
        self.assertEqual(at_rest, residual_of(plain, states[0]))

    def test_gradient_terms_reach_the_network_in_every_iteration(self):
        vertices, tets = box_mesh((2, 2, 2), 0.05)
        model = build_model(vertices, tets, gravity=(0.0, 0.0, 0.0))
        term = NodalForces(np.random.default_rng(3).normal(scale=0.5, size=vertices.shape))
        options = {"dt": DT, "iterations": 4, "self_contact": None, "prevent_inversion": False}
        weights = random_weights(1, scale_increment=0.0)
        plain = SolverNeuralSoftOptimizer(model, weights, **options)
        loaded = SolverNeuralSoftOptimizer(model, weights, gradient_terms=(term,), **options)
        states = model.state(), model.state()
        plain.step(states[0], states[0], None, None, DT)
        loaded.step(states[1], states[1], None, None, DT)
        self.assertEqual(term.calls, 4)
        # Four updates of up to 1e-4 m each that the forces redirect.
        difference = np.abs(states[1].particle_q.numpy() - states[0].particle_q.numpy()).max()
        self.assertGreater(difference, 1.0e-5)


class TestMomentumBalance(unittest.TestCase):
    """With ``balance_momentum`` the momentum along the floor obeys the equations of motion after every step."""

    DAMPING = 2.0
    # Momentum per mass [m/s] that the rounding of the positions can leave: half an ulp of 0.25 m over the step.
    TOLERANCE = 1.0e-5

    def box(self, gravity=(0.0, 0.0, -GRAVITY)):
        vertices, tets = box_mesh((3, 3, 3), 0.025, origin=(0.1, 0.05, 0.0005))
        rng = np.random.default_rng(11)
        velocities = rng.normal(scale=0.3, size=vertices.shape) + (0.4, -0.2, -0.3)
        model = build_model(vertices, tets, velocities=velocities, gravity=gravity)
        return model, area_lumped_stiffness(vertices, boundary_faces(tets)[0], 2.0e7)

    def momentum_errors(self, model, steps, built=None, **options):
        """Step and return per step ``|p_out - exp(-c h) p_in - h m g| / m`` [m/s] by axis, and the last state.

        ``built``, if given, is called with the solver before the first step.
        """
        options = dict(options, dt=DT, iterations=3, mass_damping=self.DAMPING)
        solver = SolverNeuralSoftOptimizer(model, random_weights(5, direction_gain=50.0), **options)
        mass = model.particle_mass.numpy().astype(np.float64)
        if built is not None:
            built(solver)
        gravity = model.gravity.numpy()[0].astype(np.float64)
        states = [model.state(), model.state()]
        errors = []
        for step in range(steps):
            incoming, outgoing = states[step % 2], states[(step + 1) % 2]
            solver.step(incoming, outgoing, None, None, DT)
            before = mass @ incoming.particle_qd.numpy().astype(np.float64)
            after = mass @ outgoing.particle_qd.numpy().astype(np.float64)
            expected = math.exp(-self.DAMPING * DT) * before + DT * mass.sum() * gravity
            errors.append(np.abs(after - expected) / mass.sum())
        return np.array(errors), host(states[steps % 2])

    def test_the_momentum_along_the_floor_follows_the_equations_of_motion(self):
        model, floor = self.box()
        modes = {
            "updates applied whole": dict(self_contact=None, prevent_inversion=False),
            "tetrahedra guarded": dict(self_contact=None, prevent_inversion=True),
            "self-contact": dict(self_contact=SelfContact(), prevent_inversion=True),
        }
        for name, mode in modes.items():
            with self.subTest(name):
                balanced, state = self.momentum_errors(model, 6, floor_stiffness=floor, balance_momentum=True, **mode)
                self.assertTrue(np.isfinite(state[0]).all())
                self.assertLess(balanced[:, :2].max(), self.TOLERANCE)
                # The network alone leaves an impulse along the floor, so the balance has something to remove,
                # and the floor pushes along the up axis, which the balance leaves alone.
                unbalanced, _ = self.momentum_errors(model, 6, floor_stiffness=floor, **mode)
                self.assertGreater(unbalanced[:, :2].max(), 100.0 * self.TOLERANCE)
                self.assertGreater(balanced[:, 2].max(), 100.0 * self.TOLERANCE)

    def test_the_balance_is_one_translation_along_the_floor(self):
        model, floor = self.box()
        options = dict(floor_stiffness=floor, self_contact=None, prevent_inversion=False)
        _, balanced = self.momentum_errors(model, 1, balance_momentum=True, **options)
        _, plain = self.momentum_errors(model, 1, **options)
        moved = balanced[0].astype(np.float64) - plain[0]
        np.testing.assert_array_equal(moved[:, 2], 0.0)
        self.assertGreater(np.abs(moved[0, :2]).max(), 1.0e-6)
        # One vector for every vertex, up to the rounding of the two sets of positions.
        np.testing.assert_allclose(moved[:, :2], np.broadcast_to(moved[0, :2], moved[:, :2].shape), rtol=0, atol=6e-8)

    def test_without_a_floor_every_direction_is_balanced(self):
        model, _ = self.box(gravity=(1.0, -2.0, -9.0))
        mode = dict(self_contact=None, prevent_inversion=False)
        balanced, _ = self.momentum_errors(model, 6, balance_momentum=True, **mode)
        self.assertLess(balanced.max(), self.TOLERANCE)
        unbalanced, _ = self.momentum_errors(model, 6, **mode)
        self.assertGreater(unbalanced.min(axis=1).max(), 100.0 * self.TOLERANCE)

    def test_the_momentum_is_balanced_over_more_vertices_than_one_block_of_the_sum(self):
        vertices, tets = box_mesh((5, 5, 5), 0.02, origin=(0.1, 0.05, 0.0005))
        # 216 vertices: one full block of the sum and a partial one.
        self.assertGreater(len(vertices), 128)
        self.assertNotEqual(len(vertices) % 128, 0)
        rng = np.random.default_rng(11)
        velocities = rng.normal(scale=0.3, size=vertices.shape) + (0.4, -0.2, -0.3)
        model = build_model(vertices, tets, velocities=velocities)
        floor = area_lumped_stiffness(vertices, boundary_faces(tets)[0], 2.0e7)
        mode = dict(self_contact=None, prevent_inversion=False, floor_stiffness=floor)
        balanced, state = self.momentum_errors(model, 6, balance_momentum=True, **mode)
        self.assertTrue(np.isfinite(state[0]).all())
        self.assertLess(balanced[:, :2].max(), self.TOLERANCE)
        unbalanced, _ = self.momentum_errors(model, 6, **mode)
        self.assertGreater(unbalanced[:, :2].max(), 100.0 * self.TOLERANCE)

    def test_the_floor_plane_follows_the_up_axis_of_the_model(self):
        vertices, tets = box_mesh((3, 3, 3), 0.025, origin=(0.1, 0.0005, 0.05))
        rng = np.random.default_rng(11)
        velocities = rng.normal(scale=0.3, size=vertices.shape) + (0.4, -0.3, -0.2)
        mass = np.zeros(len(vertices))
        np.add.at(mass, tets.reshape(-1), np.repeat(200.0 * signed_volumes(vertices, tets) / 24.0, 4))
        builder = newton.ModelBuilder(up_axis=newton.Axis.Y)
        for point, velocity, m in zip(vertices, velocities, mass, strict=True):
            builder.add_particle(
                pos=tuple(map(float, point)), vel=tuple(map(float, velocity)), mass=float(m), radius=0.0
            )
        for tet in tets:
            builder.add_tetrahedron(*map(int, tet), k_mu=25.0e3 / 2.6, k_lambda=25.0e3 * 0.3 / (1.3 * 0.4), k_damp=0.0)
        model = builder.finalize(device=DEVICE)
        model.set_gravity((0.0, -GRAVITY, 0.0))
        self.assertEqual(int(model.up_axis), 1)
        floor = area_lumped_stiffness(vertices, boundary_faces(tets)[0], 2.0e7)
        mode = dict(self_contact=None, prevent_inversion=False, floor_stiffness=floor)
        balanced, state = self.momentum_errors(model, 6, balance_momentum=True, **mode)
        unbalanced, _ = self.momentum_errors(model, 6, **mode)
        self.assertTrue(np.isfinite(state[0]).all())
        self.assertLess(balanced[:, [0, 2]].max(), self.TOLERANCE)
        self.assertGreater(unbalanced[:, [0, 2]].max(), 100.0 * self.TOLERANCE)
        self.assertGreater(balanced[:, 1].max(), 100.0 * self.TOLERANCE)

    def test_away_from_the_origin_the_momentum_holds_to_the_rounding_of_the_positions(self):
        vertices, tets = box_mesh((3, 3, 3), 0.025, origin=(1.3, -1.7, 0.0005))
        rng = np.random.default_rng(11)
        velocities = rng.normal(scale=0.3, size=vertices.shape) + (0.4, -0.2, -0.3)
        model = build_model(vertices, tets, velocities=velocities)
        floor = area_lumped_stiffness(vertices, boundary_faces(tets)[0], 2.0e7)
        mode = dict(self_contact=None, prevent_inversion=False, floor_stiffness=floor)
        balanced, state = self.momentum_errors(model, 6, balance_momentum=True, **mode)
        # Every coordinate along the floor stays in [1, 2) m, where single precision resolves 2^-23 m: all of them
        # are rounded the same way, so the centre of mass is off by up to half of that per step.
        self.assertTrue((np.abs(state[0][:, :2]) > 1.0).all() and (np.abs(state[0][:, :2]) < 2.0).all())
        bound = float(np.spacing(np.float32(1.0))) / (2.0 * DT)
        self.assertLess(balanced[:, :2].max(), 1.05 * bound)
        unbalanced, _ = self.momentum_errors(model, 6, **mode)
        self.assertGreater(unbalanced[:, :2].max(), 50.0 * bound)

    def test_a_soft_landing_in_self_contact_keeps_its_momentum(self):
        model, weights, options = soft_landing()
        tets = model.tet_indices.numpy().reshape(-1, 4)
        mass = model.particle_mass.numpy().astype(np.float64)
        decay = math.exp(-options["mass_damping"] * DT)
        errors = {}
        for balance in (True, False):
            solver = SolverNeuralSoftOptimizer(
                model, weights, dt=DT, self_contact=SelfContact(), balance_momentum=balance, **options
            )
            states = [model.state(), model.state()]
            errors[balance] = []
            pushed = 0.0
            for step in range(16):
                incoming, outgoing = states[step % 2], states[(step + 1) % 2]
                solver.step(incoming, outgoing, None, None, DT)
                before = mass @ incoming.particle_qd.numpy().astype(np.float64)
                after = mass @ outgoing.particle_qd.numpy().astype(np.float64)
                # No gravity and no floor: every component of the momentum only decays.
                errors[balance].append(np.abs(after - decay * before).max() / mass.sum())
                pushed = max(pushed, penalty_push(solver, outgoing))
                self.assertGreater(signed_volumes(outgoing.particle_q.numpy(), tets).min(), 0.0)
            self.assertGreater(tracked_pairs(solver), 0)
            self.assertGreater(pushed, 0.0)
            self.assertEqual(solver.contact_overflow(), (0, 0))
        self.assertLess(max(errors[True]), self.TOLERANCE)
        self.assertGreater(max(errors[False]), 100.0 * self.TOLERANCE)

    def test_the_sum_of_the_balance_is_a_double_precision_sum_with_the_same_bits_in_every_launch(self):
        rng = np.random.default_rng(5)
        count = 8191
        x, start = rng.normal(size=(2, count, 3)).astype(np.float32)
        displacement = rng.normal(scale=1.0e-3, size=(count, 3)).astype(np.float32)
        mass = rng.uniform(0.5, 2.0, size=count).astype(np.float32)
        total = float(mass.astype(np.float64).sum())
        balance = solver_module._piece_balance(np.zeros(count, dtype=np.intp), mass, wp.vec3(1.0, 1.0, 0.0), DEVICE)
        arrays = [wp.array(a, dtype=wp.vec3, device=DEVICE) for a in (x, start, displacement)]
        arrays.append(balance.mass)
        blocks, partial, translation = balance.partial.shape[0], balance.partial, balance.translation
        self.assertGreater(blocks * solver_module._SUM_BLOCK, count)
        seen = set()
        for _ in range(50):
            partial.zero_()
            wp.launch(solver_module._sum_inertial_offsets, blocks, arrays, [partial], device=DEVICE)
            inputs = [partial, balance.piece_blocks, balance.inverse_mass, balance.directions]
            wp.launch(solver_module._piece_translations, 1, inputs, [translation], device=DEVICE)
            seen.add(translation.numpy().tobytes())
        self.assertEqual(len(seen), 1)
        # The offsets are single precision, as the kernel forms them; their weighted sum is double precision.
        offsets = ((x - start) - displacement).astype(np.float64)
        expected = -(mass.astype(np.float64)[:, None] * offsets).sum(axis=0) / total
        result = translation.numpy()[0]
        np.testing.assert_allclose(result[:2], expected[:2], rtol=2.0e-7, atol=0.0)
        self.assertEqual(result[2], 0.0)
        # A single precision sum of these 8191 terms is further off than that.
        single = -np.cumsum(mass[:, None] * ((x - start) - displacement), axis=0, dtype=np.float32)[-1] / np.float32(
            total
        )
        self.assertGreater(np.abs(single[:2] / expected[:2] - 1.0).max(), 2.0e-7)

    def test_the_balance_uses_the_masses_of_the_construction(self):
        model, floor = self.box()
        options = dict(floor_stiffness=floor, self_contact=None, prevent_inversion=False, balance_momentum=True)
        _, expected = self.momentum_errors(model, 2, **options)
        mass = model.particle_mass.numpy()

        def spoil(solver):
            changed = mass.copy()
            changed[:8] *= 50.0
            model.particle_mass.assign(changed)

        try:
            _, state = self.momentum_errors(model, 2, built=spoil, **options)
        finally:
            model.particle_mass.assign(mass)
        np.testing.assert_array_equal(state[0], expected[0])
        np.testing.assert_array_equal(state[1], expected[1])

    def test_the_balance_is_refused_with_a_fixed_particle_and_taken_beside_a_gradient_term(self):
        vertices, tets = box_mesh((2, 2, 2), 0.05)
        weights = zero_update_weights()
        with self.assertRaisesRegex(ValueError, "fixed particles"):
            SolverNeuralSoftOptimizer(build_model(vertices, tets, fixed=(0,)), weights, dt=DT, balance_momentum=True)
        model = build_model(vertices, tets)
        with self.assertRaisesRegex(ValueError, "bool"):
            SolverNeuralSoftOptimizer(model, weights, dt=DT, balance_momentum=1)
        # Beside a gradient term the balance is the caller's: without the floor of the solver the balanced axes
        # have to be named, and the gate starts open. What it then does is tested in
        # test_neural_soft_inactive_particles.py.
        options = dict(dt=DT, gradient_terms=(NodalForces(np.zeros_like(vertices)),), balance_momentum=True)
        with self.assertRaisesRegex(ValueError, "needs balance_axes"):
            SolverNeuralSoftOptimizer(model, weights, **options)
        solver = SolverNeuralSoftOptimizer(model, weights, balance_axes=(True, True, True), **options)
        self.assertEqual(solver.balance_gate.numpy().tolist(), [1])


class TestReset(unittest.TestCase):
    def test_reset_makes_a_used_solver_step_like_a_new_one(self):
        # The opening of 14 degrees leaves 7 to 10 mm between the end faces: pairs are tracked from the start,
        # and the three compared steps stay outside the contact radius, where CUDA scatters nothing.
        vertices, tets, velocities = closing_ring(0.03, opening=14.0)
        model = build_model(vertices, tets, velocities=velocities)
        weights = random_weights(5, scale_increment=0.1)
        fresh, used, stale = (SolverNeuralSoftOptimizer(model, weights, dt=DT, iterations=3) for _ in range(3))
        self.assertGreater(tracked_pairs(fresh), 0)

        # Elsewhere: shifted, opening instead of closing, for three steps that change everything a solver keeps.
        start = host(model.state())
        elsewhere = start[0] + np.float32([0.3, -0.1, 0.2]), -4.0 * start[1]
        states = {}
        for solver in (used, stale):
            state = states[solver] = model.state()
            set_state(state, *elsewhere)
            solver.reset(state)
            for _ in range(3):
                solver.step(state, state, None, None, DT)
            set_state(state, *start)
        self.assertNotEqual(tracked_pairs(used), tracked_pairs(fresh))
        used.reset(states[used])
        for values, expected in zip(host(states[used]), start, strict=True):
            np.testing.assert_array_equal(values, expected)
        for name in ("reference", "vt_count", "vt_pairs", "ee_count", "ee_pairs"):
            np.testing.assert_array_equal(
                getattr(used.contact.detector, name).numpy(), getattr(fresh.contact.detector, name).numpy(), name
            )

        states[fresh] = model.state()
        for step in range(3):
            for solver in (fresh, used, stale):
                solver.step(states[solver], states[solver], None, None, DT)
            assert_states_agree(self, host(states[used]), host(states[fresh]), None, f"step {step}")
            self.assertEqual(used.residual(), fresh.residual())
            self.assertEqual(penalty_push(fresh, states[fresh]), 0.0)
            # Without reset the old history, step scale, previous velocities and pairs still act.
            self.assertGreater(np.abs(host(states[stale])[0] - host(states[fresh])[0]).max(), 1.0e-5)

    def test_the_first_step_from_rest_moves_no_vertex_farther_than_a_tenth_of_the_starting_scale(self):
        # A cube at its rest shape without gravity is in equilibrium: its gradient is rounding. The network
        # divides the gradient by its own root mean square, so its input does not carry that size, and the
        # first step answers the rounding at the starting scale: the cube is moved in proportion to that scale,
        # here by 2.9e-6 m at the start of 1e-4 m (2.9e-7 m and 2.9e-5 m at starts of 1e-5 m and 1e-3 m). A
        # reset of the solver starts the scale anew and does the same to a body that had settled. The bound is
        # a tenth of the starting scale. The bundled weights are those of the examples; five iterations are the
        # budget of the cutting example.
        weights = load_weights(BUNDLED_WEIGHTS)
        vertices, tets = box_mesh((4, 4, 4), 0.025, origin=(0.0, 0.0, 0.5))
        model = build_model(vertices, tets, gravity=(0.0, 0.0, 0.0))
        scale = 0.1 * math.exp(INITIAL_LOG_SCALE)
        for name, options in (("without truncation", dict(self_contact=None)), ("self-contact", {})):
            with self.subTest(name):
                solver = SolverNeuralSoftOptimizer(model, weights, dt=1.0 / 120.0, iterations=5, **options)
                state = model.state()
                rest = host(state)[0].astype(np.float64)
                solver.step(state, state, None, None, 1.0 / 120.0)
                first = float(np.abs(host(state)[0] - rest).max())
                self.assertLess(first, scale)
                for _ in range(20):
                    solver.step(state, state, None, None, 1.0 / 120.0)
                before = host(state)[0].astype(np.float64)
                solver.reset(state)
                solver.step(state, state, None, None, 1.0 / 120.0)
                self.assertLess(float(np.abs(host(state)[0] - before).max()), scale)

    def test_reset_starts_at_the_given_state_and_not_at_the_models(self):
        vertices, tets, velocities = closing_ring(0.03, opening=14.0)
        model = build_model(vertices, tets, velocities=velocities)
        weights = random_weights(5, scale_increment=0.1)
        options = {"iterations": 3, "self_contact": SelfContact(), "prevent_inversion": True}
        solver = SolverNeuralSoftOptimizer(model, weights, dt=DT, **options)
        composition = Composition(model, weights, **options)
        at_the_model = tracked_pairs(solver)

        # Elsewhere: closed further, shifted, and with velocities that differ from the model's along gravity,
        # which a predictor that remembered the model's velocities would take for an acceleration and drop.
        q = (closing_ring(0.0, opening=11.0)[0] + [0.3, -0.1, 0.2]).astype(np.float32)
        qd = (-2.0 * velocities + [0.1, 0.0, -0.5]).astype(np.float32)
        state = model.state()
        set_state(state, q, qd)
        solver.reset(state)
        composition.reset(q, qd)
        np.testing.assert_array_equal(solver.contact.detector.reference.numpy(), q)
        np.testing.assert_array_equal(solver._previous_qd.numpy(), qd)
        assert_same_detection(solver.contact.detector, composition.detector, "after reset")
        self.assertGreater(tracked_pairs(solver), at_the_model)

        solver.step(state, state, None, None, DT)
        expected = composition.step(q, qd)
        # No drop and no push: the step is one that CUDA repeats bit for bit.
        self.assertEqual((composition.dropped, composition.pushed), (0, 0))
        assert_states_agree(self, host(state), expected, None, "first step after reset")
        assert_same_detection(solver.contact.detector, composition.detector, "first step after reset")

    def test_contact_overflow_counts_the_pairs_that_full_rows_dropped_and_clears(self):
        vertices, tets, _ = closing_ring(0.0, opening=12.0)
        model = build_model(vertices, tets)
        settings = SelfContact(vt_capacity=1, ee_capacity=1)
        solver = SolverNeuralSoftOptimizer(model, zero_update_weights(), dt=DT, iterations=1, self_contact=settings)
        surface = ContactSurface(
            tets,
            model.particle_q.numpy(),
            filter_rings=settings.filter_rings,
            rest_exclusion_radius=settings.rest_exclusion_radius,
            device=DEVICE,
        )
        roomy = SurfaceContactDetector(surface, settings.query_radius, vt_capacity=64, ee_capacity=64)
        roomy.detect(model.particle_q)
        self.assertEqual(roomy.overflow.numpy().tolist(), [0, 0])
        dropped = tuple(int(np.maximum(rows.numpy() - 1, 0).sum()) for rows in (roomy.vt_count, roomy.ee_count))
        self.assertGreater(min(dropped), 0)
        # The detection at construction.
        self.assertEqual(solver.contact_overflow(), dropped)
        self.assertEqual(solver.contact_overflow(), (0, 0))
        # Two more detections at the same positions add up until they are read.
        state = model.state()
        solver.reset(state)
        solver.reset(state)
        self.assertEqual(solver.contact_overflow(), (2 * dropped[0], 2 * dropped[1]))
        self.assertEqual(solver.contact_overflow(), (0, 0))

        without = SolverNeuralSoftOptimizer(model, zero_update_weights(), dt=DT, iterations=1, self_contact=None)
        self.assertIsNone(without.contact)
        self.assertEqual(without.contact_overflow(), (0, 0))

    def test_pair_list_overflow_counts_the_detections_that_the_pair_list_could_not_hold(self):
        vertices, tets, _ = closing_ring(0.0, opening=12.0)
        model = build_model(vertices, tets)

        def solver_with(contact):
            return SolverNeuralSoftOptimizer(model, zero_update_weights(), dt=DT, iterations=1, self_contact=contact)

        roomy = solver_with(SelfContact())
        total = tracked_pairs(roomy)
        self.assertGreater(total, 1)
        self.assertGreater(roomy.contact.detector.pair_capacity, total)
        self.assertEqual(roomy.pair_list_overflow(), 0)
        # A list with room for exactly the pairs of the detection at construction, and one that is a pair short.
        self.assertEqual(solver_with(SelfContact(pair_capacity=total)).pair_list_overflow(), 0)
        short = solver_with(SelfContact(pair_capacity=total - 1))
        self.assertEqual(short.contact.detector.pair_capacity, total - 1)
        self.assertEqual(short.pair_list_overflow(), 1)
        # No pair was dropped, and neither reading clears the count of the list.
        self.assertEqual(short.contact_overflow(), (0, 0))
        self.assertEqual(short.pair_list_overflow(), 1)
        # Two more detections at the same positions: a reset does not clear it either.
        state = model.state()
        short.reset(state)
        short.reset(state)
        self.assertEqual(short.pair_list_overflow(), 3)
        self.assertEqual(solver_with(None).pair_list_overflow(), 0)
        # What the detector refuses, the solver refuses.
        for settings in (SelfContact(pair_capacity=0), SelfContact(bvh_constructor="grid")):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                solver_with(settings)

    def test_a_short_pair_list_and_another_hierarchy_constructor_change_no_step(self):
        model, weights, options = soft_landing()
        solvers = {
            name: SolverNeuralSoftOptimizer(model, weights, dt=DT, self_contact=SelfContact(**settings), **options)
            for name, settings in (
                ("default", {}),
                ("short", {"pair_capacity": 1}),
                ("lbvh", {"bvh_constructor": "lbvh"}),
            )
        }
        self.assertEqual(solvers["default"].contact.detector.bvh_constructor, "sah")
        self.assertEqual(solvers["lbvh"].contact.detector.bvh_constructor, "lbvh")
        states = {name: model.state() for name in solvers}
        pushed = 0.0
        for step in range(16):
            for name, solver in solvers.items():
                solver.step(states[name], states[name], None, None, DT)
            pushed = max(pushed, penalty_push(solvers["default"], states["default"]))
            # Bit for bit, also once the penalty pushes: the planes are minima over the pairs and the pushes are
            # summed in integers, from the list as from the rows, and the rows do not depend on the hierarchy.
            for name in ("short", "lbvh"):
                assert_states_agree(self, host(states[name]), host(states["default"]), None, f"{name}, step {step}")
                assert_same_detection(
                    solvers[name].contact.detector, solvers["default"].contact.detector, f"{name}, step {step}"
                )
        self.assertGreater(pushed, 0.0)
        self.assertGreater(tracked_pairs(solvers["default"]), 1)
        # The list of one entry was too short in some detection, the others never.
        self.assertGreater(solvers["short"].pair_list_overflow(), 0)
        self.assertEqual(solvers["default"].pair_list_overflow(), 0)
        self.assertEqual(solvers["lbvh"].pair_list_overflow(), 0)
        for solver in solvers.values():
            self.assertEqual(solver.contact_overflow(), (0, 0))


class TestRecordedSteps(unittest.TestCase):
    def setUp(self):
        if not ON_CUDA:
            self.skipTest("Steps are recorded in a CUDA graph.")

    def replay(self, model, weights, replays, *, terms=(), **options):
        """Record two steps of one solver, replay them and compare each replay with eager steps of a second solver.

        Returns the recorded solver, for every replay whether it detected and the pairs its rows dropped, and
        whether the contact penalty was reached. Replays are compared bit for bit until then and within the
        scatter tolerances afterwards; both solvers run the same kernels, so a fused predictor makes no
        difference here.
        """
        options = dict(options, dt=DT, gradient_terms=terms)
        recorded, eager = (SolverNeuralSoftOptimizer(model, weights, **options) for _ in range(2))
        states = [(model.state(), model.state()) for _ in range(2)]

        def two_steps(solver, pair):
            solver.step(pair[0], pair[1], None, None, DT)
            solver.step(pair[1], pair[0], None, None, DT)

        with wp.ScopedCapture(device=DEVICE) as capture:
            two_steps(recorded, states[0])
        # Recording runs nothing.
        np.testing.assert_array_equal(states[0][0].particle_q.numpy(), model.particle_q.numpy())

        run = types.SimpleNamespace(solver=recorded, detected=[], dropped=[], touched=False, state=None)
        for replay in range(replays):
            if recorded.contact is not None:
                detected_at = recorded.contact.detector.reference.numpy().copy()
            wp.capture_launch(capture.graph)
            two_steps(eager, states[1])
            ours, theirs = states[0][0], states[1][0]
            if recorded.contact is not None:
                run.detected.append(not np.array_equal(recorded.contact.detector.reference.numpy(), detected_at))
                run.touched = run.touched or penalty_push(eager, theirs) > 0.0
            tolerances = SCATTER_TOLERANCES if run.touched else None
            assert_states_agree(self, host(ours), host(theirs), tolerances, f"replay {replay}")
            if recorded.contact is not None and not run.touched:
                assert_same_detection(recorded.contact.detector, eager.contact.detector, f"replay {replay}")
            run.dropped.append(recorded.contact_overflow())
            self.assertEqual(run.dropped[-1], eager.contact_overflow())
            residual, expected = recorded.residual(), residual_of(recorded, ours, terms)
            if run.touched:
                # One state and one set of pairs: only the order of the scattered pushes can differ.
                self.assertAlmostEqual(residual, expected, delta=1.0e-5 * expected)
            else:
                self.assertEqual(residual, expected)
            self.assertGreater(residual, 0.0)
        run.state = host(states[0][0])
        self.assertGreater(np.abs(run.state[0] - model.particle_q.numpy()).max(), 1.0e-3)
        return run

    def box_on_the_floor(self):
        vertices, tets = box_mesh((3, 3, 3), 0.025, origin=(0.1, 0.05, 0.0005))
        rng = np.random.default_rng(7)
        model = build_model(vertices, tets, velocities=rng.normal(scale=0.3, size=vertices.shape))
        floor = area_lumped_stiffness(vertices, boundary_faces(tets)[0], 2.0e7)
        return model, floor, NodalForces(rng.normal(scale=0.05, size=vertices.shape))

    def test_replays_without_truncation_equal_eager_steps_bit_for_bit(self):
        model, floor, forces = self.box_on_the_floor()
        self.replay(
            model,
            random_weights(1, scale_increment=0.1),
            4,
            terms=(forces,),
            iterations=3,
            mass_damping=2.0,
            floor_stiffness=floor,
            self_contact=None,
            prevent_inversion=False,
        )

    def test_replays_of_the_float32_network_equal_eager_steps_bit_for_bit(self):
        model, floor, forces = self.box_on_the_floor()
        # Weights of width 16 and depth 2 run the float32 kernels on CUDA as well.
        run = self.replay(
            model,
            random_weights(1, 16, 2, scale_increment=0.1),
            4,
            terms=(forces,),
            iterations=3,
            mass_damping=2.0,
            floor_stiffness=floor,
            self_contact=None,
            prevent_inversion=False,
        )
        self.assertIsInstance(run.solver._network, ReferenceNetwork)

    def test_replays_that_balance_the_momentum_equal_eager_steps_bit_for_bit(self):
        model, floor, _ = self.box_on_the_floor()
        self.replay(
            model,
            random_weights(1, scale_increment=0.1),
            4,
            iterations=3,
            mass_damping=2.0,
            floor_stiffness=floor,
            self_contact=None,
            prevent_inversion=True,
            balance_momentum=True,
        )

    def test_replays_that_balance_the_momentum_in_self_contact_follow_eager_steps(self):
        model, weights, options = soft_landing()
        run = self.replay(model, weights, 8, balance_momentum=True, **options)
        self.assertTrue(any(run.detected))
        self.assertTrue(run.touched)
        self.assertEqual(set(run.dropped), {(0, 0)})

    def test_replays_that_guard_tetrahedra_equal_eager_steps_bit_for_bit(self):
        model, floor, _ = self.box_on_the_floor()
        self.replay(
            model,
            random_weights(2, scale_increment=0.3),
            4,
            iterations=3,
            mass_damping=2.0,
            floor_stiffness=floor,
            self_contact=None,
            prevent_inversion=True,
        )

    def test_replays_with_self_contact_detect_only_when_the_truncation_asks(self):
        model, weights, options = soft_landing()
        run = self.replay(model, weights, 8, **options)
        # The detection is a conditional node: it runs in the replay that uses up the travel and in no other.
        self.assertTrue(any(run.detected))
        self.assertFalse(all(run.detected))
        # Before the first detection, and so before any pair is tracked, the replays were compared bit for bit.
        self.assertFalse(run.detected[0])
        self.assertTrue(run.touched)
        self.assertEqual(set(run.dropped), {(0, 0)})

    def test_replays_with_self_contact_and_no_penalty_equal_eager_steps_bit_for_bit(self):
        # With the stiffness 0 the penalty scatters zeros, so nothing depends on the order of its additions,
        # while the detections, the continued predictors and their conditional nodes run as with a penalty.
        vertices, tets, velocities = closing_ring(0.15)
        model = build_model(vertices, tets, velocities=velocities, gravity=(0.0, 0.0, 0.0))
        weights = random_weights(3, scale_increment=0.5)
        options = {"iterations": 4, "self_contact": SelfContact(stiffness=0.0), "prevent_inversion": True}
        run = self.replay(model, weights, 4, **options)
        self.assertFalse(run.touched)
        self.assertTrue(any(run.detected))
        self.assertEqual(set(run.dropped), {(0, 0)})
        # What the eight steps ran through is counted by the composition, which ends in the same state.
        composition = Composition(model, weights, **options)
        q, qd = host(model.state())
        for _ in range(8):
            q, qd = composition.step(q, qd)
        assert_states_agree(self, run.state, (q, qd), None, "composition")
        assert_same_detection(run.solver.contact.detector, composition.detector, "composition")
        for exercised in ("continued", "refreshed"):
            self.assertGreater(getattr(composition, exercised), 0, exercised)
        self.assertEqual((composition.dropped, composition.pushed), (0, 0))

    def test_a_replayed_detection_reports_the_pairs_that_its_rows_dropped(self):
        model, weights, options = soft_landing()
        settings = SelfContact(vt_capacity=2, ee_capacity=2)
        # Four replays end before the penalty pushes: the last of them detects, once.
        run = self.replay(model, weights, 4, self_contact=settings, **options)
        self.assertFalse(run.touched)
        self.assertEqual(run.detected.count(True), 1)
        surface = ContactSurface(
            model.tet_indices.numpy().reshape(-1, 4),
            model.particle_q.numpy(),
            filter_rings=settings.filter_rings,
            rest_exclusion_radius=settings.rest_exclusion_radius,
            device=DEVICE,
        )
        roomy = SurfaceContactDetector(surface, settings.query_radius, vt_capacity=64, ee_capacity=64)
        roomy.detect(run.solver.contact.detector.reference)
        dropped = tuple(int(np.maximum(rows.numpy() - 2, 0).sum()) for rows in (roomy.vt_count, roomy.ee_count))
        self.assertGreater(min(dropped), 0)
        self.assertEqual(run.dropped, [dropped if detected else (0, 0) for detected in run.detected])


class TestConstruction(unittest.TestCase):
    def test_the_settings_reach_the_pieces(self):
        vertices, tets, _ = closing_ring(0.0)
        model = build_model(vertices, tets)
        weights = random_weights(1)
        settings = SelfContact(
            query_radius=0.008,
            contact_radius=0.001,
            stiffness=250.0,
            rest_exclusion_radius=0.003,
            filter_rings=1,
            vt_capacity=7,
            ee_capacity=9,
            gamma=0.8,
        )
        solver = SolverNeuralSoftOptimizer(
            model, weights, dt=0.5 * DT, iterations=7, self_contact=settings, prevent_inversion=False
        )
        truncation, penalty, detector = solver.truncation, solver.contact, solver.contact.detector
        self.assertEqual((solver.iterations, solver.potential.dt), (7, 0.5 * DT))
        self.assertEqual((truncation.gamma, truncation.prevent_inversion), (0.8, False))
        self.assertEqual(truncation.travel_radius, 0.8 * 0.008 / 2.0)
        self.assertEqual((penalty.radius, float(penalty.stiffness.numpy()[0])), (0.001, 250.0))
        self.assertEqual((detector.query_radius, detector.vt_capacity, detector.ee_capacity), (0.008, 7, 9))
        self.assertEqual((detector.surface.filter_rings, detector.surface.rest_exclusion_radius), (1, 0.003))

        defaults = SolverNeuralSoftOptimizer(model, weights, dt=DT)
        self.assertEqual((defaults.iterations, defaults.truncation.prevent_inversion), (10, True))
        self.assertEqual(defaults.truncation.travel_radius, 0.85 * 0.010 / 2.0)
        self.assertEqual(defaults.contact.radius, 0.0015)
        self.assertEqual(float(defaults.contact.stiffness.numpy()[0]), 1000.0)

        guarded = SolverNeuralSoftOptimizer(model, weights, dt=DT, self_contact=None)
        self.assertIsNone(guarded.contact)
        self.assertTrue(guarded.truncation.prevent_inversion)
        whole = SolverNeuralSoftOptimizer(model, weights, dt=DT, self_contact=None, prevent_inversion=False)
        self.assertIsNone(whole.contact)
        self.assertIsNone(whole.truncation)

    def test_the_contact_surface_rests_at_the_particle_positions_of_the_model(self):
        # The tetrahedra take their rest matrices from the ring that is open by 20 degrees. The model then holds
        # the ring closed to a gap of 1.2 to 2.1 mm, which lies inside the rest exclusion radius of 2.5 mm.
        open_ring, tets, _ = closing_ring(0.0)
        model = build_model(open_ring, tets)
        closed = closing_ring(0.0, opening=2.5)[0].astype(np.float32)
        model.particle_q.assign(closed)
        settings = SelfContact()
        solver = SolverNeuralSoftOptimizer(model, random_weights(1), dt=DT, iterations=1, self_contact=settings)
        surface = solver.contact.detector.surface
        np.testing.assert_array_equal(surface.rest_positions.numpy(), closed)

        def surface_at(positions):
            return ContactSurface(
                tets,
                positions,
                filter_rings=settings.filter_rings,
                rest_exclusion_radius=settings.rest_exclusion_radius,
                device=DEVICE,
            )

        at_the_model, at_the_matrices = surface_at(closed), surface_at(open_ring)
        for name in ("vt_filter_offsets", "vt_filter", "ee_filter_offsets", "ee_filter"):
            np.testing.assert_array_equal(getattr(surface, name).numpy(), getattr(at_the_model, name).numpy(), name)
        # The pairs across the gap are excluded at rest: the open ring has none of them.
        for name in ("vt_filter", "ee_filter"):
            self.assertGreater(getattr(surface, name).shape[0], getattr(at_the_matrices, name).shape[0], name)
        # The step scale of the modes without self-contact is capped at the size of the same positions.
        guarded = SolverNeuralSoftOptimizer(model, random_weights(1), dt=DT, iterations=1, self_contact=None)
        self.assertEqual(guarded._max_log_scale, math.log(np.linalg.norm(np.ptp(closed.astype(np.float64), axis=0))))
        self.assertEqual(solver._max_log_scale, math.log(solver.truncation.travel_radius))

    def test_the_floor_lies_at_the_given_height(self):
        vertices, tets = box_mesh((2, 2, 2), 0.05, origin=(0.0, 0.0, 0.002))
        model = build_model(vertices, tets, gravity=(0.0, 0.0, 0.0))
        floor = area_lumped_stiffness(vertices, boundary_faces(tets)[0], 2.0e7)
        options = {
            "dt": DT,
            "iterations": 1,
            "floor_stiffness": floor,
            "self_contact": None,
            "prevent_inversion": False,
        }
        # The box rests 2 mm above the ground: a floor at 3 mm presses its bottom vertices by 1 mm.
        residuals = []
        for height in (0.0, 0.003):
            solver = SolverNeuralSoftOptimizer(model, zero_update_weights(), floor_height=height, **options)
            state = model.state()
            solver.step(state, state, None, None, DT)
            np.testing.assert_array_equal(state.particle_q.numpy(), model.particle_q.numpy())
            potential = IncrementalPotential(model, DT, floor_stiffness=floor, floor_height=height)
            potential.begin_step(model.particle_q, model.particle_qd)
            gradient = wp.zeros(len(vertices), dtype=wp.vec3, device=DEVICE)
            potential.gradient(model.particle_q, gradient)
            expected = math.sqrt(np.sum(gradient.numpy().astype(np.float64) ** 2) / len(vertices))
            self.assertEqual(solver.residual(), expected)
            residuals.append(expected)
        # 2e7 N/m^3 over the bottom face of 0.01 m^2 and 1 mm: 200 N in all, against rounding on the ground.
        self.assertGreater(residuals[1], 1.0)
        self.assertLess(residuals[0], 1.0e-3 * residuals[1])


class TestValidation(unittest.TestCase):
    def small_model(self):
        vertices, tets = box_mesh((1, 1, 1), 0.05)
        return build_model(vertices, tets)

    def test_self_contact_settings_are_frozen_and_have_the_documented_defaults(self):
        settings = SelfContact()
        self.assertEqual(dataclasses.astuple(settings), (0.010, 0.0015, 1000.0, 0.0025, 2, 96, 160, 0.85, None, "sah"))
        with self.assertRaises(dataclasses.FrozenInstanceError):
            settings.gamma = 0.5

    def test_arguments_that_cannot_work_are_refused_before_anything_is_built(self):
        model = self.small_model()
        weights = random_weights(1, 16, 1)
        builder = newton.ModelBuilder()
        builder.add_particle(pos=(0.0, 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=1.0, radius=0.0)
        without_tetrahedra = builder.finalize(device=DEVICE)
        # Everything the constructor builds, the choice of the network included: none of it may be reached.
        built = (
            "IncrementalPotential",
            "ContactSurface",
            "SurfaceContactDetector",
            "DivideAndTruncate",
            "SelfContactPenalty",
            "_network_class",
        )
        with mock.patch.multiple(solver_module, **dict.fromkeys(built, mock.DEFAULT)) as pieces:
            for iterations in (0, -3, 2.5, True):
                with self.subTest(iterations=iterations), self.assertRaisesRegex(ValueError, "positive integer"):
                    SolverNeuralSoftOptimizer(model, weights, dt=DT, iterations=iterations)
            with self.assertRaisesRegex(ValueError, "NetworkWeights"):
                SolverNeuralSoftOptimizer(model, {"width": 16}, dt=DT)
            with self.assertRaisesRegex(ValueError, "SelfContact"):
                SolverNeuralSoftOptimizer(model, weights, dt=DT, self_contact={"query_radius": 0.01})
            with self.assertRaisesRegex(ValueError, "callable"):
                SolverNeuralSoftOptimizer(model, weights, dt=DT, gradient_terms=[np.zeros(3)])
            with self.assertRaisesRegex(ValueError, "tetrahedra"):
                SolverNeuralSoftOptimizer(without_tetrahedra, weights, dt=DT)
            # (1 - 0.85) * 0.010 m = 1.5 mm is the distance that untracked pairs keep.
            with self.assertRaisesRegex(ValueError, "contact radius"):
                SolverNeuralSoftOptimizer(model, weights, dt=DT, self_contact=SelfContact(contact_radius=0.0016))
            for name, piece in pieces.items():
                self.assertEqual(piece.call_count, 0, name)

    def test_the_network_follows_the_weights_and_the_device(self):
        model = self.small_model()
        for size in ((96, 1), (96, 2), (16, 1)):
            with self.subTest(size=size):
                solver = SolverNeuralSoftOptimizer(model, random_weights(1, *size), dt=DT, self_contact=None)
                self.assertEqual(type(solver._network).__name__, network_name(DEVICE, *size))
        self.assertEqual(network_name("cpu", 96, 1), "ReferenceNetwork")

    def test_a_new_interpreter_steps_the_solver_without_importing_torch_or_triton(self):
        devices = ("cpu", DEVICE) if ON_CUDA else ("cpu",)
        finished = subprocess.run(
            [sys.executable, "-c", STEPS_IN_A_NEW_INTERPRETER, *devices], capture_output=True, text=True, timeout=600
        )
        self.assertEqual(finished.returncode, 0, finished.stderr)
        stepped = [line for line in finished.stdout.splitlines() if line.startswith("stepped ")]
        expected = [
            f"stepped {device} {width} {depth} {network_name(device, width, depth)} imported []"
            for device in devices
            for width, depth in ((96, 1), (16, 2))
        ]
        self.assertEqual(stepped, expected)

    def test_a_contact_radius_beyond_the_reach_of_untracked_pairs_is_refused(self):
        model = self.small_model()
        weights = random_weights(1, 16, 1)
        # (1 - 0.85) * 0.010 m = 1.5 mm is the distance that untracked pairs keep.
        with self.assertRaisesRegex(ValueError, "contact radius"):
            SolverNeuralSoftOptimizer(model, weights, dt=DT, self_contact=SelfContact(contact_radius=0.0016))
        # In binary (1 - 0.8) * 0.005 falls two ulps short of 0.001; the limit itself is accepted.
        self.assertLess((1.0 - 0.8) * 0.005, 0.001)
        exact = SelfContact(query_radius=0.005, gamma=0.8, contact_radius=0.001, rest_exclusion_radius=0.0)
        solver = SolverNeuralSoftOptimizer(model, weights, dt=DT, self_contact=exact)
        self.assertEqual(solver.contact.radius, 0.001)
        self.assertEqual(solver.truncation.travel_radius, 0.8 * 0.005 / 2.0)

    def test_step_and_reset_take_what_the_base_class_takes_for_one_world(self):
        for name in ("step", "reset"):
            ours, base = (
                [(parameter.name, parameter.kind, parameter.default) for parameter in signature.parameters.values()]
                for signature in (
                    inspect.signature(getattr(SolverNeuralSoftOptimizer, name)),
                    inspect.signature(getattr(newton.solvers.SolverBase, name)),
                )
            )
            self.assertEqual(ours, base, name)
        model = self.small_model()
        weights = random_weights(1, 16, 1)
        solver, fresh = (
            SolverNeuralSoftOptimizer(model, weights, dt=DT, iterations=2, self_contact=None) for _ in range(2)
        )
        state, other = model.state(), model.state()
        solver.step(state, state, None, None, DT, observables=None)
        fresh.step(other, other, None, None, DT)
        np.testing.assert_array_equal(state.particle_q.numpy(), other.particle_q.numpy())
        with self.assertRaisesRegex(TypeError, "observables"):
            solver.step(state, state, None, None, DT, observables=object())
        np.testing.assert_array_equal(state.particle_q.numpy(), other.particle_q.numpy())

        # A mask of worlds cannot be honoured by a solver of one world, and a refused reset restarts nothing.
        history = solver._last_update.numpy().copy()
        self.assertGreater(np.abs(history).max(), 0.0)
        mask = wp.ones(2, dtype=wp.bool, device=DEVICE)
        for arguments in ((mask,), (mask, None)):
            with self.assertRaisesRegex(ValueError, "single world"):
                solver.reset(state, *arguments)
        np.testing.assert_array_equal(solver._last_update.numpy(), history)
        for arguments, keywords in (((), {"world_mask": None}), ((None, None), {}), ((), {"flags": 1})):
            solver._last_update.assign(history)
            solver.reset(state, *arguments, **keywords)
            np.testing.assert_array_equal(solver._last_update.numpy(), 0.0)

    def test_only_the_step_size_of_the_construction_is_accepted(self):
        model = self.small_model()
        solver = SolverNeuralSoftOptimizer(model, random_weights(1, 16, 1), dt=DT, iterations=1, self_contact=None)
        state = model.state()
        for dt in (0.5 * DT, DT * (1.0 + 1.0e-4), 0.0, -DT):
            with self.subTest(dt=dt), self.assertRaisesRegex(ValueError, "step size"):
                solver.step(state, state, None, None, dt)
        np.testing.assert_array_equal(state.particle_q.numpy(), model.particle_q.numpy())
        # The same step size derived another way, an ulp apart, is the same step size.
        solver.step(state, state, None, None, float(np.nextafter(DT, 1.0)))
        self.assertTrue(np.isfinite(state.particle_q.numpy()).all())


if __name__ == "__main__":
    unittest.main()
