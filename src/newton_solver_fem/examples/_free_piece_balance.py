# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""Balance the momentum of the pieces of a cut body that no hold grips, around a step of the neural soft optimizer.

The solver balances every piece or none: its ``balance_gate`` is one switch, which the cutting example sets to 0
while a hold exists, because the balance would cancel the pull of the hold on the piece it grips. The pieces
without a hold would then keep the impulse that the fixed number of iterations leaves, and follow the held one.
``FreePieceBalance`` gives those pieces the translation that the solver gives every piece while its gate is 1.
"""

import math

import newton
import numpy as np
import warp as wp


def _pieces(elements: np.ndarray, in_use: np.ndarray) -> np.ndarray:
    """Return the piece of every particle, shape (N,), int32: the particles that the elements connect.

    ``elements`` holds particle indices, shape (E, 4), and ``in_use`` one bool per particle, shape (N,). The
    label of a piece is the index of its lowest particle; a particle in use of no element is a piece of its
    own, and a particle not in use has the label -1.
    """
    # Every particle points to a particle of its piece that is not above it: in the end to the lowest one.
    lowest = np.arange(len(in_use))
    first, others = np.repeat(elements[:, 0], 3), elements[:, 1:].reshape(-1)
    while True:
        a, b = lowest[first], lowest[others]
        apart = a != b
        if not apart.any():
            break
        a, b = a[apart], b[apart]
        # Both ends of such an edge point to a particle that points to itself: the higher now points to the lower.
        lowest[np.maximum(a, b)] = np.minimum(a, b)
        while True:
            beyond = lowest[lowest]
            if np.array_equal(beyond, lowest):
                break
            lowest = beyond
    return np.where(in_use, lowest, -1).astype(np.int32)


@wp.kernel(enable_backward=False)
def _mark_held_pieces(
    nodes: wp.array2d[int], enabled: wp.array[int], piece: wp.array[wp.int32], held: wp.array[wp.int32]
):
    anchor = wp.tid()
    if enabled[anchor] != 0:
        # The four nodes of an anchor are the corners of one fragment, so they lie in one piece.
        label = piece[nodes[anchor, 0]]
        if label >= 0:
            held[label] = 1


@wp.kernel(enable_backward=False)
def _subtract_inertial_targets(
    q: wp.array[wp.vec3],
    qd: wp.array[wp.vec3],
    mass: wp.array[float],
    piece: wp.array[wp.int32],
    gravity: wp.array[wp.vec3],
    gate: wp.array[wp.int32],
    damped_dt: float,
    dt: float,
    offset: wp.array[wp.vec3d],
):
    i = wp.tid()
    label = piece[i]
    if gate[0] == 0 and label >= 0:
        # m x~ with the inertial target x~ = x + h exp(-c h) v + h^2 g of the step that follows.
        target = wp.vec3d(q[i]) + wp.float64(damped_dt) * wp.vec3d(qd[i]) + wp.float64(dt * dt) * wp.vec3d(gravity[0])
        wp.atomic_sub(offset, label, wp.float64(mass[i]) * target)


@wp.kernel(enable_backward=False)
def _add_positions(
    q: wp.array[wp.vec3],
    mass: wp.array[float],
    piece: wp.array[wp.int32],
    gate: wp.array[wp.int32],
    offset: wp.array[wp.vec3d],
):
    i = wp.tid()
    label = piece[i]
    if gate[0] == 0 and label >= 0:
        wp.atomic_add(offset, label, wp.float64(mass[i]) * wp.vec3d(q[i]))


@wp.kernel(enable_backward=False)
def _translate_free_pieces(
    offset: wp.array[wp.vec3d],
    inverse_mass: wp.array[wp.float64],
    piece: wp.array[wp.int32],
    held: wp.array[wp.int32],
    gate: wp.array[wp.int32],
    axes: wp.vec3,
    inverse_dt: float,
    q: wp.array[wp.vec3],
    qd: wp.array[wp.vec3],
):
    i = wp.tid()
    label = piece[i]
    if gate[0] == 0 and label >= 0:
        if held[label] == 0:
            mean = inverse_mass[label] * offset[label]
            translation = -wp.cw_mul(axes, wp.vec3(wp.float32(mean[0]), wp.float32(mean[1]), wp.float32(mean[2])))
            moved = q[i] + translation
            # The velocity takes the displacement of the rounded position, as the step differences positions.
            qd[i] = qd[i] + inverse_dt * (moved - q[i])
            q[i] = moved


class FreePieceBalance:
    """Translate every piece without a hold so that its momentum obeys the equations of motion after a step.

    For a step of size ``h`` from the positions ``x`` and velocities ``v`` to the positions ``X``, every piece
    ``p`` that carries no enabled anchor of the holds is translated along the balanced axes,

        ``X_i -= P sum_j m_j (X_j - x~_j) / sum_j m_j``,   ``x~_j = x_j + h exp(-c h) v_j + h^2 g``,

    the sums over the particles ``j`` of the piece of ``i``, with the projection ``P`` onto the balanced axes,
    and the velocities take the same displacement over ``h``. That is step 5 of ``SolverNeuralSoftOptimizer``
    for those pieces: afterwards the momentum [kg m/s] of each along the balanced axes is
    ``exp(-c h) p_in + h m g``, to the rounding of the single-precision positions, whatever the iterations of
    the step left undone. It is the equations of motion for a piece on which nothing pushes along a balanced
    axis; the piece that a hold pulls is left as the step returned it.

    A piece is a set of active particles that the tetrahedra with material connect, as in the solver without
    self-contact. With self-contact the pieces push each other through their surface pairs and the solver gives
    all of them one translation, which a translation of one piece here would break: this class is for a solver
    without self-contact.

    Nothing is translated in a step in which ``gate`` is nonzero, when the solver balances every piece itself;
    the kernels then read the gate and write nothing. ``begin_step`` and ``finish_step`` only launch kernels on
    arrays allocated here and on the states, and may be recorded in a CUDA graph. The sums are float64 and
    added atomically, so on CUDA a translation repeats to float64 rounding, not bit for bit.

    The pieces are found on the host, at the first :meth:`mark_held`: a cut after which no hold exists does not
    pay for them. Until then no particle has a piece and nothing is translated, so ``mark_held`` has to be
    called before the first step in which ``gate`` is 0.

    Args:
        model: Pool model of ``CutModel`` as the solver of ``gate`` was built for it, N particles. Its flags,
            masses [kg] and tetrahedra are read at the first ``mark_held`` and must be those of the solver
            then; ``model.gravity`` [m/s^2] is read on the device in every step.
        gate: The ``balance_gate`` of that solver, int32, shape (1,).
        dt: Step size ``h`` [s] of the solver.
        mass_damping: Mass-proportional damping rate ``c`` [1/s] of the solver.
        axes: Three bools, the ``balance_axes`` of the solver.

    Attributes:
        piece: Piece of every particle of the model, int32, shape (N,): the index of the lowest particle of
            the piece, or -1 for an inactive particle and, before the first ``mark_held``, for every particle.
            To be read only.
        held: 1 at the label of a piece that carried an enabled anchor at the last ``mark_held``, else 0;
            int32, shape (N,).
    """

    def __init__(self, model, gate, *, dt, mass_damping, axes):
        self.device = model.device
        self._model, self._gate = model, gate
        count = model.particle_count
        self.piece = wp.full(count, -1, dtype=wp.int32, device=self.device)
        self.held = wp.zeros(count, dtype=wp.int32, device=self.device)
        self._mass = wp.zeros(count, dtype=float, device=self.device)
        # One entry per label: 1 / sum_j m_j [1/kg], and sum_j m_j (X_j - x~_j) [kg m], which takes minus the
        # targets before the step and the positions after it.
        self._inverse_mass = wp.zeros(count, dtype=wp.float64, device=self.device)
        self._offset = wp.zeros(count, dtype=wp.vec3d, device=self.device)
        self._labelled = False
        self._dt = float(dt)
        self._damped_dt = self._dt * math.exp(-float(mass_damping) * self._dt)
        self._axes = wp.vec3(*(float(bool(axis)) for axis in axes))

    def _label_pieces(self) -> None:
        """Find the pieces of the model and their masses, as the solver takes them at its construction."""
        model = self._model
        materials = model.tet_materials.numpy()
        elements = model.tet_indices.numpy().reshape(-1, 4)[(materials[:, 0] != 0.0) | (materials[:, 1] != 0.0)]
        active = (model.particle_flags.numpy() & int(newton.ParticleFlags.ACTIVE)) != 0
        labels = _pieces(elements, active)
        mass = model.particle_mass.numpy()
        total = np.bincount(labels[active], weights=mass[active].astype(np.float64), minlength=len(labels))
        self.piece.assign(labels)
        self._mass.assign(mass)
        self._inverse_mass.assign(np.divide(1.0, total, out=np.zeros_like(total), where=total > 0.0))
        self._labelled = True

    def mark_held(self, holds) -> None:
        """Record the pieces that carry an enabled anchor of ``holds``, a ``MaterialHolds``.

        The anchors are read on the device. Call it between frames, after the holds changed and before the next
        step in which ``gate`` is 0; a recorded frame reads ``held`` at every replay. The first call downloads
        the model and finds the pieces.
        """
        if not self._labelled:
            self._label_pieces()
        self.held.zero_()
        wp.launch(
            _mark_held_pieces,
            dim=holds.anchor_capacity,
            inputs=[holds.nodes, holds.enabled, self.piece],
            outputs=[self.held],
            device=self.device,
        )

    def begin_step(self, q: wp.array, qd: wp.array) -> None:
        """Take the inertial targets of the step that follows from its start positions ``q`` [m] and velocities
        ``qd`` [m/s], vec3, one row per particle of the model."""
        self._offset.zero_()
        wp.launch(
            _subtract_inertial_targets,
            dim=self.piece.shape[0],
            inputs=[q, qd, self._mass, self.piece, self._model.gravity, self._gate, self._damped_dt, self._dt],
            outputs=[self._offset],
            device=self.device,
        )

    def finish_step(self, q: wp.array, qd: wp.array) -> None:
        """Translate the pieces without a hold in the positions ``q`` [m] and velocities ``qd`` [m/s] that the
        step returned, in place."""
        inputs = [q, self._mass, self.piece, self._gate]
        wp.launch(_add_positions, dim=self.piece.shape[0], inputs=inputs, outputs=[self._offset], device=self.device)
        wp.launch(
            _translate_free_pieces,
            dim=self.piece.shape[0],
            inputs=[self._offset, self._inverse_mass, self.piece, self.held, self._gate, self._axes, 1.0 / self._dt],
            outputs=[q, qd],
            device=self.device,
        )
