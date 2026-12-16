# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Metal substep for the embedded neural solver. Newton still owns the CPU state arrays."""

import mlx.core as mx
import numpy as np

from ....cutting import MaterialHolds
from ..solver import _DROP_KNEE
from .detection import MetalDetector
from .energy import MetalEnergy
from .loads import Floor, Grips
from .penalty import MetalPenalty
from .projection import MetalProjection

_embed = mx.fast.metal_kernel(
    name="newton_fem_embed",
    input_names=["x", "nodes", "weights"],
    output_names=["points"],
    source="""
    #pragma clang fp reassociate(off)
    uint i = thread_position_in_grid.x;
    device const packed_float3* positions = (device const packed_float3*)x;
    float3 base = positions[nodes[4*i]];
    float3 offset = 0;
    for (int k = 1; k < 4; ++k) {
        float w = weights[4*i+k];
        if (w > 0.f) offset += w * (float3(positions[nodes[4*i+k]]) - base);
    }
    ((device packed_float3*)points)[i] = base + offset;
    """,
)


def _predict(q, v, previous, gravity, dt, damped_dt):
    """Use the measured gain along gravity, fading the drop near equilibrium."""
    strength = mx.linalg.norm(gravity, axis=1, keepdims=True)
    safe = mx.where(strength > 0, strength, 1.0)
    down = gravity / safe
    gain = mx.sum((v - previous) * down, axis=1, keepdims=True)
    gain = mx.minimum(mx.maximum(gain, 0.0), dt * strength)
    realised = mx.sum((v - (damped_dt / dt) * previous) * down, axis=1, keepdims=True)
    gain = gain * mx.clip(realised / (_DROP_KNEE * dt * safe), 0.0, 1.0)
    return q + (damped_dt * v + dt * gain * down)


class MetalStep:
    """Run the embedded-contact branch of SolverNeuralSoftOptimizer.step on Metal."""

    def __init__(self, solver, config):
        potential = solver.potential
        count = potential.particle_count
        self._active = slice(None) if potential._host_particles is None else potential._host_particles
        self._rows = np.full(solver.model.particle_count, -1, dtype=np.int32)
        self._rows[self._active] = np.arange(count)
        self.network = solver._network
        self._max_log_scale = solver._max_log_scale
        self._holds = config.holds
        if self._holds is not None and (
            not isinstance(self._holds, MaterialHolds) or self._holds.device != solver.device
        ):
            raise ValueError("MetalPhysics.holds must be MaterialHolds on the CPU model.")
        with mx.stream(mx.gpu):
            self.potential = MetalEnergy(potential)
            self.detector = MetalDetector(solver.contact.detector)
            self.truncation = MetalProjection(solver.truncation)
            self.contact = MetalPenalty(solver.contact)
            embedding = solver.truncation.embedding
            self._nodes = mx.array(embedding.nodes.numpy())
            self._weights = mx.array(embedding.weights.numpy())
            worlds = potential._particle_world.numpy()
            self._world = mx.array(np.where(worlds == -1, len(solver.model.gravity) - 1, worlds))
            self._floor = Floor(config.floor, solver.model, self._rows, count) if config.floor is not None else None
            balance = solver._balance
            if balance is not None:
                self._mass = mx.array(balance.mass.numpy())[:, None]
                self._factor = mx.array(list(balance.directions)) * float(balance.inverse_mass.numpy()[0])

    def _points(self, x):
        return _embed(
            inputs=[x, self._nodes, self._weights],
            grid=(len(self._nodes), 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(len(self._nodes), 3)],
            output_dtypes=[mx.float32],
        )[0]

    def _detect(self, x, points):
        """A fresh pair list starts a new travel budget at the current positions."""
        self.pairs = self.detector.detect(points)
        self.travel = mx.zeros_like(x)

    def reset(self, q):
        with mx.stream(mx.gpu):
            x = mx.array(q.numpy())
            self._detect(x, self._points(x))
            self.detector.publish()

    def _grips(self, count):
        if self._holds is not None and self._holds.count:
            return Grips(self._holds, self._rows, count)
        return None

    def _evaluate_gradient(self, x, start, inertia, points, grips):
        gradient = self.potential.gradient(x, start, inertia)
        gradient = self.contact.add_gradient(gradient, points, self.pairs)
        if grips is not None:
            gradient = grips.add_gradient(x, gradient)
        if self._floor is not None:
            gradient = self._floor.add_gradient(x, gradient)
        return gradient

    def residual(self, solver):
        with mx.stream(mx.gpu):
            x = mx.array(solver._x.numpy())
            start = mx.array(solver.potential.start.numpy())
            inertia = mx.array(solver.potential.inertial_displacement.numpy())
            gradient = self._evaluate_gradient(x, start, inertia, self._points(x), self._grips(len(x)))
            return mx.sqrt(mx.sum(gradient * gradient) / len(x)).item()

    def _project(self, current, proposal, points):
        out, travel, refresh = self.truncation.project(current, proposal, points, self.pairs, self.travel)
        points = self._points(out)
        # Only the scalar decision crosses back to the host. A refit changes the list length.
        needed = refresh.item()
        if needed:
            self._detect(out, points)
        else:
            self.travel = travel
        return out, points, needed

    def _solve(self, start, inertia, proposal, grips, history, iterations):
        """Project the predictor, then run the learned iterations entirely on MLX arrays."""
        last_gradient, last_update, log_scale = history
        x, points, refreshed = self._project(start, proposal, self._points(start))
        if refreshed:
            # As in _continue_predictor, try the remainder once against the new pairs.
            x, points, _ = self._project(x, proposal, points)

        for iteration in range(iterations):
            gradient = self._evaluate_gradient(x, start, inertia, points, grips)
            update, new_log_scale = self.network.evaluate_mlx(gradient, last_gradient, last_update, log_scale)
            last = iteration == iterations - 1
            if last:
                update = self.potential.soft_node_steps(x, update)
            proposal = x + update
            if last:
                proposal = self.potential.raise_volumes(proposal)
            out, points, _ = self._project(x, proposal, points)
            # Carry the accepted displacement, not the unprojected network output.
            last_update, last_gradient = out - x, gradient
            log_scale = mx.minimum(new_log_scale, self._max_log_scale)
            x = out
        return x, last_gradient, last_update, log_scale

    def step(self, solver, state_in, state_out):
        """Gather active Newton rows, solve, then publish the state and cut-transfer history."""
        potential = solver.potential
        dt, damped_dt = potential.dt, potential.damped_dt
        with mx.stream(mx.gpu):
            start = mx.array(state_in.particle_q.numpy()[self._active])
            qd = mx.array(state_in.particle_qd.numpy()[self._active])
            gravity = mx.array(solver.model.gravity.numpy())[self._world]
            inertia = damped_dt * qd + (dt * dt) * gravity
            grips = self._grips(len(start))
            if grips is not None:
                grips.advance(self._holds, start, dt)

            previous_qd = mx.array(solver._previous_qd.numpy())
            history = (
                mx.array(solver._last_gradient.numpy()),
                mx.array(solver._last_update.numpy()),
                mx.array(solver._log_scale.numpy()),
            )
            proposal = _predict(start, qd, previous_qd, gravity, dt, damped_dt)
            x, last_gradient, last_update, log_scale = self._solve(
                start, inertia, proposal, grips, history, solver.iterations
            )

            # With self-contact there is only one translation, shared by all pieces.
            if solver._balance is not None and solver.balance_gate.numpy()[0]:
                x = x - self._factor * mx.sum(self._mass * ((x - start) - inertia), axis=0)
            velocity = (1.0 / dt) * (x - start)
            mx.eval(x, velocity, start, inertia, qd, last_gradient, last_update, log_scale, self.travel)

        self.detector.publish()
        for src, dst, result in (
            (state_in.particle_q, state_out.particle_q, x),
            (state_in.particle_qd, state_out.particle_qd, velocity),
        ):
            if src.ptr != dst.ptr and solver._particles is not None:
                np.copyto(dst.numpy(), src.numpy())
            dst.numpy()[self._active] = np.asarray(result)
        for target, result in (
            (solver._x, x),
            (potential.start, start),
            (potential.inertial_displacement, inertia),
            (solver._previous_qd, qd),
            (solver._last_gradient, last_gradient),
            (solver._last_update, last_update),
            (solver._log_scale, log_scale),
            (solver.truncation._travel, self.travel),
            (solver.truncation.mean, self.truncation.mean),
        ):
            np.copyto(target.numpy(), np.asarray(result))
        if grips is not None:
            np.copyto(self._holds.driven.numpy(), np.asarray(grips.driven))
