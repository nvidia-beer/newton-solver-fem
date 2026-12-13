# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0

"""A multi-layer perceptron (MLP) on tensor cores, inside the step, pulls 262,144 particles onto a spinning ring.

Every substep a Warp kernel writes the position and the velocity of each particle, scaled, as one row of six
network inputs; a perceptron of the layer sizes 6-128-128-3 with SiLU writes the force of each row straight into
``state.particle_f``; ``newton.solvers.SolverSemiImplicit`` integrates. The cloud contracts onto a ring and
spins around its axis.

What a Newton solver or example gains from ``TensorCoreMLP``, the building block shown here:

* A network in the step with Warp alone, without torch. The layers are NumPy arrays, the rows are Warp arrays,
  and an array of ``wp.vec3`` is rows of three through ``array.view(wp.float32)``, without a copy.
* One launch per evaluation and no array between the layers: the hidden activations stay in registers.
* The launch is recorded with the kernels around it. A frame of this example, four substeps of features,
  network and integration, is one CUDA graph, and replaying it from the same state gives the same bits.
* Speed. ``--kernels float32`` runs the same network as ``Float32MLP``: one plain float32 Warp kernel per
  layer with one thread per row and output, the reference and not a tuned float32 implementation. Measured
  on an NVIDIA GB10 (sm_121) with ``--viewer null --num-frames 600 --test``, which steps the two in turn, in
  three runs: the fastest of the 600 frames of physics took 1.15 to 1.18 ms with ``TensorCoreMLP`` and 155 to
  159 ms with ``Float32MLP``. "A network inside the step" in docs/usage.md has the other measurements: the
  share of the network, float32 kernels that are tuned, the CPU, and the time beside a viewer that draws.

Its limits: a CUDA device for which Warp compiles sm_80 or newer; outputs of at most 256 columns, and a hidden
layer wider than 256 units only between two layers of at most 256; inputs, weights and hidden activations are
float16, which keeps about three digits; no gradients; and it is built on a Warp build option that Warp marks
experimental. ``--kernels auto`` takes ``Float32MLP`` where ``TensorCoreMLP`` does not run, so the example also
runs on the CPU; pass a small ``--particles`` there.

The panel shows the physics time of the last frames. Beside a viewer that draws it is longer than with
``--viewer null``, because the GPU still draws the spheres of the last picture when the graph starts.

There is no training here. The two hidden layers are drawn from a fixed seed and the last layer is a linear
least-squares fit, in NumPy at start-up, to the analytic force of ``ring_force``. That fit stands in for
training, and its error is printed; the example is about evaluating a network inside a step.

``--test`` steps the frames of the run again from the start with both kernel sets in turn, prints the physics
time of a frame of each, and fails unless every state is finite and the forces that the two networks give for
the final state agree within float16 rounding, see ``FORCE_ROUNDING``.

Run: python -m newton_solver_fem.examples tensor_core_mlp
     python -m newton_solver_fem.examples tensor_core_mlp --kernels float32
     python -m newton_solver_fem.examples tensor_core_mlp --viewer null --num-frames 600 --test
"""

import argparse
from collections import deque
from time import perf_counter

import newton
import newton.examples
import numpy as np
import warp as wp

from newton_solver_fem import Float32MLP, TensorCoreMLP

FRAME_DT = 1.0 / 60.0
# Substeps per frame. They alternate between two states, so an even number ends a frame in the state it began in.
SUBSTEPS = 4
PARTICLES = 262144
MASS = 1.0  # [kg]
RADIUS = 0.007  # [m], for drawing: the particles do not touch one another.

# The analytic force field, see ring_force.
RING_RADIUS = 1.0  # [m], where the spring is at rest; the swirl makes the cloud turn, on a ring of about 1.45 m.
STIFFNESS = 4.0  # [N/m], towards the ring
SWIRL = 1.5  # [N/m], around the axis
DAMPING = 1.0  # [N s/m]
# The particles start at rest in a tube around the axis: its inner and outer radius and its half height [m].
START_RADII = (0.4, 1.8)
START_HEIGHT = 0.7

# The network. Its inputs are the position divided by LENGTH and the velocity divided by SPEED: the positions
# stay below one, the velocities below a quarter, where SiLU is close to linear, as the damper is.
HIDDEN = 128
LENGTH = 2.0  # [m]
SPEED = 16.0  # [m/s]
# The fit of the last layer: the number of sampled states, the standard deviation of their velocities [m/s]
# and the ridge term, which keeps the weights of the last layer smaller. Measured on an NVIDIA GB10 at the start
# of the default run: the largest weight is 20.5 with it and 31.7 without, and the forces of the two kernel sets
# differ by up to 0.042 N with it and 0.060 N without.
FIT_SAMPLES = 65536
FIT_SPEED = 1.5
FIT_RIDGE = 1.0e-6

# What --test allows between the forces that the two kernel sets give for the same rows, as a fraction of the
# largest force of the start. Float16 keeps 11 significant bits, so a rounded value is off by up to 2^-11 of
# its size. TensorCoreMLP rounds the inputs, the weights and the two hidden layers, and its last layer adds 128
# products whose sizes sum to far more than the force they give, so a force is off by more than one rounding.
# The test allows 32 roundings of the largest force of the start. Measured on an NVIDIA GB10 with the default
# particles: that force is 8.95 N, and the forces of the two sets differed by 0.028 to 0.048 N, 6.4 to 11
# roundings, on 13 states of each of the two runs of 600 frames.
FORCE_ROUNDING = 32.0 * 2.0**-11

# Frames whose physics time is averaged for the panel.
TIMING_WINDOW = 60


def ring_force(x, v):
    """Force [N] on particles at ``x`` [m] with velocity ``v`` [m/s], arrays of shape (n, 3).

    A spring towards the circle of ``RING_RADIUS`` around the z axis in the plane z = 0, a swirl around that
    axis and a damper. With ``r`` the distance from the axis, the spring in the plane is the horizontal
    position times ``-STIFFNESS (r^2 / RING_RADIUS^2 - 1) / 2``: a polynomial, smooth at the axis, with the
    stiffness ``STIFFNESS`` on the ring.
    """
    horizontal = x * (1.0, 1.0, 0.0)
    r2 = np.sum(horizontal * horizontal, axis=1, keepdims=True)
    force = -0.5 * STIFFNESS * (r2 / RING_RADIUS**2 - 1.0) * horizontal
    force[:, 2] = -STIFFNESS * x[:, 2]
    force[:, 0] -= SWIRL * x[:, 1]
    force[:, 1] += SWIRL * x[:, 0]
    return force - DAMPING * v


def start_cloud(rng, count):
    """Positions [m] of ``count`` particles, uniform in the tube around the axis in which the example starts."""
    r = np.sqrt(rng.uniform(START_RADII[0] ** 2, START_RADII[1] ** 2, count))
    angle = rng.uniform(0.0, 2.0 * np.pi, count)
    height = rng.uniform(-START_HEIGHT, START_HEIGHT, count)
    return np.stack((r * np.cos(angle), r * np.sin(angle), height), axis=1)


def fitted_layers(rng):
    """The three layers of the perceptron and the error of their fit to ``ring_force``.

    The two hidden layers are random: normal weights, of unit variance in the first layer and of variance
    1 / HIDDEN in the second, and normal biases of standard deviation 0.5. The last layer is the ridge
    regression of the force on the activations of the second layer over ``FIT_SAMPLES`` states: positions
    from the start cloud with normal velocities. The error is the root mean square of the difference between
    network and force over as many fresh states, as a fraction of the root mean square of the force.
    """
    hidden = [
        (rng.normal(0.0, 1.0, (HIDDEN, 6)), rng.normal(0.0, 0.5, HIDDEN)),
        (rng.normal(0.0, HIDDEN**-0.5, (HIDDEN, HIDDEN)), rng.normal(0.0, 0.5, HIDDEN)),
    ]

    def sample():
        """States as network inputs, the activations of the second layer with a column of ones, the force."""
        x, v = start_cloud(rng, FIT_SAMPLES), rng.normal(0.0, FIT_SPEED, (FIT_SAMPLES, 3))
        activations = np.hstack((x / LENGTH, v / SPEED))
        for weight, bias in hidden:
            activations = activations @ weight.T + bias
            activations = activations / (1.0 + np.exp(-activations))
        return np.hstack((activations, np.ones((FIT_SAMPLES, 1)))), ring_force(x, v)

    basis, force = sample()
    ridge = FIT_RIDGE * FIT_SAMPLES * np.eye(HIDDEN + 1)
    solution = np.linalg.solve(basis.T @ basis + ridge, basis.T @ force)
    basis, force = sample()
    error = basis @ solution - force
    return [*hidden, (solution[:-1].T, solution[-1])], float(np.sqrt(np.mean(error**2) / np.mean(force**2)))


@wp.kernel(enable_backward=False)
def write_features(q: wp.array[wp.vec3], qd: wp.array[wp.vec3], features: wp.array2d[float]):
    """The network inputs of a particle: its position [m] and velocity [m/s], each divided by its scale."""
    particle = wp.tid()
    x = q[particle] / LENGTH
    v = qd[particle] / SPEED
    for axis in range(3):
        features[particle, axis] = x[axis]
        features[particle, 3 + axis] = v[axis]


class Example:
    """Particles in the force field of a perceptron; a frame of physics is one CUDA graph, or eager steps on the CPU."""

    def __init__(self, viewer, args=None):
        args = newton.examples.default_args(self.create_parser()) if args is None else args
        if args.particles < 1:
            raise ValueError("The number of particles must be positive")
        self.viewer, self.args = viewer, args
        self.device = wp.get_device()
        self.frame_dt, self.sim_dt, self.sim_time = FRAME_DT, FRAME_DT / SUBSTEPS, 0.0

        rng = np.random.default_rng(0)
        layers, self.fit_error = fitted_layers(rng)
        tensor_cores = args.kernels == "tensor_core" or (
            args.kernels == "auto" and TensorCoreMLP.is_available(self.device)
        )
        # Both classes take the same arguments. TensorCoreMLP compiles its kernel here and raises where it
        # does not run.
        self.mlp = (TensorCoreMLP if tensor_cores else Float32MLP)(layers, "silu", device=self.device)
        self.network = f"{type(self.mlp).__name__} {'-'.join(map(str, self.mlp.sizes))}"
        print(f"{self.network} on {self.device}: relative error of the fit {100.0 * self.fit_error:.1f} %")

        points = start_cloud(rng, args.particles)
        builder = newton.ModelBuilder(gravity=(0.0, 0.0, 0.0))
        builder.add_particles(
            points.tolist(), np.zeros_like(points).tolist(), [MASS] * args.particles, radius=[RADIUS] * args.particles
        )
        self.model = builder.finalize(device=self.device)
        # Without the grid SolverSemiImplicit skips the contact between particles: its step is then the
        # integration of the forces in state.particle_f and nothing else.
        self.model.particle_grid = None
        self.solver = newton.solvers.SolverSemiImplicit(self.model)
        self.state_0, self.state_1 = self.model.state(), self.model.state()
        self.control = self.model.control()
        self.features = wp.zeros((args.particles, 6), dtype=wp.float32, device=self.device)
        # Largest force [N] of the analytic field on the particles at the start, the scale of --test.
        self.largest_force = float(np.linalg.norm(ring_force(points, np.zeros_like(points)), axis=1).max())

        # Wall time [ms] of the last frame of physics, of the last frames for the panel, and the frames stepped.
        self.physics_ms = 0.0
        self._recent_ms = deque(maxlen=TIMING_WINDOW)
        self.frames = 0
        self.graph = None
        if self.device.is_cuda:
            # Float32MLP allocates its hidden arrays in its first evaluation of these rows and refuses to do so
            # inside a recording. The forces this writes are overwritten in the first substep.
            self.mlp.evaluate(self.features, self.state_0.particle_f.view(wp.float32))
            with wp.ScopedCapture(device=self.device) as capture:
                self.simulate()
            self.graph = capture.graph

        # Eight sectors around the axis in two colours show the swirl.
        sector = np.floor(np.arctan2(points[:, 1], points[:, 0]) * 4.0 / np.pi).astype(int) % 2
        colors = np.where(sector[:, None] == 0, (1.0, 0.62, 0.22), (0.3, 0.66, 1.0))
        self.colors = wp.array(colors, dtype=wp.vec3, device=self.device)
        self.viewer.set_model(self.model)
        self.viewer.set_camera(pos=(0.0, -4.2, 2.6), pitch=-32.0, yaw=90.0)

    def simulate(self):
        """Advance ``state_0`` by one frame: ``SUBSTEPS`` steps of ``sim_dt`` [s]."""
        for _ in range(SUBSTEPS):
            state = self.state_0
            wp.launch(
                write_features,
                self.model.particle_count,
                inputs=[state.particle_q, state.particle_qd],
                outputs=[self.features],
                device=self.device,
            )
            # The force [N] of every particle, written over the forces of the state: no other force acts here.
            self.mlp.evaluate(self.features, state.particle_f.view(wp.float32))
            self.solver.step(self.state_0, self.state_1, self.control, None, self.sim_dt)
            self.state_0, self.state_1 = self.state_1, self.state_0

    def step(self):
        # Work that drawing queued on the device is not physics.
        wp.synchronize_device(self.device)
        start = perf_counter()
        if self.graph is None:
            self.simulate()
        else:
            wp.capture_launch(self.graph)
        wp.synchronize_device(self.device)
        self.physics_ms = 1.0e3 * (perf_counter() - start)
        self._recent_ms.append(self.physics_ms)
        self.sim_time += self.frame_dt
        self.frames += 1

    def render(self):
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_points("particles", self.state_0.particle_q, self.model.particle_radius, self.colors)
        self.viewer.end_frame()

    def gui(self, ui):
        ui.text(f"{self.model.particle_count:,} particles, {SUBSTEPS} network evaluations per frame")
        ui.text(f"Network: {self.network} with SiLU")
        ui.text(f"Relative error of the fit of the last layer: {100.0 * self.fit_error:.1f} %")
        if self._recent_ms:
            launch = "eager steps" if self.graph is None else "one CUDA graph"
            ui.text(f"Live physics: {np.mean(self._recent_ms):.2f} ms per 1/60 s frame ({launch}, synchronised)")

    def restart(self):
        """Put the particles back where the model has them, at rest."""
        self.state_0.particle_q.assign(self.model.particle_q)
        self.state_0.particle_qd.assign(self.model.particle_qd)
        self.sim_time, self.frames = 0.0, 0

    def test_final(self):
        """Step the frames of this run again from the start with both kernel sets in turn, and compare them.

        Where ``TensorCoreMLP`` runs, a second example with the other kernel set starts from the same
        particles; elsewhere this one is stepped alone. The physics time of a frame of each is printed, and
        every position and velocity has to be finite. Then both networks give the forces of the same rows,
        the final state of this example, and no force of one may differ from its counterpart by more than
        ``FORCE_ROUNDING`` times the largest force of the start.
        """
        frames = self.frames
        examples = [self]
        if TensorCoreMLP.is_available(self.device):
            other = "float32" if isinstance(self.mlp, TensorCoreMLP) else "tensor_core"
            with wp.ScopedDevice(self.device):
                examples.append(
                    Example(newton.viewer.ViewerNull(), argparse.Namespace(**{**vars(self.args), "kernels": other}))
                )
        self.restart()
        times = [[] for _ in examples]
        for _ in range(frames):
            for example, milliseconds in zip(examples, times, strict=True):
                example.step()
                milliseconds.append(example.physics_ms)
        for example, milliseconds in zip(examples, times, strict=True):
            state = example.state_0
            if not (np.isfinite(state.particle_q.numpy()).all() and np.isfinite(state.particle_qd.numpy()).all()):
                raise AssertionError(f"{example.network} left a state that is not finite")
            if frames:
                print(
                    f"{example.network}: {np.min(milliseconds):.3f} ms of physics per frame "
                    f"(minimum of {frames} frames; median {np.median(milliseconds):.3f} ms)"
                )
        if len(examples) < 2:
            return
        if frames:
            slow, fast = sorted(times, key=np.min, reverse=True)
            print(
                f"Ratio of the two: {np.min(slow) / np.min(fast):.0f} by minimum, {np.median(slow) / np.median(fast):.0f} by median"
            )
        state = self.state_0
        wp.launch(
            write_features,
            self.model.particle_count,
            inputs=[state.particle_q, state.particle_qd],
            outputs=[self.features],
            device=self.device,
        )
        forces = []
        for example in examples:
            force = wp.zeros_like(state.particle_f)
            example.mlp.evaluate(self.features, force.view(wp.float32))
            forces.append(force.numpy().astype(np.float64))
        apart = float(np.linalg.norm(forces[0] - forces[1], axis=1).max())
        allowed = FORCE_ROUNDING * self.largest_force
        print(f"Largest difference of the forces of the two: {apart:.4f} N; float16 rounding allows {allowed:.4f} N")
        # A difference that is not a number fails as well.
        if not apart <= allowed:
            raise AssertionError(
                f"The forces of the two kernel sets for the final state differ by up to {apart:.4f} N; "
                f"float16 rounding explains {allowed:.4f} N"
            )

    @staticmethod
    def create_parser():
        parser = newton.examples.create_parser()
        parser.set_defaults(num_frames=300)
        parser.add_argument(
            "--kernels",
            choices=("auto", "tensor_core", "float32"),
            default="auto",
            help="Kernels of the network: TensorCoreMLP, Float32MLP, or the first where it runs and else the second.",
        )
        parser.add_argument("--particles", type=int, default=PARTICLES, help="Number of particles.")
        return parser


def main():
    parser = Example.create_parser()
    viewer, args = newton.examples.init(parser)
    example = Example(viewer, args)
    newton.examples.run(example, args)


if __name__ == "__main__":
    main()
