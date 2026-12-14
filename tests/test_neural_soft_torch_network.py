# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""The torch module of a declaration computes the network of the Warp kernels, and what it trains runs in them."""

import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path

import newton
import numpy as np
import warp as wp

import newton_solver_fem
from newton_solver_fem import SolverNeuralSoftOptimizer, load_weights, save_weights
from newton_solver_fem._src.solvers.neural_soft_optimizer.declaration import NetworkDeclaration
from newton_solver_fem._src.solvers.neural_soft_optimizer.inference import tensor_core_network
from newton_solver_fem._src.solvers.neural_soft_optimizer.inference.network import ReferenceNetwork, mesh_neighbours
from newton_solver_fem._src.solvers.neural_soft_optimizer.training import training
from newton_solver_fem._src.solvers.neural_soft_optimizer.weights import NetworkWeights

try:
    import torch

    from newton_solver_fem._src.solvers.neural_soft_optimizer.training.torch_network import (
        NormalizeBackward,
        TorchNetwork,
    )
except ImportError:
    torch = None

# The float64 reference is loaded by its path, so that this module runs under discovery from the tests folder and
# as tests.<module> from the repository root alike.
_SPEC = importlib.util.spec_from_file_location(
    "neural_soft_reference", Path(__file__).with_name("neural_soft_reference.py")
)
reference = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = reference
_SPEC.loader.exec_module(reference)

BUNDLED_WEIGHTS = Path(newton_solver_fem.__file__).parent / "examples/assets/neural_soft_optimizer.npz"

DEVICE = os.environ.get("NEWTON_TEST_DEVICE", "cpu")

# The differences of an update are taken in units of the step scale of its axis, exp(new_log_scale), in which a
# direction is of order one; those of the logarithm of the step scale as they are. The module in float64 and the
# float64 reference differ by the order of their sums: at most 3.5e-15 over the networks of ``cases`` on meshes of
# up to 2,431 vertices, on the CPU and on cuda:0. The module in float32 and the float32 kernels each differ from
# the reference by float32 rounding, there at most 1.7e-6 and 1.6e-6 of the update and 5.8e-7 and 6.9e-7 of the
# logarithm, and from each other by at most 1.9e-6 and 9.5e-7, the spacing of float32 numbers of the size of that
# logarithm. The bound of each against the reference is that of the kernels in test_neural_soft_network.py, and
# the bound of one against the other twice that.
FLOAT64_TOLERANCE = 1.0e-12
FLOAT32_TOLERANCE = 2.0e-6


def module_of(weights, dtype, device="cpu"):
    """A ``TorchNetwork`` of the declaration of ``weights`` in ``dtype`` that holds their arrays."""
    module = TorchNetwork(weights.declaration).to(device=device, dtype=dtype)
    module.load_state_dict({name: torch.from_numpy(array) for name, array in weights.arrays.items()})
    return module


def inputs_of(episodes, dtype, device="cpu"):
    """The arguments of ``TorchNetwork.forward`` for ``episodes`` packed one after the other."""
    sources, offsets = [], []
    vertices = entries = 0
    for episode in episodes:
        episode_sources, episode_offsets = mesh_neighbours(episode.edges, len(episode.fixed))
        sources.append(episode_sources + vertices)
        offsets.append(episode_offsets[:-1] + entries)
        vertices += len(episode.fixed)
        entries += len(episode_sources)

    def packed(name):
        values = np.concatenate([np.atleast_2d(getattr(episode, name)) for episode in episodes])
        return torch.as_tensor(values, dtype=dtype, device=device)

    return (
        packed("gradient"),
        packed("last_gradient"),
        packed("last_update"),
        packed("log_scale"),
        torch.as_tensor(np.concatenate([episode.fixed for episode in episodes]), device=device),
        torch.as_tensor(np.concatenate(sources), dtype=torch.long, device=device),
        torch.as_tensor(np.concatenate(offsets), dtype=torch.long, device=device),
        torch.as_tensor([len(episode.fixed) for episode in episodes], dtype=torch.long, device=device),
    )


def run_module(weights, episodes, dtype, device="cpu"):
    """Update and new logarithm of the step scale of the module of ``weights`` for the packed ``episodes``."""
    return module_of(weights, dtype, device)(*inputs_of(episodes, dtype, device))


def host(tensor):
    return tensor.detach().double().cpu().numpy()


def kernels(weights, episode):
    """Update and new logarithm of the step scale of the float32 Warp kernels for one episode."""
    network = ReferenceNetwork(weights, episode.edges, episode.fixed, device=DEVICE)
    arrays = {
        name: wp.zeros(3, dtype=wp.float32, device=DEVICE)
        if "log_scale" in name
        else wp.zeros(len(episode.fixed), dtype=wp.vec3, device=DEVICE)
        for name in ("gradient", "last_gradient", "last_update", "log_scale", "update", "new_log_scale")
    }
    for name in ("gradient", "last_gradient", "last_update", "log_scale"):
        arrays[name].assign(getattr(episode, name))
    network.bind(**arrays)
    network.evaluate()
    return arrays["update"].numpy().astype(np.float64), arrays["new_log_scale"].numpy().astype(np.float64)


def grid_episode(rng, cells, **options):
    return reference.random_episode(rng, reference.grid_tetrahedra(cells), **options)


def cases(rng):
    """The bundled weights and drawn weights of the second declaration, of the one that holds every kind of step
    and of four drawn ones, by a name."""
    declared = {"variant": reference.VARIANT, "every step": reference.EVERY_STEP}
    declared |= {f"drawn {index}": reference.drawn_declaration(rng) for index in range(4)}
    drawn = {name: reference.drawn_weights(rng, declaration) for name, declaration in declared.items()}
    return {"bundled": load_weights(BUNDLED_WEIGHTS), "bundled(16, 3)": reference.random_weights(rng, 16, 3), **drawn}


@reference.needs_torch
class TestTorchNetwork(unittest.TestCase):
    def test_the_state_of_the_module_is_the_arrays_of_a_weights_file_by_name(self):
        for name, weights in cases(np.random.default_rng(1)).items():
            declaration = weights.declaration
            with self.subTest(network=name), tempfile.TemporaryDirectory() as folder:
                module = TorchNetwork(declaration)
                state = module.state_dict()
                self.assertEqual({key: tuple(value.shape) for key, value in state.items()}, declaration.shapes)
                # The arrays of the state are the arrays of the weights, and a file of them loads as a state.
                save_weights(
                    Path(folder) / "new.npz", NetworkWeights(declaration, {k: v.numpy() for k, v in state.items()})
                )
                read = load_weights(Path(folder) / "new.npz")
                other = TorchNetwork(read.declaration)
                other.load_state_dict({key: torch.from_numpy(array) for key, array in read.arrays.items()})
                self.assertTrue(all(torch.equal(value, state[key]) for key, value in other.state_dict().items()))
                other.load_state_dict({key: torch.from_numpy(array) for key, array in weights.arrays.items()})
                for key, value in other.state_dict().items():
                    np.testing.assert_array_equal(value.numpy(), weights.arrays[key], err_msg=key)
        # What AdamW trains: every vector and the last layer of each head.
        self.assertEqual(
            sorted(set(reference.VARIANT.shapes) - set(TorchNetwork(reference.VARIANT).adamw_names)),
            [f"{layer}.weight" for layer in ("direction.0", "encoder", "rounds.0", "rounds.1", "scale_head.0")],
        )

    def test_the_module_gives_the_update_and_the_step_scale_of_the_reference_and_of_the_float32_kernels(self):
        rng = np.random.default_rng(2)
        device = wp.device_to_torch(DEVICE)
        for name, weights in cases(rng).items():
            for cells, options in (((6, 5, 4), {"fixed_count": 3}), ((3, 2, 2), {"history": False})):
                episode = grid_episode(rng, cells, **options)
                update, log_scale = reference.expected(weights, episode)
                step = np.exp(log_scale)
                found = {
                    "float64": (run_module(weights, [episode], torch.float64, device), FLOAT64_TOLERANCE),
                    "float32": (run_module(weights, [episode], torch.float32, device), FLOAT32_TOLERANCE),
                }
                for precision, ((module_update, module_log_scale), tolerance) in found.items():
                    with self.subTest(network=name, cells=cells, precision=precision):
                        self.assertGreater(float(np.abs(update).max()), 0.0)
                        self.assertTrue(np.all(host(module_update)[episode.fixed] == 0.0))
                        np.testing.assert_allclose(host(module_update) / step, update / step, rtol=0.0, atol=tolerance)
                        np.testing.assert_allclose(host(module_log_scale)[0], log_scale, rtol=0.0, atol=tolerance)
                with self.subTest(network=name, cells=cells, precision="float32 kernels"):
                    kernel_update, kernel_log_scale = kernels(weights, episode)
                    module_update, module_log_scale = found["float32"][0]
                    np.testing.assert_allclose(
                        host(module_update) / step, kernel_update / step, rtol=0.0, atol=2.0 * FLOAT32_TOLERANCE
                    )
                    np.testing.assert_allclose(
                        host(module_log_scale)[0], kernel_log_scale, rtol=0.0, atol=2.0 * FLOAT32_TOLERANCE
                    )

    def test_a_step_without_lines_and_a_layer_that_torch_cannot_name_are_refused(self):
        module = TorchNetwork(reference.EVERY_STEP).double()
        first, *later = module.stages
        module.stages = ((*first[:3], ("square",), *first[3:]), *later)
        episode = grid_episode(np.random.default_rng(6), (2, 2, 2))
        with self.assertRaisesRegex(ValueError, 'no lines for the step "square"'):
            module(*inputs_of([episode], torch.float64))
        # A layer is a submodule by its name, and a torch module has attributes of its own.
        first, *later = reference.VARIANT.stages
        for name in ("float", "train", "forward", "training", "stages", "adamw_names", "encoder.to"):
            stages = ((first[0], ("linear", name), *first[2:]), *later)
            units = {key: value for key, value in reference.VARIANT.units.items() if key != "encoder"} | {name: 64}
            declaration = NetworkDeclaration(stages, units)
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, f"The layer '{name}' cannot be"):
                TorchNetwork(declaration)

    def test_packed_episodes_are_evaluated_each_on_its_own(self):
        rng = np.random.default_rng(3)
        episodes = [
            grid_episode(rng, (3, 2, 2), fixed_count=2),
            grid_episode(rng, (2, 2, 2), gradient_scale=0.0),
            grid_episode(rng, (4, 3, 2), gradient_scale=50.0, history=False),
        ]
        ends = np.cumsum([len(episode.fixed) for episode in episodes])
        for name, weights in cases(rng).items():
            with self.subTest(network=name):
                update, log_scale = run_module(weights, episodes, torch.float64)
                for index, episode in enumerate(episodes):
                    alone, alone_log_scale = reference.expected(weights, episode)
                    rows = slice(ends[index] - len(episode.fixed), ends[index])
                    step = np.exp(alone_log_scale)
                    np.testing.assert_allclose(
                        host(update)[rows] / step, alone / step, rtol=0.0, atol=FLOAT64_TOLERANCE
                    )
                    np.testing.assert_allclose(
                        host(log_scale)[index], alone_log_scale, rtol=0.0, atol=FLOAT64_TOLERANCE
                    )

    def test_the_backward_pass_gives_the_gradient_of_every_episode_unit_length(self):
        rng = np.random.default_rng(4)
        sizes = np.array([5, 1, 7, 3])
        gradient = rng.standard_normal((16, 3))
        # The squares of the second episode leave float32, those of the third vanish there, the fourth is zero.
        gradient[5:6] *= 1.0e30
        gradient[6:13] *= 1.0e-30
        gradient[13:] = 0.0
        for dtype, tolerance in ((torch.float64, 1.0e-15), (torch.float32, 2.0e-7)):
            with self.subTest(dtype=dtype):
                value = torch.as_tensor(rng.standard_normal((16, 3)), dtype=dtype).requires_grad_()
                lengths = torch.as_tensor(sizes)
                passed = NormalizeBackward.apply(value, lengths, torch.repeat_interleave(torch.arange(4), lengths))
                self.assertTrue(torch.equal(passed, value))
                upstream = torch.as_tensor(gradient, dtype=dtype)
                passed.backward(upstream)
                normalized = reference.normalize_episodes(host(upstream), sizes)
                np.testing.assert_allclose(host(value.grad), normalized, rtol=0.0, atol=tolerance)
                norms = [np.linalg.norm(part) for part in np.split(host(value.grad), np.cumsum(sizes)[:-1])]
                np.testing.assert_allclose(norms, [1.0, 1.0, 1.0, 0.0], rtol=0.0, atol=4.0 * tolerance)
                # With one row per episode the rule is the one at the increment of the step scale.
                rows = torch.as_tensor(rng.standard_normal((16, 3)), dtype=dtype).requires_grad_()
                NormalizeBackward.apply(rows, torch.ones(16, dtype=torch.long), torch.arange(16)).backward(upstream)
                np.testing.assert_allclose(
                    host(rows.grad), reference.normalize_rows(host(upstream)), rtol=0.0, atol=tolerance
                )

    def test_parameter_gradients_are_the_derivative_behind_the_two_normalised_gradients(self):
        rng = np.random.default_rng(5)
        networks = cases(rng)
        del networks["bundled"]
        episodes = [grid_episode(rng, (3, 2, 2), fixed_count=2), grid_episode(rng, (2, 2, 2))]
        sizes = np.array([len(episode.fixed) for episode in episodes])
        segment = np.repeat(np.arange(2), sizes)
        fixed = np.concatenate([episode.fixed for episode in episodes])
        start_log_scale = np.stack([episode.log_scale for episode in episodes]).astype(np.float64)
        # The gradients of the two potentials are a factor of a million apart, which the two rules remove.
        upstream = rng.standard_normal((len(fixed), 3)) * np.where(segment == 0, 1.0, 1.0e6)[:, None]
        difference = 1.0e-6
        for name, weights in networks.items():
            module, inputs = module_of(weights, torch.float64), inputs_of(episodes, torch.float64)
            update, log_scale = module(*inputs)
            update.backward(torch.as_tensor(upstream))

            def outputs(module=module, inputs=inputs):
                """Direction per vertex and increment per episode of the module as its parameters stand."""
                with torch.no_grad():
                    update, log_scale = module(*inputs)
                return host(update) / np.exp(host(log_scale))[segment], host(log_scale) - start_log_scale

            # What reaches the direction is the upstream gradient times the step scale, zero at a fixed vertex,
            # and what reaches the increment of an episode is the sum over its vertices of gradient times update.
            scale = np.exp(host(log_scale))[segment]
            to_direction = reference.normalize_episodes(np.where(fixed[:, None], 0.0, upstream * scale), sizes)
            products = upstream * host(update)
            to_increment = reference.normalize_rows(np.stack([products[segment == index].sum(0) for index in range(2)]))
            self.assertGreater(float(start_log_scale.min() + outputs()[1].min()), -19.0)
            for key, parameter in module.named_parameters():
                gradient = host(parameter.grad)
                largest = float(np.abs(gradient).max())
                flat = parameter.data.view(-1)
                for index in {int(np.abs(gradient).argmax()), int(rng.integers(gradient.size))}:
                    sides = []
                    value = float(flat[index])
                    for sign in (1.0, -1.0):
                        flat[index] = value + sign * difference
                        sides.append(outputs())
                    flat[index] = value
                    (direction, increment), (low_direction, low_increment) = sides
                    central = (
                        np.vdot(to_direction, direction - low_direction)
                        + np.vdot(to_increment, increment - low_increment)
                    ) / (2.0 * difference)
                    with self.subTest(network=name, parameter=key, index=index):
                        self.assertGreater(largest, 0.0)
                        self.assertAlmostEqual(gradient.ravel()[index], central, delta=1.0e-6 * largest)


def block_model(points, tets, positions, velocities):
    """A model of the tetrahedra at rest in ``points`` with 50 kPa, a Poisson ratio of 0.3 and 1,000 kg/m^3, and
    a state of it at ``positions`` [m] with ``velocities`` [m/s]."""
    corners = points[tets]
    volume = np.linalg.det(corners[:, 1:] - corners[:, :1]) / 6.0
    mass = np.zeros(len(points))
    np.add.at(mass, tets.reshape(-1), np.repeat(1000.0 * volume / 4.0, 4))
    builder = newton.ModelBuilder()
    for point, weight in zip(points, mass, strict=True):
        builder.add_particle(pos=tuple(map(float, point)), vel=(0.0, 0.0, 0.0), mass=float(weight), radius=0.0)
    for tet in tets:
        builder.add_tetrahedron(*map(int, tet), k_mu=5.0e4 / 2.6, k_lambda=5.0e4 * 0.3 / (1.3 * 0.4), k_damp=0.0)
    model = builder.finalize(device=DEVICE)
    state = model.state()
    state.particle_q.assign(positions.astype(np.float32))
    state.particle_qd.assign(velocities.astype(np.float32))
    return model, state


@reference.needs_torch
class TestTrainedVariant(unittest.TestCase):
    def test_the_second_network_trains_and_its_weights_file_steps_a_body_in_the_solver(self):
        steps = 400
        distribution = training.SceneDistribution(
            time_steps=(1.0 / 240.0,),
            downward_speed=(0.0, 1.0),
            horizontal_speed=(-0.5, 0.5),
            spin=(0.0, 2.0),
            spring_probability=0.0,
            fixed_probability=0.0,
            heterogeneous_probability=0.0,
        )
        config = training.TrainingConfig(
            steps=steps,
            pool_size=4,
            batch_size=4,
            iteration_budgets=(10,),
            horizons=(1, 2, 4),
            horizon_unlock_steps=steps // 4,
            ramp_steps=steps // 5,
            initial_learning_rate=3.0e-3,
            final_learning_rate=3.0e-5,
            seed=0,
        )
        rng = np.random.default_rng(0)
        meshes = [
            training.tetrahedral_block((3, 3, 3), (0.2, 0.2, 0.2), grading=(1.0, 2.0, 1.0), jitter=0.1, rng=rng)
            for _ in range(4)
        ]
        trainer = training.Trainer(meshes, config, distribution, declaration=reference.VARIANT, device=DEVICE)
        untrained = trainer.weights()
        for _ in range(steps):
            record = trainer.step()
        # Five seeds of this run ended between -0.84 and -0.55 on the CPU and between -0.84 and -0.59 on CUDA; the
        # untrained network, whose updates are zero, stays at 0. The bound means the residual at least halves.
        self.assertLess(record["convergence_10"], -0.3)

        with tempfile.TemporaryDirectory() as folder:
            save_weights(Path(folder) / "variant.npz", trainer.weights())
            trained = load_weights(Path(folder) / "variant.npz")
        declared = trained.declaration
        self.assertEqual((declared.stages, declared.units), (reference.VARIANT.stages, reference.VARIANT.units))

        # A block of the training meshes, stretched and spinning under gravity. One time step of ten iterations
        # leaves the residual of the start iterate with the untrained network, whose updates are zero, and with
        # the trained one 0.02 to 0.12 of it over those five seeds on both devices and with both kinds of kernels.
        points, tets = meshes[0]
        centred = points - points.mean(axis=0)
        positions = centred * (1.15, 0.9, 1.0) + (0.0, 0.0, 0.5)
        velocities = np.cross((0.0, 0.0, 2.0), centred)

        def residual_after_a_step(weights, network):
            model, state = block_model(points, tets, positions, velocities)
            solver = SolverNeuralSoftOptimizer(
                model, weights, dt=1.0 / 240.0, iterations=10, self_contact=None, network=network, state=state
            )
            self.assertEqual(solver.network, network)
            after = model.state()
            solver.step(state, after, None, None, 1.0 / 240.0)
            gradient = wp.zeros(len(points), dtype=wp.vec3, device=DEVICE)
            solver.potential.gradient(after.particle_q, gradient)
            self.assertTrue(np.isfinite(after.particle_q.numpy()).all())
            return float(np.linalg.norm(gradient.numpy().astype(np.float64)))

        start = residual_after_a_step(untrained, "float32")
        self.assertGreater(start, 0.0)
        networks = ("float32", "tensor_core") if tensor_core_network.is_available(DEVICE) else ("float32",)
        for network in networks:
            with self.subTest(network=network):
                self.assertLess(residual_after_a_step(trained, network), 0.5 * start)


if __name__ == "__main__":
    unittest.main()
