# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# Adapted and modified from NeDO (https://github.com/zhojyu/nedo), Apache-2.0.
"""The optimizer network of a declaration as a torch module, which torch differentiates: the form that is trained.

:class:`TorchNetwork` computes the function of ``declaration.py``, the frame written there around the stages of
the declaration, on episodes packed one after the other; every sum over vertices is taken per episode. Its state
has the names and shapes of ``declaration.shapes``, those of the weights file. :class:`PoolNetwork` runs it on
the pool of a :class:`Trainer` and holds its optimizers. Only the training imports this module: the solver runs
the same declaration in Warp kernels and needs no torch.

The backward pass is the derivative of that function except at two places, where :class:`NormalizeBackward`
gives the gradient of every episode unit length: at the direction, over the vertices of the episode, and at the
increment ``2 tanh(z / 2) - 1`` of the logarithm of the step scale, over its three axes. The loss of an episode
scales with its mass, stiffness and time step; behind the two rules every episode of a batch weighs the same.
"""

from contextlib import nullcontext

import numpy as np
import torch
import warp as wp
from torch import nn
from torch.nn import functional
from torch.optim import AdamW, Muon  # a torch without Muon: an ImportError, which Trainer explains

from ....tensor_cores.stage import ACTIVATIONS, LAYER_NORM_EPSILON
from ..declaration import NetworkDeclaration
from ..inference.network import SOFT_CLIP, TINY, mesh_neighbours
from ..weights import MIN_LOG_SCALE, NetworkWeights

ENTRIES = {
    "muon": {"momentum_buffer": np.isfinite},
    "adamw": {
        "step": lambda count: np.isfinite(count) & (count >= 0) & (count == np.floor(count)),
        "exp_avg": np.isfinite,
        "exp_avg_sq": lambda moment: moment >= 0,
    },
}
"""What an optimizer of ``torch.optim`` holds per parameter once it has stepped, in float32, with the test of each
number that a step of the optimizer leaves there: ``step`` is one number, a count of steps, the others have the
shape of the parameter. An infinite second moment is such a number: a gradient beyond the root of the float32
range leaves one, and its parameter then rests."""


class NormalizeBackward(torch.autograd.Function):
    """The identity, whose backward pass divides the gradient of each episode by its Euclidean norm.

    ``lengths`` holds the number of consecutive rows of each episode and ``episode`` the episode of each row. The
    largest entry of an episode is divided out first, so that the squares stay in range; a zero gradient stays zero.
    """

    @staticmethod
    def forward(ctx, value, lengths, episode):
        ctx.save_for_backward(lengths, episode)
        return value

    @staticmethod
    def backward(ctx, gradient):
        lengths, episode = ctx.saved_tensors
        peak = torch.segment_reduce(gradient.abs().amax(1), "max", lengths=lengths, unsafe=True)
        scaled = gradient / torch.where(peak > 0, peak, 1.0)[episode, None]
        norm = torch.segment_reduce(scaled.square().sum(1), "sum", lengths=lengths, unsafe=True).sqrt()
        return scaled / torch.where(norm > 0, norm, 1.0)[episode, None], None, None


class TorchNetwork(nn.Module):
    """The network of ``declaration``: a ``Linear`` per ``"linear"`` and a ``LayerNorm`` per named ``"layer_norm"``.

    A layer ``a.b`` is the submodule ``b`` of the submodule ``a``, so ``state_dict()`` holds the parameters by the
    names of ``declaration.shapes``: ``NetworkWeights(declaration, arrays)`` takes its arrays as they are, and
    ``load_state_dict`` takes those of a weights file. ``adamw_names`` are the parameters that AdamW trains: the
    vectors and the last layer of the direction and of the scale head; Muon trains the other matrices. Raises
    ``ValueError`` for a layer with a part of its name that is an attribute of a torch module, such as ``"train"``
    or ``"float"``.
    """

    def __init__(self, declaration: NetworkDeclaration):
        super().__init__()
        self.stages = declaration.stages
        last_layers = (f"{self.stages[-1][-3][1]}.weight", "scale_head.2.weight")
        self.adamw_names = [
            name for name, shape in declaration.shapes.items() if len(shape) == 1 or name in last_layers
        ]
        for name, shape in declaration.shapes.items():
            *path, kind = name.split(".")
            if kind == "weight":
                parent = self
                for depth, part in enumerate(path, 1):
                    if part not in parent._modules:
                        if hasattr(parent, part):
                            raise ValueError(
                                f"The layer {'.'.join(path)!r} cannot be trained under that name: a torch module "
                                f"has an attribute {part!r} of its own."
                            )
                        if depth < len(path):
                            layer = nn.Module()
                        elif len(shape) == 2:
                            layer = nn.Linear(shape[1], shape[0])
                        else:
                            layer = nn.LayerNorm(shape[0], eps=LAYER_NORM_EPSILON)
                        parent.add_module(part, layer)
                    parent = parent._modules[part]

    def forward(self, gradient, last_gradient, last_update, log_scale, fixed, sources, offsets, lengths):
        """Update [m] and new logarithm of the step scale of ``B`` packed episodes with ``N`` vertices in total.

        Args:
            gradient: Gradient of the incremental potential at the current iterate [N], shape (N, 3).
            last_gradient: Gradient at the iterate before [N], shape (N, 3); zero in the first iteration.
            last_update: Update of the iteration before [m], shape (N, 3); zero in the first iteration.
            log_scale: Logarithm of the step scale [m] per episode and axis, shape (B, 3).
            fixed: True where a vertex is held, shape (N,); the three vectors of such a vertex are not read.
            sources: The neighbours of all vertices one list after the other, by their row, int64.
            offsets: Start of the list of each vertex in ``sources``, int64 of shape (N,); a list holds the vertex
                itself and every vertex it shares an edge with, and none of another episode.
            lengths: Number of vertices of each episode, int64 of shape (B,); they are consecutive rows.

        Returns:
            The update, shape (N, 3) and zero for a fixed vertex, and the new logarithm of the step scale, (B, 3).
        """
        episodes = torch.arange(len(lengths), device=lengths.device)
        episode = torch.repeat_interleave(episodes, lengths)
        held = fixed[:, None]
        gradient, last_gradient, last_update = (
            v.masked_fill(held, 0.0) for v in (gradient, last_gradient, last_update)
        )

        def per_episode(values, reduce):
            """Sum or mean of ``values`` over the vertices of each episode, added in float64 as the kernels add."""
            return torch.segment_reduce(values.double(), reduce, lengths=lengths, unsafe=True)

        components = (3.0 * per_episode(~fixed, "sum")).clamp_min(1.0)
        rms = (per_episode(gradient.square().sum(1), "sum") / components).sqrt().to(gradient.dtype).clamp_min(TINY)
        rms, scale = rms[episode, None], log_scale.exp().clamp_min(TINY)[episode]
        x = SOFT_CLIP * torch.tanh(torch.cat((gradient / rms, last_gradient / rms, last_update / scale), 1) / SOFT_CLIP)

        stored = {}
        for steps in self.stages:
            # ("input", 9) finds the features in x, and ("output", 3) leaves the direction there.
            for kind, *arguments in steps:
                if kind == "neighbour_mean":
                    x = functional.embedding_bag(sources, stored[arguments[0]], offsets, mode="mean")
                elif kind == "linear" or (kind == "layer_norm" and arguments):
                    x = self.get_submodule(arguments[0])(x)
                elif kind == "layer_norm":
                    x = functional.layer_norm(x, x.shape[1:], eps=LAYER_NORM_EPSILON)
                elif kind in ACTIVATIONS:
                    x = getattr(functional, kind)(x)
                elif kind == "keep":
                    kept = x
                elif kind == "add":
                    x = x + (stored[arguments[0]] if arguments else kept)
                elif kind == "store":
                    stored[arguments[0]] = x
                elif kind == "pool":
                    pooled = per_episode(x, "mean").to(x.dtype)
                elif kind not in ("input", "output"):
                    raise ValueError(f'The torch module has no lines for the step "{kind}".')

        direction = NormalizeBackward.apply(x, lengths, episode)
        z = self.get_submodule("scale_head.2")(functional.silu(self.get_submodule("scale_head.0")(pooled)))
        increment = NormalizeBackward.apply(2.0 * torch.tanh(0.5 * z) - 1.0, torch.ones_like(lengths), episodes)
        new_log_scale = (log_scale + increment).clamp_min(MIN_LOG_SCALE)
        return (new_log_scale.exp()[episode] * direction).masked_fill(held, 0.0), new_log_scale


class PoolNetwork:
    """The network of a declaration on the pool of a :class:`Trainer`, with Muon and AdamW on its parameters.

    The arrays of ``pool`` are read and written in place, as tensors on the memory of the Warp arrays. On CUDA
    every method queues its work on Warp's stream of the device, in order with the kernels of the episodes.

    Muon trains the hidden weight matrices and AdamW every other parameter, see ``TorchNetwork.adamw_names``, both
    as ``torch.optim`` defines them: Muon with the momentum 0.95, five steps of its Newton-Schulz iteration and a
    rate adjusted to the root mean square of an AdamW step, AdamW with the decay rates 0.9 and 0.999.

    Args:
        declaration: The network.
        pool: Arrays of the pool, a ``PoolArrays``.
        edges: Per slot of the pool the undirected edges of its mesh, integers of shape (M, 2); slots given the
            same array share their neighbour lists.
        weight_decay: Decoupled weight decay of both optimizers.

    Attributes:
        declaration: The network.
        network: The :class:`TorchNetwork` being trained, in float32 on the device of the pool.
        optimizers: ``torch.optim.Muon`` and ``torch.optim.AdamW`` by the names ``"muon"`` and ``"adamw"``.
    """

    def __init__(self, declaration: NetworkDeclaration, pool, edges, *, weight_decay: float):
        self.declaration = declaration
        device = pool.x.device
        self._device = torch.device(wp.device_to_torch(device))
        self._stream = None
        if device.is_cuda:
            self._stream = torch.cuda.ExternalStream(wp.get_stream(device).cuda_stream, device=self._device)
        with self._stream_context():
            self.network = TorchNetwork(declaration).to(self._device)
            parameters = dict(self.network.named_parameters())
            for parameter in parameters.values():
                # A parameter that no step of the declaration leads from to the update keeps a zero gradient.
                parameter.grad = torch.zeros_like(parameter)
            adamw = [parameters.pop(name) for name in self.network.adamw_names]
            # What is left are the hidden matrices.
            muon = Muon(parameters.values(), weight_decay=weight_decay, adjust_lr_fn="match_rms_adamw")
            self.optimizers = {"muon": muon, "adamw": AdamW(adamw, weight_decay=weight_decay)}
            names = ("x", "trial", "gradient", "trial_gradient", "last_gradient", "last_update", "fixed", "log_scale")
            self._pool = {name: wp.to_torch(getattr(pool, name)) for name in names}
            # Per slot its rows of the pool and the neighbour lists of its mesh, counted from its first vertex.
            sizes = np.diff(np.append(pool.first, pool.x.shape[0]))
            lists = {}
            self._slots = []
            for first, size, slot_edges in zip(pool.first.tolist(), sizes.tolist(), edges, strict=True):
                if id(slot_edges) not in lists:
                    sources, offsets = mesh_neighbours(slot_edges, size)
                    lists[id(slot_edges)] = (self._index(sources), self._index(offsets[:-1]))
                self._slots.append((torch.arange(first, first + size, device=self._device), *lists[id(slot_edges)]))
        self._batch = None

    def _stream_context(self):
        # CPU work is synchronous. Even torch.cuda.stream(None) can probe a
        # non-CUDA accelerator on hosts such as Apple Silicon.
        return torch.cuda.stream(self._stream) if self._stream is not None else nullcontext()

    def _index(self, values) -> torch.Tensor:
        return torch.as_tensor(values, dtype=torch.long, device=self._device)

    def propose(self, selected: list[int]) -> None:
        """Run the network on the episodes ``selected`` and write their proposals ``trial = x + update``."""
        pool = self._pool
        with self._stream_context():
            sources, offsets, sizes = [], [], []
            vertices = entries = 0
            for slot in selected:
                rows, slot_sources, slot_offsets = self._slots[slot]
                sources.append(slot_sources + vertices)
                offsets.append(slot_offsets + entries)
                sizes.append(len(rows))
                vertices += len(rows)
                entries += len(slot_sources)
            rows = torch.cat([self._slots[slot][0] for slot in selected])
            lengths = self._index(sizes)
            update, new_log_scale = self.network(
                pool["gradient"][rows],
                pool["last_gradient"][rows],
                pool["last_update"][rows],
                pool["log_scale"][selected],
                pool["fixed"][rows] != 0,
                torch.cat(sources),
                torch.cat(offsets),
                lengths,
            )
            pool["trial"][rows] = pool["x"][rows] + update.detach()
        self._batch = (selected, rows, lengths, update, new_log_scale)

    def backward(self) -> tuple[list[bool], bool, bool]:
        """Differentiate the potentials at the proposals of the last :meth:`propose`, whose gradients the episodes
        wrote to ``pool.trial_gradient``, down to the parameters: their ``grad`` is the sum over the episodes.

        Returns:
            One flag per episode that is True when its proposal, the gradient there and its step scale are finite,
            whether all parameter gradients are finite, and whether all parameters are.
        """
        _, rows, lengths, update, new_log_scale = self._batch
        with self._stream_context():
            upstream = self._pool["trial_gradient"][rows]
            self.network.zero_grad(set_to_none=False)
            update.backward(upstream)
            rows_finite = (torch.isfinite(update.detach()) & torch.isfinite(upstream)).all(dim=1)
            sound = torch.segment_reduce(rows_finite.float(), "min", lengths=lengths, unsafe=True) > 0.0
            sound &= torch.isfinite(new_log_scale.detach().exp()).all(dim=1)
            parameters = list(self.network.parameters())
            finite = [
                torch.stack([torch.isfinite(value).all() for value in values]).all()
                for values in ([parameter.grad for parameter in parameters], parameters)
            ]
            # One transfer for everything a step reads back before its time steps end.
            *sound, gradients_finite, parameters_finite = torch.cat((sound, torch.stack(finite))).tolist()
        return sound, gradients_finite, parameters_finite

    def step(self, rate: float, batch_size: int) -> None:
        """Take one step of both optimizers at the learning rate ``rate`` with the gradients over ``batch_size``."""
        with self._stream_context():
            for parameter in self.network.parameters():
                parameter.grad /= batch_size
            for optimizer in self.optimizers.values():
                for group in optimizer.param_groups:
                    group["lr"] = rate
                optimizer.step()

    def accept(self) -> None:
        """Make the proposals of the last :meth:`propose` the iterates of its episodes and the iterates before
        them the history: ``last_update``, ``x``, ``last_gradient``, ``gradient`` and ``log_scale`` of the pool."""
        pool = self._pool
        selected, rows, _, update, new_log_scale = self._batch
        with self._stream_context():
            pool["last_update"][rows] = update.detach()
            pool["x"][rows] = pool["trial"][rows]
            pool["last_gradient"][rows] = pool["gradient"][rows]
            pool["gradient"][rows] = pool["trial_gradient"][rows]
            # The logarithm of the step scale is kept as the network returned it, without a cap.
            pool["log_scale"][selected] = new_log_scale.detach()

    def weights(self) -> NetworkWeights:
        """Return a copy of the parameters as NumPy arrays."""
        with self._stream_context():
            arrays = {name: value.cpu().numpy() for name, value in self.network.state_dict().items()}
        return NetworkWeights(self.declaration, arrays)

    def set_weights(self, weights: NetworkWeights) -> None:
        """Replace every parameter by those of ``weights``; ``ValueError`` for weights of another declaration."""
        declared, given = self.declaration, weights.declaration
        if (declared.stages, declared.units) != (given.stages, given.units):
            raise ValueError("The weights given declare another network than the one that is trained.")
        with self._stream_context():
            self.network.load_state_dict({name: torch.from_numpy(array) for name, array in weights.arrays.items()})

    def _optimizer_names(self, optimizer) -> list[str]:
        """Names of the parameters of ``optimizer`` in the order in which its ``state_dict`` numbers them."""
        names = {id(parameter): name for name, parameter in self.network.named_parameters()}
        return [names[id(parameter)] for group in optimizer.param_groups for parameter in group["params"]]

    def optimizer_state(self) -> dict[str, np.ndarray]:
        """What the optimizers hold per parameter, as host copies named ``<optimizer>.<parameter>.<entry>``.

        These are the entries of ``state_dict()["state"]`` of ``torch.optim``, see ``ENTRIES``. An optimizer holds
        none before its first step.
        """
        state = {}
        with self._stream_context():
            for kind, optimizer in self.optimizers.items():
                names = self._optimizer_names(optimizer)
                for index, entries in optimizer.state_dict()["state"].items():
                    for entry, value in entries.items():
                        state[f"{kind}.{names[index]}.{entry}"] = value.cpu().numpy().copy()
        return state

    def load_optimizer_state(self, state: dict[str, np.ndarray]) -> None:
        """Restore what :meth:`optimizer_state` returned; the optimizers continue from there.

        Raises ``ValueError``, before anything is restored, for an entry that is none of ``ENTRIES`` for a
        parameter of its optimizer, that is not float32 of its shape or that holds a number no step of the
        optimizer leaves there, and for a parameter that has some of its entries and not all. A parameter without
        entries starts anew, as every parameter does before the first step.
        """
        names = {kind: self._optimizer_names(optimizer) for kind, optimizer in self.optimizers.items()}
        shapes = {name: parameter.shape for name, parameter in self.network.named_parameters()}
        packed = {kind: {} for kind in names}
        for key, value in state.items():
            kind, _, rest = key.partition(".")
            name, _, entry = rest.rpartition(".")
            value = np.asarray(value)
            if (
                name not in names.get(kind, ())
                or entry not in ENTRIES[kind]
                or value.dtype != np.float32
                or value.shape != (() if entry == "step" else shapes[name])
                or not ENTRIES[kind][entry](value).all()
            ):
                raise ValueError(
                    f"The optimizer state {key!r} is no entry that its optimizer holds for a parameter it trains, "
                    "is not float32 of the shape of that entry, or holds a number that no step leaves there."
                )
            packed[kind].setdefault(names[kind].index(name), {})[entry] = torch.tensor(value)
        for kind, held in packed.items():
            partial = [names[kind][index] for index, entries in held.items() if len(entries) < len(ENTRIES[kind])]
            if partial:
                raise ValueError(f"The optimizer state holds some entries of {partial} for {kind!r} and not all.")
        with self._stream_context():
            for kind, optimizer in self.optimizers.items():
                groups = optimizer.state_dict()["param_groups"]
                optimizer.load_state_dict({"state": packed[kind], "param_groups": groups})
