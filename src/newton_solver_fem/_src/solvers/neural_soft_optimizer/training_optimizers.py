# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Muon and AdamW as FP32 Warp kernels on the parameter buffer of the training network.

Both optimizers divide the gradient ``g`` they are handed by the batch size first and decay a parameter ``p`` with
the decoupled factor ``1 - rate * weight_decay`` before they move it. The factor is an FP32 number, which is
exactly 1 while ``rate * weight_decay`` is at most ``2^-25``, about 3e-8. The decay of NeDO's schedule, 1e-6 at
rates of at most 1e-4, is below that: it changes no parameter, here as in ``torch.optim``.

AdamW, for the biases, the LayerNorms and the last layer of the two heads, at step ``t`` with ``beta_1 = 0.9``,
``beta_2 = 0.999`` and ``epsilon = 1e-8``::

    m <- m + (1 - beta_1) (g - m)
    v <- beta_2 v + (1 - beta_2) g^2
    p <- p (1 - rate * weight_decay) - rate / (1 - beta_1^t) * m / (sqrt(v) / sqrt(1 - beta_2^t) + epsilon)

Muon, for the hidden weight matrices, with the momentum ``mu = 0.95``::

    B <- B + (1 - mu) (G - B)
    X <- orthogonalise(B - (B - G) (1 - mu))
    P <- P (1 - rate * weight_decay) - rate * 0.2 sqrt(max(rows, columns)) * X

``orthogonalise`` divides its argument by ``max(Frobenius norm, 1e-7)`` and applies five times
``X <- a X + (b A + c A A) X`` with ``A = X X^T`` and ``(a, b, c) = (3.4445, -4.7750, 2.0315)``; a matrix with
more rows than columns is iterated as its transpose, so that ``A`` has the smaller side. The iteration runs in
bfloat16: its start, the norm, the normalised matrix and the result of every matrix expression, ``A``,
``b A + c A A`` and ``a X + (...) X``, are rounded to the nearest FP32 number whose lower sixteen bits are zero,
ties to even. The coefficients stay FP32. The factor on the rate gives a Muon step the root mean square of an AdamW
step.

These are the operations of ``torch.optim.AdamW`` and of ``torch.optim.Muon`` with
``adjust_lr_fn="match_rms_adamw"`` in torch 2.10, which trained the earlier weights of this package. The kernels
were compared with torch on the gradients of a training run; ``docs/method.md`` gives the figures. The products of
the iteration are summed in the order of their index, which is not the order of a BLAS, and the rounding amplifies
such differences from step to step. A step here repeats bit for bit on a device.
"""

import math

import numpy as np
import warp as wp

from .training_network import ParameterLayout

MUON_MOMENTUM = 0.95
"""Momentum of Muon."""

MUON_EPSILON = 1.0e-7
"""Lower bound of the Frobenius norm that Muon divides by."""

MUON_COEFFICIENTS = (3.4445, -4.7750, 2.0315)
"""Coefficients ``a``, ``b`` and ``c`` of one step of the quintic Newton-Schulz iteration."""

MUON_STEPS = 5
"""Steps of the Newton-Schulz iteration."""

ADAM_BETAS = (0.9, 0.999)
"""Decay rates of the first and of the second moment of AdamW."""

ADAM_EPSILON = 1.0e-8
"""Offset of the denominator of AdamW."""

_MOMENTUM_WEIGHT = float(np.float32(1.0 - MUON_MOMENTUM))
_NESTEROV_WEIGHT = float(np.float32(1.0) - np.float32(MUON_MOMENTUM))
_NS_A, _NS_B, _NS_C = (float(np.float32(value)) for value in MUON_COEFFICIENTS)
_FIRST_WEIGHT = float(np.float32(1.0 - ADAM_BETAS[0]))
_SECOND_KEEP = float(np.float32(ADAM_BETAS[1]))
_SECOND_WEIGHT = float(np.float32(1.0 - ADAM_BETAS[1]))

# Entries of the array of step-dependent numbers that the kernels read.
_GRADIENT_SCALE = 0  # 1 / batch size
_DECAY = 1  # 1 - rate * weight decay
_ADAM_STEP = 2  # rate / (1 - beta_1^t)
_ADAM_ROOT = 3  # sqrt(1 - beta_2^t)
_MUON_RATE = 4  # the first of one adjusted rate per Muon matrix


def hidden_matrix_names(shapes: dict[str, tuple[int, ...]]) -> list[str]:
    """Names of the weight matrices trained with Muon: every matrix but the last layer of the two heads."""
    last = {"direction_head.2.weight", "scale_head.2.weight"}
    return [name for name, shape in shapes.items() if len(shape) == 2 and name not in last]


@wp.kernel(enable_backward=False)
def round_bfloat16(bits: wp.array[wp.uint32]):
    # The bit pattern of the nearest bfloat16, the upper sixteen bits of an FP32 number, ties to even: adding
    # 0x7FFF, and one more if the upper half is odd, carries into the upper half exactly when that is the nearer
    # or the even neighbour. A kernel cannot read a float as bits, so the caller hands in a view of the buffer.
    i = wp.tid()
    b = bits[i]
    sixteen = wp.uint32(16)
    bits[i] = ((b + (wp.uint32(0x7FFF) + ((b >> sixteen) & wp.uint32(1)))) >> sixteen) << sixteen


@wp.kernel(enable_backward=False)
def _muon_momentum(
    gradient: wp.array2d[wp.mat44],
    hyper: wp.array[float],
    momentum: wp.array2d[wp.mat44],
    x: wp.array2d[wp.mat44],
):
    # B <- B + (1 - mu) (G - B); the Nesterov direction B - (B - G) (1 - mu) starts the iteration.
    i, k = wp.tid()
    g = gradient[i, k] * hyper[_GRADIENT_SCALE]
    b = momentum[i, k]
    b = b + _MOMENTUM_WEIGHT * (g - b)
    momentum[i, k] = b
    x[i, k] = b - (b - g) * _NESTEROV_WEIGHT


@wp.kernel(enable_backward=False)
def _row_squares(x: wp.array2d[wp.mat44], partial: wp.array[wp.float64]):
    i = wp.tid()
    total = wp.float64(0.0)
    for k in range(x.shape[1]):
        m = x[i, k]
        total += wp.float64(wp.ddot(m, m))
    partial[i] = total


@wp.kernel(enable_backward=False)
def _frobenius_norm(partial: wp.array[wp.float64], rows: int, index: int, norm: wp.array[float]):
    total = wp.float64(0.0)
    for i in range(rows):
        total += partial[i]
    norm[index] = float(wp.sqrt(total))


@wp.kernel(enable_backward=False)
def _normalize(norm: wp.array[float], index: int, x: wp.array2d[wp.mat44]):
    i, k = wp.tid()
    x[i, k] = x[i, k] / wp.max(norm[index], MUON_EPSILON)


# The products of the iteration run one thread per scalar of the result. The matrices are small, at most 96 x 384
# at width 96, so a launch takes as long as the loop of one thread, which a thread per scalar keeps shortest.


@wp.func
def _entry(x: wp.array4d[float], row: int, column: int) -> float:
    """Scalar (row, column) of a matrix stored in 4x4 blocks."""
    return x[row // 4, column // 4, row % 4, column % 4]


@wp.kernel(enable_backward=False)
def _gram_wide(x: wp.array4d[float], a: wp.array2d[float]):
    # A = X X^T for a matrix with at most as many rows as columns.
    i, j = wp.tid()
    s = float(0.0)
    for k in range(4 * x.shape[1]):
        s += _entry(x, i, k) * _entry(x, j, k)
    a[i, j] = s


@wp.kernel(enable_backward=False)
def _gram_tall(x: wp.array4d[float], a: wp.array2d[float]):
    # A = X^T X for a matrix with more rows than columns, the Gram matrix of its transpose.
    k, n = wp.tid()
    s = float(0.0)
    for i in range(4 * x.shape[0]):
        s += _entry(x, i, k) * _entry(x, i, n)
    a[k, n] = s


@wp.kernel(enable_backward=False)
def _polynomial(a: wp.array2d[float], u: wp.array2d[float]):
    # U = b A + c A A
    i, j = wp.tid()
    s = float(0.0)
    for r in range(a.shape[0]):
        s += a[i, r] * a[r, j]
    u[i, j] = _NS_B * a[i, j] + _NS_C * s


@wp.kernel(enable_backward=False)
def _apply_wide(x: wp.array4d[float], u: wp.array2d[float], out: wp.array4d[float]):
    # a X + U X
    i, k = wp.tid()
    s = float(0.0)
    for j in range(u.shape[0]):
        s += u[i, j] * _entry(x, j, k)
    out[i // 4, k // 4, i % 4, k % 4] = _NS_A * _entry(x, i, k) + s


@wp.kernel(enable_backward=False)
def _apply_tall(x: wp.array4d[float], u: wp.array2d[float], out: wp.array4d[float]):
    # a X + X U; U is symmetric.
    i, n = wp.tid()
    s = float(0.0)
    for k in range(u.shape[0]):
        s += _entry(x, i, k) * u[k, n]
    out[i // 4, n // 4, i % 4, n % 4] = _NS_A * _entry(x, i, n) + s


@wp.kernel(enable_backward=False)
def _muon_update(x: wp.array2d[wp.mat44], hyper: wp.array[float], rate: int, theta: wp.array2d[wp.mat44]):
    i, k = wp.tid()
    theta[i, k] = theta[i, k] * hyper[_DECAY] - hyper[rate] * x[i, k]


@wp.kernel(enable_backward=False)
def _adamw(
    gradient: wp.array[float],
    mask: wp.array[wp.int32],
    hyper: wp.array[float],
    theta: wp.array[float],
    first: wp.array[float],
    second: wp.array[float],
):
    i = wp.tid()
    if mask[i] == 0:
        return
    g = gradient[i] * hyper[_GRADIENT_SCALE]
    p = theta[i] * hyper[_DECAY]
    m = first[i] + _FIRST_WEIGHT * (g - first[i])
    v = second[i] * _SECOND_KEEP + _SECOND_WEIGHT * g * g
    first[i] = m
    second[i] = v
    theta[i] = p - hyper[_ADAM_STEP] * (m / (wp.sqrt(v) / hyper[_ADAM_ROOT] + ADAM_EPSILON))


class Optimizers:
    """Muon for the hidden weight matrices and AdamW for every other parameter, on the device.

    One step is a fixed list of launches; on CUDA it is recorded once as a graph and replayed. What changes from
    step to step, the learning rate and what follows from it, is uploaded as one small array.

    Args:
        layout: Layout of the two buffers.
        parameters: Device buffer of the parameters, shape (layout.size,); ``step`` changes it in place.
        gradients: Device buffer of the parameter gradients summed over a batch, of the same layout.
        batch_size: Number of episodes the gradients are divided by.
        weight_decay: Decoupled weight decay of both optimizers.

    Attributes:
        muon_names: Names of the parameter arrays that Muon trains, see :func:`hidden_matrix_names`.
        adam_names: Names of the parameter arrays that AdamW trains.
        batch_size: Number of episodes the gradients are divided by.
        weight_decay: Decoupled weight decay.
        steps: Number of steps taken.
    """

    def __init__(
        self,
        layout: ParameterLayout,
        parameters: wp.array,
        gradients: wp.array,
        *,
        batch_size: int,
        weight_decay: float,
    ):
        self.device = device = parameters.device
        self.batch_size = batch_size
        self.weight_decay = weight_decay
        self.steps = 0
        self.muon_names = hidden_matrix_names(layout.shapes)
        self.adam_names = [name for name in layout.shapes if name not in self.muon_names]
        self._layout = layout
        self._parameters = parameters
        self._gradients = gradients

        def zeros(shape, dtype=float):
            return wp.zeros(shape, dtype=dtype, device=device)

        # Muon's momentum and AdamW's two moments in the layout of the parameters; each buffer is zero where the
        # other optimizer trains.
        self._momentum = zeros(layout.size)
        self._first = zeros(layout.size)
        self._second = zeros(layout.size)
        mask = np.zeros(layout.size, dtype=np.int32)
        for name in self.adam_names:
            mask[layout.index[layout.slices[name]]] = 1
        self._adam_mask = wp.array(mask, dtype=wp.int32, device=device)
        self._hyper_host = np.zeros(_MUON_RATE + len(self.muon_names), dtype=np.float32)
        self._hyper = zeros(len(self._hyper_host))

        theta, dtheta, momentum = (layout.views(buffer) for buffer in (parameters, gradients, self._momentum))
        shapes = [layout.block_shape(name) for name in self.muon_names]
        sides = [4 * min(shape) for shape in shapes]
        entries = np.concatenate(([0], np.cumsum([16 * rows * columns for rows, columns in shapes])))
        squares = np.concatenate(([0], np.cumsum([side * side for side in sides])))
        # The iterate, twice because the steps alternate, the Gram matrix and its polynomial of every matrix, one
        # after the other in one buffer per kind, so that one launch rounds a stage of all matrices.
        self._x = [zeros(int(entries[-1])) for _ in range(2)]
        self._a = zeros(int(squares[-1]))
        self._u = zeros(int(squares[-1]))
        self._norm = zeros(len(shapes))
        self._bits = {id(buffer): buffer.view(wp.uint32) for buffer in (*self._x, self._a, self._u, self._norm)}

        def part(buffer, start, shape):
            return buffer[start : start + int(np.prod(shape))].reshape(shape)

        self._matrices = []
        for index, (name, (rows, columns), side) in enumerate(zip(self.muon_names, shapes, sides, strict=True)):
            outputs, inputs = layout.shapes[name]
            self._matrices.append(
                {
                    "theta": theta[name],
                    "gradient": dtheta[name],
                    "momentum": momentum[name],
                    # The two iterates as blocks and as scalars on the same memory.
                    "x": [part(x, int(entries[index]), (rows, columns, 4, 4)).view(wp.mat44) for x in self._x],
                    "x4": [part(x, int(entries[index]), (rows, columns, 4, 4)) for x in self._x],
                    "a": part(self._a, int(squares[index]), (side, side)),
                    "u": part(self._u, int(squares[index]), (side, side)),
                    "partial": zeros(rows, wp.float64),
                    "blocks": (rows, columns),
                    "tall": outputs > inputs,
                    # adjust_lr_fn="match_rms_adamw" of torch.optim.Muon.
                    "rate_factor": 0.2 * math.sqrt(max(outputs, inputs)),
                }
            )
        self._graph = None
        if device.is_cuda:
            # The kernels are loaded without a launch: a launch with the still empty step numbers would wipe the
            # parameters. A recording runs nothing.
            wp.load_module(__name__, device=device)
            with wp.ScopedCapture(device, force_module_load=False) as capture:
                self._launches()
            self._graph = capture.graph

    def _round(self, buffer: wp.array) -> None:
        bits = self._bits[id(buffer)]
        wp.launch(round_bfloat16, bits.shape[0], [bits], device=self.device)

    def _launches(self) -> None:
        device, hyper, matrices = self.device, self._hyper, self._matrices

        def launch(kernel, dim, inputs, outputs):
            wp.launch(kernel, dim, inputs, outputs, device=device)

        for m in matrices:
            launch(_muon_momentum, m["blocks"], [m["gradient"], hyper], [m["momentum"], m["x"][0]])
        self._round(self._x[0])
        for index, m in enumerate(matrices):
            launch(_row_squares, m["blocks"][0], [m["x"][0]], [m["partial"]])
            launch(_frobenius_norm, 1, [m["partial"], m["blocks"][0], index], [self._norm])
        self._round(self._norm)
        for index, m in enumerate(matrices):
            launch(_normalize, m["blocks"], [self._norm, index], [m["x"][0]])
        self._round(self._x[0])
        current = 0
        for _ in range(MUON_STEPS):
            for m in matrices:
                launch(_gram_tall if m["tall"] else _gram_wide, m["a"].shape, [m["x4"][current]], [m["a"]])
            self._round(self._a)
            for m in matrices:
                launch(_polynomial, m["a"].shape, [m["a"]], [m["u"]])
            self._round(self._u)
            for m in matrices:
                rows, columns = m["blocks"]
                kernel = _apply_tall if m["tall"] else _apply_wide
                launch(kernel, (4 * rows, 4 * columns), [m["x4"][current], m["u"]], [m["x4"][1 - current]])
            current = 1 - current
            self._round(self._x[current])
        for index, m in enumerate(matrices):
            launch(_muon_update, m["blocks"], [m["x"][current], hyper, _MUON_RATE + index], [m["theta"]])
        launch(
            _adamw,
            self._layout.size,
            [self._gradients, self._adam_mask, hyper],
            [self._parameters, self._first, self._second],
        )

    def step(self, rate: float) -> None:
        """Take one step of both optimizers at the learning rate ``rate`` with the gradients in the buffer."""
        self.steps += 1
        beta1, beta2 = ADAM_BETAS
        host = self._hyper_host
        host[_GRADIENT_SCALE] = 1.0 / self.batch_size
        host[_DECAY] = 1.0 - rate * self.weight_decay
        host[_ADAM_STEP] = rate / (1.0 - beta1**self.steps)
        host[_ADAM_ROOT] = math.sqrt(1.0 - beta2**self.steps)
        for index, m in enumerate(self._matrices):
            host[_MUON_RATE + index] = rate * m["rate_factor"]
        self._hyper.assign(host)
        if self._graph is None:
            self._launches()
        else:
            wp.capture_launch(self._graph)

    def state(self) -> dict[str, np.ndarray]:
        """Return what a continued run needs beside the parameters, on the host.

        ``steps`` is the number of steps taken, an int64 scalar. ``muon.momentum``, ``adamw.first`` and
        ``adamw.second`` are FP32 vectors of shape (layout.count,) in the order of ``layout.index``; each is zero
        at the parameters of the other optimizer.
        """
        index = self._layout.index
        return {
            "steps": np.int64(self.steps),
            "muon.momentum": self._momentum.numpy()[index],
            "adamw.first": self._first.numpy()[index],
            "adamw.second": self._second.numpy()[index],
        }

    def load_state(self, state: dict[str, np.ndarray]) -> None:
        """Restore what :meth:`state` returned.

        Raises ``ValueError``, before anything is restored, for a state from which the next step cannot be
        taken: a negative step count, a vector of another shape, a momentum or a first moment that is not
        finite, or a second moment that is negative or not a number. A second moment may be infinite: the
        square of a gradient beyond the root of the FP32 range leaves it so, and that parameter then rests.
        """
        layout = self._layout
        buffers = {"muon.momentum": self._momentum, "adamw.first": self._first, "adamw.second": self._second}
        steps = int(state["steps"])
        if steps < 0:
            raise ValueError(f"The optimizer state counts {steps} steps, which is negative.")
        for name in buffers:
            if np.shape(state[name]) != (layout.count,):
                raise ValueError(f"The optimizer state {name!r} needs shape ({layout.count},).")
        for name in ("muon.momentum", "adamw.first"):
            if not np.isfinite(state[name]).all():
                raise ValueError(f"The optimizer state {name!r} holds numbers that are not finite.")
        if not np.all(np.asarray(state["adamw.second"]) >= 0.0):
            raise ValueError("The optimizer state 'adamw.second' holds numbers that are negative or not numbers.")
        self.steps = steps
        for name, buffer in buffers.items():
            host = np.zeros(layout.size, dtype=np.float32)
            host[layout.index] = state[name]
            buffer.assign(host)
