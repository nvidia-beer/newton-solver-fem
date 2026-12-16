# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""A multi-layer perceptron (MLP) per row of a CPU Warp array.

For every row ``x`` of the inputs and layers ``(W_1, b_1) .. (W_L, b_L)`` compute::

    h_0 = x
    h_l = activation(W_l h_(l-1) + b_l)        for l = 1 .. L - 1
    y   = W_L h_(L-1) + b_L

with one of the activations ``silu(u) = u / (1 + exp(-u))``, ``gelu(u) = u / 2 * (1 + erf(u / sqrt(2)))``,
``relu(u) = max(u, 0)`` and ``tanh``. A solver gives its features as an array of shape (rows, inputs) and gets
(rows, outputs): a row can be a particle, an element, a contact or a world.
"""

import numpy as np
import warp as wp

from .stage import ACTIVATIONS


def _checked_layers(layers) -> tuple[list[tuple[np.ndarray, np.ndarray]], tuple[int, ...]]:
    """The layers as float64 copies and the sizes they join: inputs, hidden units of every layer, outputs.

    Raises ``ValueError`` unless ``layers`` is a non-empty sequence of pairs of a weight of shape (outputs, inputs)
    and a bias of shape (outputs,), both finite in float32, each layer taking the outputs of the one before it.
    """
    layers = list(layers)
    if not layers:
        raise ValueError("A perceptron needs at least one layer.")
    checked, sizes = [], []
    for index, layer in enumerate(layers):
        if not isinstance(layer, (tuple, list)) or len(layer) != 2:
            raise ValueError(f"layers[{index}] must be a pair of a weight and a bias.")
        weight, bias = (np.array(part, dtype=np.float64) for part in layer)
        if weight.ndim != 2 or 0 in weight.shape or bias.shape != weight.shape[:1]:
            raise ValueError(
                f"layers[{index}] needs a weight of shape (outputs, inputs) and a bias of shape (outputs,), got "
                f"{weight.shape} and {bias.shape}."
            )
        if index == 0:
            sizes.append(weight.shape[1])
        elif weight.shape[1] != sizes[-1]:
            raise ValueError(
                f"layers[{index}] takes {weight.shape[1]} inputs, but layers[{index - 1}] gives {sizes[-1]} outputs."
            )
        if not (np.isfinite(weight).all() and np.isfinite(bias).all()):
            raise ValueError(f"layers[{index}] has a weight or a bias that is not finite.")
        if max(np.abs(weight).max(), np.abs(bias).max()) > np.finfo(np.float32).max:
            raise ValueError(f"layers[{index}] has a weight or a bias beyond the float32 range.")
        sizes.append(weight.shape[0])
        checked.append((weight, bias))
    return checked, tuple(sizes)


def _checked_activation(activation) -> int:
    """Index of ``activation`` in ``ACTIVATIONS``; ``ValueError`` for another name."""
    if activation not in ACTIVATIONS:
        raise ValueError(f"The activation must be one of {', '.join(map(repr, ACTIVATIONS))}, got {activation!r}.")
    return ACTIVATIONS.index(activation)


def _checked_rows(device, sizes: tuple[int, ...], inputs, outputs) -> int:
    """Number of rows of one evaluation; ``ValueError`` unless the two arrays fit a perceptron of ``sizes``.

    ``inputs`` and ``outputs`` are contiguous ``wp.float32`` arrays on ``device`` of the shapes (rows, inputs) and
    (rows, outputs) with at least one row, and share no byte.
    """
    for name, array, columns in (("inputs", inputs, sizes[0]), ("outputs", outputs, sizes[-1])):
        if not isinstance(array, wp.array) or array.dtype != wp.float32 or array.ndim != 2:
            raise ValueError(f"The array {name!r} must be a two-dimensional Warp array of float32.")
        if array.shape[0] < 1 or array.shape[1] != columns:
            raise ValueError(
                f"The array {name!r} must have the shape (rows, {columns}) with at least one row, got {array.shape}."
            )
        if array.device != device or not array.is_contiguous:
            raise ValueError(f"The array {name!r} must be contiguous and live on {device}.")
    if outputs.shape[0] != inputs.shape[0]:
        raise ValueError(f"The outputs need the {inputs.shape[0]} rows of the inputs, got {outputs.shape[0]}.")
    # Both are contiguous float32: four bytes per entry from the first.
    if inputs.ptr < outputs.ptr + 4 * outputs.size and outputs.ptr < inputs.ptr + 4 * inputs.size:
        raise ValueError("The outputs need a buffer of their own; they share memory with 'inputs'.")
    return inputs.shape[0]


@wp.func
def activate(x: float, activation: int):
    """The function of ``ACTIVATIONS[activation]``; the last layer passes -1 and keeps ``x``."""
    if activation == 0:
        return x / (1.0 + wp.exp(-x))
    if activation == 1:
        return 0.5 * x * (1.0 + wp.erf(x * 0.7071067811865476))
    if activation == 2:
        # max(x, 0) that returns a NaN x as it is.
        return wp.where(x < 0.0, 0.0, x)
    if activation == 3:
        return wp.tanh(x)
    return x


@wp.kernel(enable_backward=False)
def _layer(
    x: wp.array2d[wp.float32],
    weight: wp.array2d[wp.float32],
    bias: wp.array[wp.float32],
    activation: int,
    y: wp.array2d[wp.float32],
):
    """``y = activation(W x + b)`` for one row and one output."""
    row, output = wp.tid()
    total = bias[output]
    for k in range(weight.shape[1]):
        total += weight[output, k] * x[row, k]
    y[row, output] = activate(total, activation)


class Float32MLP:
    """Evaluate each layer in single precision, reusing hidden arrays by batch size."""

    def __init__(self, layers, activation: str = "silu", *, device=None):
        """
        Args:
            layers: The layers in the order they are applied, each a pair of a weight of shape (outputs, inputs)
                and a bias of shape (outputs,) as NumPy arrays; they are copied.
            activation: The function between the layers, one of ``ACTIVATIONS``.
            device: CPU Warp device for inputs and outputs.
        """
        layers, self.sizes = _checked_layers(layers)
        self._activation = _checked_activation(activation)
        self.activation = activation
        self.device = device = wp.get_device("cpu" if device is None else device)
        if not device.is_cpu:
            raise ValueError("Float32MLP requires CPU Warp arrays.")
        self._layers = [
            (wp.array(weight, dtype=wp.float32, device=device), wp.array(bias, dtype=wp.float32, device=device))
            for weight, bias in layers
        ]
        # The arrays of the hidden activations, by the number of rows they were made for.
        self._hidden = {}

    def evaluate(self, inputs: wp.array, outputs: wp.array) -> None:
        """Write the outputs of the rows of ``inputs`` to ``outputs``.

        Args:
            inputs: ``wp.float32`` array of shape (rows, inputs) on the device of this object, contiguous.
            outputs: ``wp.float32`` array of shape (rows, outputs) on the same device, sharing no memory with
                ``inputs``.
        """
        rows = _checked_rows(self.device, self.sizes, inputs, outputs)
        if rows not in self._hidden:
            # Every entry is written by its layer before the next layer reads it.
            self._hidden[rows] = [
                wp.empty((rows, units), dtype=wp.float32, device=self.device) for units in self.sizes[1:-1]
            ]
        arrays = [inputs, *self._hidden[rows], outputs]
        for index, (weight, bias) in enumerate(self._layers):
            activation = self._activation if index < len(self._layers) - 1 else -1
            launch = [arrays[index], weight, bias, activation, arrays[index + 1]]
            wp.launch(_layer, (rows, self.sizes[index + 1]), launch, device=self.device)


class TensorCoreMLP:
    """Compatibility interface for callers that select an implementation with ``is_available``."""

    _UNAVAILABLE = "TensorCoreMLP is unavailable in this build. Use Float32MLP."

    def __init__(self, layers, activation: str = "silu", *, device=None):
        _checked_layers(layers)
        _checked_activation(activation)
        raise ValueError(self._UNAVAILABLE)

    @staticmethod
    def is_available(device=None) -> bool:
        """Tensor-core execution is unsupported on all devices in this build."""
        return False

    def evaluate(self, inputs: wp.array, outputs: wp.array) -> None:
        raise ValueError(self._UNAVAILABLE)
