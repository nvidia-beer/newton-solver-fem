# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""A multi-layer perceptron (MLP) per row of a Warp array: on tensor cores as one fused kernel, and in float32 anywhere.

Both classes compute, for every row ``x`` of the inputs and the layers ``(W_1, b_1) .. (W_L, b_L)``::

    h_0 = x
    h_l = activation(W_l h_(l-1) + b_l)        for l = 1 .. L - 1
    y   = W_L h_(L-1) + b_L

with one of the activations ``silu(u) = u / (1 + exp(-u))``, ``gelu(u) = u / 2 * (1 + erf(u / sqrt(2)))``,
``relu(u) = max(u, 0)`` and ``tanh``. A solver gives its features as an array of shape (rows, inputs) and gets
(rows, outputs): a row can be a particle, an element, a contact or a world.

:class:`TensorCoreMLP` runs the whole network as one kernel on the tensor cores of a CUDA device, with float16
weights and hidden activations and float32 sums; :class:`Float32MLP` runs it as one float32 Warp kernel per layer
on any device. They take the same arguments.
"""

import numpy as np
import warp as wp

from . import native
from .stage import ACTIVATIONS, MAX_ROWS, Stage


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
        # Sums and biases are float32 in both classes.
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


# --- Tensor cores ------------------------------------------------------------------------------------------------


def steps(sizes: tuple[int, ...], activation: str) -> tuple:
    """The perceptron of ``sizes`` as the steps of one stage; layer ``l`` is named ``str(l)``, counted from zero."""
    layers = []
    for layer in range(len(sizes) - 1):
        layers += [("linear", str(layer)), (activation,)]
    return (("input", sizes[0]), *layers[:-1], ("output", sizes[-1]))


class TensorCoreMLP:
    """Evaluates a perceptron per row on the tensor cores of a CUDA device, as one fused kernel.

    Weights and hidden activations are float16, sums and biases float32; the activations stay in registers, so
    there is no array between the layers. The network is one stage of ``stage.py``, declared by :func:`steps`.
    ``evaluate`` only launches its kernel: it allocates nothing and reads nothing back, so it can be recorded in a
    ``wp.ScopedCapture`` graph and replayed, and repeated evaluations of the same inputs give the same bits. The
    kernel of an architecture, its sizes and its activation, is compiled when the first object of that
    architecture is constructed and shared by all later ones. Construction also places the weights on the device
    and reads back what was compiled, so it belongs before a recording.

    Where it applies: a CUDA device for which Warp compiles sm_80 or newer, see :meth:`is_available`. A warp
    keeps a layer of up to 256 units in its registers; a wider hidden layer has to stand between two layers of
    at most 256 units and is computed 64 units at a time, and the outputs are at most 256 wide.
    :class:`Float32MLP` takes the same arguments everywhere else.

    Range. A weight beyond the float16 range, whose largest finite value is 65504, is refused. Inputs and hidden
    activations are rounded to float16 as well: a row with an input, or with a hidden activation, that is NaN,
    infinite or 65520 or more in size gets NaN in every output, and the other rows are not affected. Inputs of
    that size have to be scaled before they are given.

    Accuracy and speed. Float16 carries 11 significant bits, so about three digits of the outputs hold with two
    or three hidden layers, and every further layer rounds once more. The measurements, on one NVIDIA GB10, are in
    "Networks on tensor cores" of docs/method.md with their workloads and how each was timed: against float64,
    against :class:`Float32MLP`, and against tuned float32 layer kernels, which it outran 20 and 31 times.
    """

    def __init__(self, layers, activation: str = "silu", *, device=None):
        """
        Args:
            layers: The layers in the order they are applied, each a pair of a weight of shape (outputs, inputs)
                and a bias of shape (outputs,) as NumPy arrays; they are copied.
            activation: The function between the layers, one of ``ACTIVATIONS``.
            device: Warp CUDA device of the arrays given to ``evaluate``; the default device if ``None``.

        Raises ``ValueError`` where the kernel does not apply, with the refusal of the stage for sizes that it
        does not take (layer ``'1'`` there is ``layers[1]``), and ``RuntimeError`` where its native code does not
        build or load.
        """
        layers, self.sizes = _checked_layers(layers)
        _checked_activation(activation)
        self.activation = activation
        self.device = device = wp.get_device(device)
        if not native.is_available(device):
            raise ValueError(
                f"TensorCoreMLP needs a CUDA device for which Warp compiles sm_{native.MINIMUM_ARCHITECTURE} or "
                f"newer, got {device}. Float32MLP runs on every device."
            )
        parameters = {}
        for index, (weight, bias) in enumerate(layers):
            parameters[f"{index}.weight"], parameters[f"{index}.bias"] = weight, bias
        try:
            label = f"{activation}_{len(layers)}"
            self._stage = Stage(steps(self.sizes, activation), parameters, device=device, label=label)
        except OverflowError as error:
            index = int(error.parameter.split(".")[0])
            raise ValueError(
                f"TensorCoreMLP holds the weight of layers[{index}] as float16, whose largest finite value is "
                f"{float(np.finfo(np.float16).max):g}; it has an entry of size {np.abs(layers[index][0]).max():g}. "
                f"Float32MLP evaluates such weights."
            ) from None

    @staticmethod
    def is_available(device=None) -> bool:
        """Whether the kernel can run on ``device``: a CUDA device for which Warp compiles sm_80 or newer."""
        return native.is_available(device)

    def evaluate(self, inputs: wp.array, outputs: wp.array) -> None:
        """Write the outputs of the rows of ``inputs`` to ``outputs``.

        Args:
            inputs: ``wp.float32`` array of shape (rows, inputs) on the device of this object, contiguous.
            outputs: ``wp.float32`` array of shape (rows, outputs) on the same device, sharing no memory with
                ``inputs``.
        """
        rows = _checked_rows(self.device, self.sizes, inputs, outputs)
        if rows > MAX_ROWS:
            raise ValueError(f"TensorCoreMLP evaluates at most {MAX_ROWS} rows at a time, got {rows}.")
        self._stage.bind(rows, inputs=inputs, outputs=outputs)
        self._stage.launch()


# --- Float32 -----------------------------------------------------------------------------------------------------


@wp.func
def _activate(x: float, activation: int):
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
    y[row, output] = _activate(total, activation)


class Float32MLP:
    """Evaluates a perceptron per row in single precision with one Warp kernel per layer, on the CPU or on CUDA.

    The function and the arguments are those of :class:`TensorCoreMLP`, of which this is the reference and the
    replacement where tensor cores are missing. It is written plainly, one thread per row and output, and is no
    tuned float32 implementation: "Networks on tensor cores" in docs/method.md gives the measured times of both
    and of a tiled float32 layout.

    The activations between the layers are kept in arrays of shape (rows, units) on the device. The first
    evaluation of a number of rows allocates them, and they are kept for every number of rows the object has
    evaluated: a later evaluation of such a number only launches, and a ``wp.ScopedCapture`` graph recorded with
    one number of rows stays valid when another is evaluated. An object that meets many numbers of rows holds a
    set of arrays for each. Repeated evaluations of the same inputs give the same bits.

    That first evaluation belongs before a recording, like the construction of :class:`TensorCoreMLP`. Memory
    that Warp allocates while a CUDA graph is recorded exists only once that graph has run, so an eager
    evaluation before the first replay would read and write memory that is not there; ``evaluate`` raises
    ``RuntimeError`` instead of allocating inside a recording on a CUDA device. A perceptron of one layer has no
    such arrays.
    """

    def __init__(self, layers, activation: str = "silu", *, device=None):
        """
        Args:
            layers: The layers in the order they are applied, each a pair of a weight of shape (outputs, inputs)
                and a bias of shape (outputs,) as NumPy arrays; they are copied.
            activation: The function between the layers, one of ``ACTIVATIONS``.
            device: Warp device of the arrays given to ``evaluate``; the default device if ``None``.
        """
        layers, self.sizes = _checked_layers(layers)
        self._activation = _checked_activation(activation)
        self.activation = activation
        self.device = device = wp.get_device(device)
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
            if len(self.sizes) > 2 and self.device.is_cuda and self.device.is_capturing:
                raise RuntimeError(
                    f"Float32MLP allocates the arrays of its hidden activations at the first evaluation of a "
                    f"number of rows, here {rows}, and memory allocated while a CUDA graph is recorded exists only "
                    f"once that graph has run. Evaluate {rows} rows once before the recording."
                )
            # Every entry is written by its layer before the next layer reads it.
            self._hidden[rows] = [
                wp.empty((rows, units), dtype=wp.float32, device=self.device) for units in self.sizes[1:-1]
            ]
        arrays = [inputs, *self._hidden[rows], outputs]
        for index, (weight, bias) in enumerate(self._layers):
            activation = self._activation if index < len(self._layers) - 1 else -1
            launch = [arrays[index], weight, bias, activation, arrays[index + 1]]
            wp.launch(_layer, (rows, self.sizes[index + 1]), launch, device=self.device)
