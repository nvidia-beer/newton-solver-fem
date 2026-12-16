# SPDX-License-Identifier: Apache-2.0
# Adapted from Ofir Ozeri's NeDO-Metal, https://github.com/eDeveloperOZ/NeDO-Metal
# at 6322482. The normalization and column reductions follow Apple MLX (MIT);
# see THIRD_PARTY_NOTICES.
"""MLX/Metal inference for the bundled 96-channel, single-block optimizer."""

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import warp as wp

from ....tensor_cores.stage import LAYER_NORM_EPSILON
from ..declaration import NetworkDeclaration
from ..weights import MIN_LOG_SCALE, NetworkWeights
from .network import SOFT_CLIP, TINY, check_buffers, fixed_mask, mesh_neighbours

_normalize = mx.fast.metal_kernel(
    name="newton_fem_normalize",
    input_names=["x", "skip", "weight", "bias", "eps"],
    output_names=["normalized", "residual"],
    source="""
    #pragma clang fp reassociate(off)
    uint row = thread_position_in_grid.x / 32;
    uint lane = thread_index_in_simdgroup;
    if (row >= x_shape[0]) return;

    // A lane takes eight consecutive columns, as in NeDO-Metal.
    uint channel4 = lane * 2, offset = row * 24 + channel4;
    float4 centered[2];
    float sum = 0;
    for (uint j = 0; j < 2; ++j) {
        half4 value = 0;
        if (lane < 12) {
            value = ((device const half4*)x)[offset+j];
            if (ADD) value += ((device const half4*)skip)[offset+j];
            if (SAVE) ((device half4*)residual)[offset+j] = value;
        }
        centered[j] = float4(value);
        for (uint k = 0; k < 4; ++k) sum += centered[j][k];
    }
    float mean = simd_sum(sum) / 96.f;
    float squares = 0;
    for (uint j = 0; j < 2; ++j) {
        centered[j] -= mean;
        for (uint k = 0; k < 4; ++k)
            squares = fma(centered[j][k], centered[j][k], squares);
    }
    float inv = precise::rsqrt(simd_sum(lane < 12 ? squares : 0.f) / 96.f + eps[0]);
    if (lane < 12) {
        for (uint j = 0; j < 2; ++j) {
            half4 w = ((device const half4*)weight)[channel4+j];
            half4 b = ((device const half4*)bias)[channel4+j];
            ((device half4*)normalized)[offset+j] = fma(half4(centered[j]*inv), w, b);
        }
    }
    """,
)

_neighbour_mean = mx.fast.metal_kernel(
    name="newton_fem_neighbour_mean",
    input_names=["x", "sources", "offsets"],
    output_names=["mean"],
    source="""
    uint i = thread_position_in_grid.x, row = i / 24, channel = i % 24;
    if (row >= x_shape[0]) return;
    int begin = offsets[row], end = offsets[row+1];
    float4 sum = 0;
    for (int k = begin; k < end; ++k)
        sum += float4(((device const half4*)x)[sources[k] * 24 + channel]);
    ((device half4*)mean)[i] = half4(sum / float(end - begin));
    """,
)

_pool_rows = mx.fast.metal_kernel(
    name="newton_fem_pool_rows",
    input_names=["x"],
    output_names=["partial"],
    source="""
    #pragma clang fp reassociate(off)
    uint i = thread_position_in_grid.x, start = i / 24, channel = i % 24;
    float4 sum = 0;
    for (uint row = start; row < x_shape[0]; row += 1024)
        sum += float4(((device const half4*)x)[row * 24 + channel]);
    ((device float4*)partial)[i] = sum;
    """,
)

_pool_blocks = mx.fast.metal_kernel(
    name="newton_fem_pool_blocks",
    input_names=["partial"],
    output_names=["sums"],
    source="""
    uint lane = thread_index_in_simdgroup, i = thread_position_in_grid.x / 32;
    uint channel = i % 96, block = i / 96;
    float sum = simd_sum(partial[(block * 32 + lane) * 96 + channel]);
    if (lane == 0) sums[i] = sum;
    """,
)


def check_weights(weights: NetworkWeights) -> None:
    """Require the specific architecture that the Metal kernels specialize."""
    expected = NetworkDeclaration.bundled()
    if (weights.declaration.stages, weights.declaration.units) != (expected.stages, expected.units):
        raise ValueError("Metal inference needs the bundled network architecture (width 96, depth 1).")
    if any(np.abs(array).max() > np.finfo(np.float16).max for array in weights.arrays.values()):
        raise ValueError("Metal inference cannot represent these network weights in float16.")


def _pool(hidden):
    if len(hidden) < 8192:
        return mx.mean(hidden.astype(mx.float32), axis=0)
    partial = _pool_rows(
        inputs=[hidden],
        grid=(1024 * 24, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(1024, 96)],
        output_dtypes=[mx.float32],
    )[0]
    sums = _pool_blocks(
        inputs=[partial],
        grid=(32 * 96 * 32, 1, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(32, 96)],
        output_dtypes=[mx.float32],
    )[0]
    return mx.sum(sums, axis=0) / len(hidden)


class MetalNetwork:
    """Evaluate the same network on device arrays or on bound Warp buffers."""

    def __init__(self, weights: NetworkWeights, edges: np.ndarray, fixed: np.ndarray, *, device):
        check_weights(weights)
        self.device = wp.get_device(device)
        if not self.device.is_cpu or not mx.metal.is_available():
            raise ValueError("Metal inference needs CPU Warp physics and an available Apple Metal GPU.")
        fixed = fixed_mask(fixed)
        self.vertex_count = len(fixed)
        sources, offsets = mesh_neighbours(edges, self.vertex_count)
        self._free_components = max(1, 3 * int(np.count_nonzero(~fixed)))
        # A cut replaces the network. Reuse the default GPU stream across topologies.
        with mx.stream(mx.gpu):
            self._fixed = mx.array(fixed[:, None])
            self._graph = [mx.array(sources), mx.array(offsets)]
            self._eps = mx.array([LAYER_NORM_EPSILON], dtype=mx.float32)
            self._params = {
                name: mx.array(value.T.copy() if value.ndim == 2 else value, dtype=mx.float16)
                for name, value in weights.arrays.items()
            }
            mx.eval(self._fixed, *self._graph, self._eps, *self._params.values())
        self._buffers = None

    def _linear(self, x, name):
        return mx.addmm(self._params[f"{name}.bias"], x, self._params[f"{name}.weight"])

    def _perceptron(self, x, name):
        return self._linear(nn.silu(self._linear(x, f"{name}.0")), f"{name}.2")

    def _norm(self, x, name, skip=None, save=False):
        result, residual = _normalize(
            inputs=[
                x,
                x if skip is None else skip,
                self._params[f"{name}.weight"],
                self._params[f"{name}.bias"],
                self._eps,
            ],
            template=[("ADD", skip is not None), ("SAVE", save)],
            grid=(len(x) * 32, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[x.shape, x.shape if save else (1,)],
            output_dtypes=[mx.float16, mx.float16],
        )
        return (result, residual) if save else result

    def evaluate_mlx(self, gradient, last_gradient, last_update, log_scale):
        """Return the update and log scale on the caller's MLX stream, without a host transfer."""
        raw = mx.where(self._fixed, 0.0, gradient)
        # Scaling by the peak avoids squaring large gradients on a GPU without FP64.
        peak = mx.max(mx.abs(raw))
        scaled = raw / mx.where(peak == 0.0, 1.0, peak)
        rms = peak * mx.sqrt(mx.sum(mx.square(scaled)) / self._free_components)
        rms = mx.where(mx.isinf(peak), peak, mx.maximum(rms, TINY))
        scale = mx.maximum(mx.exp(log_scale), TINY)
        channels = [raw / rms, mx.where(self._fixed, 0.0, last_gradient) / rms]
        channels += [mx.where(self._fixed, 0.0, last_update) / scale]
        features = SOFT_CLIP * mx.tanh(mx.concatenate(channels, axis=1) / SOFT_CLIP)
        features = mx.where(self._fixed, 0.0, features)

        x = self._perceptron(features.astype(mx.float16), "input_encoder")
        neighbours = _neighbour_mean(
            inputs=[self._norm(x, "blocks.0.norm1"), *self._graph],
            grid=(len(x) * 24, 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[x.shape],
            output_dtypes=[mx.float16],
        )[0]
        normed, residual = self._norm(self._linear(neighbours, "blocks.0.projection"), "blocks.0.norm2", x, save=True)
        mlp = self._linear(nn.gelu(self._linear(normed, "blocks.0.mlp.0")), "blocks.0.mlp.2")
        hidden = self._norm(mlp, "output_norm", residual)

        control = self._perceptron(_pool(hidden)[None, :].astype(mx.float16), "scale_head")[0].astype(mx.float32)
        new_scale = mx.maximum(log_scale + 2.0 * mx.tanh(0.5 * control) - 1.0, MIN_LOG_SCALE)
        direction = mx.tanh(self._perceptron(hidden, "direction_head").astype(mx.float32))
        return mx.where(self._fixed, 0.0, mx.exp(new_scale) * direction), new_scale

    def bind(self, *, gradient, last_gradient, last_update, log_scale, update, new_log_scale) -> None:
        check_buffers(
            self.device, self.vertex_count, gradient, last_gradient, last_update, log_scale, update, new_log_scale
        )
        self._buffers = (gradient, last_gradient, last_update, log_scale), (update, new_log_scale)

    def evaluate(self) -> None:
        """Evaluate the bound Warp buffers for a CPU physics iteration."""
        if self._buffers is None:
            raise RuntimeError("The network has no buffers yet; call bind before evaluate.")
        inputs, outputs = self._buffers
        with mx.stream(mx.gpu):
            results = self.evaluate_mlx(*(mx.array(array.numpy()) for array in inputs))
            mx.eval(*results)
        # MLX must finish before Warp uses the update for its next CPU physics iteration.
        for target, result in zip(outputs, results, strict=True):
            target.assign(np.asarray(result))
