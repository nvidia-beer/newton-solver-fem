# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""CPU perceptrons and the shared neural network stage vocabulary."""

from . import stage
from .mlp import Float32MLP, TensorCoreMLP

is_available = TensorCoreMLP.is_available

__all__ = ["Float32MLP", "TensorCoreMLP", "is_available", "stage"]
