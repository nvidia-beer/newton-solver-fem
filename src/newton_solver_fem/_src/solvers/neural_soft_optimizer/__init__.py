# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Neural soft optimizer: a learned descent on the incremental potential of tetrahedral solids."""

from .declaration import NetworkDeclaration
from .embedded_surface import EmbeddedContactSurface
from .energy import IncrementalPotential, area_lumped_stiffness
from .solver import SelfContact, SolverNeuralSoftOptimizer
from .weights import NetworkWeights, load_weights, save_weights

# Names of the training module, which the solver does not need; they are loaded on first use.
TRAINING_NAMES = ("SceneDistribution", "Trainer", "TrainingConfig", "tetrahedral_block")

__all__ = [
    "EmbeddedContactSurface",
    "IncrementalPotential",
    "NetworkDeclaration",
    "NetworkWeights",
    "SceneDistribution",
    "SelfContact",
    "SolverNeuralSoftOptimizer",
    "Trainer",
    "TrainingConfig",
    "area_lumped_stiffness",
    "load_weights",
    "save_weights",
    "tetrahedral_block",
]


def __getattr__(name: str):
    if name in TRAINING_NAMES:
        from . import training  # noqa: PLC0415, see TRAINING_NAMES

        return getattr(training, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
