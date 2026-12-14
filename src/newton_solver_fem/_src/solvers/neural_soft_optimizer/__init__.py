# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Neural soft optimizer: a learned descent on the incremental potential of tetrahedral solids.

The solver is here, with what it shares with the trainer: the energy, the network's declaration and the weights with
their file format. ``inference`` holds the network as Warp kernels, in float32 and for tensor cores. ``training``
holds the trainer; its torch module is the one file that needs PyTorch, and it reads the neighbour lists and two
constants of ``inference``. ``contact`` holds the self-contact: surface, detection and penalty, which the solver and
the trainer use, and the truncation after Divide and Truncate, which the solver uses.
"""

from .contact.embedded_surface import EmbeddedContactSurface
from .declaration import NetworkDeclaration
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
        from .training import training  # noqa: PLC0415, see TRAINING_NAMES

        return getattr(training, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
