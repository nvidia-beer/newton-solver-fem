# SPDX-License-Identifier: Apache-2.0
"""Self-contained sparse FEM solvers for Newton."""

from .fem import FEMBuilder, LinearFEMData, SolverFEM, SolverLinearFEM
from .neural_soft_optimizer import (
    IncrementalPotential,
    NetworkDeclaration,
    NetworkWeights,
    SelfContact,
    SolverNeuralSoftOptimizer,
    area_lumped_stiffness,
    load_weights,
    save_weights,
)

__all__ = [
    "FEMBuilder",
    "IncrementalPotential",
    "LinearFEMData",
    "NetworkDeclaration",
    "NetworkWeights",
    "SelfContact",
    "SolverFEM",
    "SolverLinearFEM",
    "SolverNeuralSoftOptimizer",
    "area_lumped_stiffness",
    "load_weights",
    "save_weights",
]
