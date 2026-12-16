# SPDX-License-Identifier: Apache-2.0
"""Sparse differentiable FEM and material cutting for Newton."""

from ._src.cutting import (
    CutConnectivityDebug,
    CutModel,
    CutSurfaceContact,
    CutVolumeGuard,
    EmbeddedPlaneContact,
    LinearTetCut,
    MaterialHolds,
    PlaneContact,
    TetrahedralTunnelGuide,
)
from ._src.geometry import (
    HexMesh,
    Mesh,
    MeshRegion,
    RegionMesh,
    boundary_faces,
    hex_quadrature,
    list_mesh_regions,
    load_mesh,
    load_mesh_regions,
)
from ._src.geometry.assets import detect_asset_type, load_asset, load_hex_assembly
from ._src.solvers import (
    FEMBuilder,
    IncrementalPotential,
    LinearFEMData,
    NetworkDeclaration,
    NetworkWeights,
    SelfContact,
    SolverFEM,
    SolverLinearFEM,
    SolverNeuralSoftOptimizer,
    area_lumped_stiffness,
    load_weights,
    save_weights,
)
from ._src.solvers import neural_soft_optimizer as _neural_soft_optimizer
from ._src.solvers.neural_soft_optimizer import EmbeddedContactSurface
from ._src.solvers.neural_soft_optimizer.metal import MetalPhysics
from ._src.tensor_cores import Float32MLP, TensorCoreMLP

__all__ = [
    "HexMesh",
    "Mesh",
    "load_mesh",
    "MeshRegion",
    "RegionMesh",
    "list_mesh_regions",
    "load_mesh_regions",
    "boundary_faces",
    "hex_quadrature",
    "SolverFEM",
    "FEMBuilder",
    "LinearFEMData",
    "SolverLinearFEM",
    "detect_asset_type",
    "load_asset",
    "load_hex_assembly",
    "CutSurfaceContact",
    "CutModel",
    "CutVolumeGuard",
    "MaterialHolds",
    "PlaneContact",
    "EmbeddedPlaneContact",
    "LinearTetCut",
    "TetrahedralTunnelGuide",
    "CutConnectivityDebug",
    "SolverNeuralSoftOptimizer",
    "MetalPhysics",
    "SelfContact",
    "EmbeddedContactSurface",
    "IncrementalPotential",
    "area_lumped_stiffness",
    "NetworkDeclaration",
    "NetworkWeights",
    "load_weights",
    "save_weights",
    "Trainer",
    "TrainingConfig",
    "SceneDistribution",
    "tetrahedral_block",
    "TensorCoreMLP",
    "Float32MLP",
]


def __getattr__(name: str):
    # The training names of the neural soft optimizer are loaded on first use.
    if name in _neural_soft_optimizer.TRAINING_NAMES:
        return getattr(_neural_soft_optimizer, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
