# SPDX-License-Identifier: Apache-2.0
"""Persistent material cutting, contact and holds for sparse affine FEM."""

from .contact import CutSurfaceContact
from .debug import CutConnectivityDebug
from .embedded_plane_contact import EmbeddedPlaneContact
from .holds import MaterialHolds
from .model import CutModel
from .plane_contact import PlaneContact
from .tetrahedral_cut import LinearTetCut
from .tunnel import TetrahedralTunnelGuide
from .volume_guard import CutVolumeGuard

__all__ = [
    "CutSurfaceContact",
    "CutModel",
    "CutVolumeGuard",
    "MaterialHolds",
    "PlaneContact",
    "EmbeddedPlaneContact",
    "LinearTetCut",
    "TetrahedralTunnelGuide",
    "CutConnectivityDebug",
]
