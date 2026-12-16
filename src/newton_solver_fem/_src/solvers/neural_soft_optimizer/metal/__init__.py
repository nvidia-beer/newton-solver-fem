# SPDX-License-Identifier: Apache-2.0
"""Opt-in Apple GPU physics. Import MLX only when constructing the backend."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ....cutting import EmbeddedPlaneContact, MaterialHolds


@dataclass(frozen=True)
class MetalPhysics:
    """Advance an embedded self-contact model on Metal, including optional floor and grip springs.

    The solver advances the targets of ``holds`` once per step. Do not also call
    ``holds.advance_targets`` from the simulation loop.
    """

    floor: "EmbeddedPlaneContact | None" = None
    holds: "MaterialHolds | None" = None
