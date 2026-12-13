# SPDX-License-Identifier: Apache-2.0
"""Original pad metadata loads without rewriting third-party USD assets."""

import json
import unittest
from types import SimpleNamespace

import numpy as np

from newton_solver_fem._src.geometry.regions import _catalog, _ids, _region_attribute


def prim(attributes):
    return SimpleNamespace(
        GetAttribute=lambda name: SimpleNamespace(Get=lambda: attributes.get(name)), GetPath=lambda: "/Pad"
    )


class TestRegionNamespace(unittest.TestCase):
    def test_original_manifest_and_identifiers_are_supported(self):
        manifest = [
            {
                "id": 0,
                "name": "pad",
                "prim_path": "/Pad",
                "color_srgb": [255, 0, 0],
                "tetrahedron_count": 1,
                "vertex_count": 4,
            }
        ]
        root = prim({"suturebot:regionManifest": json.dumps(manifest)})
        stage = SimpleNamespace(GetDefaultPrim=lambda: root, GetPrimAtPath=lambda path: root)
        self.assertEqual(_catalog(stage)[0].tetrahedron_count, 1)
        source = prim({"suturebot:globalVertexIndices": [1, 3, 5], "suturebot:boundaryIsCutInterface": [0, 1]})
        np.testing.assert_array_equal(_ids(source, "fem:globalVertexIndices", 3), [1, 3, 5])
        self.assertEqual(_region_attribute(source, "fem:boundaryIsCutInterface"), [0, 1])

    def test_native_fem_metadata_takes_precedence(self):
        source = prim({"fem:globalVertexIndices": [2, 4], "suturebot:globalVertexIndices": [1, 3]})
        np.testing.assert_array_equal(_ids(source, "fem:globalVertexIndices", 2), [2, 4])


if __name__ == "__main__":
    unittest.main()
