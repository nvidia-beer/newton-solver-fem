# SPDX-FileCopyrightText: Copyright (c) 2026 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
"""Network declarations validate stage arguments before inference or training."""

import unittest

from newton_solver_fem import NetworkDeclaration


class TestStageArguments(unittest.TestCase):
    def test_missing_and_extra_step_arguments_are_rejected_by_name(self):
        for step in (
            ("input",),
            ("input", 9, 3),
            ("neighbour_mean", 0),
            ("linear",),
            ("linear", "a", "b"),
            ("silu", 0.2),
            ("gelu", 1),
            ("relu", 0),
            ("tanh", 0),
            ("keep", 3),
            ("layer_norm", "n", 1.0e-3),
            ("add", 0, 1),
            ("store",),
            ("store", 0, 1),
            ("pool", 0),
            ("output",),
            ("output", 3, 4),
        ):
            with self.subTest(step=step), self.assertRaisesRegex(ValueError, f"has no step .*'{step[0]}'"):
                NetworkDeclaration([[step]], {})

    def test_column_counts_must_be_integers(self):
        for step in (("input", 9.0), ("input", True), ("neighbour_mean", 0, 32.0), ("output", 2.5), ("output", "3")):
            with self.subTest(step=step), self.assertRaisesRegex(ValueError, "whole numbers"):
                NetworkDeclaration([[step]], {})


if __name__ == "__main__":
    unittest.main()
