# SPDX-License-Identifier: Apache-2.0
"""Shared Newton viewer options for the CPU/Metal examples."""

import argparse

import newton.examples


def create_viewer_parser():
    """Restrict Warp to the CPU before Newton initializes the device and viewer."""
    parser = argparse.ArgumentParser(
        parents=[newton.examples.create_parser()],
        add_help=False,
        conflict_handler="resolve",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--device", choices=("cpu",), default="cpu", help="Warp device. Metal uses CPU Warp arrays.")
    parser.add_argument("--viewer", choices=("gl", "usd", "rerun", "null", "viser"), default="gl", help="Viewer.")
    return parser
