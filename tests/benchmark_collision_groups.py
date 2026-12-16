# SPDX-License-Identifier: Apache-2.0
"""Compare grouped and ungrouped detection on identical live Baymax cut snapshots.

Run with uv run --locked python tests/benchmark_collision_groups.py. The 301-frame
prefix retains the video scenario's six incisions, full mesh, radii and solver
budgets. Timing covers detection alone, including refits, in captured CUDA graphs.
Construction is reported separately. No rendering or profiler runs in the timed region.
"""

import argparse
import json
import runpy
import time
from pathlib import Path
from unittest import mock

import numpy as np
import warp as wp
from newton.viewer import ViewerNull

from newton_solver_fem._src.solvers.neural_soft_optimizer.contact import detection
from newton_solver_fem.examples.example_soft_baymax_neural import Example

ROOT = Path(__file__).resolve().parents[1]


def compare(original, repeats):
    """Check both complete row sets before timing the same positions and budgets."""
    surface, device = original.surface, original.device
    positions = wp.clone(original.reference)
    options = dict(
        vt_capacity=original.vt_capacity,
        ee_capacity=original.ee_capacity,
        pair_capacity=original.pair_capacity,
        bvh_constructor=original.bvh_constructor,
    )
    build = wp.Bvh

    def ungrouped_bvh(*args, **kwargs):
        kwargs.pop("groups", None)
        return build(*args, **kwargs)

    detectors, construction_ms, graphs = [], [], []
    for grouped in (False, True):
        wp.synchronize_device(device)
        start = time.perf_counter()
        if grouped:
            detector = detection.SurfaceContactDetector(surface, original.query_radius, **options)
        else:
            # Reproduce the previous construction and row order. This is local
            # to the benchmark; runtime always uses connected components.
            with (
                mock.patch.object(detection, "vertex_groups", return_value=np.zeros(surface.vertex_count, np.int32)),
                mock.patch.object(wp, "Bvh", side_effect=ungrouped_bvh),
            ):
                detector = detection.SurfaceContactDetector(surface, original.query_radius, **options)
        wp.synchronize_device(device)
        construction_ms.append(1000 * (time.perf_counter() - start))
        detector.detect(positions)
        detectors.append(detector)
        with wp.ScopedCapture(device=device) as capture:
            for _ in range(10):
                detector.detect(positions)
        graphs.append(capture.graph)

    reference, grouped = detectors
    for kind in ("vt", "ee"):
        counts = getattr(reference, kind + "_count").numpy()
        np.testing.assert_array_equal(counts, getattr(grouped, kind + "_count").numpy())
        active = np.arange(getattr(reference, kind + "_capacity"))[None, :] < counts[:, None]
        np.testing.assert_array_equal(
            getattr(reference, kind + "_pairs").numpy()[active], getattr(grouped, kind + "_pairs").numpy()[active]
        )
    for name in ("overflow", "pair_count", "list_overflow"):
        np.testing.assert_array_equal(getattr(reference, name).numpy(), getattr(grouped, name).numpy())

    for graph in graphs:
        wp.capture_launch(graph)
    times = [[], []]
    for repeat in range(repeats):
        for which in (0, 1) if repeat % 2 == 0 else (1, 0):
            wp.synchronize_device(device)
            start = time.perf_counter()
            wp.capture_launch(graphs[which])
            wp.synchronize_device(device)
            times[which].append(100 * (time.perf_counter() - start))
    medians = [float(np.median(values)) for values in times]
    return {
        "vertices": surface.vertex_count,
        "faces": len(surface.faces),
        "edges": len(surface.edges),
        "query_radius": original.query_radius,
        **options,
        "pairs": int(reference.pair_count.numpy()[0]),
        "rows_identical": True,
        "construction_ms": dict(zip(("ungrouped", "grouped"), construction_ms, strict=True)),
        "median_detection_ms": dict(zip(("ungrouped", "grouped"), medians, strict=True)),
        "speedup": medians[0] / medians[1],
        "samples_ms": dict(zip(("ungrouped", "grouped"), times, strict=True)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--output", type=Path, default=ROOT / "nsys/results/collision_groups/benchmark.json")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    wp.init()
    if not wp.get_device(args.device).is_cuda:
        parser.error("This benchmark requires CUDA graph capture")
    before_frame = runpy.run_path(str(ROOT / "tools/video_scenarios.py"))["before_frame"]
    viewer = ViewerNull()
    samples = []
    try:
        example = Example(viewer, Example.create_parser().parse_args(["--device", args.device]))
        for frame in range(301):
            before_frame("soft_baymax_neural", example, frame)
            example.step()
            if frame in (0, 150, 300):
                sample = {"frame": frame, **compare(example.solver.contact.detector, args.repeats)}
                samples.append(sample)
                print(json.dumps(sample), flush=True)
        example.test_final()
    finally:
        viewer.close()
    report = {
        "device": str(wp.get_device(args.device)),
        "gpu": wp.get_device(args.device).name,
        "warp": wp.__version__,
        "scope": "Interleaved synchronized detection, ten calls per graph; construction separate; no rendering.",
        "samples": samples,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
