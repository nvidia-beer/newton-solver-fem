# SPDX-License-Identifier: Apache-2.0
"""Time live Metal Baymax physics through the six video cuts, without rendering.

uv run --locked --extra examples --extra metal python -m tests.benchmark_metal --compare
"""

import argparse
import hashlib
from collections import Counter, defaultdict
from contextlib import ExitStack
from time import perf_counter
from unittest.mock import patch

import numpy as np
import warp as wp
from newton.viewer import ViewerNull

from newton_solver_fem._src.solvers.neural_soft_optimizer.contact import parallel
from newton_solver_fem._src.solvers.neural_soft_optimizer.contact.detection import SurfaceContactDetector
from newton_solver_fem._src.solvers.neural_soft_optimizer.contact.self_contact import SelfContactPenalty
from newton_solver_fem._src.solvers.neural_soft_optimizer.contact.truncation import DivideAndTruncate
from newton_solver_fem.examples.example_soft_baymax_neural import Example
from tools.video_scenarios import before_frame, cut_strokes

SCENE = "soft_baymax_neural"


def _report(label, frames):
    times = np.array([frame["step"] for frame in frames])
    parts = ("detect", "project", "penalty", "network") if "network" in frames[0] else ()
    means = " ".join(f"{key}={np.mean([frame[key] for frame in frames]):.2f}" for key in parts)
    print(
        f"{label}: {len(times)} frames, ms: mean={times.mean():.2f} median={np.median(times):.2f} "
        f"p95={np.percentile(times, 95):.2f} {means}",
        flush=True,
    )
    return times.mean()


def _audit_contacts(stats):
    """Compare the two detectors at the same proxy positions, independently of trajectory drift."""
    from newton_solver_fem._src.solvers.neural_soft_optimizer.metal.detection import MetalDetector

    detect = MetalDetector.detect
    reference = None

    def audited(backend, points):
        nonlocal reference
        pairs = detect(backend, points)
        d = backend.detector
        if reference is None or reference.surface is not d.surface:
            reference = SurfaceContactDetector(
                d.surface,
                d.query_radius,
                vt_capacity=d.vt_capacity,
                ee_capacity=d.ee_capacity,
                pair_capacity=d.pair_capacity,
                parallel_cpu=True,
            )
        reference.detect(wp.array(np.asarray(points), dtype=wp.vec3, device="cpu"))
        count = int(reference.pair_count.numpy()[0])
        if reference.overflow.numpy().any() or not np.array_equal(np.asarray(pairs), reference.pairs.numpy()[:count]):
            raise RuntimeError(f"GPU and Warp contacts differ at detection {stats['queries'] + 1}.")
        stats["queries"] += 1
        stats["pairs"] += count
        return pairs

    return patch.object(MetalDetector, "detect", audited)


def _run(workers, *, metal_physics=False, audit=False):
    from newton_solver_fem._src.solvers.neural_soft_optimizer.inference.metal_network import MetalNetwork

    digest = hashlib.sha256()
    stats = Counter()
    stages = defaultdict(list)
    min_j = np.inf
    elapsed = Counter()
    strokes = cut_strokes(SCENE)
    arguments = ["--network", "metal", "--device", "cpu", "--viewer", "null"]
    if metal_physics:
        arguments.append("--metal-physics")
    args = Example.create_parser().parse_args(arguments)

    def measure(cls, method, key):
        original = getattr(cls, method)

        def timed(obj, *args, **kwargs):
            start = perf_counter()
            result = original(obj, *args, **kwargs)
            elapsed[key] += 1000 * (perf_counter() - start)
            if key == "detect":
                start = perf_counter()
                count = int(obj.pair_count.numpy()[0])
                if count > obj.pair_capacity or obj.overflow.numpy().any():
                    raise RuntimeError("Cannot verify a detection with an incomplete pair list or dropped pairs.")
                digest.update(obj.pair_count.numpy().data)
                digest.update(obj.pairs.numpy()[:count].data)
                elapsed["verify"] += 1000 * (perf_counter() - start)
            return result

        return patch.object(cls, method, timed)

    print("Metal physics" if metal_physics else f"CPU worker limit: {workers}", flush=True)
    with ExitStack() as stack:
        if audit:
            stack.enter_context(_audit_contacts(stats))
        elif not metal_physics:
            stack.enter_context(patch.object(parallel, "WORKERS", workers))
            stack.enter_context(measure(SurfaceContactDetector, "detect", "detect"))
            stack.enter_context(measure(DivideAndTruncate, "project", "project"))
            stack.enter_context(measure(SelfContactPenalty, "add_gradient", "penalty"))
            stack.enter_context(measure(MetalNetwork, "evaluate", "network"))
        viewer = ViewerNull()
        stack.callback(viewer.close)
        example = Example(viewer, args)
        for frame in range(270):
            if frame in strokes:
                start = perf_counter()
                before_frame(SCENE, example, frame)
                if not audit:
                    print(f"Cut and rebuild: {1000 * (perf_counter() - start):.1f} ms")
            elapsed = Counter()
            start = perf_counter()
            example.step()
            elapsed["step"] = 1000 * (perf_counter() - start) - elapsed["verify"]
            if frame >= 4:
                stages[example.cut_revision].append(elapsed)
            q, qd = example.state_0.particle_q.numpy(), example.state_0.particle_qd.numpy()
            digest.update(q.data)
            digest.update(qd.data)
            if metal_physics:
                # MLX dispatch is lazy: time only complete steps and sample contacts at frame boundaries.
                detector = example.solver.contact.detector
                digest.update(detector.pair_count.numpy().data)
                digest.update(detector.pairs.numpy()[: int(detector.pair_count.numpy()[0])].data)
            # Check the signed volume ratio of every active fragment outside the timed interval.
            active = slice(example.fragment_count)
            corners = q[example.model.tet_indices.numpy()[active]].astype(np.float64)
            edges = (corners[:, 1:] - corners[:, :1]).transpose(0, 2, 1)
            j = np.linalg.det(edges @ example.model.tet_poses.numpy()[active])
            if not (np.isfinite(q).all() and np.isfinite(qd).all() and np.isfinite(j).all() and j.min() > 0):
                raise RuntimeError(f"Non-finite state or inverted fragment at frame {frame}.")
            min_j = min(min_j, j.min())
        example.test_final()
        if example.cut_revision != len(strokes):
            raise RuntimeError("The full sequence of cuts did not run.")
    if audit:
        print(
            f"Matched {stats['pairs']:,} ordered pairs across {stats['queries']} detections; minimum det(F)={min_j:.6g}"
        )
        return
    for revision, frames in stages.items():
        _report(f"After {revision} cuts", frames)
    mean = _report("Overall", [frame for frames in stages.values() for frame in frames])
    print(f"Minimum det(F): {min_j:.6g}; state and contact SHA-256: {digest.hexdigest()}")
    return mean, digest.digest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compare", action="store_true", help="Run serial contact first and require matching hashes.")
    mode.add_argument("--metal-physics", action="store_true", help="Time the experimental GPU step end to end.")
    mode.add_argument(
        "--audit-contacts", action="store_true", help="Check every GPU detection against Warp without timing."
    )
    args = parser.parse_args()
    if args.audit_contacts:
        _run(parallel.WORKERS, metal_physics=True, audit=True)
        return
    if args.compare:
        baseline, reference = _run(1)
    mean, digest = _run(parallel.WORKERS, metal_physics=args.metal_physics)
    if args.compare:
        if digest != reference:
            raise RuntimeError("Serial and threaded states or ordered contact pairs differ.")
        print(f"Matching states and contacts; physics speedup: {baseline / mean:.2f}x")


if __name__ == "__main__":
    main()
