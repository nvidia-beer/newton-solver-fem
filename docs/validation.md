# Numerical validation

## Package validation (2026-11-10)

The retained package passed fresh CPU and CUDA suites. All 12 core FEM source
files remained byte-identical through the package cleanup. The
[package validation report](validation/package-20261110.json) records the
commands, results and archive checks.

| Suite | Result | Wall time |
| --- | --- | ---: |
| CPU | 149 tests discovered; 136 passed and 13 CUDA-only checks skipped | 185.959 s |
| CUDA | All 149 tests passed | 8.399 s |

All three complete demonstration recipes passed their checks:

| Example | Workload and result |
| --- | --- |
| `linear_fem` | 240 frames of the Tet4/Hex8 showcase |
| `linear_fem_baymax_cut` of that package, the Baymax cutting with `SolverFEM` | 540 frames; six accepted cuts and ten material components |
| `diffsim_bear` | One Adam update over 300 training frames, followed by 240 newly simulated inference frames; objective 227.4442749 → 197.6306458 |

The wheel contains 82 entries and is 852,200 bytes; its contents match the
retained package scope. The source archive also builds successfully and is
817,637 bytes. The rebuilt Docker image passed an isolated two-frame CUDA
`linear_fem --test` run with no network or source-directory mounts; only a
disposable Warp cache was mounted. Test and recipe wall times include setup and are not live-FPS
measurements. The older numerical and performance evidence below remains
separate from these fresh package checks.

## One declaration of the optimizer network (2026-12-13)

The FP32 kernels and the tensor-core kernels read the layers of the network
from one declaration
([A variant of the network](method.md#a-variant-of-the-network)); before, each
was written out for the bundled family. Checked on an NVIDIA GB10 with Warp
1.20.0 and Newton 1.8.0; the kernels of before and the new ones ran in a
process each wherever bits are compared. Other jobs shared the machine; what
they did while times were taken is said there.

- The same bits as before. The FP32 kernels on `cuda:0` and on the CPU, 48
  output arrays each: the bundled weights and five drawn sets of widths 16 to
  128 and depths 1 to 3, on the network inputs of the falling, the landing,
  the resting and a twice cut Baymax (8,965 and 9,925 vertices). The
  tensor-core kernels on 16 arrays: the bundled weights and a drawn set of
  width 96 on those inputs. `soft_baymax_neural` over 300 frames, positions
  and velocities after every 60th frame, with and without self-contact;
  two runs of the kernels of before gave equal bits there as well.
- The time of a whole evaluation on the Baymax, before against now, by the
  smallest of 15 samples of 200 evaluations: the two alternated in one
  process, measured once with the kernels of before built first and once with
  the new ones built first. No other job used the GPU during the FP32 runs
  and the first of the two tensor-core runs; jobs of others used the CPU
  throughout. FP32 on `cuda:0`, mean of the two orders: 856.7 against
  826.4 µs (8,965 vertices) and 931.9 against 915.0 µs (9,925); which of the
  two is built first moves a time by up to 11 %, more than the two differ.
  Tensor cores: 65.2 against 64.7 µs and 90.2 against 88.8 µs in the first
  order, 69.2 against 67.2 µs and 95.0 against 93.4 µs in the second. FP32 on
  the CPU, 107 and 117 ms: in eight pairs of two measurements the new kernels
  were between 0.17 % faster and 0.41 % slower, while the time of the kernels
  of before moved by 0.43 % between the runs.
- The second network, `tools/network_variant.py`, with drawn and untrained
  weights: `soft_baymax_neural --weights` stepped 120 frames across two
  scripted cuts (8,965, then 9,097 and 9,544 active vertices) on the
  tensor-core kernels and on the FP32 kernels with finite positions. The
  positions of the two runs differed by at most 1.6 µm in a coordinate after
  the first frame, 45 µm after the third and 0.08 m after 120: untrained
  weights do not converge, so the run shows that a variant steps and is cut,
  not that it optimizes.

## Neural soft optimizer against SolverFEM (2026-12-10)

`tests/benchmark_neural_soft_optimizer.py` steps a drop of the uncut Baymax
from 0.2 m (8,965 vertices, 38,730 tetrahedra, 180 frames of
1/60 s) with both solvers on an NVIDIA GB10 with Warp 1.17.0 and Newton 1.7.0;
no other job used the GPU. The network runs as Warp kernels on tensor cores
(FP16). The weights are the bundled ones, SHA-256 `ca530fbcb289…`.

- The reference is explicit symplectic Euler with 1600 substeps per frame; it
  differs from the run with 800 substeps by 0.0076 mm in the mean.
- The error of a run is the RMS distance of its vertices to the reference, as
  the mean over the frames.
- The time is the mean wall time of one frame of physics as a captured graph
  with a device synchronization; the best of three runs.
- `SolverFEM` refreshes its tangent once per frame and leaves its iterations
  early, as `soft_baymax_cg` runs it. It becomes more accurate with more substeps:
  172 / 97 / 45.4 / 26.5 / 16.7 / 9.94 / 5.47 / 2.87 mm in 1.61 / 2.00 / 2.55 /
  3.10 / 4.19 / 6.38 / 10.68 / 19.26 ms at 1 / 2 / 4 / 8 / 16 / 32 / 64 / 128
  substeps.
- The comparison is at equal error: the time of `SolverFEM` is interpolated
  between the two rows that bracket the error of the neural row, linearly in
  the logarithms.

Neural rows without truncation (`prevent_inversion=False`, no self-contact),
which is the only mode that solves the model of the reference:

| Substeps × iterations | Error [mm] | Time [ms] | SolverFEM at that error [ms] | Ratio |
| --- | ---: | ---: | ---: | ---: |
| 1 × 10 | 30.2 | 0.84 | 2.95 | 3.50 |
| 2 × 5 | 17.6 | 0.95 | 4.05 | 4.27 |
| 4 × 5 | 14.3 | 1.88 | 4.77 | 2.53 |
| 4 × 10 | 10.6 | 3.62 | 6.04 | 1.67 |
| 8 × 5 | 8.63 | 3.74 | 7.20 | 1.93 |
| 1 × 20 (under-converged) | 11.9 | 1.62 | 5.52 | 3.40 |
| 2 × 10 (under-converged) | 11.2 | 1.73 | 5.81 | 3.35 |
| 4 × 20 (under-converged) | 7.90 | 6.72 | 7.78 | 1.16 |
| 8 × 10 (under-converged) | 4.20 | 6.77 | 13.60 | 2.01 |

The implicit Euler step itself, solved with 80 network iterations, has an error
of 19.4 / 13.2 / 8.2 / 4.5 mm at 1 / 2 / 4 / 8 substeps. A row marked
under-converged lies below that error: its lag cancels part of the error of the
scheme, so it is not more accurate than its step.

Limits of this result:

- The weights were trained on the Baymax mesh with scene ranges around this
  drop. No other mesh or scene was measured.
- The reference has no self-contact and passes through itself after the landing
  (up to 1,118 of 4,943 surface vertices inside a tetrahedron they do not
  belong to), and 25 of its tetrahedra invert. The modes of the neural soft
  optimizer forbid both, so their error against this reference is not a solver error
  alone and they are not compared:

| Substeps × iterations | Inversion guard: error [mm], time [ms] | Guard and self-contact: error [mm], time [ms] |
| --- | ---: | ---: |
| 1 × 10 | 103, 1.24 | 51.0, 1.83 |
| 2 × 5, the default of `soft_baymax_neural` | 96.2, 1.33 | 33.9, 1.98 |
| 2 × 10 | 41.4, 2.49 | 23.0, 3.35 |
| 4 × 5 | 43.1, 2.73 | 21.8, 3.60 |
| 4 × 10 | 19.0, 4.90 | 21.2, 6.17 |
| 8 × 5 | 28.8, 5.27 | 16.8, 6.78 |

  `SolverFEM` with 4 × 30, which `soft_baymax_cg` runs, took 2.45 ms in that run
  (45.4 mm).

The example `neural_soft_optimizer` of the package of that date, which dropped
the uncut Baymax as a plain model with either solver, over 600 frames, most of
them at rest: three instances were
stepped in turn in one process, in an order that rotates from frame to frame;
the time is that example's `physics_ms`. Mean per frame: the neural default with
guard and self-contact 1.79 ms, the guard alone 1.41 ms, `SolverFEM` with
4 × 30 2.41 ms. Median during the landing (frames 26 to 120): 2.05, 1.42 and
2.52 ms. Median at rest (frames 301 to 600): 1.64, 1.40 and 2.23 ms. All three
passed that example's final check, which asked for a body at rest.

### Cutting example

`tests/benchmark_cut.py --frames 300 --warmup 10` steps the body of the
Baymax examples headless through its three line strokes, on the same
idle GPU, one pipeline per process: `SolverFEM` with 4 × 30 and without its
self-collision (`--solver cg`, the physics of `soft_baymax_cg`), the neural
solver with 2 × 5 without self-contact (`--solver neural`, the physics of
`soft_baymax_neural --no-self-collision`) and with it (`--self_collision`,
the physics of `soft_baymax_neural`). The time is
one frame of physics with a device synchronization, over the frames after the
warm-up; a frame with a cut is counted apart.

With `--cuts_at_start --interpenetration` the strokes are applied before the
first frame, so all three step the same three pieces (40,034 fragments), and
`tests/cut_interpenetration.py` counts, outside the timed intervals, the
surface vertices that lie inside material they do not belong to:

| Pipeline | Frame median / 95th percentile / max [ms] | Vertices deeper than 0.1 mm at frame 299 | Deepest [mm] |
| --- | ---: | ---: | ---: |
| `SolverFEM` 4 × 30 | 5.63 / 7.38 / 8.62 | 1,032 of 6,821 | 93.5 |
| Neural 2 × 5 | 2.57 / 3.85 / 5.32 | 1,021 | 110.6 |
| Neural 2 × 5 with self-contact | 4.35 / 11.41 / 16.21 | 5 | 0.15 |

With the strokes at frames 30, 90 and 150:

| Pipeline | Frame without a cut, median / 95th percentile / max [ms] | Frames with a cut [ms] |
| --- | ---: | ---: |
| `SolverFEM` 4 × 30 | 6.07 / 6.99 / 8.61 | 648, 669, 689 |
| Neural 2 × 5 | 2.57 / 3.44 / 4.08 | 80, 110, 79 |
| Neural 2 × 5 with self-contact | 4.07 / 7.75 / 9.65 | 214, 316, 325 |

Limits of this result:

- One run per row and one sequence of three strokes. By the median the neural
  solver with self-contact is 1.3 to 1.5 times faster than `SolverFEM` without
  self-collision; its slowest frames are slower (95th percentile 11.4 against
  7.4 ms with the strokes at the start).
- With self-contact the deepest overlap during the run was 1.26 mm, at frame
  60 of the samples taken every 30 frames. Edges that pierce triangles of
  their own piece remain: 286 crossings at frame 299, against 466 for
  `SolverFEM` and 523 for the neural solver without self-contact. These lie
  between neighbours that the contact filter leaves out; see
  [Self-contact of a cut body](method.md#self-contact-of-a-cut-body).
- `SolverFEM` with its own self-collision was not part of these runs.
- The rows are of the package of that date with Warp 1.17.0 and Newton 1.7.0.
  The package requires Warp 1.20.0 and Newton 1.8.0, and its neural solver
  takes less time for a frame and for a cut than these rows show; the times
  in [Cutting example](method.md#cutting-example) are of the present package
  and were taken on a GPU that other jobs shared, so they are not set in
  these tables.

### Open points of the Baymax examples (2026-12-13)

What does not work yet in `soft_baymax_neural`, so that nobody has to find it
again:

- Small pieces that a stroke cuts off do not fall as they should with the
  neural solver: they hover, settle slowly or land late, and a lone small
  body can be thrown; see
  [Cutting example](method.md#cutting-example). `soft_baymax_cg` lands them
  as free fall does. The planned repair is a conjugate-gradient step for the
  small pieces; it is not in the package.
- One test fails for that reason on `cuda:0` and on the CPU:
  `tests.test_cut_example_neural.TestNeuralCutPipeline.test_a_hold_asked_under_the_floor_presses_with_its_limited_force`.
- The bundled weights were trained on uncut bodies only. `--train-steps`
  trains further on uncut Baymax episodes; 200 and 2,000 steps left the
  resting body and the behaviour after cuts as with the bundled weights, and
  longer training was not measured.
- The two examples and their shared module `_soft_baymax.py` replaced
  `neural_soft_optimizer` and `linear_fem_baymax_cut`. Compared at commit
  `5a1466a`, their runs had the bits of `linear_fem_baymax_cut` wherever a
  run repeats its own: on the CPU in 15 runs of 12 frames (no event, a hold,
  two scripted incisions under each tool of `--cutter_mode`) and on `cuda:0`
  for `soft_baymax_neural` without cut or hold over 300 frames.
  After a cut or a hold on `cuda:0`, and with SolverFEM there, they differed
  from the replaced example as two runs of one example do.
  `neural_soft_optimizer` was another scene (self-contact by default, smaller
  holds that let go, one scene for both solvers); its runs were not compared
  bit for bit.
- With `--no-self-collision` a hold on a thin part of the falling body leaves
  tetrahedra there nearly flat, and they stay so: after a hold on a foot or
  on an arm (the pointer stays where it grabbed for 300 frames, then the hold
  is cleared) the smallest det F was below 1e-4 during the next 3 s, and the
  body was then 0.41 to 0.46 m high in place of 0.31 m and moved at 0.18 to
  0.42 m/s (14 of 14 runs on `cuda:0`); `--test` passes on that body. With
  self-contact, the default, the hold flattens tetrahedra as well while it
  lasts (det F down to 2e-6), and once it is cleared the body comes to rest
  whole: 3 s later it lay 0.30 to 0.31 m high with det F of 0.65 to 0.69 and
  no vertex faster than 6 mm/s (16 of 16 runs on `cuda:0`;
  [test_example_soft_baymax.py](../tests/test_example_soft_baymax.py) asks
  it of the hold on a foot).

## Historical measurements

The following retained measurements were collected on 2026-10-28 with Newton 1.7.0,
Warp 1.17.0, Python 3.12, Linux ARM64 and NVIDIA GB10. They describe those
configurations and hardware; they are not fresh timing measurements from a
documentation build. Rendering and cold compilation are excluded unless stated.

## Forward simulation

| Scene | Physical configuration | Measured result |
| --- | --- | --- |
| Baymax cutting | 8,965 nodes, 38,730 tets; 60 Hz; 4 substeps; 30 CG iterations; 300 frames; three cuts | Ordinary median 11.783 ms, p95 13.460 ms; cut-frame median 18.721 ms, max 21.424 ms |
| Six-object showcase | 10,030 particles, 39,800 Tet4, 385 Hex8, 54,392 edge springs; 10 substeps; 50 iterations | 46.758 ms/frame over 300 warmed frames; 0.356× realtime |
| Differentiable bear inference | 1,986 particles, 5,354 tets, 9,323 edge springs; 80 substeps; 300 frames | Median 26.836 ms, p95 28.330 ms; 0.619× realtime |

Cutting retained captured storage, committed all three incisions, and ended
with 40,315 fragments/146,350 active BSR blocks in 1,720,180 reserved blocks.
Physical mass remained 7.51521 kg to float32 accumulation accuracy; minimum
Jacobian was approximately 0.329. Every frame was finite with positive element
volume. Ordinary cutting frames met 60 Hz; editing frames did not. The full
showcase and checked bear were slower than realtime. These are physical stepping
measurements, not video playback rates or guarantees of all-scene stability.

A separate unchanged-scene before/after differentiation measurement gave
48.308/48.342 ms per showcase frame. The 0.07% difference is smaller than a
meaningful effect established by single samples; ordinary simulation records
no tape. See `validation/showcase-{before,after}-differentiation.json`.

## Derivatives and optimization

The CPU suite ran 62 tests: 58 passed, four CUDA-only skips (187.537 s).
The CUDA suite passed all 62 (7.522 s). Coverage includes Tet4/Hex8 state/force
VJPs, Tet activation/controller gradients, fixed contact branches, repeated and
clamped stretches, owned snapshots, revision guards, checkpoint/full-Tape
agreement, sparse cut updates, rollback, holds and surface growth. A 120-frame
CPU Tet/Hex fixture passed. No derivative through cuts is claimed.

One genuine Adam update on the 300-frame bear trajectory reduced the objective
227.444229 → 197.617142 (gradient norm 15.003851). Forward/transpose residual guards
passed, updated frame checkpoints had minimum Jacobian 0.786158, and 300 fresh
inference frames remained finite. Initial forward including setup took 8.229 s;
backward with recomputation/setup took 18.207 s; updated forward took 8.044 s.
Frame checkpoints used 14,346,864 bytes plus an 81-state recomputation segment;
that is not total solver memory. Training adds backward/recomputation cost.

A small force fit reduced loss 0.372905731 → 1.68e-12 in four accepted updates,
recovering -0.200000033 N for a -0.2 N target. Its fixed support is an explicit
differentiable projection after each step. Historical results are retained in
`validation/force-fit-differentiable.json`, `validation/bear.json`,
`validation/cut.json`, and `validation/showcase.json`.

## Reproduce checks

```bash
uv sync --locked --extra examples
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked python -m unittest discover -s tests -v
NEWTON_TEST_DEVICE=cuda:0 uv run --locked python -m unittest discover -s tests -v
uv run --locked python tests/benchmark_showcase.py --device cuda:0 --warmup 30 --frames 300
uv run --locked python tests/benchmark_cut.py --frames 300 --warmup 10 --validate_every_frame --output /tmp/fem-cut.json
uv run --locked --extra examples python tests/benchmark_neural_soft_optimizer.py --tangent frame --cg 1:30 2:30 4:30 8:30 16:30 32:60 64:60 128:60 --modes none --repeats 3 --output /tmp/fem-neural.json
uv run --locked python -m newton_solver_fem.examples diffsim_bear --device cuda:0 --train-iters 1 --sim-steps 300 --viewer null --num-frames 300 --save-weights /tmp/bear-policy.npz --test
```

GPU reductions and contact switches can change long trajectories. Timing
comparisons require unchanged scenes, budgets, synchronized warm execution and
an otherwise idle device. Refer to [method](method.md) for the gradient scope.

## Cleanup verification (2026-10-28)

This historical standalone suite ran with `python -m unittest discover -s tests -v`:

| Device | Tests | Result | Wall time |
| --- | --- | --- | --- |
| CPU | 72 | Passed; four CUDA-only skips | 211.386 s |
| CUDA (`NEWTON_TEST_DEVICE=cuda:0`) | 72 | All passed | 34.598 s |

The CUDA run used `WARP_CACHE_PATH=/tmp/newton-solvers-cleanup-warp`; test time
includes compilation and setup, so it is not a solver performance measurement.
Lint and formatting passed for all 77 Python files. Wheel and source-archive
builds succeeded. The Docker image built and passed imports, example discovery
and native USD loading in an isolated container with no network or host mounts.
The Docker launcher also passed a two-frame CPU headless example with `--test`.
These checks validate the cleanup and retained behavior; they do not establish
a real-time guarantee.
