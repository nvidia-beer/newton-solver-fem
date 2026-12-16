# Numerical validation

## Reproduce checks

Run from the repository root. Warp uses the CPU. The `train` extra enables
PyTorch tests; `metal` enables MLX tests on Apple Silicon.
Tests requiring an optional package can be skipped when it is absent.

```bash
uv run --locked ruff check .
uv run --locked ruff format --check .
NEWTON_TEST_DEVICE=cpu uv run --locked --extra examples --extra train --extra metal python -m unittest discover -s tests -v
```

Set `NEWTON_TEST_LONG=1` to include full-size Baymax drops, holds, scripted
cuts and topology rebuilds. These tests run hundreds of simulation frames
and can take much longer than the default suite.

Known CPU failure on the M5 (2026-12-16): the small cube in
`test_a_hold_asked_under_the_floor_presses_with_its_limited_force`
reached a force residual of 0.592774 N against a 0.01 N limit. The
unmodified `2196e01` and the native cleanup produced the same residual.
The test still enforces the original limit.

Compare live physics only after warm-up, keeping the scene, numerical
budget and interactions fixed. Report initialization, training, rendering
and topology edits separately. See the [example guide](usage.md#macos-apple-silicon)
for the Metal workload and [method](method.md#cuts-and-differentiation)
for the fixed-matrix adjoint and its limits.

## Historical CPU checks

These are earlier engineering checks, not a report of this branch's test
suite or predictions of macOS performance.

- On 2026-10-28 a 120-frame CPU Tet4/Hex8 fixture passed with Newton 1.7.0
  and Warp 1.17.0. The derivative checks cover fixed contact branches and
  fixed matrix solves, not derivatives through cutting.
- On 2026-12-13, with Newton 1.8.0 and Warp 1.20.0, the switch to
  [declared networks](method.md#a-variant-of-the-network) preserved all 48
  compared FP32 CPU output arrays. Inputs covered falling, landing, resting
  and twice-cut Baymax states with the bundled weights and five drawn sets
  of widths 16–128 and depths 1–3. On the shared ARM64 workstation, one
  CPU network evaluation took 107 ms for 8,965 vertices and 117 ms for
  9,925. Across eight paired measurements the change ranged from 0.17%
  faster to 0.41% slower, within the previous implementation's 0.43%
  run-to-run variation. These are network evaluations, not physics frames.
- On 2026-12-14, CPU positions and velocities matched bit for bit before
  and after the upgrade from Newton 1.8.0 and Warp 1.20.0 to Newton 1.9.0
  and Warp 1.20.1. Both Baymax examples ran ten frames across two cuts
  and the 270-frame six-stroke recording scenario, ending with 11 pieces
  for `SolverFEM` and 10 for the neural solver.

## Training on PyTorch (2026-12-13)

These historical CPU comparisons used Warp 1.20.0, Newton 1.8.0,
NumPy 2.5.5 and PyTorch 2.10.0. The earlier implementation of the
backward pass used hand-written Warp kernels. See [Training](method.md#training)
for the analytic upstream gradient and the two normalization rules.

- The function. The torch module in float64 gives the update and the new
  step scale of the float64 reference within $3.5\cdot10^{-15}$ of the step
  scale (48 bits) and in float32 those of the FP32 kernels within
  $1.9\cdot10^{-6}$ (19 bits) on the CPU, for the bundled
  weights, a second size of the bundled family, `tools/network_variant.py`
  and four drawn declarations on meshes of up to 2,431 vertices. The FP32
  kernels are themselves within $1.6\cdot10^{-6}$ of the reference there.
- The gradient. On the same 118 input arrays of two pools (width 16 and
  depth 2 on four meshes of 27 to 60 vertices; width 96 and depth 1 on meshes
  of up to 9,261 vertices) the parameter gradients of torch in float64
  differed from those of the pass written by hand, array by array and
  relative to the largest entry of the array, by at most $4.1\cdot10^{-7}$
  and $1.1\cdot10^{-6}$ on the CPU. PyTorch in float32, the precision that
  trains, differed from PyTorch in float64 by at most $2.4\cdot10^{-6}$.
- Repeatability. Two trainers built alike took the same 20 steps bit for bit,
  every entry of their state compared after every step, in 12 CPU runs: pools of
  three blocks of 64, 343 and 2,197 vertices, widths 16, 32 and 96, with and
  without self-contact. This is not a guarantee across installations.

The [bundled weights](../src/newton_solver_fem/examples/assets/README.md)
were produced by an earlier trainer. In a separate historical experiment
on 2026-12-14 the PyTorch trainer ran `--scenes baymax --steps 140000
--budgets 5 10 20 --seed 317`, resuming at step 55,000. The mean convergence
statistics over the last ten records were −0.80, −1.24 and −1.88. This
experiment used different hardware, not CPU Warp or Metal. It did not
replace the bundled weights and is not a benchmark of either current path.

## Open points of the Baymax examples (2026-12-13)

These limitations were observed in earlier experiments. They describe
failure modes to check for, not a current list of passing or failing tests.

- Small pieces that a stroke cuts off do not fall as they should with the
  neural solver: they hover, settle slowly or land late, and a lone small
  body can be thrown; see
  [solver limits](method.md#limits). In a CPU drop test on a 5 cm cube
  of six tetrahedra the energy reached 1,961 times its initial value.
  `SolverFEM` landed the same small body.
- The bundled weights were trained on uncut bodies only. `--train-steps`
  also uses uncut Baymax episodes. A low residual on the uncut body does
  not establish that detached pieces will settle correctly.
- A hold on a thin part of a falling body can leave nearly flat tetrahedra,
  especially without self-contact. A finite state with positive volumes
  can still be far from equilibrium.

## Baymax Metal inference (2026-12-16)

On an Apple M5 with macOS 26.7.1, MLX 0.32.5 and CPU Warp 1.20.1, the
uncut `soft_baymax_neural` scene took a median of 850 ms per physics frame
(833–913 ms) with `--network float32` and 52 ms (27–139 ms) with
`--network metal`. This was one run per backend: 16 consecutive live
`Example.step()` calls after four warm-up frames, using the default collision
settings, two substeps and five iterations per substep, with no rendering,
initialization or replay in the measurement. Neither run included cuts;
both used serial CPU contact.

With the bundled weights on 24- and 9,261-vertex tet graphs, the worst
absolute differences in the tested inputs were 0.0038 in the predicted
direction (update divided by its step scale) and 0.000058 in log step scale.
The full Metal Baymax scene also stepped for 270 frames with self-contact
and all six scripted incisions, rebuilding the network after each cut and
ending with 10 material pieces.

### Parallel CPU contact with Metal inference

On the same M5, [the six-cut benchmark](../tests/benchmark_metal.py)
ran the same Metal network first with serial contact, then with eight CPU
workers. It timed 266 live physics frames of 270 (four warm-up frames),
with the default two substeps, five iterations, 10 mm query radius, 1.5 mm
contact radius and 384/576 row capacities. It excluded initialization,
rendering, cut/rebuild calls, hashing and volume checks. Run it with
`uv run --locked --extra examples --extra metal python -m tests.benchmark_metal --compare`.

Mean physics time fell from 222.45 to 77.72 ms per frame (2.86×), median
from 153.04 to 61.97 ms and p95 from 639.29 to 173.06 ms. Mean detection
fell from 100.97 to 21.08 ms, projection from 66.83 to 19.01 ms and the
proxy penalty from 13.68 to 4.21 ms. Network time also varied (33.63 and
25.08 ms); the network implementation was unchanged. After the sixth cut,
the last 30 frames averaged 605.97 and 168.68 ms, respectively. These are
one paired run, not a frame-rate guarantee. The six separate cut and
rebuild calls still took 220–645 ms each with eight workers.

The runs had identical SHA-256 digests over every detection's count and
ordered pairs and every frame's particle positions and velocities. No
row or list overflowed. Every frame ended with finite states and positive
signed volume ratios across all active fragments (minimum $\det F=0.20962$).
This checks equivalence to serial contact on this trajectory, not the
absence of all intersections or convergence of the neural optimizer.
`test_dat_detection.py` also checks deliberately undersized rows and lists
through repeated refits; `test_dat_cut_truncation.py` compares the bits of
the node limits, projected positions and gradients with and without the
row fallback.

### Experimental Metal physics (2026-12-16)

On the same M5, `python -m tests.benchmark_metal --metal-physics` followed
by the same command without the flag measured the GPU and hybrid paths.
The GPU run averaged 20.30 ms per physics frame (median 18.36, p95 34.17);
the hybrid run averaged 74.48 ms (median 59.18, p95 169.20). Before cuts
the means were 15.32 and 40.78 ms. After six cuts they were 31.66 and
164.20 ms. Cut/rebuild calls took 224–639 ms on the GPU path, excluded
from live physics as above. MLX dispatch is lazy, so the GPU measurement
times whole synchronized steps, not the Python calls that enqueue kernels.

The inputs and numerical budgets were the same, but the trajectories were
**not identical**. The RMS position difference over active particles was
2.1 µm after the first frame and 2.35 mm just before the first cut. After
cuts the particle indices need not refer to the same material. The GPU run
ended with 11 pieces, the hybrid run with 10; these are workload timings,
not a fixed-topology kernel speed comparison. The minimum signed volume
ratio at frame boundaries was 0.0676972 on Metal and 0.20962 on Warp.

`python -m tests.benchmark_metal --audit-contacts` reran the GPU trajectory
with an independent Warp detector at the **same proxy positions** for every
GPU search. All 47,845,637 ordered pairs across 543 detections matched
without overflow. This tests the search, not the equivalence of force or
projection arithmetic. `tests/test_metal_*.py` compare those stages at
common inputs, and `tests/test_neural_soft_metal.py` covers the complete
step, including grip motion, separate output buffers, reset and cut rebuild.
