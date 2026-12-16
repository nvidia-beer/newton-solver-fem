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
  weights: `soft_baymax_neural --no-self-collision --weights` stepped 120
  frames across two
  scripted cuts (8,965, then 9,097 and 9,544 active vertices) on the
  tensor-core kernels and on the FP32 kernels with finite positions. The
  positions of the two runs differed by at most 1.6 µm in a coordinate after
  the first frame, 45 µm after the third and 0.08 m after 120: untrained
  weights do not converge, so the run shows that a variant steps and is cut,
  not that it optimizes.

## Training on PyTorch (2026-12-13)

The trainer differentiates the network with torch and steps it with
`torch.optim.Muon` and `torch.optim.AdamW` ([Training](method.md#training));
before, the backward pass and both optimizers were written out as Warp
kernels for the bundled family. The solver still runs every network in Warp
and imports no torch. Checked on an NVIDIA GB10 with Warp 1.20.0, Newton
1.8.0, NumPy 2.5.5 and torch 2.10.0+cu130; "before" is the trainer in Warp
kernels, run from its own tree. Jobs of others shared the GPU and the CPU
throughout; where a time was taken, what they did is said.
The training tool of these records is now the example
`train_neural_soft_optimizer`. Its defaults were those of the trainer,
`--steps 500000 --scenes broad --budgets 10 20 30 --seed 20261210`: the
default pool, seed and schedule of the records are these, where the example
now defaults to the recipe of the bundled weights.
`soft_baymax_neural` reserved four copies of a node in these runs and
reserves eight now: the uncut body steps the same bits with either (200
frames with the bundled weights, with and without self-contact), and the
runs across cuts were not repeated with eight.

- The function. The torch module in float64 gives the update and the new
  step scale of the float64 reference within $3.5\cdot10^{-15}$ of the step
  scale (48 bits) and in float32 those of the FP32 kernels within
  $1.9\cdot10^{-6}$ (19 bits), on `cuda:0` and on the CPU, for the bundled
  weights, a second size of the bundled family, `tools/network_variant.py`
  and four drawn declarations on meshes of up to 2,431 vertices. The FP32
  kernels are themselves within $1.6\cdot10^{-6}$ of the reference there.
- The gradient. On the same 118 input arrays of two pools (width 16 and
  depth 2 on four meshes of 27 to 60 vertices; width 96 and depth 1 on meshes
  of up to 9,261 vertices) the parameter gradients of torch in float64
  differed from those of the pass written by hand, array by array and
  relative to the largest entry of the array, by at most $6.7\cdot10^{-7}$
  and $9.7\cdot10^{-7}$ on `cuda:0` and $4.1\cdot10^{-7}$ and
  $1.1\cdot10^{-6}$ on the CPU; torch in float32, the precision that trains,
  differed from torch in float64 by at most $1.2\cdot10^{-6}$ on `cuda:0`
  and $2.4\cdot10^{-6}$ on the CPU. The pass written by hand was documented
  at $7.6\cdot10^{-7}$ from torch in float64.
- The rate, before against now, in alternating processes on a GPU that no
  other job used, as the median of eight chunks of 50 steps after the first
  100. Pool of the training tool: 44.5 and 44.3 against 47.6 and 47.0
  steps/s. Pool of `--train-steps`: 26.0, 26.6 and 26.7 against 31.2, 30.9
  and 31.2 steps/s. Whole runs of 3,000 steps of the tool, in alternated
  pairs, logged 49 to 56 against 53 to 58 steps/s in the median of their
  records in four pairs, and 30 to 40 against 35 to 47 in four more that ran
  beside other jobs on the GPU; in one of those eight pairs the trainer
  before was the faster one. The step is
  plain torch: no `torch.compile` and no CUDA graph surround it. On the GPU
  the trainer held 381 MiB of Warp's memory pool on the tool's pool and
  763 MiB on the pool of `--train-steps`, where the documents of the trainer
  before gave 860 MiB and 1.8 GiB. torch had reserved 0.5 GiB after the
  first step of the tool's pool, 1.1 GiB after 100 and 1.5 GiB from step
  1,000 to step 6,000, where the measurement ended, and 0.8 GiB from step 10
  to step 2,000 of the pool of `--train-steps`; it keeps that until the
  process ends. The host memory of the process rose from 0.4 GiB after the
  imports to 2.4 GiB after the first step, on both pools.
- Further training in the example, `--train-steps 200` and `2,000` from the
  bundled weights, before against now. The convergence figure of the console
  agrees in both printed digits at steps 40 to 200 and differs from step 400
  on (-0.83 against -0.89 after 2,000 steps). The uncut body dropped from
  0.2 m over 3,000 frames, run without torch: the residual at rest at frames
  300, 1,000 and 3,000 is 1.03 to 1.15 (with `--no-self-collision`) and 1.06
  to 1.22 (with self-contact) $\cdot10^{-5}$ N now, 1.11 to 1.16 and 1.07 to 1.13
  before and 1.15 to 1.21 with the bundled weights; the lowest vertex is
  within 1 mm of the floor in frame 14 or 15 in all twelve runs, and the
  final check after 360 frames passes in all twelve. After 20,000 steps, a
  run of now alone, the residual is 0.94 to 0.96 and 0.97 to 1.00
  $\cdot10^{-5}$ N, where the documents of the trainer before gave 0.96 and
  0.96 to 0.99, the body lands in frame 14 and the final check passes.
- From random weights, 3,000 steps of the training tool from eight seeds,
  before against now in alternated processes; every episode stayed valid.
  From one seed the convergence statistics of the two differ by at most
  0.0009 after 100 steps and 0.010 after 300 and part by more than 0.02
  between step 400 and step 1,100. At step 3,000 the mean over the seeds for
  10, 20 and 30 iterations is -0.38, -0.51 and -0.63 before and -0.38, -0.50
  and -0.65 now; the standard deviation over the seeds is 0.07, 0.13 and 0.12
  before and 0.08, 0.10 and 0.21 now, and that of the difference of the two
  on one seed 0.08, 0.16 and 0.18. So the statistic does not tell the two
  trainers apart, and it does not show that they are equal beyond that
  scatter. Each of the 16 weights files then ran the uncut Baymax of the
  example for 400 frames without torch and without self-contact. Residual at
  frame 300: 6e-3 to 1.5 N
  before, 1.6e-5 to 1.2 N now, three files of now below 4e-5 N. The body
  still moved faster than 0.1 m/s at frame 400 with six files of before and
  four of now. The final check after 360 frames passed for all eight of
  before and seven of now: with the file of the default seed of now the body
  left the scene, 5.4 m from the origin. No weights of 3,000 steps are for
  use, and one case in eight does not tell the trainers apart either.
- Repeatability. Two trainers built alike took the same 20 steps bit for bit,
  every entry of their state compared after every step, in 24 runs: pools of
  three blocks of 64, 343 and 2,197 vertices, widths 16, 32 and 96, with and
  without self-contact, on the CPU and on `cuda:0`. On `cuda:0`, two
  processes of the training tool wrote the same bytes, weights file and
  checkpoint, after 300 steps of the default pool, and so did a third that
  was interrupted after 230 steps and resumed at step 200; two processes of
  `--train-steps 200` wrote the same weights file. The CPU and `cuda:0` do
  not take the same steps.
- The second network, end to end. The training tool trained it from a copy
  of `tools/network_variant.py` outside the package (`--declaration`) for
  3,000 steps of the default pool at 85 steps/s; interrupted after 1,234
  steps and resumed at step 1,000 it wrote the bytes of an uninterrupted
  run, weights file and checkpoint. Without torch, `soft_baymax_neural
  --no-self-collision --weights` ran the file for 120 frames across two
  scripted cuts with
  finite positions on the tensor-core kernels and on the FP32 kernels, whose
  positions differ by at most 16 mm. A frame of the uncut falling body took
  1.38 ms against 1.56 ms with the bundled weights on tensor cores and
  3.66 ms against 9.84 ms on the FP32 kernels (the smallest of 120 frames,
  alternated frame by frame). The run is short: the convergence statistic
  ended at -0.14, -0.35 and -0.31 for 10, 20 and 30 iterations, the uncut
  body lands in frame 26 where the bundled weights land it in frame 15, and
  its residual at rest is 0.05 to 0.44 N where they leave
  $1.2\cdot10^{-5}$ N; the final check of the example passes.
- The recipe of the bundled weights with this trainer, one run
  (2026-12-14): `train_neural_soft_optimizer --scenes baymax
  --steps 140000 --budgets 5 10 20 --seed 317`, in two processes, the second
  resumed at the checkpoint of step 55,000, beside other jobs on the GPU: 11
  to 56 steps/s in the 140 records, 31 in their median, 1 h 31 min. Every
  episode stayed valid in every record; 68 records counted self-contact
  pairs that found no room in their rows, at most 268,238 in the 1,000 steps
  of a record. The convergence statistic for 5, 10 and 20 iterations was
  -0.75, -1.09 and -1.71 in the mean of the ten records of steps 46,000 to
  55,000, -0.80, -1.22 and -1.76 at 91,000 to 100,000 and -0.80, -1.24 and
  -1.88 at 131,000 to 140,000. Warp's pool held 383 MiB, and torch had
  reserved 1.1 GiB at every checkpoint of the first process and 1.5 GiB in
  the second. The weights then ran `soft_baymax_neural --weights` without
  torch, and the bundled weights beside them in the same session, on the
  tensor-core kernels. Uncut over 3,000 frames, the body lands in frame 15
  and the final check after 360 frames passes with both; the residual at
  frames 300, 1,000 and 3,000 is 1.17, 1.16 and 1.49 against 1.21, 1.16 and
  1.16 $\cdot10^{-5}$ N with `--no-self-collision`, and with self-contact
  1.82, 1.85 and 1.71 against 1.15, 1.15 and 1.15. Across the three strokes of
  `tests/benchmark_cut.py` at frames 30, 90 and 150, over 210 frames,
  every stroke is accepted, all positions stay finite and the final check
  passes with both. Without self-contact the residual at frame 210 is
  $3.2\cdot10^{-3}$ against $1.8\cdot10^{-3}$ N and the fastest vertex
  moves at 8 against 10 mm/s. With self-contact they are 0.32 against
  0.011 N (2.2 against 0.004 N at frame 200) and 0.39 against 0.08 m/s: the
  cut pieces in contact had not come to rest with the new weights. So the
  trainer carries a whole run of that recipe to weights that land and hold
  the uncut body like the bundled ones; one run does not show that its
  weights are as good after a cut with self-contact, and the bundled weights
  were not replaced.
- Without torch. In an environment with the same Warp, Newton and NumPy and
  no torch, the package and the module of the trainer are imported without
  it, `soft_baymax_neural` runs and passes its final check, and
  `--train-steps` and the training tool end with the `ImportError` that names
  what to install. One test hides torch from the import in a subprocess and
  asks the trainer, the tool and the example for that error; it runs with and
  without torch. The extra asks for torch 2.10 or newer, the oldest version
  that the suite and the measurements ran with. torch 2.9.1 has
  `torch.optim.Muon` as well and passed the tests of the trainer on the CPU;
  nothing else was run with it. With `torch.optim.Muon` taken away the
  trainer raised the same error. The test of `tests/test_standalone.py` that
  imports every module of the installed package leaves out the torch module
  of the trainer where torch is not installed. It reads the installed
  package and not the checkout, so it ran in two environments installed
  from this tree: without the extra it failed before that rule and passes
  with it, and with the extra it imports the module and passes.
- The suite, 960 tests without the 20 that start `run.sh` or Docker
  (2026-12-14, beside other jobs): on `cuda:0` with torch (474 s, 2
  skipped), on `cuda:0` without torch (473 s, 53 skipped, 51 of them the
  tests that train, with that reason) and on the CPU with torch (581 s, 173
  skipped). Each run had the failure of the test named under
  [Open points of the Baymax examples](#open-points-of-the-baymax-examples-2026-12-13).
  The run without torch had a second one, in
  `test_the_mouse_lifts_the_body_of_the_learned_optimizer` of
  `tests/test_example_soft_baymax.py`, which steps nothing of the trainer:
  the fastest vertex of the body that hangs from a hold moved at 0.119 m/s
  after 150 frames, where the test allows 0.1; a later run of the suite
  without torch had it again, at 0.128 m/s. Measured alone, one process
  per run, that speed was above 0.1 m/s in 2 of 101 runs with self-contact,
  the default of the example (0.23 m/s in one of 31 runs of this tree and
  0.15 m/s in one of 70 runs of the tree without this trainer; the median
  was 0.02 m/s), and in none of 40 runs without self-contact (0.041 m/s at
  most). The comparison of two wall-clock times of the contact
  detector in `tests/test_dat_detection.py` fails under load: it did in an
  earlier run of the suite, and repeated alone right afterwards, five times
  per process in turn, it failed 7 of 10 times in the tree with this trainer
  and 7 of 10 times in the tree before it; test and detector were the same
  files in both.

Open:

- torch is the optional extra `train` of `pyproject.toml` and `uv.lock`:
  without it the locked environment and the Docker image cannot train, and
  the tests of the trainer are skipped there with that reason. The lock
  holds torch 2.15.0; every check and measurement above for which no other
  version is named, the suite with torch too, ran with torch 2.10.0+cu130
  beside the locked packages. With torch 2.15.0, in the environment that
  `uv sync --locked --extra examples --extra train` makes, the suite ran
  again on `cuda:0` (522 s) and on the CPU (576 s), each with the same
  counts and the one failure that every run above had, and
  `soft_baymax_neural --train-steps 200` trained and passed its final check.
  Three measurements were repeated with it: the memory of `--train-steps`
  (0.75 GiB of Warp's pool, 0.79 GiB reserved by torch), its rate (31 to 33
  steps per second beside another job, where torch 2.10.0+cu130 gave 31 in
  the same minutes) and the same bytes of the weights from two processes
  after 200 steps. Weights trained with the two versions differ (24 of 26
  arrays after 200 steps, by at most 3.0e-4 in an entry). No Docker image
  was built with the extra.
- torch 2.10.0+cu130 warns on the GB10 at the start of every training that
  the CUDA capability 12.1 of the GPU lies above the range it supports, 8.0
  to 12.0. Every measurement made with it had that warning; torch 2.15.0
  does not give it there. No other GPU or driver was tried.
- No run of the default schedule of 500,000 steps was made with this
  trainer. Its longest run is the one of 140,000 steps above, one seed; the
  bundled weights are those of an earlier trainer in torch, and the
  comparison with the trainer in Warp kernels ends at 3,000 steps.
- What weights of this trainer do after a cut was measured in that one run
  alone, over 210 frames; with self-contact they left the cut pieces
  moving where the bundled weights did not.
- The count of damaged checkpoint files that are refused or load the
  undamaged values ([Training](method.md#training)) was taken on the
  checkpoint of the trainer before and not repeated; so were the share of
  time steps that end with an inverted tetrahedron and the share of
  iterations above the solver's cap of the step scale, named there.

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
  The package requires Warp 1.20.1 and Newton 1.9.0, and its neural solver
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
  resting body as with the bundled weights and 20,000 lowered its residual
  at rest by 13 to 21 %
  ([Training on PyTorch](#training-on-pytorch-2026-12-13)), and what such
  weights do after cuts was not measured with the present trainer.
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

The extra `train` installs torch, without which the tests of the trainer are
skipped.

```bash
uv sync --locked --extra examples --extra train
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

As CI runs the suite (one process, four cores, no GPU, no torch, an empty
kernel cache), it took 17 min 46 s on 2026-12-14 with at most 7.1 GiB
resident, measured on an aarch64 workstation without the 20 tests that execute
`run.sh` or the docker scripts. Before that date it reached 19.5 GiB, because
seven test classes kept the cutters of their `setUpClass` until the process
ended and one test kept three Baymax examples alive. On `cuda:0` the high-water
mark of Warp's pool fell from 20.1 GiB to 7.3 GiB; the tests that hold two
Baymax bodies at once set what remains.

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

## Newton 1.9.0 and Warp 1.20.1 (2026-12-14)

The package requires Newton 1.9.0 and Warp 1.20.1; the lock also holds ruff
0.17.7 and, beside torch 2.15.0, cuda-bindings 13.5.1. Every measurement
above this section was made with the versions that its section names, none
of them with these, and none was taken again. What follows ran with the new
versions on an NVIDIA GB10 beside other jobs; "before" is the same tree with
Warp 1.20.0 and Newton 1.8.0, in a process each.

- What changed in the package. Newton 1.9.0 hands the attribute `control` of
  an example to its viewer, which refuses a `Control` of another model than
  the one it shows: `soft_baymax_neural` and `soft_baymax_cg` ended there
  under `python -m newton_solver_fem.examples` and keep theirs under another
  name now. `Model.contacts` is gone, and the hex mode of `linear_fem` no
  longer calls it. `model.gravity` holds an entry per world and one for the
  particles of no world; `SolverFEM` reads the entry of the world of each
  particle, as the neural solver does. The viewer shows the scene in a
  rectangle of its window, between its panels, and gives the camera the size
  of that rectangle: the mouse tools of the Baymax examples count the pixels
  of their rays and of their markers from the corner of that rectangle.
  `ModelBuilder.add_builder` turns the particles of a rotated copy, and
  `FEMBuilder` no longer refuses such a copy of a Hex8 body. The native
  sources of Warp that `GraphMeshRefit` repeats are the same files in 1.20.0
  and 1.20.1, and its gate admits 1.20.1.
- The suite, 963 tests without the 20 that start `run.sh` or Docker (961
  since the clean-up of the same day, which removed two): on
  `cuda:0` with torch (479 s, 2 skipped), on `cuda:0` without torch (437 s,
  53 skipped) and on the CPU with torch (551 s, 173 skipped), with the skips
  of before. Each run had the failure of the test named under
  [Open points of the Baymax examples](#open-points-of-the-baymax-examples-2026-12-13).
  An earlier run of the first (653 s) also had the comparison of two
  wall-clock times in `tests/test_dat_detection.py`, which then passed alone
  three times of three with either set of versions.
  The run without torch had the test of `tests/test_standalone.py` that
  imports every module of the installed package, in its form before commit
  `91395f1`; with the test of that commit it passed.
- Bits. `soft_baymax_neural` without a cut on `cuda:0` over 200 frames, with
  and without self-contact; on the CPU ten frames of both Baymax examples
  across two cuts and the strokes of the README videos over 270 frames (six
  strokes, 11 pieces with `SolverFEM` and 10 with the neural solver): the
  positions and velocities of every compared frame had the bits of before.
  300 steps of `--train-steps` gave the same bytes of the weights with
  cuda-bindings 13.0.3 and 13.5.1.
- Times. `tests/benchmark_cut.py` and
  `tests/benchmark_neural_soft_optimizer.py` as in the sections above, the
  two sets of versions alternating, 5 or 15 processes each. Beside the other
  jobs the runs of one set differed by a factor of 2 to 3. By the fastest
  run of each frame the two sets agreed within 3 % in every configuration:
  1.87 against 1.90 ms for a frame of the uncut body with self-contact and
  4.82 against 4.82 ms with `SolverFEM`. The counts of deep vertices after
  the cuts stayed in the ranges of before. No table above was measured again.
- The mouse tools in the viewer, on a surface of 1280 x 720 pixels without a
  display, where the scene took a rectangle of 650 x 602 pixels at (280, 62):
  the rays of the hold, of the line and of the cylinder passed 0.1 pixel
  beside the pointer, against 248 pixels before the change named above; the
  marker of a hold was drawn 0.2 pixel from the pointer, and the sphere was
  7.9 pixels wide for the 8 asked. With the panels hidden the rays passed 0.1
  pixel beside the pointer before and after. In `soft_baymax_neural` at
  1920 x 1080 a hold took the point under the pointer, and a line drawn
  across the body cut it there.
- Not run with the new versions: a window on a screen, a framebuffer of
  another size than its window, the Docker image, CI and the recording of
  the videos.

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
