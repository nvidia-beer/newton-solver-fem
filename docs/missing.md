# What is missing

State of 2026-12-14 on the branch `neural-soft-optimizer`.

The goal of the work: a learned optimizer in place of the conjugate-gradient
solve of the FEM step, with Divide and Truncate self-contact, first on the
uncut Baymax and then with cutting, faster than conjugate gradients, in code
that stays small, as the base of a paper on fast cutting of soft bodies.

What works, with its numbers, is in the [overview](overview.md). This page
lists what does not, the most important first. Every figure was measured on
one NVIDIA GB10 unless said otherwise.

## 1. Cut-off pieces do not fall, land and lie

With the learned optimizer a piece that a stroke cuts off falls too slowly,
at every size, with and without self-contact. Dropped alone, a half of the
body gets 0.57 to 0.66 of its free fall, a limb 0.3 to 0.6, a slab 0.1 to
0.4 and a crumb 0 to 0.3: the crumbs hover. With self-contact the pieces on
the body are slower still and do not come to rest (50 to 220 mm/s after 600
frames). Nothing passes through the body or the floor. `soft_baymax_cg` lands
every piece on time.

The causes, each switched off and on again for the same pieces:

- The optimizer does not deliver the weight of such a piece. The network's
  update is one step scale for all rows on a gradient normalised over all
  rows. More iterations cure limbs, not crumbs.
- Divide and Truncate bounds every row about the mean of all rows, so the
  translation of a piece is cut as if it were a deformation.
- A cut piece carries self-contact penalty in its rest shape (a piece of
  0.23 N weight has 10.2 N of pushes inside it), and all pieces share one
  balancing translation. This is why they do not lie still.

Two repairs were built. Neither is in the repository and neither had an
independent check; both exist as patches on the development machine only.

- Piece steps without self-contact: a conjugate-gradient step for the small
  pieces (23 files, about 2,800 lines). With `--no-self-collision`, 1,478 of
  1,493 cut-off pieces fall as free fall, land and rest. A frame takes 2.7
  to 4.0 times as long with 4 small pieces and 2.9 to 7.8 times with 349.
  With self-contact, the default, it changes nothing. One piece of 6 rows
  does not rest in 3 of 11 runs.
- A prototype with self-contact: the translation of every piece is solved by
  a 3 x 3 Newton step on its net force, Divide and Truncate gets a frame per
  piece, and a pair pushes only when it is closer than at rest. Crumbs of 8
  to 28 rows land 0 to 3 frames late where they hovered, limbs within one
  frame where they were 4 to 57 late, and in nine of twelve scenes
  everything is at rest at the end. The uncut drop keeps its bits. A frame
  after six strokes takes 7.15 ms against 3.86 ms. Not solved: a piece that
  lands on the body at free-fall speed crushes the body under it (it folds
  into itself in six of nine runs of one scene), the repair is switched off
  during a hold, and the frame of a piece has no rotation.

Open decision: continue the prototype with self-contact, land the piece
steps without it, or drop both.

## 2. The network never saw a cut body in training

The bundled weights were trained on uncut Baymax episodes, by an earlier
trainer. The present trainer was run for 140,000 steps at most, one seed,
and never for its default schedule of 500,000. What its weights do after a
cut was measured in one run over 210 frames: with self-contact they left the
cut pieces moving where the bundled weights did not. No episode with a cut is
part of the training.

## 3. A hold presses elements flat, and a lifted body is thrown now and then

Lifted by the mouse, the hanging body has 2 to 4 tetrahedra below det F 0.05
in every run, and in 2 of 60 runs it is thrown (0.129 and 0.246 m/s where
the test allows 0.1). It is not self-contact and not an honest swing: the
vertices away from the flat tetrahedra move at 0.021 m/s.

The cause: the learned optimizer has no floor for the volume of a whole
tetrahedron. `IncrementalPotential.raise_volumes` sweeps cut fragments only.
A load above what the material resists presses whole tetrahedra flat until
the inversion guard stops them at det F 1e-4, holds their nodes still and
lets them go at once. `SolverFEM` sweeps every tetrahedron with material
(`CutVolumeGuard`), holds the same tetrahedra at det F 0.05 and has no throw.

A repair was built and is not in the repository: `raise_volumes` over every
tetrahedron. It removed the throws (none in 131 runs with self-contact and
41 without) and kept the bits of the uncut drop, but under the adversarial
network of `tests/test_dat_cut_solver.py` a cut fragment inverted in 4 of
218 runs, against none of 54 without it.

More on holds without self-contact is in the
[open points of the Baymax examples](validation.md#open-points-of-the-baymax-examples-2026-12-13).

## 4. No step is checked against the objective

Nothing asks whether an update of the network lowered the objective, so the
network can leave the balance. One test shows it:
`tests.test_cut_example_neural.TestNeuralCutPipeline.test_a_hold_asked_under_the_floor_presses_with_its_limited_force`
fails on the aarch64 development machine (residual 0.109 N on `cuda:0` and
0.017 N on the CPU, where 0.01 N is allowed) and passes on the x86-64 runner
of the CI. Its outcome hangs on the last bit of an update, so it must not be
marked as an expected failure.

## 5. The speed figures are thin for a paper

- The comparison at equal error (0.95 ms against 4.05 ms per frame, uncut
  drop) is of 2026-12-10 with Warp 1.17.0 and Newton 1.7.0. It was not
  measured again with the present code and versions; a first look gave an
  error of 17.29 mm where the table says 17.6 mm.
- That row is the optimizer without inversion guard and without
  self-contact, the only mode that solves the model of the reference. The
  mode the example runs is not compared at equal error.
- In the rows with cuts `SolverFEM` runs without self-contact, because it
  has none. The rows with self-contact compare two different models.
- Every time was taken on one machine. A comparison needs an idle GPU; most
  measurements of the last days ran beside other jobs.

## 6. One body

Every measurement is the Baymax (8,965 vertices, 38,730 tetrahedra), and the
weights were trained on that mesh with scene ranges around its drop. The
larger phantom pad was probed once and is neither an example nor a
benchmark. No other shape, material or resolution was measured.

## 7. Nothing of the paper exists

No baseline beside `SolverFEM` (a network trained as NeDO trains it, the
method of arXiv 2604.15513), no ablation, no second body, no figure and no
text. NeDO's released weights are not used in this repository and no result
obtained with them may be quoted.

## 8. Smaller open points

- Nobody has looked at a window since the move to Newton 1.9.0. The mouse
  tools were measured in Newton's viewer off screen only (0.1 px from the
  pointer). Not tried: a high-DPI display, moved or closed panels. With the
  UI hidden the tools act but their markers are not drawn. The tools read
  `RendererGL._get_scene_viewport`, a private name of Newton: check it at
  every move of the Newton version.
- On `cuda:0` the cutter refuses a stroke now and then with "Material node
  reserve exhausted" (the second of two strokes three frames apart in 1 to 2
  of 7 runs).
- `network="auto"` falls back to the float32 kernels without a word where
  tensor cores are not available.
- The final check of the example (`--test`) passes for a body that never
  lands.
- The CI installs no `train` extra, so the 51 tests of the trainer never run
  there, and the README does not name that extra among the dependencies.
- `SolverFEM` writes `state_in.particle_f` in its step, which Newton 1.9.0
  documents as an input: a force a caller writes there before the step is
  not applied. Newton's kinematic particles are neither refused nor read by
  the two solvers.
- On the CPU with the default threads of PyTorch two trainers built alike in
  one process differ after two steps; with one thread they agree.
- Nothing fails when the memory of the test suite grows again. It peaks at
  7.4 GiB in one process; the runner of the CI has 16 GB.
- PyOpenGL is bounded below 4; version 4 was not tried.

## Left out on purpose, the owner's call

- Code that only tests call: the surface audit in `embedded_surface.py`
  (about 290 of 1,711 lines), `IncrementalPotential.energy`, and
  `GraphMeshRefit` (263 lines and 795 lines of tests). Removing the energy
  takes away the tests that hold the gradient against it.
- A second part of the clean-up of 2026-12-14 (`energy.py` 749 to 653 lines,
  `training.py` 1,532 to 1,511) removes public names and was not taken.
