# Example guide

The launcher discovers the runnable examples below. Their geometry is
bundled under `src/newton_solver_fem/examples/assets/`; no external source
checkout is required. See the [main example gallery](../README.md#examples)
for recorded demonstrations. Movie playback rate is not live simulation speed.

| Example | What it demonstrates | Source |
| --- | --- | --- |
| `linear_fem` | Six Tet4/Hex8 solids deform under gravity and floor contact. | [Example and options](../src/newton_solver_fem/examples/example_linear_fem.py) |
| `linear_fem_baymax_cut` | Drill, slice or carve material and lift separated pieces with spring holds. | [Example and controls](../src/newton_solver_fem/examples/example_linear_fem_baymax_cut.py) |
| `diffsim_bear` | Optimize tetrahedral activation through the fixed-matrix adjoint, then simulate the controller. | [Example and training options](../src/newton_solver_fem/examples/diffsim/example_diffsim_bear.py) |
| `neural_soft_optimizer` | A learned optimizer steps a dropped Baymax with self-contact, and the mouse lifts the body; conjugate gradients are selectable for comparison. | [Example and options](../src/newton_solver_fem/examples/example_neural_soft_optimizer.py) |
| `tensor_core_mlp` | A multi-layer perceptron (MLP) evaluated on tensor cores inside the step gives 262,144 particles their force; the plain float32 kernels are selectable for comparison. | [Example and options](../src/newton_solver_fem/examples/example_tensor_core_mlp.py) |

## Setup

Install the `examples` extra for the OpenGL viewer and USD loading:

```bash
uv sync --locked --extra examples
./run.sh
```

Use `./run.sh --list` to list examples, or `./run.sh <example>` to select one directly.

For Docker, use `./docker/build.sh`, then `./docker/run.sh --list` or
`./docker/run.sh <example>`. Visual Docker runs require a local X11 display and
readable `XAUTHORITY`. For supported CPU/headless scenes, use
`./docker/run.sh --cpu --headless <example>`.

Locally, choose an example with
`uv run --locked python -m newton_solver_fem.examples <example>` and append
`--help` for its options. Use `--device cpu` to select CPU execution, or
`--viewer null --num-frames N` for a finite run without OpenGL. These options do
not remove the simulation or, for the bear's default mode, its training work.

## Tet4 and Hex8 solids

`linear_fem` defaults to the six-body showcase. `--mode tet` or `--mode hex`
selects one element family. Materials and numerical budgets are illustrative;
"linear" refers to the shape functions, not a linear constitutive force.
The ordinary viewer controls handle camera movement and pause.

```bash
uv run --locked python -m newton_solver_fem.examples linear_fem --mode hex
```

## Cutting and material holds

The Baymax example starts with the cylinder tool. Left-click to drill through
the body. Choose **Line**, left-drag and release for an incision; choose
**Sphere** and hold the left button to carve along the initial viewing
direction. Right-drag to lift material. Releasing creates a spring hold at a
green marker; middle-click the marker or choose **Clear holds** to release it.
A hold whose material an edit removes is released by that edit, with its
marker; a grip that is being dragged then ends without one.
**Reset body and cuts** restores the initial body. The connectivity debug view
can display the separated material pieces and grip connections.

Cuts retain the parent Tet4 affine fields with duplicated disconnected nodes,
volume weights and sparse topology updates. Capacity and distortion checks can
reject an operation, and an edit that would remove all material of the body is
rejected with either solver (**Reset body and cuts** starts anew).
**Self-collision is disabled by default** to avoid its
additional simulation cost. Cutting, material holds, floor contact and the
volume safeguard remain active; deformable surfaces and cut pieces can pass
through each other in this mode. `--no-self-collision` selects it explicitly.

The sphere and the cylinder clip the fragments that their surface crosses on a
work list of 256 entries, which doubles when a tool crosses more and is kept
until **Reset body and cuts**; a fragment that lies wholly inside the tool is
removed without an entry. Each entry takes 1.2 MiB of device memory: a sphere
of 150 mm radius at the centre of the Baymax of the example leaves a list of
4,096 entries, 4.7 GiB, one of 300 mm 2,048 entries, 2.3 GiB (one sphere on a
fresh body each, `cuda:0`, with either solver; the device memory in use grew
from 3.6 GiB to 8.0 GiB and to 5.6 GiB with the neural solver, and from
3.9 GiB to 8.3 GiB and to 5.9 GiB with `SolverFEM`). A tool whose longer list
the free memory of the device does not hold is rejected.

Enable self-contact with:

```bash
uv run --locked python -m newton_solver_fem.examples linear_fem_baymax_cut --self-collision
```

When enabled, self-contact includes connected flaps and detached pieces,
with vertex/triangle and edge/edge checks on the actual cut boundary. A mass-weighted
contact correction follows the FEM solve, and a displacement guard runs after the
volume update. `--contact_thickness` sets the desired
surface separation (default 0.0005 m); `--piece_contact_stiffness` controls both
self-contact and piece-contact response when `--self-collision` is enabled.
Setting that stiffness to zero disables the response and displacement guard.

Try a Line incision, lift one side with a hold, then release it against the body
or another cut piece. The conservative guard can slow or stop a blocked step;
it is not a general repair of already intersecting geometry or a converged
frictional contact solver. See [the method](method.md) for its scope.

The opt-in full-resolution regression slices the bundled Baymax, replays the
captured simulation through contact, and checks that a common tangential impulse
can still move the cut body:

```bash
NEWTON_TEST_FULL_RESOLUTION=1 NEWTON_TEST_DEVICE=cuda:0 uv run --locked python -m unittest discover \
  -s tests -p test_cut_contact_full_resolution.py -v
```

`--solver neural` steps the cut body with the
[neural soft optimizer](#neural-soft-optimizer) in place of `SolverFEM`; the
cutter, the tools, the holds and the drawing stay the same:

```bash
uv run --locked python -m newton_solver_fem.examples linear_fem_baymax_cut --solver neural
```

`--substeps` and `--solver_iterations` then default to two substeps of five
network iterations per frame; with `--solver cg`, the default, they are four
substeps of up to 30 CG iterations. `--weights` names the network weights and
defaults to the bundled file. `--ground_stiffness` is the floor penalty of
either solver, `--linear_damping` the mass damping of either, and a hold pulls
with the same springs; `--material_damping` belongs to `SolverFEM` and has no
effect on the neural solver. Without `--self-collision` cut surfaces pass
through each other with either solver. Every accepted cut builds the neural
solver anew and records its frame again, as
[the method](method.md#cutting-example) describes. The scripted strokes of
`tools/video_scenarios.py` are timed on the body that `SolverFEM` moves. The
last of them, the plane z = 0.22 m at frame 255, meets only the top of the
body of the neural solver, which was at 0.222 to 0.229 m in the 12 runs in
which it was read. A stroke that passes above the body stops that script: the
last one was accepted in all 22 runs with the solver as
[the method](method.md#cutting-example) measures it, and passed above the body
in 2 of 17 runs before the last iteration of a step treated the small
fragments of a cut.

A hold of the neural solver pulls with a limited force: the weight of the
uncut body plus the force that accelerates it at 9.81 m/s^2, 147 N in the
default scene. In every substep its target is drawn back to within 14.7 mm of
the grip, the limit over the 10,000 N/m of the springs, at the positions that
the substep starts from. A request that the body cannot follow then presses
with about that force. Measured in eleven runs with the head asked 1 m under
the floor for two seconds: the lowest point stayed within 1.0 mm of the floor,
1 to 18 tetrahedra at the grip were pressed almost flat, with det F down to
1e-5, the body slid 0.4 to 0.6 m along the floor, and 90 frames after the
release it lay at rest with det F from 0.69 to 1.07. A pressed tetrahedron
does not always recover: in 6 of 41 runs of this request on `cuda:0`, as
`tests/test_cut_example_neural.py` makes it, one stayed at det F of 5e-5 to
1.5e-4 ninety frames after the release, and that test, which asks for more
than 0.5, fails in such a run. On the CPU, in one run of a shorter request
(one second under the floor, 40 frames after the release), the body recovered
to det F 0.69. Without the limit that
request pushed the body up to 116 mm through the floor and threw it 23 m up in
one run of two. The holds of `SolverFEM`, whose springs are in its matrix,
keep no limit.

While a hold exists the neural solver balances the momentum of no piece, and
the example balances that of every piece that no hold grips, so that such a
piece keeps its own momentum along the floor. Measured in eight runs: a hold
that dragged the body 0.1 m in two seconds left the two arms that had been cut
off within 0.007 mm of where they lay; without that balance they followed the
body by 84 to 90 mm. A piece that is held is not balanced, and with
`--self-collision` no piece is balanced by itself, with a hold or without one
(see the [limits](method.md#limits)): in four runs of that drag with
`--self-collision` the arms moved 7 to 27 mm.

With `--self-collision` the neural solver keeps the cut body apart from
itself:

```bash
uv run --locked python -m newton_solver_fem.examples linear_fem_baymax_cut --solver neural --self-collision
```

Its self-contact acts on a contact surface that lies 0.75 mm, half the contact
radius of 1.5 mm, under every cut face, as
[the method](method.md#self-contact-of-a-cut-body) describes with its limits.
The drawn faces of a cut can therefore overlap: by up to 1.5 mm where the
material next to the cut is not stretched, and by more at single vertices
where it is. The deepest drawn vertex that was measured lay 1.2 mm inside
another piece, in the scripted strokes, a slice in the fall and a half that
was lifted and dropped.

Pairs of the contact surface that lie closer than 0.5 mm at rest are not kept
apart. A cut leaves pairs micrometres apart, which the truncation cannot
move: with them a hold that lifted one half of a sliced Baymax carried the
other half 17 to 113 mm up and threw the body out of the scene in 5 of 13
runs. With the exclusion, in 48 runs with such a hold, the half without a
hold rose by at most 1.9 mm and nothing left the scene.

The contact has no friction, and with `--self-collision` no piece is balanced
by itself, so pieces do not come to rest on each other: they slide off each
other and creep along the floor. Measured: the pieces moved at 0.1 to
4.6 mm/s 2.5 s after the last stroke of the benchmark; one to three pieces
moved faster than 50 mm/s 1.25 s after the last scripted stroke; and under a
hold on the upper half of a sliced Baymax the lower half slid 0.19 m in two
seconds while the held half rested on it, and crept 16 to 29 mm in two
seconds once the held half was lifted off.

`--contact_thickness` and `--piece_contact_stiffness` belong to the
self-contact of `SolverFEM` and have no effect here. Every accepted cut builds
the contact surface anew beside the solver: a cut takes 0.16 to 0.22 s,
against 0.04 to 0.08 s without self-contact (9 and 12 cuts of the cutting
benchmark on `cuda:0`, while one or two other processes used the device). The
panel reports pairs that the detector
dropped from full rows, where the surface is then not guarded, and
`test_final` fails on them, as it does when a particle of the body is farther
than 5 m from the origin; with the rows of the example none were dropped in
ten runs of the scripted strokes. The pieces lie beside each other with
`--self-collision`, and the strokes of `tools/video_scenarios.py` meet them
differently from run to run: in twelve runs the last stroke was accepted in 6
and passed above the body in 5, and in 1 the cutter refused the fifth and the
sixth stroke for want of node copies (`--node_copies`).

`tests/benchmark_cut.py --solver neural` runs the benchmark strokes with the
neural solver and reports its residual in place of the matrix of `SolverFEM`.
For either solver `--cuts_at_start` applies the three strokes before the first
frame, on the undeformed body, `--interpenetration` adds to every sample
how far the surface has passed through the body, and `--self_collision` runs
the example with `--self-collision`; for the neural solver every sample then
holds the tracked pairs, the fullest rows, the dropped pairs and the overflow
count of the pair list of its self-contact.

## Differentiable bear

The default run performs one Adam update on a 300-frame training trajectory,
then displays newly simulated controller inference. It does not replay stored
training positions. Frame checkpoints reduce trajectory storage by recomputing
substeps during the backward pass. The 80 physical substeps per frame and
backward solve make training more expensive than inference.

```bash
uv run --locked python -m newton_solver_fem.examples diffsim_bear \
  --train-iters 1 --sim-steps 300 --save-weights /tmp/bear-controller.npz
uv run --locked python -m newton_solver_fem.examples diffsim_bear \
  --inference --load-weights /tmp/bear-controller.npz
```

`--train-iters`, `--sim-steps`, `--load-weights`, `--save-weights` and `--no-graph`
control the optimization or numerical execution. Gradient support is limited
to the documented fixed-matrix contract; it does not include topology creation.
The [validation guide](validation.md) separates forward simulation, training,
rendering and historical timing results.

## Neural soft optimizer

`neural_soft_optimizer` drops the uncut Baymax from 0.2 m onto a penalty floor
without friction. By default the neural soft optimizer steps it and keeps its
surface from passing through itself. `--solver cg` steps the same mesh, masses,
material and penalty floor with `SolverFEM`, the reference solver, which has no
self-contact in this example; with it the body lands on its feet, topples and
comes to rest lying on the floor. Whether the neural solver brings the body to
the same rest depends on the weights and the budget, and `--test`, described
below, is the check. Both solvers get the same damping coefficient c; over a
step h `SolverFEM` scales the velocity by 1 - c h and the potential of the
neural solver by exp(-c h).

The neural solver evaluates its network with Warp kernels and needs nothing
beyond the packages of the other examples:

```bash
uv sync --locked --extra examples
./run.sh neural_soft_optimizer
./run.sh neural_soft_optimizer --solver cg
```

On a CUDA device for which Warp compiles sm_80 or newer, weights of width 96
and depth 1, as bundled, run as tensor-core kernels in FP16. Warp compiles
them with its other kernels at the first run and keeps them in its kernel
cache. Other weights, older CUDA devices and the CPU run the network as FP32
Warp kernels, and so does a device on which the native code of the
tensor-core kernels does not build or load: the solver then gives a
`RuntimeWarning` with Warp's message. `SolverNeuralSoftOptimizer` takes
`network="float32"` or `network="tensor_core"` to ask for one of the two,
the latter raising where it cannot run, and its attribute `network` names
the kernels in use. On a machine with several CUDA devices Warp, where it
emits PTX, compiles for the oldest of them that is sm_75 or newer, so beside
an sm_75 card a newer one runs the FP32 kernels unless
`wp.config.ptx_target_arch` is set to 80 or more before the first kernel is
compiled; this is read from Warp 1.20.0 and was not run. The tensor-core
kernels were run on one device, an NVIDIA GB10 (sm_121).
The Docker image is built as for the other examples; the neural solver needs
no package of its own.

`--substeps` sets the substeps per 1/60 s frame and `--iterations` the network
iterations per substep, or with `--solver cg` the cap of CG iterations; zero
selects the default of the solver. `--self-collision` is the default of the
neural solver; `--no-self-collision` lets the surface pass through itself, and
tetrahedra are still kept from inverting. `--solver cg` has no self-contact and
ignores the option and `--weights`, which loads another file written by
`save_weights` for the neural solver. `--young_modulus`, `--density`,
`--linear_damping`, `--drop_height`, `--gravity` and `--ground_stiffness` are
those of the cutting example.

Right-drag the body to lift it, with either solver. Releasing the button leaves
a spring hold at a green marker; middle-click the marker or choose **Clear
holds** to release it. Esc cancels the grab in progress. Up to 16 holds can be
placed, and the panel shows how many there are. A hold that the body overloads
lets go by itself, as described below, and the panel counts those holds. A
middle-drag still moves the
camera, and the other viewer controls handle camera movement and pause. The
pick tool takes a middle click only without a modifier, and on X11 pyglet
reports NumLock and CapsLock as modifiers of a mouse click: a click sent with
either bit left the hold in place, so with one of them on use **Clear holds**.
This was read in pyglet and sent to the tool, not tried in a window.

The holds are the `MaterialHolds` of the cutting example. A hold joins a patch
of the surface, here of 0.03 m radius, by springs of 10,000 N/m in total to a
target. Three points describe a hold. Its request is the point that the
pointer asks for, in the plane through the grabbed point that faces the
camera; the green marker of a released hold is drawn there. Its target is the
point that the springs pull towards; it follows the request at no more than
0.5 m/s. Its grip is where the patch is: the mean of the patch points,
weighted by area, each less its offset from the grabbed point at the press.
The springs pull with 10,000 N/m times the distance from the grip to the
target. The patch keeps the shape it had when it
was grabbed and does not turn. `SolverFEM` takes the springs and their dampers
into its matrix and its forces. For the neural solver the energy of the springs
is one more term of the potential, without the dampers. While a hold exists the
example switches the momentum balance of the neural solver off, because the
balance would cancel the pull of a hold along the floor. Grabbing and releasing
write arrays that the recorded frame reads; the CUDA graph is not recorded
again. A body that hangs at rest from one hold has its grip m g / k = 7.4 mm
below the marker.

Below, det F is the determinant of the deformation gradient of a tetrahedron,
its volume divided by its rest volume: 1 in the rest shape, 0 for a flat
tetrahedron and negative for an inverted one. The body lying at rest has a
smallest det F of 0.65 to 0.69, depending on how it came to lie.

Five settings limit what a request does that the body cannot follow. They come
from runs at the default budgets in which the head, an arm, a foot or the belly
of the body was grabbed, and they leave the cases listed after them:

- In every substep the target is drawn back to within 14.7 mm of the grip, at
  the positions that the substep starts from. There the springs of a hold pull
  with at most 147 N in the default scene, the weight of the body plus the
  force that accelerates it at 9.81 m/s^2. The step then moves the body, so
  the bound does not hold at the end of a frame: up to 203 N, 1.4 times the
  limit, were measured there with the neural solver and 0.6 times the limit
  with `SolverFEM`. Without this limit a request 0.6 m below the floor sent
  the body of the neural solver off at 45 to 51 m/s.
- A hold lets go when the body has drawn its target more than 0.05 m away from
  its request, or, while the target is on its way there, more than 0.05 m
  back from where it had come to: a grab in progress ends, a released hold
  disappears with its marker, and the panel counts the holds that let go. The
  example checks this after every frame. The limit above makes
  the target follow a body that the hold cannot keep, and this rule ends that.
  A hold pressed on a foot of the falling body is such a case with the neural
  solver. Without the rule the body left with the target in three of four
  runs, more than 2 m from the marker within five seconds, and in all four a
  tetrahedron was below det F 0.1 in 93 to 98 % of the frames of the hold.
  With it the hold let go after 19 or 20 frames, a tetrahedron was below 0.1
  in 15 to 18 frames, and the body came to rest on the floor with det F 0.65.
  A released hold cannot be removed during a grab; it lets go when that grab
  has ended.
- The request of a grab goes down by no more than the height of the lowest
  vertex of the body above the floor at the moment of the grab, and the marker
  of a hold that is released lower is drawn where the request was kept. A body
  that lies on the floor when it is grabbed is therefore dragged along it and
  cannot be pressed into it. With the force limit alone such a press left
  tetrahedra of the neural solver almost flat, det F between 1e-5 and 3e-4,
  and inverted tetrahedra of `SolverFEM` for as long as it lasted. The height
  is taken once, at the grab, so a body that was grabbed in the air can be
  lowered by it also after it has stretched, turned or landed under the hold.
  Held by the belly from its first frame, the body of the neural solver hung
  with its feet on the floor; the request then went down the 0.2 m of the
  grab, and the body was pressed onto its legs with det F down to 0.06.
- The patch has a radius of 0.03 m, against 0.08 m in the cutting example. With
  0.08 m, lifting the lying body by the head by 0.3 m inverted tetrahedra of
  `SolverFEM`, and they stayed inverted while the body hung at rest; with
  0.04 m they still inverted for 14 frames when the request then jumped 0.3 m
  sideways. With 0.03 m the smallest det F of that lift and jump, in three
  directions, was 0.20 with `SolverFEM` and 0.09 with the neural solver, and
  0.35 with the body hanging at rest. The targets of these runs followed at
  1 m/s.
- The target follows the pointer at no more than 0.5 m/s, against 1 m/s in the
  cutting example. At 1 m/s a drag of the lying head by 0.125 m along the
  floor inverted tetrahedra of `SolverFEM` for up to 7 frames in three of four
  directions; at 0.5 m/s the smallest det F of those four drags was 0.30.

With these settings no measured run of the neural solver inverted a
tetrahedron, but they do not make every grab harmless:

- The patch of a hold does not turn, so a body that turns under its hold
  twists the material at the grip. The lying body, dragged 2 m by the head
  along its own axis and away from its feet, turned 2 degrees and kept det F
  at 0.68 with both solvers. Dragged 2 m across its axis it turned to trail
  behind its head, by up to 75 degrees with the neural solver and 77 with
  `SolverFEM`. At 60 degrees the smallest det F was 0.11 to 0.12 with either
  solver. From 67 to 69 degrees on, after 1 to 1.25 m of the drag, the
  neural solver had a tetrahedron below 0.03, below 0.1 in 177 of the 270
  frames and never inverted, and `SolverFEM` had an inverted one, in 124 of
  the 270 frames with det F down to -0.37. A mouse drag of the head 2 m to
  the right of the default camera is such a drag: a tetrahedron was
  below 0.1 in 212 of 270 frames with the neural solver and inverted in 183
  with `SolverFEM`, with det F down to -0.83, and one second after the
  release both solvers were back at 0.69. With the pointer kept at the end of
  that drag, the twisted body of the neural solver went on after the target
  had arrived and drew it along, and the hold let go 0.6 to 1.1 s after the
  arrival; without the rule by which a hold lets go, the body was still flat
  and moving ten seconds after it, the target 0.27 to 0.32 m from the
  request. `SolverFEM`
  kept the hold and its inverted tetrahedra, with det F -0.63 three seconds
  after the arrival. A body that is grabbed upright and
  comes to lie has turned a quarter turn under its hold: lowered to the floor
  by a hold on its arm, the body of the neural solver had a tetrahedron below
  0.1 in 96 of 120 frames, at a quarter of the force limit.
- An arm of the falling body carries it with the neural solver: the hold
  stayed, with a tetrahedron below 0.1 in 18 to 36 of the frames in which the
  body swung. After that hold was released, the falling body had a
  tetrahedron below 0.1 in 107 of the next 120 frames. A foot does not carry
  the body: the hold lets go as described above.
- `SolverFEM` has no guard against inversion, and its hold forces stayed
  below the limit, so no hold of it let go. It inverted tetrahedra in the
  drags across the body above; under a hold on a foot of the falling body, in
  285 of 300 frames and still at rest, with det F -0.25; under a hold on an
  arm, in 18 of 300 frames; and after that hold was released, in 107 of the
  next 120 frames, when no hold existed.
- A second hold pushed 0.6 m through the lying body past another one squeezes
  it between the two. `SolverFEM` inverted tetrahedra in 107 of the 120 frames
  of the push, with det F down to -0.52, and they stayed inverted until a hold
  was released. The neural solver kept every tetrahedron positive but almost
  flat, with a smallest det F of 3e-5 and a tetrahedron below 0.1 in 108 of
  the 120 frames; the pushed body drew the target of the first hold along,
  that hold let go when the button went up, and 6 frames later no tetrahedron
  was below 0.1.

On CUDA one frame of physics is one CUDA graph, with either kind of kernels.
With `--device cpu` the neural solver steps eagerly through the FP32 kernels
and is far from interactive: 1.15 s per frame at the default budget on the
CPU of the GB10 (median of the first 8 frames with Warp 1.20.0, at a load
average of 8 on its 20 cores).

The panel names the solver, whether the neural solver runs with self-contact,
and the budget, and shows the live physics time per frame: the wall time from
the launch of the frame's graph to the end of a device synchronisation,
averaged over the last 60 frames. The device is synchronised before the timer
starts, so rendering is not part of it, and it is not the playback rate of a
recording.

For both solvers the panel also shows the residual of the frame's last substep:
the root mean square over the free vertices of the gradient of the incremental
potential [N] at the state the substep ended in. It is read four times per
second, outside the timed step. The neural solver reports it with its
self-contact penalty. For `--solver cg` the example evaluates the same
potential, without self-contact, between the states before and after the
substep. The two damping factors differ; with that, the tolerance of CG and
rounding, about 1e-4 N remain in free fall at the default four substeps. For
both solvers the potential includes the energy of the springs of the holds,
with their targets where the last substep left them; the dampers that the
holds have with `SolverFEM` are not part of it. For
the neural solver the panel also shows the number of surface pairs that were
dropped because a contact row was full, and the number of detections whose
pairs did not fit the detector's pair list. Such a detection drops no pair and
only slows the contact kernels; `--test` prints the number and does not fail
on it.

`--test` is the acceptance check of a solver, a budget or new weights. At the
end of the run it asks for a finite state, no inverted tetrahedron, a centre of
mass that is within 0.01 m horizontally of where it started and, for the neural
solver, no dropped surface pair; these apply with any arguments. The floor has no
friction and gravity is vertical, so no force moves the centre of mass
sideways: with `--solver cg` it is 0.05 mm from its start after 180 frames. The
neural solver meets the bound through its `balance_momentum` option, which the
example switches on: with it the centre stays within 0.1 mm over six seconds
at every budget tried, without it the same budgets drifted 2 to 96 mm. The
check also asks that the body of the default scene lies at rest: no vertex
faster than 0.1 m/s after any of the last 60 frames, the lowest vertex within
2 mm of the floor and the lying body between 0.295 m and 0.326 m high.

The run must therefore last until the body has lain still for 60 frames, and
how long that takes depends on the solver, the mode and the budget. The table
gives the smallest `--num-frames` with which `--viewer null --test` exited
with status 0 on CUDA with the bundled weights; with one frame less it exited
with status 1. Judged by the same conditions after every frame, each of these
runs also passed at every later frame up to 600, and up to 300 with
`--solver cg`. The last column is the range of the first passing frame over
six runs of 420 frames: the example as it is and five runs that differ from
it by one FP32 unit in one coordinate of one vertex, changed after frame 9 or
after frame 37.

| Arguments | Smallest passing `--num-frames` | In six runs |
| --- | --- | --- |
| `--solver cg` | 167 | not measured |
| none (2 substeps of 5 iterations) | 151 | 151 |
| `--substeps 1 --iterations 10` | 171 | 171 to 172 |
| `--substeps 4 --iterations 5` | 156 | 156 |
| `--substeps 2 --iterations 10` | 152 | 152 |
| `--substeps 1 --iterations 5` | 202 | 202 to 210 |
| `--no-self-collision` | 211 | 211 to 215 |
| `--no-self-collision --substeps 1 --iterations 10` | 220 | 220 to 221 |
| `--no-self-collision --substeps 1 --iterations 5` | 313 | 312 to 313 |

A run of 180 frames is long enough for the first five rows and too short for
the last four: `--substeps 1 --iterations 5 --num-frames 180 --test` exits
with status 1 and reports a vertex at 0.370 m/s in the last 60 frames, while
the fastest vertex after frame 180 itself moves at 0.017 m/s. After a change
of `--substeps`, `--iterations`, the mode or the weights, give `--num-frames`
a larger value; without the option this example runs 600 frames. More frames
do not help where the body does not come to rest. With
`--no-self-collision --substeps 4` the check passed from 168 frames on the
command line and from frame 168 or 169 in five of the six runs; in the sixth
a vertex still moved at 0.12 m/s in the last 60 of its 420 frames.
[The method](method.md#predictor-and-network) names the budgets at which runs
of 900 frames did not come to rest.

## Training the neural soft optimizer

`tools/train_neural_soft_optimizer.py` trains the network weights that
`neural_soft_optimizer` loads. Training is self-supervised: it needs no data
set and no reference solver, only the bundled meshes. It runs in Warp kernels
and needs no torch. Install the extra `examples`, for USD loading; a CUDA
device is needed for a practical rate:

```bash
uv sync --locked --extra examples
uv run --locked python tools/train_neural_soft_optimizer.py \
  --output weights.npz --checkpoint training.npz --log training.jsonl
```

| Argument | Default | Meaning |
| --- | --- | --- |
| `--output` | required | Weights file (`.npz`) in the format of `save_weights`, written with every checkpoint. |
| `--checkpoint` | required | Resume file (`.npz`) that holds the whole run. If it exists, the run continues from it. |
| `--steps` | 500000 | Training steps of the whole schedule. One more horizon is unlocked every 1 % of them and the stiffness ramp covers the first 20 %. |
| `--budgets` | 10 20 30 | Network iterations per time step; every episode draws one of them. |
| `--scenes` | `broad` | Ranges of material, loads and start state. `broad` is the distribution of `SceneDistribution`; `baymax` narrows it around the Baymax example. |
| `--seed` | 20261210 | Seed of the random blocks, the initial weights and every draw. |
| `--width` | 96 | Channels of the network, a positive multiple of 8. |
| `--depth` | 1 | Graph blocks of the network. |
| `--device` | `cuda:0` | Warp device. |
| `--log` | none | JSON lines file to which the progress records are appended. |
| `--log-every` | 100 | Training steps between progress records. |
| `--checkpoint-every` | 10000 | Training steps between checkpoints. |

By default the network has width 96 and depth 1, the size that the tensor-core
kernels of the solver serve; the solver evaluates weights of another size
with its FP32 kernels. The pool holds twelve meshes: the
bundled Baymax four times and once at half size, five random blocks of about
500 to 4,000 vertices, and the bundled sphere and box. Self-contact acts in
the five Baymax slots and in three of the block slots.
[The method](method.md#training) gives the loss, the schedules, the `broad`
scene ranges and the known differences between training and the solver.
`--scenes baymax` draws a Young's modulus of 10 to 60 kPa, a Poisson ratio of
0.25 to 0.35, a density of 100 to 400 kg/m³, a mass damping of 2 to 8 1/s, a
floor penalty of $10^7$ to $4\cdot10^7$ N/m³ and step sizes of 1/60, 1/120
and 1/240 s; its episodes always have gravity and a floor, a uniform material
and no fixed patch.

Every `--checkpoint-every` steps and at the end the tool writes the resume
file to `--checkpoint` and the weights of that checkpoint to `--output`. Both
are complete under a `.partial` name before either replaces its predecessor.
Every `--log-every` steps the tool prints one line and appends one record to
`--log`:

- `step` and `learning_rate`;
- `convergence`: per budget, the running mean over the completed time steps
  of that budget of log10 of the gradient's root mean square at the end of a
  time step over that at its start iterate. It is `null` before the first
  sample, and time steps that end in a degenerate state or with a residual
  that is zero or not finite are left out;
- since the last record: `valid_fraction`, the share of episodes whose update
  was accepted; `degenerate_episodes`, the number replaced for stretched
  edges, inverted tetrahedra or leaving the region; `dropped_contacts`, the
  number of self-contact pairs that found no room in their rows; and
  `steps_per_second`.

The printed line ends with `DROPPED n self-contact pairs` when the records
since the last line dropped any.

To resume, run the same command again. If the `--checkpoint` file exists the
run continues at its step and the weights of the checkpoint are written to
`--output` anew. A checkpoint names its run: `--steps`, `--budgets`, `--seed`,
`--width`, `--depth` and `--scenes` must be those of the first run, and a
checkpoint written for other values or other meshes is refused before
anything is restored: the tool prints the reason as its error, ends with exit
code 2 and leaves both files as they are. The reason names the fields of
`TrainingConfig` that differ; the tool derives `horizon_unlock_steps` and
`ramp_steps` from `--steps`, so they can appear beside `steps`. A damaged
checkpoint is refused in the same way. The log
receives the record
`{"step": s, "resumed": true}` and then repeats the step numbers that the
interrupted run logged beyond its checkpoint. The checkpoint holds the
network, both optimizers, the step count, the random generator and the pool
with every episode, so a resumed run continues the interrupted one bit for
bit, and two runs of one seed take the same steps bit for bit, on one device
with one installation; [the method](method.md#training) says where that was
measured and where it ends. A `.pt` checkpoint that an earlier version wrote
with torch is refused with that reason; such a run starts anew. Ctrl+C ends
the run with exit code 130 and saves nothing; the last checkpoint resumes it.
A parameter of the network that is not finite ends the run with that error
and saves nothing either.

The learning rate falls along half a cosine over `--steps` and is small only
near the end, so weights written at an earlier checkpoint are not the result
of the run. Choose `--steps` for the time that is available instead of
stopping a longer run early.

Measured rate on an NVIDIA GB10 with the default pool, budgets and scenes,
always while other jobs kept the GPU busy: in a schedule of 2,000 steps,
timed in chunks of 50 steps, 7.2 steps/s in the median, 10.5 steps/s at the
10th percentile of the step time and 13.9 steps/s in the fastest chunk; in a
schedule of 1,000 steps under a heavier load 4.0, 4.5 and 4.6 steps/s. The
torch trainer of the earlier version, in the same processes and in
alternating chunks, was faster: this trainer took 1.29 and 1.32 times its
step time in the median over the rounds of the two runs. The rate on an idle
GPU and a run of the default 500,000 steps have not been timed. After 100
steps the trainer held 860 MiB of Warp's memory pool on the GPU.

To make a weights file the example's bundled asset, try it first and then
copy it over the asset:

```bash
uv run --locked python -m newton_solver_fem.examples neural_soft_optimizer \
  --weights weights.npz --viewer null --num-frames 360 --test
cp weights.npz src/newton_solver_fem/examples/assets/neural_soft_optimizer.npz
NEWTON_TEST_DEVICE=cuda:0 uv run --locked python -m unittest \
  tests.test_example_neural_soft_optimizer -v
```

`--test` checks that the body comes to rest as described under
[Neural soft optimizer](#neural-soft-optimizer); the example's tests also
compare its free fall with backward Euler. Record in
`src/newton_solver_fem/examples/assets/README.md` what the bundled weights
were trained with.

## A network inside the step

`tensor_core_mlp` shows what `TensorCoreMLP`, a building block of this
package, gives a Newton step. 262,144 particles without contact start at rest
in a tube around the z axis. In each of the four substeps of a 1/60 s frame a
Warp kernel writes the position and the velocity of every particle, divided
by 2 m and 16 m/s, as a row of six network inputs; a multi-layer perceptron
(MLP) with the layer sizes 6-128-128-3 and SiLU writes the force of every row
into `state.particle_f`, which it takes as rows of three floats through
`particle_f.view(wp.float32)`; and `newton.solvers.SolverSemiImplicit`
integrates. The cloud contracts onto a ring and turns around the axis. The
spring of the force is at rest 1 m from the axis, and the turn widens the
ring to about 1.45 m: after 1,200 frames the particles were 1.435 to 1.460 m
from the axis and turned at 1.51 rad/s. On a CUDA device a frame is one CUDA
graph. The example needs nothing beyond the packages of the other examples:

```bash
./run.sh tensor_core_mlp
./run.sh tensor_core_mlp --kernels float32
./run.sh tensor_core_mlp --viewer null --num-frames 600 --test
```

Nothing is trained. The two hidden layers are drawn from a fixed seed, and
the last layer is a ridge least-squares fit, made in NumPy at start-up, to an
analytic force: a spring towards the ring, a swirl around the axis and a
damper, `ring_force` in the example. The fit stands in for training. The
example prints its error, `relative error of the fit 3.3 %`: the root mean
square of the difference between the network and the analytic force over
65,536 fresh states, as a fraction of the root mean square of that force.

`--kernels tensor_core` evaluates the network with `TensorCoreMLP` and raises
where it does not run. `--kernels float32` evaluates it with `Float32MLP`,
the same function as one plain float32 Warp kernel per layer. `--kernels
auto`, the default, takes the first where it runs and the second elsewhere,
so `--device cpu` works. `--particles` sets the number of particles. On the
CPU pass a small number: 4,096 particles took 0.30 s per frame there and 256
took 19 ms (minimum and median of 20 frames, two runs each).

The panel names the kernels in use, the fit error and the live physics time
of a frame, averaged over the last 60 frames: the wall time from the launch
of the frame to the end of a device synchronisation. Beside a viewer that
draws, that time is longer than the physics alone, because the GPU still
draws the 262,144 spheres of the last picture when the graph starts: with an
off-screen GL viewer of 960 x 540 pixels on the device named below, 300
frames of `TensorCoreMLP` took 6.0 ms each at the least and 6.4 to 6.5 ms in
the median (two runs), and 1.24 ms at the least and 1.28 ms in the median
when OpenGL was made to finish the picture before the step. The recorded clip
is such a run; its playback rate is not a measurement.

`--test` puts the particles back and steps the frames of the run again, a
frame of each kernel set in turn; where `TensorCoreMLP` does not run it steps
the float32 kernels alone. It prints the physics time of a frame of each as
the minimum and the median over the frames, and their ratio. Then both
networks give the forces of the same rows, the final state of the run, and
it prints the largest difference between a force of one and the same force
of the other, beside the difference it allows. For 600 frames; the times are
those of a run with Warp 1.17.0 without other load on the GPU, and the last
line was the same with Warp 1.17.0 and with Warp 1.20.0:

```text
TensorCoreMLP 6-128-128-3: 1.153 ms of physics per frame (minimum of 600 frames; median 1.173 ms)
Float32MLP 6-128-128-3: 155.056 ms of physics per frame (minimum of 600 frames; median 160.746 ms)
Ratio of the two: 135 by minimum, 137 by median
Largest difference of the forces of the two: 0.0404 N; float16 rounding allows 0.1398 N
```

It fails if a position or a velocity is not finite, or if that difference is
above what it allows. Float16 keeps 11 significant bits, so one rounding is
off by up to $2^{-11}$ of the value. The check allows 32 such roundings of
the largest force of the start, 8.95 N. The forces of the two kernel sets
differed by 0.028 to 0.048 N, 6.4 to 11 roundings, on 13 states of each of
the two runs of 600 frames; the comparison does not depend on the length of
the run.

The positions of the two runs are not compared, because they drift apart
without limit. The two rings have the same radius and turn at slightly
different rates: with 20,000 particles, 1.4490 m at 1.511 rad/s with
`TensorCoreMLP` and 1.4499 m at 1.513 rad/s with `Float32MLP` from frame
1,200 on. The largest distance between a particle of one run and the same
particle of the other was 4.1e-6 m after one frame, 2.0e-4 m after ten,
1.9e-2 m after 300, 3.8e-2 m after 600 and 0.32 m after 6,000, which is
about 3 mm/s.

### What a Newton solver gains

All of the following was measured on one NVIDIA GB10 (sm_121) with Warp
1.17.0 and Newton 1.7.0, at the default 262,144 particles and with the null
viewer, as wall time between two synchronisations of the device. `nvidia-smi`
showed no other load on the GPU when a run started.

- **A network in the step with Warp alone.** There is no torch and no second
  runtime. The layers are NumPy arrays, the rows are Warp arrays, and an
  array of `wp.vec3` is rows of three through `array.view(wp.float32)`,
  without a copy.
- **One launch and no array between the layers.** `TensorCoreMLP` keeps the
  hidden activations in registers. `Float32MLP` launches one kernel per layer
  and holds the activations of this network in two arrays of 262,144 x 128
  floats, 128 MiB each.
- **One CUDA graph with the solver step.** The four substeps of a frame, each
  the feature kernel, the network and `SolverSemiImplicit`, are recorded with
  `wp.ScopedCapture` and replayed as one graph. Replaying took 1.13 and
  1.14 ms where the same launches made one by one took 1.15 and 1.17 ms
  (minima of 200 alternated rounds in each of two runs; medians 1.14 and
  1.15 ms against 1.16 and 1.18 ms). A frame is twelve launches of 262,144
  threads or more, so the graph saves little here; what the example shows is
  that the network does not stand in the way of one.
- **The same bits on replay.** After a restart the same frames give the
  positions and velocities of the first run bit for bit, with either kernel
  set, on CUDA and on the CPU: `tests/test_example_tensor_core_mlp.py` checks
  it over five frames of 4,096 particles.
- **Speed.** With `--test` over 600 frames, in three runs, a frame of physics
  took 1.15 to 1.18 ms with `TensorCoreMLP` and 155 to 159 ms with
  `Float32MLP` (minima; medians 1.17 to 1.19 ms and 160 to 161 ms), which is
  132 to 135 times as long by minimum and 134 to 137 times by median. Other
  load on the GPU moves the medians more than the minima. The four network
  evaluations of a frame alone took 0.83 ms against 155 and 156 ms (minima
  of 200 alternated rounds in two runs; 186 and 188 times as long, 190 and
  191 by median), and the feature kernels and the integration 0.34 ms.

`Float32MLP` is the plain reference: one thread per row and output, and no
tuned float32 implementation. The float32 layer kernels of the neural soft
optimizer, which take four rows and four outputs per thread, were 4 and 12
times as fast as it at the two sizes measured, so against such kernels
`TensorCoreMLP` was 31 and 20 times as fast and not 135; see
[Networks on tensor cores](method.md#networks-on-tensor-cores), which gives
those times and the times of a perceptron alone.

The limits. `TensorCoreMLP` needs a CUDA device for which Warp compiles sm_80
or newer, and it was run on one device, the GB10; everywhere else the
example runs the float32 kernels. The outputs are at most 256 wide, and a
hidden layer wider than 256 units has to stand between two layers of at most
256, where it is computed 64 units at a time. Inputs,
weights and hidden activations are rounded to float16, which keeps about
three digits: the inputs have to be scaled to order one, as the example
scales them, and a row with an input of 65,520 or more in size gets NaN
outputs. There are no gradients through an evaluation. The kernels are
native CUDA code that Warp compiles through a build option it marks
experimental, as found in Warp 1.17.0 and 1.20.0.

Another network. A perceptron is the one network with a public name. A
network with a LayerNorm, a residual, a mean over the neighbours of a row or
a mean over all rows is declared inside this package as a list of steps in
Python, from which the same code writes its kernel; the network of the neural
soft optimizer is declared that way and has no native code of its own.
[Networks on tensor cores](method.md#networks-on-tensor-cores) lists the
steps and shows a residual block in nine of them.

## Optional CUDA preconditioning

Use the ordinary public API; configure options before warming and capturing a
step graph:

```python
solver = SolverFEM(model, solver_type="cg", preconditioner_type="block_diag")
solver.linear_solver_chebyshev_degree = 4
solver.linear_solver_chebyshev_ratio = 256.0
```

This selects Chebyshev preconditioning, or block FSAI for a supported compact
fixed-node solve. Degree zero is the default plain block-Jacobi baseline.
`linear_solver_compact=False` disables the free-node reduction. These options
need conditional CUDA graphs; other devices retain their existing solve.
Warm again and recapture after changing these settings. Keep the same timestep,
mesh, tolerance, substeps and iteration cap when comparing live performance.
Use `nsys/profile_examples.py`; its raw CUDA/NVTX traces and generated reports
belong under ignored `nsys/results/`. No speedup is implied by fewer iterations.
