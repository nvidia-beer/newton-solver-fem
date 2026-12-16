# Example guide

The launcher discovers the runnable examples below. Their geometry is
bundled under `src/newton_solver_fem/examples/assets/`; no external source
checkout is required. See the [main example gallery](../README.md#examples)
for recorded demonstrations. Movie playback rate is not live simulation speed.

| Example | What it demonstrates | Source |
| --- | --- | --- |
| `linear_fem` | Six Tet4/Hex8 solids deform under gravity and floor contact. | [Example and options](../src/newton_solver_fem/examples/example_linear_fem.py) |
| `soft_baymax_neural` | A learned optimizer steps a soft Baymax that the mouse cuts, lifts and holds; its weights can be trained further before the run. | [Example and options](../src/newton_solver_fem/examples/example_soft_baymax_neural.py) |
| `soft_baymax_cg` | `SolverFEM` with conjugate gradients steps the same Baymax with the same tools and holds; nothing is trained. | [Example and options](../src/newton_solver_fem/examples/example_soft_baymax_cg.py) |
| `diffsim_bear` | Optimize tetrahedral activation through the fixed-matrix adjoint, then simulate the controller. | [Example and training options](../src/newton_solver_fem/examples/diffsim/example_diffsim_bear.py) |
| `tensor_core_mlp` | A multi-layer perceptron (MLP) evaluated on tensor cores inside the step gives 262,144 particles their force; the plain float32 kernels are selectable for comparison. | [Example and options](../src/newton_solver_fem/examples/example_tensor_core_mlp.py) |
| `train_neural_soft_optimizer` | Trains the network of the neural soft optimizer from random initial values, in the terminal; `soft_baymax_neural` runs the weights it writes. Needs PyTorch and about 1.5 hours on a GPU. | [Example and training options](../src/newton_solver_fem/examples/example_train_neural_soft_optimizer.py) |

## Setup

Install the `examples` extra for the OpenGL viewer and USD loading:

```bash
uv sync --locked --extra examples
./run.sh
```

Use `./run.sh --list` to list examples, or `./run.sh <example>` to select one directly.
After `soft_baymax_neural` or `soft_baymax_cg` is chosen in the menu, it asks whether to run with
self-collision and with cutting tools; Enter keeps the defaults (cutting tools, and self-collision in
`soft_baymax_neural` only).
An example named on the command line is asked nothing and takes its options from there.
`./run.sh` installs the `examples` extra and what the chosen example needs beyond it: PyTorch, the
extra `train`, for `train_neural_soft_optimizer`.

On Linux, for Docker use `./docker/build.sh`, then `./docker/run.sh --list`,
`./docker/run.sh <example>` or `./docker/run.sh` for the same menu with the
same questions. Visual Docker runs require a local X11 display and
readable `XAUTHORITY`. For supported CPU/headless scenes, use
`./docker/run.sh --cpu --headless <example>`. An image holds the extras it
was built with: `train_neural_soft_optimizer` needs one built with
`./docker/build.sh -- --build-arg TRAIN="--extra train"`.

Locally, choose an example with
`uv run --locked python -m newton_solver_fem.examples <example>` and append
`--help` for its options. Use `--device cpu` to select CPU execution, or
`--viewer null --num-frames N` for a finite run without OpenGL. These options do
not remove the simulation or, for the bear's default mode, its training work.

### macOS (Apple Silicon)

Use a native arm64 terminal on macOS 14 or newer. Install `uv` (for example,
`brew install uv`); it can install the project's Python 3.12. Docker is not
required.

```bash
uv sync --locked --extra examples
./run.sh linear_fem --viewer null --num-frames 2 --test
./run.sh linear_fem --mode hex
./run.sh tensor_core_mlp --particles 256
```

Warp selects the CPU automatically on macOS. CUDA graphs, CUDA tensor-core
kernels and Nsight CUDA profiling are not available. The neural examples
default to float32 Warp kernels, and optional PyTorch training runs on the CPU.

To run Baymax's neural optimizer on the Apple GPU:

```bash
./run.sh soft_baymax_neural --network metal
./run.sh soft_baymax_neural --network metal --viewer null --num-frames 2 --test
```

The launcher installs the optional `metal` extra for those commands. With
`--network metal` alone, the GPU runs inference; tetrahedral physics, contact
and cutting stay on the CPU. Large surfaces automatically use up to eight
CPU workers for contact. Metal supports the bundled Baymax architecture (width 96, one graph
block), including custom weights that fit in FP16. For other architectures, use
`--network float32` or omit the option.

For the experimental **GPU physics and inference** path, run:

```bash
./run.sh soft_baymax_neural --metal-physics
./run.sh soft_baymax_neural --metal-physics --viewer null --num-frames 30 --test
```

This selects the Metal network automatically. Keep self-collision enabled.
Newton's state arrays still live on the CPU; do not set `--device metal`.
The time step runs on the Apple GPU, including FEM forces, contact, projection,
grips and the ground. Cutting, topology rebuilds and host orchestration stay
on the CPU. This is an MLX/Metal backend, not Core ML or the Neural Engine.
Different rounding can change the trajectory and what a later stroke cuts.
Use the hybrid `--network metal` mode for the Warp reference behavior.

To time live physics through the six scripted cuts and compare against serial
CPU contact with the same Metal network, run from the repository root:

```bash
uv run --locked --extra examples --extra metal python -m tests.benchmark_metal --compare
```

Omit `--compare` for just the optimized run. The benchmark reports cut times
separately, checks signed volume ratios, and in comparison mode requires
identical hashes of particle states and ordered contact lists.
Replace `--compare` with `--metal-physics` to time the GPU step. Use
`--audit-contacts` to compare every GPU search to Warp at identical proxy
positions instead of timing it.

The default scenes and training schedules were sized for an NVIDIA GPU:
start with a small particle count for `tensor_core_mlp`, try `soft_baymax_cg`
before `soft_baymax_neural`, and use `diffsim_bear --inference` to skip bear
training. Use `--viewer null` with a frame limit in a terminal without a GUI
session.

To run the CPU test suite, including the PyTorch trainer:

```bash
uv sync --locked --extra examples --extra train
NEWTON_TEST_DEVICE=cpu uv run --locked --extra examples --extra train python -m unittest discover -s tests -v
```

The [known Baymax instability](validation.md#open-points-of-the-baymax-examples-2026-12-13)
can fail the full suite on CPU as well as CUDA.

For recording, install `ffmpeg` and pass `--device cpu` explicitly to
`tools/record_examples.py`. Keep laptop recordings separate from the README
workloads:

```bash
uv run --locked --extra examples python tools/record_examples.py tensor_core_mlp \
  --device cpu --frames 12 --output-dir .cache/mac-recordings -- --particles 256
```

## Tet4 and Hex8 solids

`linear_fem` defaults to the six-body showcase. `--mode tet` or `--mode hex`
selects one element family. Materials and numerical budgets are illustrative;
"linear" refers to the shape functions, not a linear constitutive force.
The ordinary viewer controls handle camera movement and pause.

```bash
uv run --locked python -m newton_solver_fem.examples linear_fem --mode hex
```

## Soft Baymax

`soft_baymax_neural` and `soft_baymax_cg` drop the tetrahedral Baymax (8,965
vertices, 38,730 tetrahedra) from 0.2 m onto a penalty floor without friction
and let the mouse cut, lift and hold it. The
[neural soft optimizer](method.md#neural-soft-optimizer) steps the body of the
first, with network weights that the example can train further before it
runs; `SolverFEM` with conjugate gradients steps the body of the second, and
nothing is trained there. The body, the cutter, the tools, the holds, the
drawing and the panel are the same code for both
([_soft_baymax.py](../src/newton_solver_fem/examples/_soft_baymax.py)), and
the cutter builds the body whether or not a cut is ever made:

```bash
uv run --locked python -m newton_solver_fem.examples soft_baymax_neural
uv run --locked python -m newton_solver_fem.examples soft_baymax_cg
uv run --locked python -m newton_solver_fem.examples soft_baymax_neural --cutter_mode none
```

In both examples the uncut body lands on its feet, topples and comes to rest
lying on the floor. Measured on `cuda:0` at the default budgets, one run of
300 frames each: no vertex was faster than 0.1 m/s after frame
91 in `soft_baymax_neural` and after frame 107 in
`soft_baymax_cg`, and the centre of mass ended 0.003 mm and
0.014 mm beside where it started. The neural soft optimizer leaves the
lowest vertex 0.23 mm under the floor; `SolverFEM` at its default
budget lets the body sink 32.3 mm into the penalty floor.
[test_example_soft_baymax.py](../tests/test_example_soft_baymax.py) asserts
for both examples that the body falls as backward Euler prescribes, comes to
rest where it fell and is lifted by the mouse.

### Cutting tools

Both examples start with the cylinder tool; `--cutter_mode line` or
`--cutter_mode sphere` starts with another. Left-click to drill through
the body. Choose **Line**, left-drag and release for an incision; choose
**Sphere** and hold the left button to carve along the initial viewing
direction. Right-drag to lift material. Releasing creates a spring hold at a
green marker; middle-click the marker or choose **Clear holds** to release it.
A hold whose material an edit removes is released by that edit, with its
marker; a grip that is being dragged then ends without one.
**Reset body and cuts** restores the initial body. The connectivity debug view
can display the separated material pieces and grip connections.

`--cutter_mode none` leaves the cutting tools out: the left button stays
with the camera, the panel offers no cutter, and the mouse only lifts, holds
and releases. The body is built in the same way, without the fragments that
are kept in reserve for cuts and without the prepared edits. After
construction Warp's memory pool on `cuda:0` then holds 2.73 GiB in
place of 3.66 GiB in `soft_baymax_neural` and 2.94 GiB in place
of 3.89 GiB in `soft_baymax_cg` (one run each). The neural soft
optimizer steps such a body to the same bits as a body whose tools are never
used ([test_example_soft_baymax.py](../tests/test_example_soft_baymax.py)).

Cuts retain the parent Tet4 affine fields with duplicated disconnected nodes,
volume weights and sparse topology updates. Capacity and distortion checks can
reject an operation, and an edit that would remove all material of the body is
rejected in both examples (**Reset body and cuts** starts anew).
`soft_baymax_neural` runs with the self-contact of its solver and
`soft_baymax_cg` without, to avoid its additional simulation cost there; each
is described in the section of its example below. `--no-self-collision` and
`--self-collision` choose for either example. Without self-contact deformable
surfaces and cut pieces can pass through each other.

The sphere and the cylinder clip the fragments that their surface crosses on a
work list of 256 entries, which doubles when a tool crosses more and is kept
until **Reset body and cuts**; a fragment that lies wholly inside the tool is
removed without an entry. Each entry takes 1.2 MiB of device memory: a sphere
of 150 mm radius at the centre of the Baymax leaves a list of
4,096 entries, 4.7 GiB, one of 300 mm 2,048 entries, 2.3 GiB (one sphere on a
fresh body each, `cuda:0`, with either solver; the device memory in use grew
from 3.6 GiB to 8.0 GiB and to 5.6 GiB with the neural soft optimizer
without self-contact, and
from 3.9 GiB to 8.3 GiB and to 5.9 GiB with `SolverFEM`). A tool whose longer
list the free memory of the device does not hold is rejected.

### Holds

Right-drag the body to lift it. Releasing the button leaves a spring hold at
a green marker; middle-click the marker or choose **Clear holds** to release
it. Esc cancels the grab in progress. Up to 16 holds can be placed, and the
panel shows how many there are. A middle-drag still moves the camera, and the
other viewer controls handle camera movement and pause. The pick tool takes a
middle click only without a modifier, and on X11 pyglet reports NumLock and
CapsLock as modifiers of a mouse click: a click sent with either bit left the
hold in place, so with one of them on use **Clear holds**. This was read in
pyglet and sent to the tool, not tried in a window.

A hold is a `MaterialHolds` grip: it joins a patch of the surface of 0.08 m
radius by springs of 10,000 N/m in total to a target. Its request is the
point that the pointer asks for, in the plane through the grabbed point that
faces the camera; the green marker of a released hold is drawn there. Its
target is the point that the springs pull towards; it follows the request at
no more than 1 m/s. Its grip is where the patch is: the mean of the patch
points, weighted by area, each less its offset from the grabbed point at the
press. The patch keeps the shape it had when it was grabbed and does not
turn. `SolverFEM` takes the springs and their dampers into its matrix and its
forces. For the neural soft optimizer the energy of the springs is one more
term of the potential, without the dampers. Grabbing and releasing write
arrays that the recorded frame reads; the CUDA graph is not recorded again. A
body that hangs from one hold has its grip m g / k = 7.4 mm below the marker:
[test_example_soft_baymax.py](../tests/test_example_soft_baymax.py) lifts the
body by 0.15 m and finds the grip 150 frames later within 0.2 mm of that
point in `soft_baymax_cg` and, on a body that still swings, within 2.5 mm in
`soft_baymax_neural`.

`--test` checks the state at the end of a run of either example: it is finite,
no fragment is inverted, no point of the surface is farther than 5 m from the
origin and none is more than 0.3 m under a floor that has a stiffness; the
landing body of `soft_baymax_cg` sinks 74 mm into its penalty floor, and
0.25 m with `--substeps 1`.
`soft_baymax_neural` also asks that no surface pair was dropped from
a full contact row, and `soft_baymax_cg --self-collision` that no
self-contact was left unresolved.

### Cutting benchmark

`tests/benchmark_cut.py` runs three line strokes on the body of
`soft_baymax_cg`, and with `--solver neural` on that of `soft_baymax_neural`,
whose residual it reports in place of the matrix of `SolverFEM`.
For either `--cuts_at_start` applies the three strokes before the first
frame, on the undeformed body, `--interpenetration` adds to every sample
how far the surface has passed through the body, and `--self_collision` runs
the example with `--self-collision` in place of `--no-self-collision`; for the
neural soft optimizer every sample then holds the tracked pairs, the fullest
rows, the dropped pairs and the overflow count of the pair list of its
self-contact.

## Soft Baymax with the neural soft optimizer

`soft_baymax_neural` steps the body with `SolverNeuralSoftOptimizer`. It
evaluates its network with Warp kernels and needs nothing beyond the packages
of the other examples:

```bash
uv sync --locked --extra examples
./run.sh soft_baymax_neural
./run.sh soft_baymax_neural --no-self-collision
```

`--substeps` and `--solver_iterations` default to two substeps of five
network iterations per 1/60 s frame. `--weights` names the network weights
and defaults to the bundled file; [training them further](#training-the-weights-further)
is described below. A weights file carries the declaration of its network, so
`--weights` also runs a network of other layers
([A variant of the network](method.md#a-variant-of-the-network)).
`--ground_stiffness` is the floor penalty and
`--linear_damping` the mass damping coefficient c, which scales the velocity
by exp(-c h) over a step h. Every accepted cut builds the solver anew and
records its frame again, as [the method](method.md#cutting-example)
describes.

On a CUDA device for which Warp compiles sm_80 or newer, the bundled weights
and every other network within the limits of those kernels, the bundled
family at widths 32 to 256 in steps of 32 among them, run as tensor-core
kernels in FP16. Warp compiles
them with its other kernels at the first run and keeps them in its kernel
cache. Other networks, older CUDA devices and the CPU run the network as FP32
Warp kernels, and so does a device on which the native code of the
tensor-core kernels does not build or load: the solver then gives a
`RuntimeWarning` with Warp's message. `SolverNeuralSoftOptimizer` takes
`network="float32"` or `network="tensor_core"` to ask for one of the two,
the latter raising where it cannot run, with the reason: the device, or the
limit of the tensor-core kernels that the layers of the network exceed. Its
attribute `network` names the kernels in use. On a machine with several CUDA devices Warp, where it
emits PTX, compiles for the oldest of them that is sm_75 or newer, so beside
an sm_75 card a newer one runs the FP32 kernels unless
`wp.config.ptx_target_arch` is set to 80 or more before the first kernel is
compiled; this is read from Warp 1.20.1 and was not run. The tensor-core
kernels were run on one device, an NVIDIA GB10 (sm_121).

On Apple Silicon, `network="metal"` opts into Metal inference with CPU
Warp physics by default. Install `uv sync --locked --extra metal` if using
the solver directly. An explicit request raises if Metal or the required
architecture is unavailable; `auto` never selects Metal by itself.
For GPU physics also pass `metal_physics=MetalPhysics(floor=floor, holds=holds)`
to `SolverNeuralSoftOptimizer`, with `MetalPhysics` imported from `newton_solver_fem`.
This path requires an `EmbeddedContactSurface`, self-contact, free active
particles and the inversion guard. `floor` and `holds` are optional
`EmbeddedPlaneContact` and `MaterialHolds`, in place of `gradient_terms`
or `floor_stiffness`. The solver advances the grip targets once per step.

On CUDA one frame of physics is one CUDA graph. With `--device cpu` and
the default network, the solver steps eagerly through the FP32 kernels:
1.1 s per frame at the default budget on the CPU of the GB10
(the first six frames of the falling body took 1.09 to 1.10 s each in one run and 1.15 to 1.18 s in another, while other jobs ran on the machine).

The scripted strokes of `tools/video_scenarios.py` are five vertical planes
and then the plane z = 0.22 m, which has to meet the pieces before they have
fallen over and lie under it. The pieces of `soft_baymax_neural` push on each
other and fall over at another pace in every run, so there the script makes
that stroke before frame 240, while they stand 0.29 to 0.31 m high; for
`soft_baymax_cg` it stays before frame 255. A stroke that is not accepted
stops the script. Measured on `cuda:0`: all six strokes were accepted in 20
of 20 runs of `soft_baymax_neural`, which ended with 10 or 11 pieces. In 30
further runs all six were accepted again; in 1 of them the last stroke also
cut off three single tetrahedra, which fell through the floor, and the final
check of `--test` failed.

### Holds of the neural soft optimizer

A hold pulls with a limited force: the weight of the
uncut body plus the force that accelerates it at 9.81 m/s^2, 147 N in the
default scene. In every substep its target is drawn back to within 14.7 mm of
the grip, the limit over the 10,000 N/m of the springs, at the positions that
the substep starts from. A request that the body cannot follow then presses
with about that force. Measured in 20 runs with the head asked 1 m under
the floor for two seconds: the lowest point stayed within 1.0 mm of the floor
at every tenth frame, where it was read, and went up to 3.3 mm under it in
the frames between (18 further runs, read at every frame);
det F went down to 6e-5 at the grip, where 18 to 32 tetrahedra were under
0.1 while the body slid 0.43 to 0.45 m along the floor (read in 15 of the
runs), and 90 frames after the release it lay at rest with det F from 0.69 to
1.07. A pressed tetrahedron does not always recover: in 6 of 41 runs of this
request on `cuda:0` without self-contact one stayed at det F of 5e-5 to
1.5e-4 ninety frames after the release, where
`tests/test_cut_example_neural.py` asks for more than 0.5; in the 20 runs
with self-contact all recovered. On the CPU, in one run of a shorter request
without self-contact (one second under the floor, 40 frames after the
release), the body recovered to det F 0.69. Without the limit that
request pushed the body up to 116 mm through the floor and threw it 23 m up in
one run of two. The holds of `soft_baymax_cg`, whose springs are in the
matrix of `SolverFEM`, keep no limit.

While a hold exists the solver balances the momentum of no piece, and with
`--no-self-collision` the example balances that of every piece that no hold
grips, so that such a piece keeps its own momentum along the floor. Measured
in eight runs with that option: a hold that dragged the body 0.1 m in two
seconds left the two arms that had been cut off within 0.007 mm of where they
lay; without that balance they followed the body by 84 to 90 mm. A piece that
is held is not balanced, and with self-contact, the default, no piece is
balanced by itself, with a hold or without one (see the
[limits](method.md#limits)): in four runs of that drag with self-contact the
arms moved 7 to 27 mm.

### Self-contact of the neural soft optimizer

The solver keeps the cut body apart from itself; `--no-self-collision` runs
it without that:

```bash
uv run --locked python -m newton_solver_fem.examples soft_baymax_neural --no-self-collision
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

The contact has no friction, and with self-contact no piece is balanced
by itself, so pieces do not come to rest on each other: they slide off each
other and creep along the floor. Measured: the pieces moved at 0.1 to
4.6 mm/s 2.5 s after the last stroke of the benchmark; one to three pieces
moved faster than 50 mm/s 1.25 s after the last scripted stroke, and 5 s
after it the four smallest of the ten pieces, of 700 to 2,200 tetrahedra,
still moved at 39 to 125 mm/s in the mean of their nodes and the six larger
ones at 1 to 84 mm/s (three runs; with `--no-self-collision` all but one or
two small pieces moved at 2 mm/s or less by then, two runs); and under a
hold on the upper half of a sliced Baymax the lower half slid 0.19 m in two
seconds while the held half rested on it, and crept 16 to 29 mm in two
seconds once the held half was lifted off.

Every accepted cut builds the contact surface anew beside the solver, and a
cut takes longer with self-contact. Measured on `cuda:0` while one to three
other processes used the device, `Example.cut` with self-contact against
without: 0.12 to 0.31 s for each of the first two scripted strokes, rising
to 0.43 to 0.69 s for the sixth (53 runs), against 0.04 to 0.11 s for any of
the six (12 runs); 0.24 to 0.64 s against 0.07 to 0.16 s for a hole of the
cylinder through the trunk, 3 to 12 mm in radius; 0.50 to 0.85 s against
0.04 to 0.10 s for one step of a sphere of 15 mm radius carved into the body
with those holes (three holes and seven steps in each of four runs); and
0.16 to 0.22 s against 0.04 to 0.08 s for the three cuts of the cutting
benchmark (9 and 12 cuts). The panel reports pairs that the detector
dropped from full rows, where the surface is then not guarded, and
`--test` fails on them; with the rows of the example none were dropped in
20 runs of the scripted strokes.

Self-contact costs time and memory. Measured on `cuda:0` with and without it
alternating frame by frame in one process, while another process used the
device at up to 96 %: the shortest frame of the uncut body took 2.1 ms
against 1.6 and 1.7 ms (two runs), and after the six scripted strokes 4.1 to
5.3 ms against 2.2 ms, with medians of 11 to 14 ms against 2.3 to 3.1 ms
(three runs). Warp's memory pool held 3.66 GiB against 3.59 GiB after
construction and at most 3.96 GiB against 3.63 GiB over the strokes.

A stroke through pieces that still stand crosses the faces of earlier cuts,
where a node already has two to four copies in use. `soft_baymax_neural`
therefore reserves eight copies of every node (`--node_copies`;
`soft_baymax_cg` reserves four): the last scripted stroke took up to six of
them in those 20 runs, and five in 5 of 5 runs with `--no-self-collision`.
With four copies and that stroke before frame 255 the cutter refused it in 3
of 20 runs with self-contact ("Material node reserve exhausted"), and it
passed above the fallen pieces in 1.

### Training the weights further

`--train-steps N` trains the weights of `--weights` further for N steps
before the body runs, and before the window opens; the body then steps with
the result. `--save-weights FILE` writes the weights that step the body, in
the format that `--weights` reads; without `--train-steps` those are the
weights that were loaded. The default, `--train-steps 0`, trains nothing and
builds no trainer:

```bash
./run.sh soft_baymax_neural --train-steps 2000 --save-weights trained.npz
./run.sh soft_baymax_neural --weights trained.npz
```

The training is the self-supervised one of `Trainer`
([the method](method.md#training)): it needs no data and no reference solver.
Its pool holds twelve episodes of the Baymax of the example, all with
self-contact, with the material, the damping, the gravity, the floor and the
substep of the options of the run. An episode starts up to 0.5 m above the
floor in a random pose, half of them turned about the vertical only, moving
at up to 4 m/s downwards and 3 m/s sideways and turning at up to 10 rad/s;
three in ten start stretched and bent, and every fifth has a spring that
pulls at a patch of the surface. Each time step of an episode takes
`--solver_iterations` network iterations. The schedule is the end of a run:
every horizon from the first step, the contact stiffness in full, and a
learning rate that falls from 3e-5 to 1e-7 along half a cosine over the N
steps. A weights file holds the network alone, so the optimizer starts
without the moments of the run that made the file. The same options on the
same device gave the same weights bit for bit wherever it was measured, two
processes on `cuda:0` that wrote the same bytes after 200 steps among them;
torch does not promise that on CUDA
([the method](method.md#training)). While it trains the trainer holds
0.75 GiB of Warp's memory pool on `cuda:0` and torch reserves 0.8 GiB, from
the tenth step to step 2,000 alike. Once
the weights are returned, before the body is built, Warp's pool holds
nothing of it; torch keeps what it reserved until the process ends.

Five console lines report the progress: the step, the steps per second, the
seconds left and the convergence figure of the trainer, the running mean of
log10 of the residual at the end of a time step over that at its start,
which is `nan` until the first time step of an episode has ended. A
negative number of steps, a weights file that cannot be read and a folder of
`--save-weights` that does not exist are refused before any training, and so
is `--ground_stiffness 0`: the trainer has no episode on a floor without
stiffness. The network that is trained is the one that the weights declare,
the bundled one or [a variant](method.md#a-variant-of-the-network). Training
needs PyTorch in the environment; without it `--train-steps`
ends with an `ImportError` that says so, and the example without
`--train-steps` runs as before. Torch is the project's extra `train`, torch
2.10 or newer, locked at torch 2.15.0: `./run.sh` adds it to the locked
environment for a run that names `--train-steps`,
`uv sync --locked --extra examples --extra train` installs it by hand, and
`./docker/build.sh -- --build-arg TRAIN="--extra train"` builds an image
that has it. `uv sync` makes the environment exactly the locked one: it
removes packages installed by hand unless `--inexact` is given, and without
that extra it removes torch again. The runs below were made with torch
2.10.0+cu130, which warns on an NVIDIA GB10 at the start that the CUDA
capability 12.1 of the GPU is above the range it supports; torch 2.15.0 does
not warn there.

Measured on an NVIDIA GB10 (`cuda:0`), one training run per N from the
bundled weights with the default options. The training runs at 31 steps per second
on a GPU that no other job uses (the median of chunks of 50 steps after the
first 100, in three processes) and ran at 9 to 25 while other jobs used it.
The uncut body was then dropped from
0.2 m and run for 3,000 frames, with `--no-self-collision` and with
self-contact. The residual is that of the last step of a
frame; within one run it scatters by about 3 % from frame to frame at rest.
A damped free fall reaches the floor in frame 14.

| Training steps | Residual at frames 300 / 1,000 / 3,000 [1e-5 N] with `--no-self-collision` | The same with self-contact | Lowest vertex within 1 mm of the floor | Last frame with a vertex above 0.1 m/s, without / with self-contact |
|---:|---:|---:|---:|---:|
| 0 (bundled) | 1.21 / 1.16 / 1.16 | 1.15 / 1.15 / 1.15 | frame 15 | 150 / 91 |
| 200 | 1.13 / 1.10 / 1.15 | 1.11 / 1.22 / 1.13 | frame 15 | 138 / 102 |
| 2,000 | 1.06 / 1.03 / 1.03 | 1.06 / 1.06 / 1.07 | frame 15 | 133 / 87 |
| 20,000 | 0.96 / 0.94 / 0.96 | 1.00 / 0.99 / 0.97 | frame 14 | 135 / 87 |

After 200 and after 2,000 steps the uncut body behaves as with the bundled
weights: the residual at rest lies between 12 % below and 6 % above theirs,
and the body comes to rest between 17 frames sooner and 11 frames later.
After 20,000 steps, which took 16 minutes beside other jobs on the GPU, the
residual at rest is 18 to 21 % lower without self-contact and 13 to 16 %
lower with it, and the body comes to rest 15 and 4 frames sooner. The final
check of `--test` after 360 frames passes for all four, with and without
self-contact.

The convergence figure of the console lines does not order the runs: it was
-0.87, -0.89 and -0.95 at the end of the runs of 200, 2,000 and 20,000 steps
and between -0.82 and -0.99 along them, and in the first steps of a run, when
every episode is at its start, it is higher (-0.62 after 40 steps). What
weights trained further do after a cut was not measured. The pieces of a
cut Baymax move for a time that changes widely from cut to cut with any
weights: one horizontal cut at each of five heights of the body at rest left
a vertex above 0.1 m/s for 300 (still moving), 300, 244, 53 and 300 frames of
300 with the bundled weights.

Use `--train-steps` to continue given weights on this body with the options
of the run, in minutes. Use the example
[`train_neural_soft_optimizer`](#training-the-neural-soft-optimizer) for
weights from
random initial values, for other meshes or ranges of materials, and for long
runs: it draws from a pool of several meshes, ramps the contact stiffness and
unlocks the horizons over the run, writes checkpoints and resumes from them.

## Soft Baymax with SolverFEM

`soft_baymax_cg` steps the body with `SolverFEM`: one linearised step of
backward Euler per substep, solved by preconditioned conjugate gradients.
The solver has no weights, so the example has no `--weights`, no
`--train-steps` and no `--save-weights`:

```bash
./run.sh soft_baymax_cg
./run.sh soft_baymax_cg --self-collision
```

`--substeps` and `--solver_iterations` default to four substeps of up to 30
CG iterations per 1/60 s frame. `--ground_stiffness` is the floor penalty and
`--linear_damping` the mass damping coefficient c, by which `SolverFEM`
scales the velocity by 1 - c h over a step h; `--material_damping` is the
viscous damping of the material. After an accepted cut the matrix entries of
the changed elements are updated in place; `--no-streaming_topology` rebuilds
the sparse matrix for comparison. With `--device cpu` a frame takes
0.15 s at the default budget on the CPU of the GB10 (20 frames of the falling body after the first, 0.146 to 0.201 s each, while other jobs ran on the machine).

With `--self-collision` the self-contact includes connected flaps and
detached pieces, with vertex/triangle and edge/edge checks on the actual cut
boundary. A mass-weighted contact correction follows the FEM solve, and a
displacement guard runs after the volume update. `--contact_thickness` sets
the desired surface separation (default 0.0005 m); `--piece_contact_stiffness`
controls both self-contact and piece-contact response. Setting that stiffness
to zero disables the response and displacement guard.

Try a Line incision, lift one side with a hold, then release it against the body
or another cut piece. The conservative guard can slow or stop a blocked step;
it is not a general repair of already intersecting geometry or a converged
frictional contact solver. See [the method](method.md) for its scope.

The opt-in full-resolution regression slices the bundled Baymax of
`soft_baymax_cg --self-collision`, replays the
captured simulation through contact, and checks that a common tangential impulse
can still move the cut body:

```bash
NEWTON_TEST_FULL_RESOLUTION=1 NEWTON_TEST_DEVICE=cuda:0 uv run --locked python -m unittest discover \
  -s tests -p test_cut_contact_full_resolution.py -v
```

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

## Training the neural soft optimizer

The example `train_neural_soft_optimizer` trains the network weights that
`soft_baymax_neural` loads, from random initial values; `soft_baymax_neural`
itself [trains given weights further](#training-the-weights-further). It runs
in the terminal and opens no window. Choose it in the menu of `./run.sh`, or
name it, and run the result:

```bash
./run.sh train_neural_soft_optimizer
./run.sh soft_baymax_neural --weights trained_weights.npz
```

With no arguments the run is the recipe of the bundled weights: 140,000
steps with `--scenes baymax`, `--budgets 5 10 20` and `--seed 317`. One run
of it with the present trainer took 1 h 31 min on an NVIDIA GB10 beside
other jobs on the GPU, at 31 steps/s in the median of its records. It writes
the weights to `trained_weights.npz` and the resume file to
`trained_checkpoint.npz` in the current folder, for the first time after
10,000 steps, and its last line is the command that runs `soft_baymax_neural`
with the weights. The same command again continues a run that was
interrupted; resuming is described below. The run does not give the bundled
file again: those weights came from an earlier trainer and other initial
values. The weights of that one run landed and held the uncut Baymax like
the bundled ones; 60 frames after the last of three cuts with self-contact
their fastest vertex moved at 0.39 m/s against 0.08 m/s with the bundled
ones ([validation](validation.md) has the run), and the bundled file was not
replaced.

Training is self-supervised: it needs no data
set and no reference solver, only the bundled meshes. The episodes and their
physics run in Warp kernels, and PyTorch differentiates the network: training
needs torch in the environment, the project's extra `train` (torch 2.10 or
newer), beside the extra `examples` for USD loading. `./run.sh` adds both to
the locked environment when this example is named or chosen in the menu.
Where torch is missing, the example, `Trainer` and `--train-steps` end with
an `ImportError` that says so; running a network needs no torch. A CUDA
device is needed for a practical rate. By hand, with other files and a log,
and in Docker, where the image must be built with the extra and the files go
to the checkout:

```bash
uv sync --locked --extra examples --extra train
uv run --locked python -m newton_solver_fem.examples train_neural_soft_optimizer \
  --output weights.npz --checkpoint training.npz --log training.jsonl

./docker/build.sh -- --build-arg TRAIN="--extra train"
./docker/run.sh train_neural_soft_optimizer
```

| Argument | Default | Meaning |
| --- | --- | --- |
| `--output` | `trained_weights.npz` | Weights file (`.npz`) in the format of `save_weights`, written with every checkpoint. |
| `--checkpoint` | `trained_checkpoint.npz` | Resume file (`.npz`) that holds the whole run. If it exists, the run continues from it. |
| `--steps` | 140000 | Training steps of the whole schedule. One more horizon is unlocked every 1 % of them and the stiffness ramp covers the first 20 %. |
| `--budgets` | 5 10 20 | Network iterations per time step; every episode draws one of them. |
| `--scenes` | `baymax` | Ranges of material, loads and start state. `broad` is the distribution of `SceneDistribution`; `baymax` narrows it around the Baymax examples. |
| `--seed` | 317 | Seed of the random blocks, the initial weights and every draw. |
| `--width` | 96 | Columns of the bundled network. |
| `--depth` | 1 | Graph blocks of the bundled network. |
| `--declaration` | none | Python file whose `DECLARATION` is the network to train instead of the bundled one, such as `tools/network_variant.py`; not with `--width` or `--depth`. |
| `--device` | `cuda:0` if available, otherwise `cpu` | Warp device. |
| `--log` | none | JSON lines file to which the progress records are appended. |
| `--log-every` | 100 | Training steps between progress records. |
| `--checkpoint-every` | 10000 | Training steps between checkpoints. |

By default the network has width 96 and depth 1. The tensor-core kernels of
the solver serve widths 32 to 256 in steps of 32 at any depth; the solver
evaluates the other widths with its FP32 kernels, which take a multiple of
four. `--declaration FILE` trains another network: the file is Python that
names a `NetworkDeclaration` `DECLARATION`
([a variant of the network](method.md#a-variant-of-the-network)), and the
weights file that the run writes carries it, so `--weights` of the example
runs it without the file. The file names the whole network: the example ends
with an error for `--width` or `--depth` beside it. The pool holds twelve meshes: the
bundled Baymax four times and once at half size, five random blocks of about
500 to 4,000 vertices, and the bundled sphere and box. Self-contact acts in
the five Baymax slots and in three of the block slots.
[The method](method.md#training) gives the loss, the schedules, the `broad`
scene ranges and the known differences between training and the solver.
`--steps 500000 --scenes broad --budgets 10 20 30 --seed 20261210` name the
defaults of the trainer (`TrainingConfig`, `SceneDistribution`).
`--scenes baymax` draws a Young's modulus of 10 to 60 kPa, a Poisson ratio of
0.25 to 0.35, a density of 100 to 400 kg/m³, a mass damping of 2 to 8 1/s, a
floor penalty of $10^7$ to $4\cdot10^7$ N/m³ and step sizes of 1/60, 1/120
and 1/240 s; its episodes always have gravity and a floor, a uniform material
and no fixed patch.

Every `--checkpoint-every` steps and at the end the run writes the resume
file to `--checkpoint` and the weights of that checkpoint to `--output`. Both
are complete under a `.partial` name before either replaces its predecessor.
Every `--log-every` steps it prints one line and appends one record to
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

To resume, run the same command again in the same folder. If the
`--checkpoint` file exists, with no arguments `trained_checkpoint.npz`, the
run continues at its step and the weights of the checkpoint are written to
`--output` anew; a run that is complete trains nothing more. To train anew
with the same options, move both files away or name others. A checkpoint
names its run: `--steps`, `--budgets`, `--seed`,
`--width`, `--depth`, `--declaration` and `--scenes` must be those of the
first run, and a
checkpoint written for other values or other meshes is refused before
anything is restored: the example prints the reason as its error, ends with
exit
code 2 and leaves both files as they are. The reason names the fields of
`TrainingConfig` that differ; the example derives `horizon_unlock_steps` and
`ramp_steps` from `--steps`, so they can appear beside `steps`. For another
`--width`, `--depth` or `--declaration` the reason is that the checkpoint
was written for another network. A damaged
checkpoint is refused in the same way. The log
receives the record
`{"step": s, "resumed": true}` and then repeats the step numbers that the
interrupted run logged beyond its checkpoint. The checkpoint holds the
network, both optimizers, the step count, the random generator and the pool
with every episode. Wherever it was measured on one device with one
installation, a resumed run continued the interrupted one bit for bit and
two runs of one seed took the same steps bit for bit; torch does not promise
that on CUDA, and [the method](method.md#training) says what was measured. A
checkpoint of an earlier version of this package is refused by its version
in the same way: to start such a run anew, move the file away or name
another `--checkpoint`. Ctrl+C ends
the run with exit code 130 and saves nothing; the last checkpoint resumes it.
A parameter of the network that is not finite ends the run with that error
and saves nothing either.

The learning rate falls along half a cosine over `--steps` and is small only
near the end, so weights written at an earlier checkpoint are not the result
of the run. Choose `--steps` for the time that is available instead of
stopping a longer run early. A short run from random initial values gives no
usable weights: with the second network of `tools/network_variant.py`, one
seed and no self-contact, the uncut body left the scene after a run of 500
steps, had not landed within 400 frames after runs of 1,000 and 1,500 steps
and landed after runs of 2,000 and 3,000. The final check of `--test` passed
for the two that had not landed: it does not ask that the body lands.

Measured rate on an NVIDIA GB10 with the pool of the example and
`--scenes broad --budgets 10 20 30`, the defaults then, on
a GPU that no other job used: the first steps of a schedule of
500,000 steps ran at 47 to 48 steps/s, the median of chunks of 50 steps after
the first 100 in two processes. Four whole runs of 3,000 steps logged 53 to
58 steps/s in the median of their records, and four more, beside other jobs
on the GPU, 35 to 47; under such a load the chunks once ran at 18 steps/s.
The
second network of `tools/network_variant.py` trained at 85 steps/s. A run of
500,000 steps has not been timed. The trainer held 381 MiB of
Warp's memory pool on the GPU. torch had reserved 1.1 GiB after 100 steps
and 1.5 GiB from step 1,000 to step 6,000, where that measurement ended;
in the run of the recipe, 140,000 steps with `--scenes baymax`, it was
1.1 GiB at every
checkpoint of the first 55,000 steps and 1.5 GiB in the process that
resumed the run, which took 1 h 31 min beside other jobs on the GPU.
The process held 2.4 GiB of host memory from its first step on, against
0.4 GiB before the trainer was built and torch imported; on a machine whose
GPU shares the host's memory, such as the GB10, host and GPU memory add up.

To make a weights file the example's bundled asset, try it first and then
copy it over the asset:

```bash
uv run --locked python -m newton_solver_fem.examples soft_baymax_neural \
  --weights trained_weights.npz --viewer null --num-frames 360 --test
cp trained_weights.npz src/newton_solver_fem/examples/assets/neural_soft_optimizer.npz
NEWTON_TEST_DEVICE=cuda:0 uv run --locked python -m unittest \
  tests.test_example_soft_baymax -v
```

`--test` checks the state at the end of the run as described under
[Soft Baymax](#holds); the example's tests check that the body comes to
rest where it fell and compare its free fall with backward Euler. Record in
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
experimental, as found in Warp 1.20.1.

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
