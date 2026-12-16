# Neural Baymax renderer

[soft_baymax_neural](../src/newton_solver_fem/examples/example_soft_baymax_neural.py)
is the only bundled example. It includes its tetrahedral mesh, trained weights
and interactive cutting tools. See the [recording](../README.md#examples).

## Setup

Install `uv` and use Python 3.12. The launcher selects the viewer and USD
dependencies, plus MLX for Metal and PyTorch for `--train-steps` when requested.
Run from the repository root:

```bash
./run.sh soft_baymax_neural
./run.sh soft_baymax_neural --help
```

Use `--viewer null --num-frames 2 --test` to run without opening a window.

### macOS (Apple Silicon)

Use a native arm64 terminal on macOS 14 or newer. Install `uv` (for example,
`brew install uv`); it can install the project's Python 3.12.

Warp uses the CPU. Neural inference defaults to float32 Warp kernels,
and optional PyTorch training runs on the CPU.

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

To run the CPU test suite, including the PyTorch trainer:

```bash
uv sync --locked --extra examples --extra train
NEWTON_TEST_DEVICE=cpu uv run --locked --extra examples --extra train python -m unittest discover -s tests -v
```

See [Baymax limitations](validation.md#open-points-of-the-baymax-examples-2026-12-13)
for cases where a finite state does not imply physical settling.

For recording, install `ffmpeg` and pass `--device cpu` explicitly to
`tools/record_examples.py`. Keep laptop recordings separate from the README
workloads:

```bash
uv run --locked --extra examples python tools/record_examples.py soft_baymax_neural \
  --device cpu --frames 12 --output-dir .cache/mac-recordings
```

## Soft Baymax

The [neural optimizer](method.md#neural-soft-optimizer) steps a body of
8,965 vertices and 38,730 tetrahedra. It drops 0.2 m onto a frictionless
penalty floor, topples and comes to rest. Some floor penetration is
expected; its depth depends on stiffness and the iteration budget.

### Cutting tools

The renderer starts with the cylinder tool; `--cutter_mode line` or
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
are kept in reserve for cuts and without the prepared edits.

Cuts retain the parent Tet4 affine fields with duplicated disconnected nodes,
volume weights and updated connectivity. Capacity and distortion checks can
reject a cut. An edit cannot remove all material. Self-contact is enabled
by default. With `--no-self-collision`, pieces can pass through each other.

The sphere and the cylinder clip the fragments that their surface crosses on a
work list of 256 entries, which doubles when a tool crosses more and is kept
until **Reset body and cuts**; a fragment that lies wholly inside the tool is
removed without an entry. At about 1.2 MiB per entry, a large stroke can
require several GiB of temporary storage. Start with a small tool radius.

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
turn. For the neural soft optimizer the energy of the springs is one more
term of the potential, without the dampers. Grabbing and releasing change
the arrays the next step reads. At equilibrium the grip of a body hanging
from one hold should be $mg/k$ below the marker, about 7.4 mm here.

`--test` checks the final state: it is finite,
no fragment is inverted, no point of the surface is farther than 5 m from the
origin and none is more than 0.3 m under a floor that has a stiffness.
It also checks that no full contact row dropped a surface pair.

### Cutting benchmark

On Apple Silicon, use the [six-cut benchmark](#macos-apple-silicon) to
measure live steps separately from cutting and rebuilding. See
[validation](validation.md#parallel-cpu-contact-with-metal-inference)
for the workload and checks.

## Neural solver options

`--substeps` and `--solver_iterations` default to two substeps of five
network iterations per 1/60 s frame. `--weights` names the network weights
and defaults to the bundled file; [training them further](#training-the-weights-further)
is described below. A weights file carries the declaration of its network, so
`--weights` also runs a network of other layers
([A variant of the network](method.md#a-variant-of-the-network)).
`--ground_stiffness` is the floor penalty and
`--linear_damping` the mass damping coefficient c, which scales the velocity
by exp(-c h) over a step h. Every accepted cut rebuilds the solver for
the new mesh, as [the method](method.md#cutting-example) describes.

The default `network="auto"` and explicit `network="float32"` both select
float32 Warp kernels on the CPU. The solver's `network` attribute reports
the selected implementation.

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

`tools/video_scenarios.py` makes five vertical cuts, then cuts at z = 0.22 m
before the pieces fall below that height. The last stroke comes before
frame 240.
A rejected stroke stops the script. Rounding can change which fragments
a later stroke meets.

### Holds of the neural soft optimizer

A hold pulls with a limited force: the weight of the
uncut body plus the force that accelerates it at 9.81 m/s^2, 147 N in the
default scene. In every substep its target is drawn back to within 14.7 mm of
the grip, the limit over the 10,000 N/m of the springs, at the positions that
the substep starts from. A request that the body cannot follow then presses
with about that force. A strong downward request can still flatten
tetrahedra near the grip. In one CPU run without self-contact, after a
one-second request under the floor the minimum det F recovered to 0.69
40 frames after release. This is not a guarantee of recovery.

While a hold exists the solver balances the momentum of no piece, and with
`--no-self-collision` the example balances that of every piece that no hold
grips, so that such a piece keeps its own momentum along the floor.
A held piece is not balanced. With self-contact, the default, no piece
is balanced by itself, with a hold or without one (see the
[limits](method.md#limits)).

### Self-contact of the neural soft optimizer

The solver keeps the cut body apart from itself; `--no-self-collision` runs
it without that:

```bash
./run.sh soft_baymax_neural --no-self-collision
```

Its self-contact acts on a contact surface that lies 0.75 mm, half the contact
radius of 1.5 mm, under every cut face, as
[the method](method.md#self-contact-of-a-cut-body) describes with its limits.
The drawn faces of a cut can therefore overlap: by up to 1.5 mm where the
material next to the cut is not stretched, and by more at single vertices
where it is.

Pairs of the contact surface that lie closer than 0.5 mm at rest are not kept
apart. A cut can leave pairs micrometres apart. Without this exclusion,
the truncation may lock two pieces together under a hold.

The contact has no friction, and with self-contact no piece is balanced
by itself, so pieces do not come to rest on each other: they slide off each
other and creep along the floor. See [the contact limits](method.md#self-contact-of-a-cut-body).

Every accepted cut rebuilds the contact surface alongside the solver. The
panel reports any pairs dropped from full rows. Those pairs are not guarded
and `--test` fails if any were dropped.

A stroke through pieces that still stand crosses the faces of earlier cuts,
where a node already has two to four copies in use. `soft_baymax_neural`
therefore reserves eight copies of every node (`--node_copies`).
A stroke that needs more copies than are available is rejected.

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
without the moments of the run that made the file. Use the [Trainer API](method.md#training) to resume a complete training state.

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
`--train-steps` runs as before. `./run.sh` adds the
`train` extra (PyTorch 2.10 or newer) when `--train-steps` is given.
To install it by hand, use `uv sync --locked --extra examples --extra train`.
