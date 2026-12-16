# How it works

The neural renderer simulates a deformable body made of tetrahedra. A cut
changes the mesh and the neural solver continues on the separated pieces.

## 1. A time step is a minimisation

To advance the body by a step $h$, implicit Euler asks for the positions $X$
that make one number as small as possible:

$$
G(X)=\underbrace{\sum_i\frac{m_i}{2h^2}\lVert X_i-y_i\rVert^2}_{\text{inertia}}
+\underbrace{\sum_e V_e\,\psi(F_e(X))}_{\text{elastic energy}}
+\underbrace{P(X)}_{\text{floor, contact, holds}}
$$

Here $y_i$ is where inertia and gravity alone would carry vertex $i$, $\psi$
the elastic energy density of tetrahedron $e$ with volume $V_e$, and $P$ a sum
of penalties. The first term wants every vertex to keep flying, the second wants every
tetrahedron to keep its shape, the third keeps the body out of the floor and
out of itself. The minimiser is the body at the end of the step. Both solvers
solve this same problem; they differ in how they search for the minimum.

## 2. Two ways to find the minimum

**Conjugate gradients (`SolverFEM`).** Approximate $G$ around the current
positions by a quadratic bowl. Its minimum solves a sparse linear system
$A\,d=b$ with one $3\times3$ block per pair of neighbouring vertices, and
conjugate gradients (CG) solves it in up to 30 iterations. This is the
classical method: predictable and differentiable, but the matrix has to be
assembled, and a cut changes it.

**A learned optimizer (`SolverNeuralSoftOptimizer`).** No matrix. The solver
only ever evaluates the gradient $\partial G/\partial X$, which is the force
out of balance at each vertex, and a small network turns it into a step:

```mermaid
flowchart LR
    X[positions X] --> g[gradient of G]
    g --> N[network]
    N -->|step per vertex| T[shorten the step where surfaces would cross]
    T --> X
```

Per vertex the network reads nine numbers: the gradient now, the gradient one
iteration ago and the step it took last time. It mixes them with the mean
over the vertex's mesh neighbours, and answers with a direction per vertex
and one step length per axis for the whole body. Five such iterations make a
substep, two substeps a frame. The inputs are divided by their own size, so
the same weights can be used after a cut changes the mesh. This does not
guarantee convergence on a new mesh or at a different time step.

## 3. Training without data

The network is not shown solutions. Its loss is the quantity it is meant to
lower: $G$ after its own step,

$$
L(\theta)=G\big(X+\text{step}_\theta(X)\big).
$$

The gradient of $G$ is known in closed form, so no reference solver and no
recorded motion is needed. Training throws random bodies about (falling,
spinning, stretched, pulled by springs), lets the network step them, and
rewards steps that lower $G$. The bundled weights were trained this way;
`Trainer` can train a network from scratch, and
`soft_baymax_neural --train-steps N` continues training on the Baymax
before the window opens. PyTorch differentiates the network on the CPU.
Inference does not require PyTorch.

## 4. Keeping the body out of itself

A penalty alone lets fast surfaces tunnel through each other. Divide and
Truncate places a plane in the gap between each tracked pair of nearby
surface pieces where it can certify a gap. It shortens the proposed steps
to keep the vertices on their own side. This does not protect filtered or
dropped pairs. `soft_baymax_neural` uses self-contact by default;
`--no-self-collision` switches it off. The inversion guard still limits
steps that would turn tetrahedra inside out.

## 5. Cutting

A stroke of the line, cylinder or sphere tool clips the tetrahedra it passes
through into fragments and gives the two sides their own vertices, so the
material comes apart. The renderer rebuilds the neural solver with the
same weights and transfers its history to the new mesh.

## 6. CPU and Metal execution

By default Warp runs the physics and the neural optimizer on the CPU.
The network evaluates its layers in float32.

On Apple Silicon, `--network metal` runs the bundled network on the Apple
GPU via MLX, leaving physics on the CPU. `--metal-physics` also moves the
neural time step to Metal. Cutting and rebuilding the mesh stay on the CPU.

In one Apple M5 run of the six scripted cuts, live physics averaged
20.30 ms per frame with experimental Metal physics and 74.48 ms with
Metal inference and CPU physics. These times exclude cuts, rebuilds and
rendering. The trajectories diverged, ending with 11 and 10 pieces
respectively. See the [measurements and limits](validation.md#experimental-metal-physics-2026-12-16).

## What does not work yet

- Small pieces that a stroke cuts off do not fall as they should with the
  neural solver: they hover or settle slowly.
- The bundled weights were trained on uncut bodies only.

See the [Baymax limitations](validation.md#open-points-of-the-baymax-examples-2026-12-13)
and the [solver limits](method.md#limits).

## Try it

Left-click to cut, right-drag to lift and middle-click to release a hold.

```bash
./run.sh soft_baymax_neural --metal-physics
./run.sh soft_baymax_neural --network metal
./run.sh soft_baymax_neural --no-self-collision
./run.sh soft_baymax_neural --cutter_mode none
./run.sh soft_baymax_neural --train-steps 2000 --save-weights trained.npz
```

## Read more

- [Renderer guide](usage.md): setup, controls and options.
- [Method](method.md): every equation, measurement and limit behind this page.
- [Papers mapped to the code](papers.md): Stable Neo-Hookean elasticity,
  the Neural Deformable Optimizer (NeDO), Divide and Truncate, streaming
  assembly.
- [Validation results](validation.md).
