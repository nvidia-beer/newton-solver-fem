# How it works

A soft body here is a mesh of tetrahedra. Two solvers move it, a cutter
slices it while it moves, and both solvers keep working on the pieces. This
page explains the ideas in the order in which a frame uses them.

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
the same weights serve a range of mass, stiffness and step size, and a mesh
that a cut has just changed. The range has an end. Measured on this body: it
lands at a tenth to ten times its density, at ten times its stiffness and at
one to eight substeps a frame; at a tenth of its stiffness or a hundred times
its density it is thrown into the air.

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
`train_neural_soft_optimizer` trains a network from random weights in about
1.5 hours on a GPU, and
`soft_baymax_neural --train-steps N` continues that training on the Baymax
before the window opens. PyTorch differentiates the network while it trains,
as a module built from the same declaration that the solver runs; running
the weights is Warp alone and needs no torch.

## 4. Keeping the body out of itself

A penalty alone lets fast surfaces tunnel through each other. Divide and
Truncate adds a guarantee: for every pair of surface pieces that are close,
a plane is placed in the gap between them, and each vertex's step is cut
short so that it stays on its own side. Pairs that are tracked can then not
cross, whatever the network proposed. `soft_baymax_neural` runs with it, and
`--no-self-collision` switches it off. The same shortening keeps tetrahedra
from turning inside out, with self-contact or without it.

## 5. Cutting

A stroke of the line, cylinder or sphere tool clips the tetrahedra it passes
through into fragments and gives the two sides their own vertices, so the
material comes apart. Then each solver catches up with the new mesh:
`SolverFEM` updates the changed entries of its matrix in place; the neural
solver has no matrix and is simply built again for the new mesh, with the
same weights.

## 6. The network runs on tensor cores

Evaluating the network for every vertex in every iteration is the cost of
the neural solver. Its layers run in half precision on the GPU's tensor
cores, as Warp kernels without torch; an evaluation of the bundled network
is five launches. `TensorCoreMLP` is the same building block for a plain
multi-layer perceptron, one launch per evaluation; the `tensor_core_mlp`
example shows it on its own.

The layers of the optimizer network are declared once, as a short list of
steps. The Warp kernels in single precision and the tensor-core kernels both
read that declaration, and a weights file carries it. A network of other
layers is therefore a new declaration, with no kernel written for it, and
`--weights` runs it.

## What it buys

Measured on one NVIDIA GB10 on the Baymax (8,965 vertices, 38,730
tetrahedra); the conditions and limits of each number are in the
[validation results](validation.md).

| | Neural | `SolverFEM` with CG |
| --- | ---: | ---: |
| Uncut drop, time per frame at equal error (17.6 mm); neural without the inversion guard that the example keeps on | 0.95 ms | 4.05 ms |
| Cut in three pieces, median frame, no self-contact | 2.57 ms | 5.63 ms |
| Cut in three pieces, median frame, neural with self-contact | 4.35 ms | 5.63 ms (without) |
| A frame with one of the three cuts of the cutting benchmark, no self-contact | 80 to 110 ms | 650 to 690 ms |
| A frame with one of the three cuts of the cutting benchmark, neural with self-contact | 210 to 330 ms | 650 to 690 ms (without) |
| Surface vertices deeper than 0.1 mm inside other material after the cuts | 5 with self-contact | 1,032 (without) |

## What does not work yet

- Small pieces that a stroke cuts off do not fall as they should with the
  neural solver: they hover or settle slowly. `soft_baymax_cg` lands them.
  One test fails for that reason.
- The bundled weights were trained on uncut bodies only.

The full list is in
[Open points of the Baymax examples](validation.md#open-points-of-the-baymax-examples-2026-12-13).
What is missing against the goal of the work, with the measured causes, is in
[What is missing](missing.md).

## Try it

The two Baymax examples are the same body and tools with the two solvers. The left
button cuts, right-drag lifts, middle-click releases.

```bash
./run.sh                                   # menu; asks about self-collision and cutting tools
./run.sh soft_baymax_neural                # learned optimizer, bundled weights
./run.sh soft_baymax_cg                    # SolverFEM with conjugate gradients
./run.sh soft_baymax_neural --no-self-collision    # cut surfaces pass through each other
./run.sh soft_baymax_neural --cutter_mode none        # no cutting tools
./run.sh soft_baymax_neural --train-steps 2000 --save-weights trained.npz
./run.sh soft_baymax_neural --weights trained.npz
./run.sh train_neural_soft_optimizer       # train from scratch: PyTorch, about 1.5 hours
./run.sh soft_baymax_neural --weights trained_weights.npz
```

## Read more

- [Example guide](usage.md): setup, controls and options of every example.
- [Method](method.md): every equation, measurement and limit behind this page.
- [Papers mapped to the code](papers.md): Stable Neo-Hookean elasticity,
  the Neural Deformable Optimizer (NeDO), Divide and Truncate, streaming
  assembly.
- [Validation results](validation.md).
