# What is in the package

Soft bodies of tetrahedra and hexahedra for [Newton](https://github.com/newton-physics/newton),
written as Warp kernels, with two solvers that step the same model and a
cutter that works with both:

| Part | What it does | Read more |
| --- | --- | --- |
| `SolverFEM` | Sparse finite elements (Tet4, Hex8). One linearised implicit step per substep, solved by preconditioned conjugate gradients (CG). Differentiable. | [Method](method.md) |
| `SolverNeuralSoftOptimizer` | A small network proposes the descent steps that minimise the same implicit time step, a fixed number of them per substep. Trained without data or a reference solver. Self-contact after Divide and Truncate. | [Method](method.md#neural-soft-optimizer), [training](usage.md#training-the-neural-soft-optimizer) |
| `LinearTetCut` and the cutting tools | Cut a tetrahedral body with a line, a cylinder or a sphere while it is simulated. | [Method](method.md#cuts-and-differentiation), [tools](usage.md#cutting-tools) |
| `TensorCoreMLP` | A multi-layer perceptron on GPU tensor cores inside a Warp step, without torch. The neural solver runs on it. | [Method](method.md#networks-on-tensor-cores) |

## The two Baymax examples

Both drop the same soft Baymax (8,965 vertices, 38,730 tetrahedra) on the
floor and let the mouse cut it (left button), lift it (right-drag) and release
it (middle-click). They differ only in the solver:

| | `soft_baymax_neural` | `soft_baymax_cg` |
| --- | --- | --- |
| Solver | `SolverNeuralSoftOptimizer` | `SolverFEM` with CG |
| Per frame of 1/60 s | 2 substeps of 5 network iterations | 4 substeps of up to 30 CG iterations |
| Training | Starts at once with bundled weights; `--train-steps N` trains them further first | None: the solver has no weights |

```bash
./run.sh                                   # menu; asks about self-collision and cutting tools
./run.sh soft_baymax_neural
./run.sh soft_baymax_cg
./run.sh soft_baymax_neural --self-collision
./run.sh soft_baymax_neural --cutter_mode none        # no cutting tools
./run.sh soft_baymax_neural --train-steps 2000 --save-weights trained.npz
./run.sh soft_baymax_neural --weights trained.npz
```

Options of both: `--self-collision` (off by default) and
`--cutter_mode line|cylinder|sphere|none` (cylinder by default). The
[example guide](usage.md#soft-baymax) has the controls and every option.

## Neural solver against CG

Measured on one NVIDIA GB10; the conditions and limits of each number are in
the [validation results](validation.md).

| Baymax | Neural | `SolverFEM` with CG |
| --- | ---: | ---: |
| Uncut drop, time per frame at equal error (17.6 mm) | 0.95 ms | 4.05 ms |
| Cut in three pieces, median frame, no self-contact | 2.57 ms | 5.63 ms |
| Cut in three pieces, median frame, neural with self-contact | 4.35 ms | 5.63 ms (without) |
| A frame in which a cut is made | 80 to 110 ms | 650 to 690 ms |
| Surface vertices deeper than 0.1 mm inside other material after the cuts | 5 with self-contact, 1,021 without | 1,032 (without) |

## What does not work yet

- Small pieces that a stroke cuts off do not fall as they should with the
  neural solver: they hover or settle slowly. `soft_baymax_cg` lands them.
  One test fails for that reason.
- The bundled weights were trained on uncut bodies only.

The full list is in
[Open points of the Baymax examples](validation.md#open-points-of-the-baymax-examples-2026-12-13).

## Documents

- [Example guide](usage.md): setup, controls and options of every example.
- [Method](method.md): the equations, the measurements and their limits.
- [Papers mapped to the code](papers.md).
- [Validation results](validation.md).
