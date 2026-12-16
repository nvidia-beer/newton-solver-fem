# Papers mapped to this implementation

| Paper | Implemented portion and code |
| --- | --- |
| Smith, de Goes and Kim, [Stable Neo-Hookean Flesh Simulation (2018)](https://www.tkim.graphics/NEO/StableNeoHookean2018.pdf) | The regularized isotropic energy and rest correction are used by the Tet4 force kernels in [kernels.py](../src/newton_solver_fem/_src/solvers/fem/kernels.py) and its Q1 `eval_hexahedra` kernel. Stretch/determinant clamps and the approximate PSD tangent are implementation choices; this is not the paper's full nonlinear solve. |
| Sifakis, Der and Fedkiw, [Arbitrary Cutting of Deformable Tetrahedralized Objects (2007)](https://pages.cs.wisc.edu/~sifakis/papers/cutting.pdf), §3 | [LinearTetCut](../src/newton_solver_fem/_src/cutting/tetrahedral_cut.py) clips embedded material regions; [CutModel](../src/newton_solver_fem/_src/cutting/model.py) retains parent affine basis functions with duplicated nodes, fragment volume weights and barycentric mass integrals. |
| Acharya and Hyde, [STA-FEM (2026)](https://arxiv.org/abs/2605.11673), §3.4 and Algorithm 1 | [StreamingTetAssembly](../src/newton_solver_fem/_src/solvers/fem/streaming.py) maintains additive element blocks under local topology changes. It adapts the element-assembly idea to reserved copies of basis nodes; it does not implement the paper's graph-Laplacian proxy or benchmark. |
| Chen et al., [Divide and Truncate (2026)](https://arxiv.org/abs/2604.15513), §§3–5 | [CutSelfCollision](../src/newton_solver_fem/_src/cutting/self_collision.py) adapts separating-plane VT/EE bounds and the query-radius motion bound to the embedded cut boundary. One common mechanical displacement scale preserves its affine bindings; moving planes handle touching lips. The proposal still comes from `SolverFEM`, not VBD. Contact response combines [stabilized penalties](../src/newton_solver_fem/_src/cutting/contact_forces.py) with a [mass-weighted projection](../src/newton_solver_fem/_src/cutting/contact_projection.py) of sampled rows; it does not implement the paper's OGC response. No paper performance or unconditional nonpenetration claim is made. |
| Zhou, Zhou, Cao, Macklin and Chen, [Neural Deformable Optimizer (2026)](https://zhoujingyu.com/nedo/), released code | [SolverNeuralSoftOptimizer](../src/newton_solver_fem/_src/solvers/neural_soft_optimizer/solver.py) ports the learned optimizer from cloth to Tet4 solids: the graph network with its carried step scale per axis, the adaptive predictor, the self-supervised training on the incremental potential and the fused FP16 inference. The potential, the floor, the detection, the inversion guard and the training scenes are this repository's. See the [mapping and the differences](#neural-deformable-optimizer-and-divide-and-truncate). No NeDO checkpoint is used and no paper result is claimed. |
| Chen et al., [Divide and Truncate (2026)](https://arxiv.org/abs/2604.15513), §3.3, §3.5, Algorithms 2 and 3 | [DivideAndTruncate](../src/newton_solver_fem/_src/solvers/neural_soft_optimizer/contact/truncation.py) truncates the updates of the neural soft optimizer per vertex with division planes for boundary VT/EE pairs, a travel bound relative to a common translation and an inversion guard for tetrahedra. Divide and Project, rotational and animated degrees of freedom and the OGC response are not implemented. |

## Streaming assembly pseudocode to code

| STA-FEM Algorithm 1 step | Current implementation |
| --- | --- |
| 1–2: initialize persistent connectivity and matrix state | [SolverFEM.prepare_tetrahedral_updates](../src/newton_solver_fem/_src/solvers/fem/solver.py) constructs `StreamingTetAssembly` before graph capture. It reserves candidate BSR connections for a finite pool of copied original nodes. Incision geometry itself is chosen at runtime. |
| 4–5: receive edits and update connectivity | [LinearTetCut.propose*](../src/newton_solver_fem/_src/cutting/tetrahedral_cut.py) stages clipped geometry, [FragmentConnectivityGPU.launch](../src/newton_solver_fem/_src/cutting/fragment_connectivity_gpu.py) identifies separated basis regions, and [CutModel.update](../src/newton_solver_fem/_src/cutting/model.py) writes the accepted topology/masses. Capacity checks precede publication. |
| 6–15: increment only affected contributions | [StreamingTetAssembly.update](../src/newton_solver_fem/_src/solvers/fem/streaming.py) stages changed elements; `_remove_elements`, `_reuse_blocks`, and `_add_elements` subtract cached old blocks and add new ones. This corresponds to §3.4's additive element extension, **not** Algorithm 1's six-edge multiplicity thresholding. |
| 16: finalize the sparse operator | [_compact_rows](../src/newton_solver_fem/_src/solvers/fem/streaming.py), `_map_compact_slots`, and `_restore_matrix` assemble active rows into persistent storage; mass terms and the block-diagonal preconditioner are refreshed. |
| 17: solve the current system | [SolverFEM.implicit_integration](../src/newton_solver_fem/_src/solvers/fem/solver.py) runs the existing sparse Krylov solve. No dense inverse, Cholesky rank update or Woodbury solve is added. |

Here element tangents depend on deformation and material as well as connectivity;
unchanged blocks are reused only when those inputs agree. Tests in
[test_reference_streaming.py](../tests/test_reference_streaming.py) compare the
maintained matrix with a full rebuild. This verifies the implemented sparse
update, not the paper's full fracture/refinement/merge performance results.
See [method](method.md) for time integration and differentiation scope.

## Sparse preconditioning

[chebyshev.py](../src/newton_solver_fem/_src/solvers/fem/chebyshev.py) implements
fixed-coefficient Chebyshev semi-iteration of the block-Jacobi splitting as an
SPD CG preconditioner. `_block_gershgorin` computes two global spectral bounds;
`_chebyshev_coefficients` constructs the polynomial, and `matvec` applies it.
[fused_chebyshev.py](../src/newton_solver_fem/_src/solvers/fem/fused_chebyshev.py)
fuses its sparse product/vector update and stores a symmetrically scaled half
copy for preconditioning only.

[fsai.py](../src/newton_solver_fem/_src/solvers/fem/fsai.py) implements the block
factorized sparse approximate inverse construction associated with Kolotilina
and Yeremin: local Cholesky solves obtain the last block row of each inverse
factor, and two sparse products apply $G^T G$. It uses the existing lower
sparsity pattern, bounded GPU tiles, and symmetric rounded factor storage.
The outer Krylov solve still uses the float32 FEM matrix; these preconditioners
preserve `SolverFEM` time integration. See [method](method.md)
for equations, fallback paths and derivative scope.

## Displacement coordinates

`SolverFEM.implicit_integration` solves $A d=h b$ for the correction
$d=h\Delta v$; `update_state_displacement` applies it to $x+hv$.
This is an algebraic change of coordinates in the same linearly implicit
method. It introduces neither a VBD sweep nor nonlinear energy minimization.
`PreparedFEMStep` exposes this displacement equation alongside its compatible
velocity interface, and `differentiation.step` records the timestep factors
around the existing fixed-matrix sparse adjoint. Tests in
[test_displacement_step.py](../tests/test_displacement_step.py) compare against
the original velocity equation using an independent dense solve.

## Neural Deformable Optimizer and Divide and Truncate

[SolverNeuralSoftOptimizer](../src/newton_solver_fem/_src/solvers/neural_soft_optimizer/solver.py)
ports the learned optimizer of NeDO from cloth to Tet4 solids and bounds its
updates with Divide and Truncate (DAT). Two sources were used:

- **NeDO.** Zhou, Zhou, Cao, Macklin and Chen,
  [Neural Deformable Optimizer (2026)](https://zhoujingyu.com/nedo/), through
  its released code [zhojyu/nedo](https://github.com/zhojyu/nedo) at commit
  `5f9e94f`, Apache-2.0. The paper was not at hand when the port was written.
  The first table therefore names files and functions of that code and cites
  no equation or algorithm number of the paper.
- **DAT.** Chen, Hsu, Ayman and Macklin,
  [Divide and Truncate (2026)](https://arxiv.org/abs/2604.15513), version 1,
  and its code from Newton as NeDO carries it in `nedo/collision/dat.py` and
  `nedo/collision/separators.py`.

[Method](method.md#neural-soft-optimizer) gives the equations as implemented.
All modules are in `src/newton_solver_fem/_src/solvers/neural_soft_optimizer/`: the solver at its top, the two
networks in `inference/`, the trainer and its torch module in `training/`, the self-contact in `contact/`.

### NeDO code to code

| NeDO code | This repository | Remark |
| --- | --- | --- |
| `nedo/nn/network.py`: `LearnedOptimizer`, `MeanGraphBlock`, `node_features`, `soft_clip`, `free_rms`, `scale_controller` | `ReferenceNetwork` with the kernels `_gradient_rms`, `_features`, `_layer_norm`, `_neighbour_mean`, `_step_scale` and `_update` in [network.py](../src/newton_solver_fem/_src/solvers/neural_soft_optimizer/inference/network.py); `NetworkDeclaration.bundled` in [declaration.py](../src/newton_solver_fem/_src/solvers/neural_soft_optimizer/declaration.py) | Same nine features, soft clip at 10, layers and scale increment $2\tanh(z/2)-1$, as Warp kernels in FP32. The layers are declared as stages of steps, which the kernels read; NeDO's network is the bundled family, with NeDO's parameter names and shapes. |
| `MeshGraph`; `NormalizeBackward`, `NormalizePackedBackward` | `mesh_neighbours` in network.py; `TorchNetwork` and `NormalizeBackward` in [torch_network.py](../src/newton_solver_fem/_src/solvers/neural_soft_optimizer/training/torch_network.py) | Neighbours are the tetrahedron edges. The trained torch module is built from the declaration and takes the episodes of a batch packed one after the other; one `NormalizeBackward` gives the gradient of every episode unit length, at the direction over its vertices and at the scale increment over its three axes. |
| `nedo/nn/fused.py`: `fused_reduce`, `fused_encode`, `fused_update`, `fused_finish`, `_pack_weight`, `_pack_bias`, `FusedOptimizer` | The stages of `NetworkDeclaration.bundled`, the kernels `_gradient_statistics`, `_scale_hidden` and `_step` and `TensorCoreNetwork` in [tensor_core_network.py](../src/newton_solver_fem/_src/solvers/neural_soft_optimizer/inference/tensor_core_network.py); the pieces `layer_norm`, `store_rows`, `neighbour_mean` and `pool_rows` of [tensor_cores.cuh](../src/newton_solver_fem/_src/tensor_cores/tensor_cores.cuh), from which [stage.py](../src/newton_solver_fem/_src/tensor_cores/stage.py) writes the kernel of each stage; `float16`, `weight_records`, `column_records` in [native.py](../src/newton_solver_fem/_src/tensor_cores/native.py); `_stages` in tensor_core_network.py, which folds the LayerNorms | NeDO's split at the neighbour mean, FP16 weights and activations, pooled sum in $2^{-32}$ fixed point. The layers per vertex are one generated CUDA kernel per stage, two for NeDO's network at depth 1, that Warp compiles and launches, in place of Triton; statistics of the gradient, features, scale head and step are Warp kernels. |
| `nedo/state.py`: `History` | Buffers of the solver for the last gradient, the last update and the step scale; `INITIAL_LOG_SCALE`, `MIN_LOG_SCALE` | Start scale $10^{-4}$ m, or the solver's cap of the scale where that is lower; floor $-20$. |
| `nedo/solver/solver.py`: `_predict_step`, `Solver.prepare` | `_predict` in [solver.py](../src/newton_solver_fem/_src/solvers/neural_soft_optimizer/solver.py), `IncrementalPotential.begin_step` | Adaptive predictor, here along any gravity direction and with a drop that fades below half of gravity. |
| `Solver.iterate`, `Solver.accept`, `Solver.clamp_log_scale`, `Solver._truncate`, `Solver.finish` | `SolverNeuralSoftOptimizer.step` with `_propose`, `_accept_projection`, `_accept_update`; `IncrementalPotential.finish_step` | Same order of gradient, network, truncation and acceptance; same cap $\ln(\gamma r_q/2)$ on the step scale. |
| `nedo/solver/graph.py`: `IterationGraph`, `_accept`, `_check_capacity` | The caller's `wp.ScopedCapture` around `step`; detection as a `wp.capture_if` node; `contact_overflow()`, `pair_list_overflow()` | No resident graph object and no regrowth of pair buffers. |
| `nedo/energy/tet.py`: `_tet_energy`, `_tet_gradient`, `TetEnergy`; `nedo/energy/kernels.py`: `vertex_gradient`, `trajectory_total_energy` | `_corner_gradients`, `_nodal_gradient`, `_elastic_energy`, `_nodal_energy` of `IncrementalPotential` in [energy.py](../src/newton_solver_fem/_src/solvers/neural_soft_optimizer/energy.py) | Another density and another layout; see the differences. |
| `nedo/energy/contact.py`: `contact_potential`; `nedo/energy/kernels.py`: `cloth_vt_gradient`, `cloth_ee_gradient`, `_scatter_contact_gradient` | `_normal_load`, `_add_pushes`, `_add_gradient` of `SelfContactPenalty` in [self_contact.py](../src/newton_solver_fem/_src/solvers/neural_soft_optimizer/contact/self_contact.py) | Gradient of the cubic penalty $k(r_c-d)^3/(3r_c)$; the energy itself is not evaluated. The pushes on a vertex are summed in integers, where NeDO scatters with atomic additions. `friction_work` is not ported. |
| `nedo/collision/topology.py`: `contact_filter_keys`; `nedo/collision/hash.py`: `_add_rest_exclusions` | `ContactSurface` in [surface.py](../src/newton_solver_fem/_src/solvers/neural_soft_optimizer/contact/surface.py) | Ring filter and rest exclusion, with rings counted on the edge graph of the tetrahedra. |
| `nedo/collision/hash.py`: `GridQuery`, `SurfaceDetector` | `SurfaceContactDetector` in [detection.py](../src/newton_solver_fem/_src/solvers/neural_soft_optimizer/contact/detection.py) | Replaced: two refitted `wp.Bvh`, fixed rows and one flat list of the pairs of the rows instead of a hash grid with flat pair buffers. |
| `nedo/collision/separators.py`: `separation_eps`, `vt_separator`, `ee_separator`, `division_plane`, `plane_truncation_t`, `_pair_eps`, `vt_division_plane`, `ee_division_plane` | `_vt_separator`, `_ee_separator`, `_division_point`, `plane_truncation_t`, `pair_separation_eps`, `vt_division_plane`, `ee_division_plane` in [separators.py](../src/newton_solver_fem/_src/solvers/neural_soft_optimizer/contact/separators.py) | Same rules, same constants. `pair_separation_eps` holds both `separation_eps` and `_pair_eps`. |
| `nedo/collision/dat.py`: `DAT.project`, `_init_projection`, `_vt_truncate`, `_ee_truncate`, `_apply_truncation` | `DivideAndTruncate.project` with `_relative_displacement`, `_truncate_pairs`, `_apply` in [truncation.py](../src/newton_solver_fem/_src/solvers/neural_soft_optimizer/contact/truncation.py) | Same fractions and the same ray and ball rule; frame, travel and inversion guard differ. |
| `nedo/train/runner.py`: `learning_rate`, `contact_scale`, `build_optimizers`, `train` | `TrainingConfig.learning_rate`, `TrainingConfig.stiffness_scale`, `Trainer`, `Trainer.step` in [training.py](../src/newton_solver_fem/_src/solvers/neural_soft_optimizer/training/training.py); [example_train_neural_soft_optimizer.py](../src/newton_solver_fem/examples/example_train_neural_soft_optimizer.py); `PoolNetwork` in torch_network.py | Half cosine $10^{-4}$ to $10^{-7}$, weight decay $10^{-6}$, `torch.optim.Muon` with `match_rms_adamw` on the hidden weight matrices and `torch.optim.AdamW` on the rest, the summed gradients divided by the batch size, as in NeDO. |
| `nedo/train/pool.py`: `horizons`, `EpisodePool.new_episode`, `accept_many` | `TrainingConfig.active_horizons`, `draw_horizon`, `Episode`, `Trainer.reset_pool` | Pool of 12, horizons 1 to 128 with unlocking, window and caps. |
| `nedo/train/batch.py`: `TrainingBatch.iterate_and_backward`, `_TotalEnergy`, `_StaticGraphBucket.backward` | `Trainer.step`, `Episode.evaluate`, `PoolNetwork.backward` | The loss is the potential after the update; its analytic gradient, evaluated in Warp kernels, is the upstream gradient of `update.backward`. The arrays of the pool reach torch through `wp.to_torch` without a copy. |
| `train.yaml`; `nedo/model.py`: `Model.edge_ratios` | Defaults of `TrainingConfig`; `Episode.finish_time_step` | Batch 8, budgets 10, 20 and 30, ramp from 1/300 over 100,000 steps, edge ratio 4 on 5 % of the edges, training without DAT. |

### DAT paper to code

| DAT paper | This repository | Remark |
| --- | --- | --- |
| §3.3, Eq. 5–8: exclusive half-spaces of a pair | `vt_division_plane`, `ee_division_plane`; the axis from `_vt_separator`, `_ee_separator` | The gap is certified from the vertices in FP32 (`_certify_separator`); a pair without a certified gap is left unconstrained. |
| Eq. 9–12: approaches and position of the plane | `_division_point` | The rule of the Newton and NeDO code: each side receives the share of the gap that corresponds to its own approach, limited to $[0.05,0.95]$ and to $\varepsilon$ per side; a gap below $2\varepsilon$ is halved. This is not the formula as printed. |
| Theorem 3.1, Eq. 13–15: vertices in their half-space keep the primitives apart | Relied on, not computed | The planes hold for straight vertex paths. |
| Eq. 16: truncation ratio | `plane_truncation_t` | A displacement that does not reach the plane offset by $\varepsilon$ is kept whole, one that reaches it keeps $\gamma$ of the way; the paper keeps the whole displacement only for $t_i\ge1/\gamma_r$. A vertex within $\varepsilon$ may only move away. |
| §3.4, Eq. 17: Divide and Project | Not implemented | |
| §3.5, Fig. 4: inversion constraint | `_truncate_tetrahedra` | The four planes of a vertex against its opposite face, as in the paper, and three pairs of opposite edges, which the paper does not have. |
| §3.6, Eq. 18–20 and Algorithm 1; §3.7: rotational and animated degrees of freedom | Not ported | |
| Algorithm 2, lines 2–7: planes and `atomic_min` | `_truncate_pairs` | On CUDA one thread per pair of the detector's list, as in the paper, up to 262,144 threads, which share a longer list; one thread per detector row where the list is incomplete. |
| Algorithm 2, lines 8–12: bound $0.5\gamma_rr_q$ | `_apply`, `DivideAndTruncate.travel_radius` | The bound holds for the travel summed since the last detection, relative to the common translation, and for boundary vertices only. |
| Eq. 16 and Algorithm 2 for surface points that are not degrees of freedom | `EmbeddedDivideAndTruncate` with `_limit_proxy` and `_truncate_proxy_pairs` in [embedded_contact.py](../src/newton_solver_fem/_src/solvers/neural_soft_optimizer/contact/embedded_contact.py) | Not in the paper. On a cut body the planes of §3.3 are placed between contact proxies $s_j=\sum_kw_{jk}q_k$ and the fractions go to the nodes: with $A_j$ the weighted sum of the positive approaches of the nodes of a proxy and $\rho_j$ its room, every approaching node keeps at most $\gamma\rho_j/A_j$ when $A_j>\rho_j$. For a proxy bound to one node this is `plane_truncation_t`. The bound $0.5\gamma_rr_q$ holds for the nodes that support a proxy. See [Method](method.md#self-contact-of-a-cut-body). |
| Algorithm 3: simulation step | `SolverNeuralSoftOptimizer.step` | The network replaces the solver iteration; iterates are committed after every truncation. |
| §4.1: detection once every 5 iterations; $r_c\approx0.2$ mm, $r_q=1.5r_c$ | `wp.capture_if` on `DivideAndTruncate.refresh`; `SelfContact` | Detection when a boundary vertex has used its travel. Defaults $r_q=10$ mm and $r_c=1.5$ mm, with $r_c\le(1-\gamma)r_q$ enforced. |

### Deliberate differences

- **Tetrahedra instead of cloth.** NeDO's released training builds its
  episodes from garments on moving bodies and has no tetrahedral scene. Here
  the graph is the edge graph of the tetrahedra, the elements are Tet4, and
  the scenes come from `SceneDistribution`: procedural drops, throws, springs
  and fixed patches of the bundled meshes and of blocks from
  `tetrahedral_block`, at four step sizes instead of 1/300 s only.
- **The potential.** The elastic density is the smooth branch of `SolverFEM`,
  stable Neo-Hookean with the logarithmic term and
  $\alpha=1+3\mu/(4\lambda)$, so that both solvers of this package integrate
  the same material. NeDO's `TetEnergy` has no logarithmic term and the rest
  shift $1+\mu/\lambda$. Gravity is part of the inertial target instead of a
  potential term.
- **Gradient layout.** `IncrementalPotential.gradient` gathers per node from
  corner slots in a fixed order and is bitwise repeatable; NeDO scatters with
  atomic additions.
- **The floor.** An analytic penalty plane with area-lumped nodal stiffness,
  the arithmetic of `PlaneContact`, replaces NeDO's contact with body meshes.
  There is no friction.
- **Detection.** Warp BVHs with one row per boundary vertex and edge, sorted
  rows, a fixed capacity and a counted overflow replace the Triton hash grid
  with flat pair buffers that the host enlarges. One flat list of the pairs
  of the rows is written beside them for the planes and the penalty; it is
  never enlarged, and the rows are read where it is too short.
- **Frame and travel of the truncation.** The mean displacement is removed
  before the planes are placed and added back afterwards, the travel is the
  sum of the relative displacements since the last detection, and only
  boundary vertices are bound to the travel radius. NeDO measures the travel
  as the absolute distance from the detected position for every vertex.
- **Inversion guard.** Neither NeDO nor Newton 1.9.0 guards tetrahedra. The
  guard here is described in
  [Method](method.md#inversion-guard); the four vertex-face planes of the DAT
  paper alone do not prevent an inversion through opposite edges.
- **Contact radius.** The solver refuses $r_c>(1-\gamma)r_q$, the distance an
  untracked pair is certain to keep.
- **Cut bodies.** The DAT paper truncates surface vertices that are degrees
  of freedom, and neither paper cuts a body. The surface of a cut body here
  is made of points embedded in fragments, and the two lips of a cut coincide
  when it is made, so there is no gap to divide. This package's own, without
  a source in either paper: the contact proxies half a contact radius under
  the cut faces (`EmbeddedContactSurface`), the truncation of node
  displacements for planes between proxies by the summed positive approaches
  of the nodes of a proxy, with its proof in
  [Method](method.md#self-contact-of-a-cut-body), the travel bound on the
  nodes that support a proxy, and the penalty gradient carried to the nodes
  by the transposed embedding. The rest exclusion of NeDO has a second use
  on such a surface: a cut leaves proxies of one piece micrometres apart,
  the planes of §3.3 leave such a pair no room, and its nodes then stay
  behind their piece, so `soft_baymax_neural` excludes pairs closer than
  0.5 mm at rest, which are then not kept apart
  ([limits](method.md#self-contact-of-a-cut-body)). Taken from the DAT paper
  as for an uncut body:
  the division planes (§3.3), the truncation ratio where a proxy is bound to
  one node (Eq. 16), the bound $0.5\gamma_rr_q$ and the inversion constraint,
  here on the node quadruples of the fragments. `CutSelfCollision` of the
  `SolverFEM` pipeline, in the first table, is another adaptation of the
  paper: one displacement scale for the whole body and moving planes on the
  cut boundary itself.
- **Soft nodes of a cut body.** Neither paper has them. A node that a cut
  leaves with less than a tenth of its rest stiffness takes, in the last
  iteration of a step, a Newton step of the incremental potential in that
  node alone with its exact 3 by 3 second derivative. That is the local
  system of Vertex Block Descent (Chen, Liu, Yang and Yuksel, 2024), solved
  here once per step for these nodes only, all at once with a damping weight
  where that method sweeps colour by colour. The cut fragments then pass one
  sweep of the volume projection of `CutVolumeGuard`, a constraint projection
  with inverse-mass weights in the form of Position Based Dynamics (Müller,
  Heidelberger, Hennix and Ratcliff, 2007). The rule, the measurements and
  what is open are in
  [Method](method.md#inactive-particles-and-cut-bodies).
- **Predictor.** The adaptive predictor follows `model.gravity` in any
  direction; NeDO's is written for gravity along $-y$. After a projection
  that used up the travel, the predictor is continued once; NeDO continues up
  to eight times. The gravity drop of the solver is multiplied by
  $\min(1,s/0.5)$, where $s$ is the share of the gravity acceleration that
  the previous step added to the damped inertia of the vertex. In VBD and in
  NeDO the drop follows the measured acceleration down to zero; at two
  substeps per frame of five iterations each, the default of
  `soft_baymax_neural`, that
  drop repeated from step to step what the iterations had moved the lightest
  vertices and kept the body from coming to rest in 10 of 33 runs with
  self-contact. With the factor all 33 came to rest; at some other numbers of
  substeps and iterations not every run did
  ([Predictor and network](method.md#predictor-and-network)).
- **Fused inference.** NeDO's design is kept: its split of the network at
  the neighbour mean into fused kernels, FP16 weights and stored activations
  with FP32 sums and an FP32 scale head, the second and the output LayerNorm
  folded into the layers behind them, the root mean square of the gradient
  taken relative to its peak, the wide perceptron in chunks of 64 hidden
  units, a neighbour table whose unused slots name a row of zeros, and the
  pooled sum as $2^{-32}$ fixed-point integers added atomically. This
  repository's own: the network is declared in Python as stages of steps,
  two stages for the bundled weights, and the kernels of those are CUDA code
  that is written from generic pieces
  and that Warp compiles and launches, without Triton or torch; the matrix
  products are the tensor-core instruction `mma.sync` (m16n8k16, FP16
  operands, FP32 sums) written out, with one warp owning 16 rows, the sums of
  one product serving as the operand of the next without an exchange between
  lanes, and the weights stored per lane in the order of the products; the
  pooled sum is spread over 16 copies. The statistics of the gradient, the
  features, the scale head and the step are Warp kernels around the
  stages, whose sums are FP32 sums per block added in a fixed order, so that
  an evaluation repeats bit for bit; they read the solver's Warp buffers
  directly instead of a staged copy of the gradient and zero the fixed rows
  in `_step`. The FP16 weights are rounded once in NumPy from parameters
  folded in float64. All are launched like any Warp kernel, so one
  `wp.ScopedCapture` holds network and physics. Declarations and devices
  that the kernels do not serve run the network as FP32 Warp kernels. The
  matrix products, the layout of a warp, the records of the weights and the
  generator of a stage are a package of their own, in which a perceptron for
  any Warp array of rows is declared as well
  ([Networks on tensor cores](method.md#networks-on-tensor-cores)).
- **Metal inference.** Ofir Ozeri's [NeDO-Metal](https://github.com/eDeveloperOZ/NeDO-Metal/tree/6322482),
  `two_layers/garment_network.py`, supplies the SIMD LayerNorm and residual
  pattern (`_normalize`), neighbour gathering (`_neighbour_mean`) and two-pass
  pooling (`_pool_rows`, `_pool_blocks`) in
  [metal_network.py](../src/newton_solver_fem/_src/solvers/neural_soft_optimizer/inference/metal_network.py).
  The neighbour kernel uses the solver's tetrahedral CSR graph; `_predict`
  applies this repository's inputs, fixed-vertex rules, and weights using MLX
  dense layers. No cloth forces, geometry or weights were ported.
  With this backend, large surfaces use the CPU `_detect_cpu` and
  `_pack_rows` kernels in `detection.py` for the same two BVHs and filters.
  The parallel reductions in `parallel.py` and `self_contact.py` combine
  the DAT minima and integer pushes; they do not change the plane or force
  equations.
- **Metal physics.** The optional
  [GPU step](../src/newton_solver_fem/_src/solvers/neural_soft_optimizer/metal/step.py)
  runs this package's Tet4 adaptation of the NeDO loop. `MetalEnergy`
  evaluates the incremental potential gradient and cut corrections;
  `MetalDetector` and `MetalPenalty` replace the Warp pair search and
  contact gradient. `MetalProjection.project` implements the DAT relative
  travel rule and `planes.py` supplies the VT/EE separators. The embedded
  proxy limits and seven-pair tet guard are this package's extensions.
  These physics kernels are not part of Ofir's inference port.
- **Declared network.** NeDO's network is one torch module and its fused
  kernels are written for that module. Here the layers are one declaration,
  stages of steps, which the FP32 kernels and the tensor-core kernels both
  read, from which the trained torch module is built and which the weights
  file carries: a network of other layers is a new declaration, is trained
  by the same trainer and runs through the same Warp kernels
  ([A variant of the network](method.md#a-variant-of-the-network)).
- **Training.** The stiffness ramp of an episode is fixed when the episode is
  drawn; NeDO applies it at every step. A time step of training starts from
  the adaptive predictor without the factor that fades the drop in the
  solver; NeDO's `train.yaml` starts from the inertial position. Episodes
  with more than 1 % inverted tetrahedra or
  outside a 4 m region are replaced, in addition to NeDO's edge rule. torch
  differentiates the network and steps both optimizers as in NeDO, while the
  episodes and their physics are Warp kernels on arrays that torch shares;
  the default seed of `TrainingConfig` is 20261210 where NeDO's is 317; and
  a checkpoint is one
  `.npz` that stores the pool beside the network and the optimizers, so that
  a resumed run continues every episode where it was. The trained weights of
  this package
  come from the example `train_neural_soft_optimizer`; no NeDO checkpoint is
  bundled or required.

### Not ported

Cloth membrane, bending and stitch energies; contact with body meshes and
joints; friction; batched worlds and the resident iteration graph with
regrowth of the pair buffers; Morton reordering of vertices; the static-graph
training buckets; Divide and Project (§3.4), rotational (§3.6) and animated
(§3.7) degrees of freedom and the OGC contact response of the DAT paper. No
performance or accuracy result of either paper is claimed for this
implementation.
