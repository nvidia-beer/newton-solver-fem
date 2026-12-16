# Sparse FEM method

`SolverFEM` advances position-only Tet4 and Q1 Hex8 solids in SI units.
Tet4 uses constant reference gradients; Hex8 uses $2\times2\times2$ Gauss
quadrature. Both assemble $3\times3$ blocks into a sparse BSR matrix. “Linear”
refers to the shape functions; the constitutive force is nonlinear.

The [paper-to-code mapping](papers.md) identifies the implemented portions of
Stable Neo-Hookean elasticity, embedded cutting and STA-FEM streaming assembly.

## Elasticity and stepping

For deformation gradient $F$, $I_C=\mathrm{tr}(F^T F)$, $J=\det F$, and
Lamé coefficients $\mu,\lambda>0$, the smooth-branch energy is

$$
\psi(F)=\frac\mu2(I_C-3)-\frac\mu2\log(I_C+1)
 +\frac\lambda2(J-\alpha)^2,\qquad
\alpha=1+\frac{3\mu}{4\lambda}.
$$

Its stress is $P=\mu(1-1/(I_C+1))F+\lambda(J-\alpha)\mathrm{cof}\,F$.
The force evaluates clamped principal stretches (default $[0.05,20]$) and
replaces $J$ by $\max(J,0.01)$ in the volumetric stress. Thus the displayed
energy derivative applies on the unclamped branch. Viscous forces are explicit.
These regularizations do not guarantee positive integrated element volumes.

With lumped mass $M$, step $h$, approximate stiffness $\widetilde K$, and
assembled spring damping $C_s$, define the existing impulse right-hand side

$$
A=M+h^2\widetilde K+hC_s,\qquad
b=h(f_{\rm elastic}+f_{\rm viscous}+f_{\rm contact}+f_{\rm ext}+Mg)
-h^2\widetilde K v,
$$

and solve for the displacement correction $d=h\Delta v$:

$$
A d=h b,\qquad x^+=x+h v+d,\qquad v^+=v+d/h.
$$

This is an exact change of variable from $A\Delta v=b$. The correction $d$
is relative to the predictor $x+hv$, not the full displacement $x^+-x$.
Sparse assembly, force evaluation, preconditioners and relative convergence
targets are retained; floating-point rounding can differ. Each substep still
evaluates its forces once; it retains the linearly implicit update.

`SolverFEM.displacement_increment` exposes the solved correction in metres.
The existing `velocity_increment` remains $d/h$ in m/s and is still the writable
warm start. A solve converts that guess to displacement
units, normalizes its own RHS when needed, and restores both physical increments
afterward. Reset, timestep changes and topology refresh clear both increments.
The ordinary `state_in.particle_f` workspace retains its impulse units.

The omitted geometric Hessian terms make this a linearly implicit update,
not a converged nonlinear equilibrium. Block-Jacobi Krylov solves never form
a dense global matrix. For cut cells, mass is integrated over occupied volume.

The fast-path Krylov relative residual tolerance is the public
`linear_solver_tolerance` setting, defaulting to $10^{-2}$, with zero absolute
tolerance. Each solve retains its caller-selected iteration cap.
The differentiable branch retains its separate checked
fixed-matrix solve contract.

The non-differentiable CPU CG path exposes the same operator as one public
Warp reduction batch spanning all scalar degrees of freedom. This avoids
redundant lane work in the installed Warp CPU tiled reduction; the matrix,
preconditioner, right-hand side, iteration cap and tolerance stay unchanged.
Existing batched operators and other Krylov methods retain their original
paths. Reduction order can differ, so parity is checked against the physical
solution and true residual rather than bitwise equality.

Ground contact is an analytic penalty with inward normal damping and velocity
friction capped by both Coulomb force and particle weight. Surface contact
uses evolving boundary geometry. External forces enter through
`step(..., external_forces=forces)`; incoming `particle_f` is workspace.

Stationary boundaries use `SolverFEM(..., fixed_particle_indices=indices)`.
With $P$ the projector onto free nodes, the solve is
$(PAP+I-P)d=hPb$. Boundary positions remain at the model's construction
positions and boundary velocities are zero. Physical masses and the original
matrix remain intact, including the constrained columns needed by the elastic
velocity predictor. Boundary state entries are restored before force evaluation
and after integration; tangent/topology reassembly also restores fixed positions.
This option currently excludes differentiable stepping,
streaming topology and component scaling; no gradient support is claimed for it.

The CPU operator masks constrained entries during the sparse multiply;
the predictor still has access to the original matrix.

`refresh_tangent(positions, dt)` updates stiffness in place after its first
sparse-pattern preparation. For a non-differentiable, non-streaming solver,
changing `dt` outside a tape also rebuilds mass, spring and triangle
terms and clears the numerical velocity/displacement increments. Subsequent
steps must use that timestep. Differentiable and streaming solvers retain
their construction-timestep contract. A changed model allocation requires
a new solver.

After sparse-slot preparation, Tet4 tangent evaluation also accumulates its
blocks directly into the stored matrix, removing their separate assembly read
pass. Triplets remain current for inspection/full rebuilds. Only stored matrix
blocks are cleared; reserved capacity is initialized to zero at construction.
Hex8, springs and triangle contributions retain their existing assembly.
Constitutive forces, tangent equations, substep counts and iteration budgets
are unchanged by these optimizations.

### Prepared FEM mechanics

`SolverFEM.prepare_step(state, control, contacts, h)` exposes one attempt's
affine mechanics through
[PreparedFEMStep](../src/newton_solver_fem/_src/solvers/fem/prepared_step.py).
Preparation copies the accepted state, evaluates the ordinary forces once,
and retains the elastic velocity predictor. The displacement equation is
$A_D d=h b(f_{\rm ext})$, with the same constrained sparse operator,
load-before-predictor arithmetic, fixed boundaries and integration as `step`.
`base_rhs` is the zero-additional-load impulse in N s; `rhs(forces)` accepts
additional nodal forces in N. For compatibility, `solve(rhs)` returns $d/h$
and `reconstruct(delta_v, state_out)` accepts a velocity increment.
`displacement_rhs(forces)` returns $h b$ in kg m, `solve_displacement(rhs)`
returns $d$ in metres, and `reconstruct_displacement(d, state_out)` applies it
to the prepared predictor. Both solve interfaces use displacement coordinates
internally and update both increment views. `apply_operator`,
`apply_preconditioner`, and reconstruction are resident operations that do not
advance physical history.

The caller refreshes the material tangent separately, as for ordinary stepping,
and prepares again after any accepted state, timestep, material or support
change. One owned workspace is reused per FEM solver. Optional `prepare_solve`
and `solve` supply a reference Krylov solution; a simultaneous integrator may
instead solve the prepared equation directly. These operations currently
exclude differentiation, streaming topology and component scaling. They do
not change the existing `SolverFEM.step` or fixed-matrix adjoint contract.

## Regional Tet4 geometry

`list_mesh_regions(path)` reads a USD catalog without loading volume payloads.
`load_mesh_regions(path, region_ids)` loads only the selected regions and returns
a `RegionMesh` in world-space metres with Z up. `None` uses authored active
regions; an empty iterable returns an empty mesh. Visibility does not select
physics, and explicit selection uses an in-memory session layer without
modifying the source asset.

The default prim carries a JSON string `fem:regionManifest`. Each entry has
`id`, `name`, `prim_path`, `color_srgb` (three values in [0,255]),
`tetrahedron_count` and `vertex_count`. Each region's `Volume` child is a
`TetMesh` containing:

| Attribute | Meaning |
| --- | --- |
| `newton:referencePoints` or `points` | Reference vertices; the exact embedding is preferred when present |
| `tetVertexIndices` | Local four-vertex connectivity |
| `surfaceFaceVertexIndices` | Authored regional boundary triangles |
| `fem:globalVertexIndices` | Unique nonnegative original vertex IDs within the payload, shared across adjoining regions |
| `fem:globalTetrahedronIndices` | Unique nonnegative original cell IDs; selected regions may not overlap |
| `fem:boundaryIsCutInterface` | Boolean per boundary triangle identifying an interface to another region |

The reader applies USD transforms, stage units and Y/Z-up conversion, welds
matching global vertices and checks coordinate consistency, cell orientation,
authored boundaries and manifold surface topology. Matching selected interface
faces disappear from the union. Exposed interface vertices are returned as
`fixed_vertex_indices`; these are labels, not automatic constraints. Callers
choose whether to pass them to `SolverFEM`. Materials, masses and physical
state are outside this geometry API. See
[regions.py](../src/newton_solver_fem/_src/geometry/regions.py) for the schema
validation and [region tests](../tests/test_mesh_regions.py) for synthetic
selection and welding checks.

## Cuts and differentiation

Cuts clip material into convex fragments while preserving the parent affine
basis. Disconnected regions receive copied basis nodes; fragment volumes weight
energy and barycentric first moments determine mass. The mass of a node is the
sum of the shares of its fragments, which `CutModel` adds as whole numbers of
a unit and rounds to single precision once, so the mass does not depend on the
order in which the fragments are listed. The unit is $2^{-b}$ of the mass of
the largest uncut tetrahedron, rounded up to a power of two ($b=44$ and
$1.1\cdot10^{-16}$ kg for the Baymax pool), and a positive share counts as at
least one unit. Cached element blocks are
subtracted/added in reserved sparse adjacency, and active rows are compacted
without reallocating storage. Capacity failures roll back. Tiny components
use mass scaling; a bounded volume guard limits distortion.

### Embedded surface self-contact

This section describes the contact API for `SolverFEM`. The neural renderer
uses [embedded self-contact](#self-contact-of-a-cut-body) instead.

`CutSurfaceContact` handles nonincident surfaces within the same connected
piece and between separated pieces. Each triangle supplies three vertex/triangle
and three edge/edge penalty samples, using the nearest eligible target for each.
The positive contact thickness is a separation distance in metres. Forces are
scattered through the transpose of the barycentric surface binding, preserving
equal and opposite generalized contact forces. The existing row-sum penalty
stabilization is retained; this is a frictionless response approximation.
At zero-gap seams, contact normals come from a separating plane of the actual
triangles, or opposing face normals for coincident lips. This avoids an exterior
face normal incorrectly resisting separation along the cut.

After FEM generates a trial displacement $u_{FEM}$, a mass-weighted contact
projection corrects closing motion in these sampled rows. With frozen row
Jacobian $J_r$, old skin gap $g_r$, and $t_r=\min(g_r,0)$, its target is

\[
\min_u \tfrac12(u-u_{FEM})^TM(u-u_{FEM}),\qquad g_r+J_ru\ge t_r.
\]

This prevents worsening an existing skin overlap without forcing freshly cut,
still connected lips immediately apart. The implementation performs 128 accelerated
projected dual iterations, using a conservative componentwise row-sum bound on
$JM^{-1}J^T$ and a device-side adaptive momentum restart.
Repeated node coefficients are combined and packed before forming the bound;
the 128 iterations traverse only the retained nonzero coefficients. Changes in
nonnegative multipliers scatter through $M^{-1}J^T$, retaining balanced internal
impulses and unconstrained tangential motion; fixed nodes supply external reactions.
The iteration evaluates corrections in displacement coordinates and reconstructs
the final correction from accepted multipliers, avoiding repeated small additions
to world-space positions.
Geometry-valid samples are retained even when the old-velocity force predictor
marks their penalty inactive. `projection.maximum_violation` reports the residual
of this finite-budget, frozen-geometry response. Floor contact retains its penalty
response. The volume correction and collision guard run after this projection.

Render vertices are dependent coordinates: $s=Wq$. Shared endpoint IDs are
constructed from the actual sparse mechanical-node bindings, not positions or
component labels. A vertex is excluded from its incident triangles, and edges
sharing an endpoint are excluded. Coincident cut lips with different mechanical
bindings remain distinct. These IDs and surface provenance are refreshed during
topology publication and restored by the existing cut transaction on failure.
At nonconforming boundaries, geometrically coincident feature samples whose
interpolated mechanical bindings agree within $10^{-6}$ are also treated as
incident. Sharing only some supporting nodes does not exclude a contact.

After the FEM solve and volume correction, `CutSurfaceContact.truncate` guards
the **complete** trial motion $u=q_{trial}-q_n$, including inertial motion $hv_n$.
It maps $u$ to the boundary, traverses all nearby triangle pairs in a BVH and
tests their nonincident vertex/triangle and edge/edge features. Separating-plane
bounds are reduced to one common scalar $\alpha\in[0,1]$.
When all active mechanical nodes are free, the guard first removes one common
mass-weighted translation $T$ from the proposal, and retains that translation
while scaling the remaining motion. With ground contact enabled, only the two
floor-tangent components of $T$ are retained; vertical motion follows the
original bounded path. Any active fixed node, including an interior node,
sets $T=0$. Unused reserve nodes are excluded using the published node labels.
The accepted update is

\[
q_{n+1}=q_n+T+\alpha(u-T),\qquad v_{n+1}=(q_{n+1}-q_n)/h,\qquad
s_{n+1}=Wq_{n+1}.
\]

The same translation applies across every component, so relative collision
trajectories and element volumes are unchanged. A local contact can therefore
limit deformation without deleting the whole body's tangential impulse.
Nonfinite motion or unresolved intersections disable translation as well as
the remaining step.

This is a conservative adaptation of Planar-DAT, not a VBD elasticity solve.
Pair planes can translate so coincident incision lips can move together or open.
Touching exterior seams use whole-triangle separating axes. Opposing lips also
test a rotating triangle plane: the signed point/plane volume is cubic along
the proposed trajectory, and its minimum over the accepted interval is checked
in double precision. A projected-area bound keeps that plane nondegenerate.
For opposing material lips, a moving edge-cross plane supplies an additional
edge/edge certificate, with its orientation fixed by the reference edges.
It checks their cubic signed separation throughout the step and rejects a
collapsing cross normal.
For coincident opposing cut lips, material coordinates identify a stable outward
side. The example supplies the immutable original coordinates for every reserved
basis copy, so subsequent cuts and rollback retain this orientation. These pairs
use a fixed new-overlap allowance of one quarter of the geometric tolerance;
larger initial roundoff overlap must remain unchanged or improve. The allowance
is not renewed each iteration. This admits float32 roundoff during
shared rotation while preventing a tiny crossing from reversing the contact side.
The bound applies throughout the interval, rather than only at its endpoint.
Exterior cut seams use whole-triangle separating planes with the same bounded
allowance. A continuous lower bound on their combined projected width prevents
the separating axis from reversing within the accepted trajectory. Unoriented
feature alternatives must establish clearance beyond the classification tolerance.
An edge/face intersection at a reference seam is treated as tolerance contact
only when a whole-triangle separator certifies initial overlap within the
geometric tolerance. Every projected pair gap must then remain above the
smaller of its initial value and the negative quarter-tolerance target;
existing overlap beyond that target cannot worsen. This keeps
an accepted rounding-scale seam overlap from becoming an unresolved contact
on the next step. Deeper intersections remain unresolved.
An approaching zero-gap pair can reduce $\alpha$ to zero. A bound on the embedded
displacement after removing $T$, relative to the query radius, covers unqueried pairs;
queries and anchors are refreshed every substep. Candidate traversal has no
fixed-size pair buffer that silently discards overflow. Surface capacities and
topology arrays remain fixed during each step.

The original FEM sparse equation generates the proposal; a truncated state no
longer satisfies that unconstrained equation exactly. Common scaling can damp
or stall relative deformation when one contact blocks movement. Nearest-feature
contact sampling and its fixed projection budget are not a converged all-contact
solve. The guard does
not repair arbitrary initially intersecting geometry. Plane tests use a float32
geometric tolerance; they do not establish exact zero penetration. No general contact
gradient or conservation guarantee is claimed. `collision_alpha` and
`collision_counters` expose device diagnostics. The existing volume safeguard
remains necessary and runs before collision truncation; later position changes
would need another collision check.

For a fixed assembled $A$, differentiable mode records the force/predictor,
the conversion $r_x=hb$, and the displacement state update. Its sparse adjoint is

$$
d=A^{-1}r_x,\qquad A^Tz=\bar d,\qquad
\bar r_x\mathrel{+}=z,\qquad \bar b\mathrel{+}=h z.
$$

The timestep is fixed, and these factors preserve the original velocity-solve
derivatives. Forward and transpose convergence checks retain the original
velocity-equation units through scalar normalization.

Supported derivatives are initial position/velocity, external nodal force, and
Tet activation. Geometry, mass, material, $h$, contact coefficients, and matrix
assembly are fixed; cut topology and contact creation are discrete. Clamps and
contact switches have branch-local derivatives. Checked forward/transpose
solves require $\|Ax-b\|\le2\cdot10^{-5}\|b\|+10^{-10}$; failures raise errors.
This differentiates a converged fixed-matrix solve, not finite CG iterations.
Use unique taped states and keep the model fixed. Ordinary untaped
stepping allocates no adjoint/trajectory storage. `SolverLinearFEM` is an alias.

See [validation](validation.md) for checks and reproducible commands.

## Neural soft optimizer

`SolverNeuralSoftOptimizer`
([solver.py](../src/newton_solver_fem/_src/solvers/neural_soft_optimizer/solver.py))
advances a Tet4 solid by implicit Euler steps without assembling a matrix. A
step runs a fixed number of iterations: a small graph network reads the
gradient of the step's incremental potential and proposes a position update,
and Divide and Truncate (DAT) shortens that update so that tracked surface
pairs stay apart and no tetrahedron inverts. Network and training follow NeDO,
which was released for cloth; the
[paper mapping](papers.md#neural-deformable-optimizer-and-divide-and-truncate)
lists what was taken over and every deliberate difference. Quantities are SI,
positions and gradients are FP32 unless stated, and the model holds one world.

Unless marked CPU or Metal, numerical case studies below are historical
observations from earlier builds on different hardware. They explain
algorithm choices and failure modes, not expected results on macOS.
See [validation](validation.md#baymax-metal-inference-2026-12-16) for the
Apple Silicon measurements and their workloads.

### Incremental potential

For positions $x$ and velocities $v$ at the start of a step of size $h$, lumped
masses $m_i$, mass damping rate $c$ [1/s] and gravity $g$,
[IncrementalPotential](../src/newton_solver_fem/_src/solvers/neural_soft_optimizer/energy.py)
evaluates

$$
G(X)=\sum_i\frac{m_i}{2h^2}\lVert X_i-x_i-d_i\rVert^2
 +\sum_e V_e\,\psi(F_e(X))
 +\frac12\sum_i k_i\min(n\cdot X_i-z_0,0)^2,\qquad
d_i=he^{-ch}v_i+h^2g.
$$

A minimiser of $G$ is the end position of the step, and $(X-x)/h$ its end
velocity. `begin_step` stores $x$ and $d$ and reads `model.gravity` on the
device; masses, particle flags, rest shapes and materials are read once at
construction.

The density $\psi$ is the smooth-branch energy of
[Elasticity and stepping](#elasticity-and-stepping) with the same $\alpha$ and
stress $P$, shifted by a constant so that $\psi(I)=0$; $\mu$ and $\lambda$ are
the first two columns of `model.tet_materials`. It has neither the stretch
clamp nor the volume floor of the `SolverFEM` force kernel and no viscous
term. Neither $\psi$ nor $P$ divides by $J$, so both stay finite for inverted
and collapsed elements. With the stretch clamp of `SolverFEM` switched off,
the gradient equals minus its tetrahedral force to $5\cdot10^{-7}$ of the
largest entry (tested to $10^{-5}$). With the default clamp bounds the two
differ by $2.3\cdot10^{-4}$, because that kernel rebuilds $F$ from a singular
value decomposition even when no stretch is clamped.

The floor is the plane $n\cdot X=z_0$ with $n$ the unit vector of
`model.up_axis`; it is frictionless. `area_lumped_stiffness` turns a surface
penalty [N/m³] into the nodal stiffness $k_i$ [N/m]: each boundary triangle
gives one third of its rest area to each of its vertices, with the arithmetic
of `PlaneContact`. An active particle with zero inverse mass is fixed: its
gradient row, its $d_i$ and its end velocity are zero. A particle without the
`ACTIVE` flag is not part of the potential, which holds one row per active
particle; see [Inactive particles and cut bodies](#inactive-particles-and-cut-bodies).

`gradient` takes two launches and no atomic addition. `_corner_gradients` runs
per element. It forms $F$, takes the volume term from the current edges alone
($\mathrm{cof}(F)D_m^{-T}=\mathrm{cof}(D_s)/(6V)$ and $J=\det D_s/(6V)$) and
writes the four corner gradients, the columns of $VPD_m^{-T}$ and their
negative sum, to slots of its own: corner $c$ of element $e$ of $T$ lies at
$cT+e$, so that neighbouring threads write neighbouring memory.
`_nodal_gradient` runs per node and adds the inertia term, the floor
term and the corner slots of the node in a stored order. One thread thus sums
each row in a fixed order, and the gradient is bitwise repeatable on a device,
which an atomic scatter is not. `energy` sums $G$ in float64 from the FP32
positions through 64 partial sums and is repeatable to rounding only.

FP32 positions limit how small the gradient can become. On Baymax (8,965
nodes, 38,730 tetrahedra, $E=25$ kPa, 0.2 m above the origin), the CPU
gradient at the rest positions was at most $2.6\cdot10^{-6}$ N, or
$3.6\cdot10^{-7}$ N in the root mean square, with the positions rounded
to single precision before forming the rest shapes as in the examples.
With rest shapes formed from double-precision positions, the corresponding
values were $1.1\cdot10^{-4}$ N and $1.6\cdot10^{-5}$ N.
Moving every coordinate of a slightly deformed state
by one FP32 quantum changes the float64 gradient by up to $1.4\cdot10^{-4}$ N,
or $1.7\cdot10^{-5}$ N in the root mean square, about 80 times the arithmetic
error of the kernels. A residual below about $10^{-5}$ N in the root mean
square is rounding; no tolerance belongs below it.
[test_neural_soft_energy.py](../tests/test_neural_soft_energy.py) holds the
float64 reference, the `SolverFEM` and `PlaneContact` comparisons and the
repeatability check.

### Predictor and network

A step starts from the adaptive predictor of VBD, as NeDO uses it, with one
factor on its gravity drop that is this solver's own (`_predict`):

$$
X^0_i=x_i+he^{-ch}v_i+h^2\,\mathrm{clamp}(a_i\cdot\hat g,0,\lvert g\rvert)\,
\min(1,s_i/\kappa)\,\hat g,
\qquad a_i=(v_i-v_i^-)/h,\qquad \hat g=g/\lvert g\rvert,
$$

$$
s_i=\frac{\max\bigl((v_i-e^{-ch}v_i^-)\cdot\hat g,\,0\bigr)}{h\lvert g\rvert},
\qquad\kappa=0.5,
$$

where $v^-$ are the velocities at the start of the previous step, or $v$
right after `reset`. $s$ is the share of the gravity acceleration that the
previous step added to the damped inertia of the vertex. A supported vertex,
and one whose velocity only decayed, has $s=0$ and takes no drop; for
$s\ge\kappa$ the predictor is that of VBD and NeDO. A vertex that fell freely
has $v=e^{-ch}v^-+hg$ and $s=1$, so the factor is 1 and the clamp alone
decides its drop,

$$
h^2\,\mathrm{clamp}\bigl(\lvert g\rvert-(1-e^{-ch})\,v^-\cdot\hat g/h,\,0,\,
\lvert g\rvert\bigr).
$$

That is the whole gravity drop $h^2\lvert g\rvert$ only without damping, or
while the vertex rises. While it falls, the drop is smaller by
$h(1-e^{-ch})\,v^-\cdot\hat g$, the damped part of the previous velocity:
with the $c=5$ 1/s of `soft_baymax_neural` and $h=1/120$ s a vertex that
falls at 1 m/s takes 50 % of $h^2\lvert g\rvert$, and one that falls at
2.0032 m/s or faster takes none: damping balances gravity at 2.00316 m/s.
Fixed vertices stay at $x$.

The factor limits what a drop hands on to the next one. A step that nothing
truncates ends at $X^0+U$, with $U$ [m] the sum of the updates of its
iterations and of the translation of the momentum balance, if there is one.
Its velocity along gravity then exceeds the damped inertia by
$d+U\cdot\hat g/h$, where $d$ [m/s] is the drop over $h$, so the share that
the next predictor reads is

$$
s^+=\max\bigl(d/(h\lvert g\rvert)+u,\,0\bigr),\qquad
u=U\cdot\hat g/(h^2\lvert g\rvert).
$$

Without the factor, $d/(h\lvert g\rvert)=\min(s,1)$ for $c=0$: every later
predictor repeats the drop, and with it what the iterations once moved the
vertex along gravity, until iterations move it back. With the factor, and for
$v^-\cdot\hat g\ge0$, $d\le h\lvert g\rvert\,s\min(1,s/\kappa)$, so for
$s\le\kappa$

$$
s^+\le\max(2s^2+u,\,0).
$$

While $\lvert u\rvert\le\bar u<1/8$, a share that starts below
$(1+\sqrt{1-8\bar u})/4$ stays under a bound that tends to
$(1-\sqrt{1-8\bar u})/4\le2\bar u$, and the drop under one that tends to at
most $8\bar u^2h^2\lvert g\rvert$. The condition $\bar u<1/8$ says that a
step moves the vertex less than $h^2\lvert g\rvert/8$ along gravity beyond
its predictor. That length shrinks with the square of the step: at the 60
frames per second of `soft_baymax_neural` it is 85 µm with 2 substeps per frame
($h=1/120$ s), 21 µm with 4 and 5.3 µm with 8. $U$ sums the updates of all
iterations of the step, each bounded per component by the step scale that
the network sets, so whether the condition holds depends on the step size,
on the number of iterations and on the weights; nothing guarantees it. The
bound does not cover a step whose displacement the truncation cut, a vertex
that moved against gravity, or a share above $\kappa$, where the drop is that
of VBD. The factor therefore limits the feedback of the drop and does not
remove it.

In a historical sensitivity study, the uncut Baymax fell from 0.2 m with
`PlaneContact`, momentum balance and the bundled weights. Perturbing one
coordinate by one FP32 unit changed whether the body settled. With two
substeps of five iterations and self-contact, 33 of 33 trials settled with
the factor and 23 without. Settling meant no vertex exceeded 5 mm/s in
the last 150 of 900 frames. At two substeps of three iterations, none of
four trials settled with or without the factor. These observations motivate
the default budget but are not a stability guarantee.

[The network](../src/newton_solver_fem/_src/solvers/neural_soft_optimizer/inference/network.py)
reads nine features per vertex,

$$
\sigma(r_i/\rho),\qquad\sigma(r_i^-/\rho),\qquad\sigma(u^-_{ia}/s_a),
\qquad\sigma(y)=10\tanh(y/10).
$$

Here $r_i=\partial(G+E_c)/\partial X_i$ [N] is the gradient at the iterate,
including the self-contact penalty $E_c$ and the caller's gradient terms;
$r^-$ is the gradient at the previous iterate; $u^-$ [m] is the displacement
that the previous iteration applied after truncation; $s_a=e^{\ell_a}$ [m] is
the step scale of world axis $a$; and $\rho$ is the root mean square of $r$
over the free components. CPU Warp adds the squares in float64. Dividing by
$\rho$ makes the input independent of the scale of $G$, that is of mass,
stiffness, step size and units.

The layers between the features and the outputs are declared once, in
[declaration.py](../src/newton_solver_fem/_src/solvers/neural_soft_optimizer/declaration.py), as stages of steps
([A variant of the network](#a-variant-of-the-network)); the features above
and the rule below are the frame of every declaration. The layers give a
direction $D_i\in(-1,1)^3$ per vertex, behind a tanh, and one row of features
as the mean over all vertices, from which the scale head (linear, SiLU,
linear to 3) gives $z\in\mathbb R^3$. In the bundled family,
`NetworkDeclaration.bundled(width, depth)`, an encoder (linear $9\to W$, SiLU, linear $W\to W$)
is followed by `depth` graph blocks. A block adds a linear map of the mean of
the normalised features over a vertex and its neighbours, the vertices it
shares a tetrahedron edge with, and then a perceptron (LayerNorm, linear
$W\to4W$, GELU, linear $4W\to W$). An output LayerNorm follows, whose rows
are the ones averaged for the scale head, and the direction head is linear,
SiLU, linear $W\to3$, tanh. The update is

$$
c_a=2\tanh(z_a/2)-1\in(-3,1),\qquad
\ell_a^+=\max(\ell_a+c_a,-20),\qquad
u_{ia}=e^{\ell_a^+}D_{ia},
$$

and zero on fixed rows. The bundled family holds 113,574 parameters at width
96 and depth 1. A new
network returns a zero update and an unchanged scale. $\ell$ starts at
$\ln10^{-4}$, or at its cap where that is lower, and is carried, with $r^-$
and $u^-$, from iteration to iteration and from step to step. The network
applies the floor $-20$
($2.06\cdot10^{-9}$ m). The solver caps the carried $\ell$ at $\ln R$ with
self-contact, $R$ being the travel radius below, and at $\ln L$ without, $L$
being the diagonal of the bounding box of `model.particle_q` at construction.
The network adds its increment, which is below 1, before the cap applies, so
no component of an update exceeds $eR$ or $eL$, and the scale cannot grow
until positions overflow.

`network="auto"` (the default) and `network="float32"` both use
`ReferenceNetwork` on the CPU. The solver's `network` attribute names the
implementation in use. Inference does not need PyTorch. The trainer
differentiates the corresponding PyTorch module
([Training](#training)).

On Apple Silicon, `network="metal"` selects
[MetalNetwork](../src/newton_solver_fem/_src/solvers/neural_soft_optimizer/inference/metal_network.py)
for the bundled width-96, single-block architecture. By default CPU Warp computes
the forces, contact and position updates. At each iteration Metal receives the
current and previous gradients, previous update, and log scale, and returns
the new update and log scale synchronously. It keeps the weights, fixed mask
and CSR neighbour graph on the GPU for reuse between iterations.
MLX runs the dense layers with FP16 weights and activations; the custom Metal
kernels accumulate LayerNorm, neighbour and pooling reductions in FP32.
Gradient RMS is computed in FP32 relative to the largest free component to
avoid overflow in the sum of squares; the carried log scale and step scaling
are also FP32. This preserves the algorithm and fixed-boundary rules, not
bitwise equality with Warp.

Passing `metal_physics=MetalPhysics(...)` additionally selects the experimental
[Metal step](../src/newton_solver_fem/_src/solvers/neural_soft_optimizer/metal/step.py)
for an embedded contact surface with no fixed nodes. The active positions,
velocities and learned history enter MLX at the substep boundary. The
predictor, incremental potential gradient, embedded contact loads, inference,
last-iteration soft-node Newton steps and volume correction, DAT projection
and common momentum correction use GPU arrays. The predictor still gets
one additional projection if it exhausts the travel budget. The host reads
the refresh flag and the counts needed to size the next list, not the
network inputs or outputs between iterations. It publishes the state,
history and latest contact rows to Warp at the end of the substep.
The cutter and construction of each new topology stay on the CPU.

Metal uses FP32 where Warp can use FP64. The displacement mean carries
rounding residuals through a tree reduction. The embedded floor computes
$g_s=\sum_i w_{si}z_i-h$ and adds $\sum_s w_{si}k_s\min(g_s,0)$ along
the vertical axis. Floor and grip contributions are gathered in sample
order with compensated sums, not unordered floating-point scatter. Contact
pushes use the same fixed-point unit bound as Warp but convert in FP32;
two atomic 32-bit additions with low-word carry implement each 64-bit sum.
The common momentum correction uses an FP32 mass-weighted reduction.
This path does not differentiate through inference, projection or cuts.

[ReferenceNetwork](../src/newton_solver_fem/_src/solvers/neural_soft_optimizer/inference/network.py)
is written in Warp in FP32, runs on the CPU and takes any
declaration whose linear layers, the last one of the direction aside, have a
multiple of four units. It launches one kernel per step, a linear layer
together with the activation or the addition behind it. A thread of a linear
layer computes four outputs for four vertices and sums them as four separate
vectors. The two sums over vertices, the squares of the gradient and the pooled features,
are taken per block of 128 vertices in float64 and the blocks added in index
order.

The CPU reference propagates non-finite inputs rather than masking them
with the floor of the scale.
With a free vertex, a NaN in $r$, $r^-$ or $u^-$ of a
free vertex or in $\ell$, and an infinite entry of $r$ of a free vertex, make
$\ell^+$ NaN on every axis and the update of every free vertex NaN, as in the
float64 reference of the tests: the features of a row are then NaN, and with
them the mean over all vertices. The divisor $s_a$ is bounded below by the
smallest normal FP32 number; that bound and the floor of $\ell^+$ keep a NaN,
which a maximum would replace by the bound. An infinite
entry of $r^-$ or $u^-$ saturates $\sigma$ and leaves the outputs finite, and
the update of a fixed vertex is zero in every case. With every vertex fixed no
feature reads $\ell$, and a NaN in it stays on its own axis; the float64
reference, which divides the zero of a fixed row by $s_a$, has NaN on three.

### A variant of the network

A network is a `NetworkDeclaration(stages, units)` of
[declaration.py](../src/newton_solver_fem/_src/solvers/neural_soft_optimizer/declaration.py). `stages` are tuples of steps in the
vocabulary below, and `units` gives
the number of units of every `"linear"` by its name and of `"scale_head.0"`,
the first layer of the scale head. A stage carries one row $x$ per vertex
from its first step to its last:

| Step | What it does |
| --- | --- |
| `("input", 9)` | $x$ is the nine features; it begins the first stage |
| `("neighbour_mean", slot, columns)` | $x$ is the mean, over the vertex and its neighbours, of the rows stored in `slot`; it begins every later stage |
| `("linear", name)` | $x\leftarrow Wx+b$ with `name.weight` of shape (units, inputs) and `name.bias` |
| `("silu",)`, `("gelu",)`, `("relu",)`, `("tanh",)` | the activation of every entry |
| `("layer_norm", name)`, `("layer_norm",)` | $x\leftarrow\gamma(x-m)/\sqrt{v+10^{-5}}+\beta$ with the mean $m$ of the row, the mean $v$ of its squared deviations, `name.weight` as $\gamma$ and `name.bias` as $\beta$; without a name $\gamma=1$ and $\beta=0$ |
| `("keep",)`, `("add",)` | keeps $x$; adds the kept row to $x$ |
| `("store", slot)`, `("add", slot)` | stores $x$ in `slot` for the stages behind; adds the row that the vertex has in `slot` |
| `("pool",)` | the mean of $x$ over all vertices, fixed ones included, is the row that the scale head reads |
| `("output", 3)` | $x$ is the direction; it ends the last stage, behind a `"linear"` of three units and `("tanh",)` |

A row reads other rows only between two stages, through the neighbour mean.
The constructor derives the shape of every parameter from the steps
(`shapes`, in the order of the steps and with the scale head last) and raises
`ValueError` with the reason for steps that do not fit one another or the
frame: the first stage begins with the features and every later one with the
mean of a slot stored with the columns it names, one step is the `"pool"`,
and the direction is the only `"output"`. A name at two steps is one set of
parameters. A layer is named by text of parts joined by dots, as a torch
module names its state; no name begins another up to a dot, and
`"scale_head.0"` and `"scale_head.2"` are the scale head of the frame, which
no step names. A slot is a whole number from zero on.
`NetworkDeclaration.bundled(width, depth)` gives the declaration of the
bundled family. [tools/network_variant.py](../tools/network_variant.py) holds a
second network: 64 columns, ReLU, two rounds over the neighbours that add to
the row, no perceptron and one LayerNorm, 13,446 parameters against 113,574.

`NetworkWeights(declaration, arrays)` holds the parameters, and the weights
file carries the declaration: `save_weights` writes format version 2, an
`.npz` with the declaration as JSON text beside the arrays, and
`load_weights` reads it and the files of version 1, which held `width` and
`depth` and load as `NetworkDeclaration.bundled(width, depth)`; the bundled
file is one of those. The CPU kernels support linear layers whose widths
are multiples of four, apart from the final direction layer. Metal inference
is restricted to the bundled width-96, single-block architecture.

When adding a step, update the declaration, its readers and the float64
reference in [neural_soft_reference.py](../tests/neural_soft_reference.py).
`EVERY_STEP` there exercises all step kinds.

1. Register the step and its argument count in `STEPS` in `stage.py`,
   and its effect on column counts in `_shapes` in `declaration.py`.
   Include slot readers in `SLOT_READERS` so the declaration validates
   the stored rows and the FP32 kernels retain a slot through its last
   read. Register activations in `ACTIVATIONS`.
2. The FP32 kernels: one kernel in
   [network.py](../src/newton_solver_fem/_src/solvers/neural_soft_optimizer/inference/network.py) and one branch of the loop over the steps in
   `ReferenceNetwork.__init__`. An activation is one branch of `activate` in
   `mlp.py` instead, which
   the kernels of network.py call with the position of the name in
   `ACTIVATIONS`.
3. The float64 definition that the tests compare every reader with: one
   branch of `float64_stages` in neural_soft_reference.py, or one entry of
   its `FUNCTIONS` for an activation, and the step in `EVERY_STEP`.
4. The torch module that is trained: one branch of the loop over the steps in
   `TorchNetwork.forward` of
   [torch_network.py](../src/newton_solver_fem/_src/solvers/neural_soft_optimizer/training/torch_network.py).
   An activation needs none where `torch.nn.functional` has a function of
   its name. torch differentiates the branch, so the step needs no backward
   pass of its own.

A variant is trained like the bundled network ([Training](#training)):
`Trainer(..., declaration=...)` trains the declaration it is given, and
`--train-steps` of `soft_baymax_neural` trains the
network that the weights of `--weights` declare. Muon trains every weight
matrix but the last one of the direction and of the scale head, AdamW the
rest; a new network starts with those two last layers at no step, whatever
its stages are. The trainer does not ask whether the kernels of the solver
take the declaration. Test the declaration with the intended inference
implementation before a long training run.

### Self-contact detection and penalty

Self-contact is tested between boundary vertices and boundary triangles (VT)
and between pairs of boundary edges (EE).
[ContactSurface](../src/newton_solver_fem/_src/solvers/neural_soft_optimizer/contact/surface.py)
extracts the boundary once on the host and lists the pairs that are never
tested: a VT pair when the vertex, or a vertex within `filter_rings - 1` hops
of it, belongs to the triangle; an EE pair when the edges share a vertex or an
end of one lies within `filter_rings - 1` hops of an end of the other; and any
pair closer than `rest_exclusion_radius` at rest. Hops are counted on the edge
graph of the whole mesh, all six edges of every tetrahedron, so two boundary
vertices joined through the interior are neighbours. One ring keeps incidence
only; the default is two. The rest exclusion is one detection at the rest
positions.

[SurfaceContactDetector](../src/newton_solver_fem/_src/solvers/neural_soft_optimizer/contact/detection.py)
records every unfiltered pair whose FP32 distance, point to triangle or
segment to segment, is below the query radius $r_q$. Two `wp.Bvh` hold the
triangle and the edge boxes; their topology is built at rest, with the
surface-area heuristic unless `bvh_constructor` names another constructor,
and a detection refits them, which allocates nothing. The recorded pairs do
not depend on the constructor. On the CPU Warp uses the surface-area
heuristic for both `"sah"` and `"lbvh"`.

In serial execution `_detect` fills one row per boundary vertex with triangle ids and
one row per boundary edge with the ids of higher-numbered edges, so each
unordered edge pair is stored once. A row first keeps the boxes that its
traversal meets and tests them afterwards. If the scratch space for boxes
fills up, the traversal starts again and tests each candidate as it visits
it. The rows are sorted before use.
A row holds at most `vt_capacity` or `ee_capacity` entries: of a longer row
the lowest ids are kept and the others are counted in `overflow`, which the
solver returns from `contact_overflow()`.

The same launch appends every row to one list of pairs, `pairs`, from an
atomic counter: $(v,f)$ for a vertex and a triangle, $(-1-i,j)$ for two edges
$i<j$. Both truncation and the penalty use this list; neither the fractions
nor the penalty gradient depend on its order.
The list has `pair_capacity` entries, by default the sum of the row capacities
and at most 1,048,576, which are 8 MB: the detections of the uncut Baymax drop
record up to 9,195 pairs, those of a Baymax squashed flat under noise 303,024.
`pair_count` counts every pair of the rows whether the list had
room for it or not, and a count above the capacity makes both readers take
the rows instead. List overflow alone therefore drops no pair and
preserves the fractions and gradient.
`list_overflow` counts the detections that ended so; the solver returns it
from `pair_list_overflow()`.

With `network="metal"`, CPU physics and at least 4,096 surface edges the solver runs
contact on up to eight CPU workers. Warp executes a CPU launch serially.
Each worker therefore runs a separate recorded launch, after the two BVHs
have been refitted. `_detect_cpu` stripes blocks of at most 64 rows across
workers. For each row it stamps the excluded primitive ids with the row's
local slot in a private array, cleared once per detection. The stamp equals
the slot exactly for ids in that row's filter. This lets the traversal test
boxes immediately, using the same radius padding, closest points, strict
distance comparison and lowest-id overflow rule as `_detect`. After all
workers finish, `_pack_rows` adds their dropped-pair counts and appends
sorted rows in serial CPU order. No nearest-neighbour limit is introduced.

The same workers share long, complete lists for embedded division planes
(at least 8,192 pairs) and penalty gradients (at least 32,768 pairs). The
inversion guard partitions meshes with at least 8,192 tetrahedra. Each
worker writes only its own partial results: CPU atomics within a Warp
launch are not used to synchronize launches. A node's final fraction is
the minimum of the surface and tetrahedron minima, and its contact load
is the sum of the same rounded integers as in the serial penalty. No FP32
sum changes order. Short lists use one CPU launch, and incomplete lists
still fall back to the rows.

With GPU physics, `MetalDetector` orders the primitives by rest-position
Morton code and refits two complete binary trees from the current proxies.
Each query traverses all overlapping boxes, applies the CSR exclusions and
the same strict distance test, and inserts hits in ascending id order.
A prefix sum of row counts gives disjoint list ranges. Neither the search
nor the number of candidates tested is limited to a nearest-neighbour count.
Unlike Warp, the Metal backend requires a complete compact list: it reports
overflow and raises before using incomplete rows or an incomplete list.
The GPU projection combines the proxy and tetrahedron limits by unsigned
atomic minima of nonnegative FP32 fractions, whose bit ordering is monotone.

[SelfContactPenalty](../src/newton_solver_fem/_src/solvers/neural_soft_optimizer/contact/self_contact.py)
adds, over the recorded pairs,

$$
E_c=\sum_{\rm pairs}\frac{k\,(r_c-d)_+^3}{3r_c},\qquad
N=\frac{k\,(r_c-d)_+^2}{r_c},\qquad
\frac{\partial E_c}{\partial X_i}=-w_iNn,
$$

with the pair distance $d$, the unit separation direction $n$ and the weights
$w=(1,-b_0,-b_1,-b_2)$ for a vertex and the barycentric coordinates $b$ of its
closest triangle point, or $w=(1-s,s,t-1,-t)$ for the closest points of two
edges. Closest points are recomputed at every evaluation. The weights sum to
zero and $\sum_iw_iX_i$ is parallel to $n$, so a pair exerts neither net
force nor net torque. The largest load is $kr_c$, and $N=0$ at $d=0$, where
no direction exists. There is no friction. Many pairs may push on a vertex.
The gradient does not depend on their order:
`_add_pushes` rounds each push on a vertex to a whole number of units of
$kr_c/2^b$ and adds the 64-bit integers, which is exact in any order, and
`_add_gradient` turns the sum of a vertex into FP32 and adds it to the
gradient once. The rounding moves a push by at most half a unit, $2^{-b-1}$
of the largest load, $5\cdot10^{-13}$ of it at $b=40$. $b=40$, or less where
the rows could hold $2^{21}$ pairs
or more, so that not even full rows at the largest load on one vertex
overflow 64 bits: $b=39$, half a unit $9\cdot10^{-13}$ of the largest load,
for Baymax with the default row capacities. The number of units in 1 N is
computed in FP32.

Only recorded pairs contribute, and the rows are frozen between detections.
An unrecorded pair was at least $r_q$ apart at the last detection. By the
travel bound below each of its vertices has since moved at most
$R=\gamma r_q/2$ relative to the common translation, so the pair is still at
least $(1-\gamma)r_q$ apart. The solver therefore refuses a contact radius
$r_c>(1-\gamma)r_q$: within that bound every pair the penalty acts on is
recorded. `SelfContact` defaults to $r_q=10$ mm, $r_c=1.5$ mm and
$\gamma=0.85$, hence $R=4.25$ mm, with $k=1000$ N/m, a rest exclusion of
2.5 mm and two rings. Its `pair_capacity` and `bvh_constructor` are those of
the detector.

### Divide and Truncate

`DivideAndTruncate.project`
([truncation.py](../src/newton_solver_fem/_src/solvers/neural_soft_optimizer/contact/truncation.py))
takes the iterate $X$ and a proposal $X+u$ and writes

$$
X_i^+=X_i+\bar u+\tau_it_i\tilde u_i,\qquad\tilde u_i=u_i-\bar u,
$$

with two fractions $t_i,\tau_i\in[0,1]$ per vertex. $\bar u$ is the mean of
$u$ over all vertices, summed in float64 ten terms at a time in levels of
fixed order (`_sum_blocks`, `_sum_sums`, `_mean_displacement`), or zero if any
vertex is fixed. A
translation changes no distance inside the solid, so only the relative
displacement $\tilde u$ can cause contact or inversion. Without this frame a
body in free fall would spend its travel on the fall and ask for a detection
in every step. A fixed vertex has $\tilde u_i=0$ and its position is copied.

**Division planes.** For every recorded pair at $X$,
[separators.py](../src/newton_solver_fem/_src/solvers/neural_soft_optimizer/contact/separators.py)
looks for a unit axis $n$ and a gap $\Delta>0$ between the two primitives
along it. The first candidate is the axis through the closest points. Its gap
is evaluated again from the vertices in FP32 (`_certify_separator`), so a
positive gap is a certificate for the rounded axis and not only for the exact
one. If that gap is not positive or below $2\varepsilon$, feature axes are
tried and the largest certified gap wins: for a vertex and a triangle the face
normal and its cross products with the three sides (`_vt_separator`); for two
edges the common normal, each end against the other edge, and the
closest-point axis made perpendicular to either edge (`_ee_separator`). $n$
points from the triangle to the vertex, or from the second edge to the first.
The division plane has the normal $n$ and passes through

$$
p=q+\lambda\Delta n,\qquad
\lambda=\mathrm{clamp}\Big(\frac{\delta_-}{\delta_++\delta_-},
\lambda_0,1-\lambda_0\Big),\qquad
\lambda_0=\max(0.05,\varepsilon/\Delta),
$$

where $q$ is the vertex of the side behind the plane that lies furthest along
$n$, and $\delta_+$ and $\delta_-$ are the largest approaches along the axis,
$\max(0,-n\cdot\tilde u_i)$ over the vertices in front and
$\max(0,n\cdot\tilde u_j)$ over those behind. The side that approaches more
receives more of the gap; $\lambda=1/2$ when neither approaches or
$\Delta<2\varepsilon$ (`_division_point`, `vt_division_plane`,
`ee_division_plane`). $\varepsilon$ is the distance every vertex keeps from
its planes: $10^{-6}$ m, or four FP32 units in the last place of the largest
coordinate of the pair where that is more, which is above about 2 m
(`pair_separation_eps`).

**Truncation fraction.** For a vertex in front of a plane, and with $-n$ for
one behind it, `plane_truncation_t` forms

$$
s_0=n\cdot(X_i-p)-\varepsilon,\qquad s_1=s_0+n\cdot\tilde u_i.
$$

The vertex keeps its whole displacement if $s_1\ge0$. If it would cross the
offset plane, $s_0\ge0>s_1$, it keeps $t=\gamma s_0/(s_0-s_1)$, the fraction
$\gamma$ of the way to it. A vertex that is already closer than $\varepsilon$,
$s_0<0$, may only move away: $t=1$ if $s_1\ge s_0$ and $t=0$ otherwise. $t_i$
is the smallest fraction over all planes of the vertex, taken with
`wp.atomic_min` by `_truncate_pairs` over the detector's list, or over
the rows where the list is incomplete. A minimum does not
depend on the order of the pairs.

**Travel ball.** In `_apply` a boundary vertex keeps only the part $\tau_i$
of $t_i\tilde u_i$ that leaves its travel, the sum of the relative
displacements applied to it since the last detection, inside the ball of
radius $R=\gamma r_q/2$. Interior vertices take part in no surface pair and
are not bounded. `refresh` is raised when the ball shortens a vertex or a
vertex ends within $10^{-6}R$ of the ball's surface; the solver then detects
at the new positions, which restarts the travel.

For an update that starts free of penetration these rules give, in exact
arithmetic: a recorded pair ends with both primitives at least $\varepsilon$
from its plane, on opposite sides; and an unrecorded, unfiltered pair stays at
least $(1-\gamma)r_q$ apart. FP32 places and evaluates a plane with an error
of about $2^{-20}$ of the extent of the pair plus one unit in the last place
of its coordinates, and rounds every output coordinate once; for primitives up
to decimetres at coordinates up to metres that stays below $\varepsilon/2$.
A pair for which no axis certifies a positive gap is left unconstrained.
A needle triangle is certified like any other, in every order of its corners
and down to corners that are collinear or coincide. This is measured, not
proven: of 25 million pairs at $4\varepsilon$ or more from needles with edges
of 1 mm, 30 mm and 1 m, heights from a tenth of the edge to zero and
coordinates up to 11 m, every one was certified. Not promised are a pair
closer than $4\varepsilon$, and the width of the certified gap: the
closest-point axis is taken as soon as it certifies $2\varepsilon$, which
against a needle or a triangle of metre size can be a small part of the
distance. The plane is then nearer to one side than it had to be.
[test_dat_separators.py](../tests/test_dat_separators.py),
[test_dat_truncation.py](../tests/test_dat_truncation.py) and
[test_dat_integration.py](../tests/test_dat_integration.py) check the planes,
the fractions and whole scenarios with an exact crossing predicate.

### Inversion guard

With `prevent_inversion`, the default, `_truncate_tetrahedra` gives every
tetrahedron seven pairs that are always active and are divided and truncated
like recorded pairs, with $\tilde u$ and the same fraction $t_i$: each vertex
against its opposite face and the three pairs of opposite edges. Four points
become coplanar only with one of them in the triangle of the others or with
two of their segments crossing (Radon's theorem). Those seven contacts are
therefore the only ways in which a tetrahedron loses its volume, and a
tetrahedron of positive volume keeps the sign of its volume. The four
vertex-face planes alone, which are the constraint of the DAT paper, let a
tetrahedron invert through a pair of opposite edges.

The seven planes of a tetrahedron are left out when

$$
2m<0.9\Big(D-32\varepsilon-\frac{32L(\varepsilon+2^{-23}L)}{D}\Big),
$$

with $m$ the largest $\lvert\tilde u\rvert$ of its four vertices, $D$ the
smallest of its four heights and of the three distances between the lines of
opposite edges, and $L$ its longest edge. In exact arithmetic the planes of
such a tetrahedron truncate nothing. The FP32 terms are a measured bound with
a margin, not a proof: over 13.5 million flattened and stretched tetrahedra
the fractions with and without the early-out never differed.

In detail, the rule is
$2m<c\,(D-k\varepsilon-KL(\varepsilon+\operatorname{ulp}(L))/D)$ with
$c=0.9$, $k=32$ and $K=32$ (`_SKIP_FRACTION`, `_SKIP_EPS`, `_SKIP_ROUNDING`)
and $\operatorname{ulp}(L)=2^{-23}L$.

*Exact arithmetic.* Let $\Delta$ be the certified gap of one pair and
$\lambda_{\min}=0.05$ the smallest share of it (`MIN_PLANE_SHARE`). The plane
leaves a side the room $\rho=\mu\Delta-\varepsilon$, where the share $\mu$,
$\lambda$ behind the plane and $1-\lambda$ in front of it, is that side's part
$\delta/(\delta_++\delta_-)$ of the two approaches, limited to
$[\lambda_{\min},1-\lambda_{\min}]$, and `plane_truncation_t` returns 1 unless
a vertex approaches by more than its room. Approaches obey $\delta\le m$ and
$\delta_++\delta_-\le2m$. If $2m\le c\,(\Delta-k\varepsilon)$ with $c\le1$ and
$ck\ge1/\lambda_{\min}$, then $\Delta\ge\varepsilon/\lambda_{\min}$, so
$\lambda_{\min}$ is not raised to $\varepsilon/\Delta$, and

- share not limited:
  $\rho-\delta=\mu\,(\Delta-\delta_+-\delta_-)-\varepsilon\ge\lambda_{\min}(\Delta-2m)-\varepsilon$;
- share raised to $\lambda_{\min}$:
  $\rho-\delta>\lambda_{\min}\Delta-\varepsilon-\lambda_{\min}(\delta_++\delta_-)\ge\lambda_{\min}(\Delta-2m)-\varepsilon$;
- share cut to $1-\lambda_{\min}$:
  $\rho-\delta\ge(1-\lambda_{\min})\Delta-\varepsilon-m\ge(1/2-\lambda_{\min})\Delta$;

where
$\lambda_{\min}(\Delta-2m)-\varepsilon\ge\lambda_{\min}(1-c)\Delta+(\lambda_{\min}ck-1)\varepsilon\ge0$.
No vertex of the pair is truncated. Every $\Delta$ is at least $D$, because
the closest-point axis certifies the distance of two primitives, which is no
smaller than the distance of the plane or lines they lie in. So in exact
arithmetic the rule with $K=0$ leaves out only planes that truncate nothing,
and $c=1$, $k=1/\lambda_{\min}=20$ would do.

*FP32.* $c=0.9$ and $k=1.6/\lambda_{\min}=32$ keep
$0.005\Delta+0.44\varepsilon$ of the binding inequality in hand. Placing and
evaluating a plane costs at most about $2^{-20}L$ (projections of vectors up
to $L$) plus $\varepsilon/4$ (the stored plane point), and the $K$ term keeps
$D$ above $1.9\cdot10^{-3}L$, so that reserve is ten times the rounding. The
$K$ term itself covers what rounding takes from $\Delta$ and adds to $D$: the
rounded closest points tilt the axis, which costs the certified gap the tilt
times $L$, and the cancellation in the volume overestimates $D$ by up to
$3\operatorname{ulp}(L)L/D$. Over 2.4 million flattened and stretched
tetrahedra at offsets of 0, 1 and 10 m the largest loss of $\Delta$ was
$4L(\varepsilon+\operatorname{ulp}(L))/D$, and over the 13.5 million the
fractions with and without the early-out differed for $K=0$ (1519 tetrahedra)
and never for $K\ge1$. $K=32$ is therefore a measured bound with a margin, not
a proof.

Independently of the planes, a tetrahedron that is left out cannot invert: its
vertices move less than $D/2$ each, so no vertex reaches its opposite face and
no edge its opposite edge, and four points become coplanar only by one of
those seven contacts.

The planes are fixed in space during a projection, only the common
translation moves with the body, and every vertex is truncated by itself. A
tetrahedron therefore advances along its thin direction by less than its
smallest height per projection, also in a rigid motion that keeps its shape.
One projection of the rest Baymax under a rigid rotation about its centroid
with a tip travel of 2, 4 and 6 mm truncates 22, 145 and 413 vertices, with a
smallest fraction of 0.45, 0.23 and 0.15, where `prevent_inversion=False`
truncates 0, 0 and 5. The guard thus costs convergence wherever thin
tetrahedra rotate or shear quickly, and a state reached with it differs from
the unguarded solve.

### Step order and momentum balance

`step` ignores `control` and `contacts` and does, in this order:

1. `potential.begin_step` with $x$ and $v$.
2. The predictor $X^0$. It reads the gravity of the world of each particle,
   as the potential does.
3. With truncation, $X^0$ is projected from $x$. If that uses up the travel
   radius of a boundary vertex, the pairs are detected where the projection
   stopped and the rest of the way is projected once more, followed by one
   more detection if needed.
4. `iterations` times: the gradient $r$ of $G$, of $E_c$ and of the caller's
   `gradient_terms` at $X$; the network; the truncation of $X+u$; the
   acceptance, in which the applied displacement and $r$ become the history
   and $\ell$ is clamped; and a detection if the truncation raised `refresh`.
5. With `balance_momentum`, in a step in which `balance_gate` is nonzero, the
   momentum balance below.
6. `potential.finish_step`: $v^+=(X-x)/h$ and $q^+=X$.

A fixed number of iterations leaves the step unsolved, and the sum of the
residual over the vertices is then a net impulse on the solid. Along the
floor nothing but gravity and damping, which the inertial target holds, may
push: elastic and self-contact forces sum to zero and the floor acts along the
up axis. On a frictionless floor that impulse shows as a
drift (measured on the Baymax drop without the balance: 2 to 96 mm sideways
in six seconds, against 0.06 mm for `SolverFEM`). With `balance_momentum`
every piece $c$ is translated once at the end of the step,

$$
X_i \leftarrow X_i - P\,\frac{\sum_{j\in c} m_j\,(X_j-\tilde x_j)}{\sum_{j\in c} m_j}
\quad (i\in c),
\qquad \tilde x_j = x_j + h e^{-ch} v_j + h^2 g,
$$

with the masses of the model at construction and $P$ the projection onto the
balanced axes. These are `balance_axes`: by default the two axes of the floor
with `floor_stiffness` and all three without.

Without self-contact a piece is a set of active particles that the tetrahedra
of the solve connect: a body, or a part that a cut separated from it. Nothing
acts between two pieces, so $G$ changes under a translation of one piece only
through the inertia of that piece, which is quadratic: the translations are
the exact minimiser of $G$ over them, and the momentum of every piece along
the balanced axes obeys the equations of motion after every step,
$p_c^+ = e^{-ch} p_c + h\,m_c\,g$, whatever the iterations left undone. With
self-contact all active particles are one piece. Bodies then push each other
through their pairs, $E_c$ is unchanged only under a translation of them all,
and a translation of one body alone would move its pairs by a distance that
the truncation has not accounted for; so the total momentum obeys the law and
that of each body does not. No vertex moves relative to another of its piece,
so the volumes and, with self-contact, the pairs and their travel are
untouched up to one rounding of each coordinate, as for the common translation
of the truncation. CPU Warp sums over blocks of 128 vertices in double
precision and adds the block sums in index order. The assumption is that
the potential
does not change under these translations: the option is refused with a fixed
particle. It is off by default; `soft_baymax_neural` switches it on.

Measured with the bundled weights and five iterations per step: of two boxes
0.22 m apart, one at rest on the floor and one landing, the resting one
drifted 8.0 mm sideways in 120 steps of 1/120 s under one translation for
both and 3.5 µm under one for each (CPU).

Beside `gradient_terms` the translations are the same, so after them the
momentum of every piece along the balanced axes is $e^{-ch}p_c+h\,m_c\,g$
whatever the terms did: the balance cancels the net force of the terms on the
piece along those axes together with the impulse that the iterations left.
That is the equation of motion only for terms that do not change under a
translation of a piece along the balanced axes, and the caller answers for it
in two ways:

- `balance_axes` names the balanced axes, three bools. Where a term is the
  floor, as `EmbeddedPlaneContact` is on a cut body, its normal must not be
  balanced: the entry of that axis is `False`, `(True, True, False)` for a
  floor along $z$. Balanced, the push of the floor is cancelled and the solid
  falls through it (measured on a box of a Y-up model 10 mm above a floor term
  along $y$: its centre 1.23 m lower after 60 steps of 1/120 s with all three
  axes, 10 mm lower, on the floor, with `(True, False, True)`). The solver
  cannot check the axes against the terms, so beside terms and without
  `floor_stiffness` it refuses `None` and the axes have to be named. The up
  axis is refused beside `floor_stiffness`.
- `balance_gate` is one `int32` on the device, 1 after construction and after
  `reset`. The translation is applied in the steps in which it is nonzero; the
  kernel reads it on every step. While a term pushes along a balanced
  axis, as a hold does while it
  is held, the caller sets it to 0. In such a step the term acts on the
  momentum, and so does the impulse that the iterations left: nothing is
  guaranteed for it.

A step with the gate at 1 has the bits of the step without a gate, and a step
with the gate at 0 those of a solver built without the balance. Measured with
the bundled weights on a box at rest on the floor that a term pulls along the
floor with 1 m/s² times its mass, over eight steps of 1/120 s with five
iterations on the CPU: with the gate at 1 the centre of mass gains
$3\cdot10^{-6}$ of the velocity that the pull alone would give, where
rounding of positions allows $5.4\cdot10^{-5}$; with the gate at 0 it
gains 0.68 of it, the rest being what
five iterations leave undone.

Two limits remain. Positions are single precision and are rounded after the
translation, in the same direction for all coordinates of one binade, so the
velocity of the centre of mass of a piece is off by up to
$\operatorname{ulp}(\lvert x\rvert)/(2h)$ per step and axis, with $x$ the
coordinates of the piece along the floor; the error accumulates (measured on a
box without damping over six seconds: 0.1 mm of drift at 0.1 m from the
origin, 5.8 mm at 1.3 to 1.7 m and 32 mm at 5 to 6 m, against about 1 m
without the balance), so the solid should stay near the origin. And with
self-contact the translation is common to all particles: of several bodies
that are not connected, and of the parts of a cut body, the total momentum is
balanced and not that of each (the resting box above, 0.22 m from the other
and so far outside the query radius, drifted 5.4 mm with self-contact). A
balance of each piece there would have to carry the forces of the pairs
between the pieces and to pass the truncation; it is not built.

The number of iterations is fixed; there is no convergence test and no line
search. `residual()` returns the root mean square of $\lvert r_i\rvert$ [N]
over the free vertices at the end of the last step. History, recorded pairs
and travel are carried from step to step, so a step expects the state that
the previous step returned. After any other change of the state, and before
a first step from a state other than the one the solver was built at, call
`reset`. The solver is built at the `state` given to the constructor, or
without it at `model.particle_q` and `model.particle_qd`; a solver built at a
state is as after a `reset` at that state, and with self-contact it has
detected the pairs once, there. The first step from a state at rest moves
vertices, because the input of the network does not carry the size of the
gradient: by 3 % of the starting scale on a cube of 125 nodes without gravity
($2.9\cdot10^{-6}$ m at the starting scale of $10^{-4}$ m, bundled weights,
five iterations), so a new solver and a `reset` set a settled body in motion.
`dt` must be the step size given at construction. With `self_contact=None`
the surface may pass through itself
and only the inversion guard truncates; with `prevent_inversion=False` as
well, updates are applied whole.

The Warp step uses buffers allocated at construction. With self-contact,
the solver checks `refresh` after projection to decide whether to detect
again. `contact_overflow()` counts pairs dropped from full rows;
`pair_list_overflow()` counts detections whose flat list ran out of room.

### Inactive particles and cut bodies

A particle without `ParticleFlags.ACTIVE` is not part of the solve.
`IncrementalPotential` holds one row per active particle in model order;
`active_particles` lists their model indices and is `None` when every particle
is active. The solver works on these rows: the network and its pooled
statistics, the truncation, the momentum balance, the cap of the step scale
and `residual()` see nothing else. `step` gathers the rows from `state_in`
with one launch and scatters positions and velocities to `state_out` with one
more at its end; the inactive rows of `state_out` take the values of
`state_in` bit for bit. Gradient terms keep arrays indexed like the model: per
evaluation the iterate and the gradient so far are scattered to two such
arrays, the terms add there, and the gradient is gathered once, so a term adds
to the same numbers as on full rows; the inactive rows of the positions hold
those of `state_in`, and those of the gradient hold no defined value: they are
never cleared and never read. With every particle active nothing is gathered or
scattered.
[test_neural_soft_inactive_particles.py](../tests/test_neural_soft_inactive_particles.py)
compares the active rows of a pool model bit for bit with the same mesh as an
ordinary model.

A model with an inactive particle is taken as a pool, as `CutModel` builds one
for the cutter: copies of the nodes that a later cut activates, and spare
tetrahedron slots without material that repeat the first element. Those slots
are left out of the graph of the network, of the inversion guard and of the
contact surface, and a tetrahedron with material on an inactive particle
raises an error. On the uncut pool self-contact is therefore built as on the
mesh: the contact surface of the pooled Baymax has the 9,882 boundary faces of
the mesh. A model that holds cut fragments, tetrahedra with material whose
`cut_volume_fractions` is not 1, is refused with self-contact on that
boundary, that is, without a `contact_surface` of the cut body. A fragment
keeps the four corners of its whole tetrahedron and ends at a cut face inside
it, so the boundary of the tetrahedra is not the surface of a cut solid: after
one slice through Baymax the tetrahedra have 10,938 boundary faces, the cut
surface has 13,514 triangles, and 326 of those faces reach up to 7.5 mm across
the cut plane at rest. The floor of a cut body is `EmbeddedPlaneContact` on
the embedded surface, passed as a gradient term with
`balance_axes=(True, True, False)`.

On a cut body the potential is that of `SolverFEM`. On a deformed Baymax after
an incision and after a slice the gradient equals minus
`eval_tetrahedral_forces` with the stretch clamp off to $1.9\cdot10^{-6}$ of
the largest entry on the CPU (tested to
$10^{-5}$), and the inertia of the rows is `model.cut_physical_mass`: the
change of the gradient under a translation gives it back to
$2.8\cdot10^{-6}$ of the largest mass (tested to $10^{-4}$).

**Soft nodes and collapsing fragments.** A fragment has the materials and the
mass of its tetrahedron times its volume fraction $\phi_e$, and a cut leaves
node copies that small fragments alone hold. A free node $i$ is *soft* when
its fragments keep less than a tenth of the rest stiffness of their whole
tetrahedra,

$$
\sum_{e\ni i}\phi_e\,V_e(\mu_e+\lambda_e)\,\lvert b_{e,i}\rvert^2
<0.1\sum_{e\ni i}V_e(\mu_e+\lambda_e)\,\lvert b_{e,i}\rvert^2,
$$

with $\mu_e$, $\lambda_e$ of the whole tetrahedron and $b_{e,i}$ [1/m] the
gradient of the shape function of the node in $e$, and when each of them has
$\mu>0$. The mass of such a node falls with its stiffness, so its own problem
is no harder than that of any node, but the network gives every node an
update of one size, a few percent of what a soft node needs: in a box of 162
tetrahedra whose corner keeps a thousandth, that corner, set 5 mm beside its
place, is 4.6 mm away after three steps of five iterations and 2.6 mm after
twelve. On a cut body such a node stays behind when the body lands, its
fragments stretch and flatten, and the truncation, which keeps $\det F$
positive and no more, then stops the ordinary nodes of a flat fragment.

On a model with cut fragments, $\phi_e<1$, the last iteration of a step
therefore does two things more. Each soft node takes, in place of its row of
the network's update, a Newton step of $G$ in that node alone
(`IncrementalPotential.soft_node_steps`):

$$
\Delta X_i=-w_iH_i^{-1}\frac{\partial G}{\partial X_i},\qquad
H_i=\frac{m_i}{h^2}I+k_i\,nn^T[\,n\cdot X_i<z_0\,]
+\sum_{e\ni i}V_e\Big[\mu_e\Big(1-\frac1{I_C+1}\Big)\lvert b\rvert^2I
+\frac{2\mu_e}{(I_C+1)^2}(Fb)(Fb)^T
+\lambda_e(\mathrm{cof}F\,b)(\mathrm{cof}F\,b)^T\Big],
$$

here with the materials of the fragments. $H_i$ is the second derivative of
$G$ in $X_i$ exactly, because $\det F$ is affine in one node, and it is
positive definite, so $G$ is strictly convex in one node. The soft nodes step
at once from one iterate, and $w_i$ is one over the largest number of soft
nodes in a fragment of node $i$: a soft node whose fragments hold no other
takes the whole step, and the corner of the box is 0.18 mm from its place
after one step and 0.05 mm after three. $H_i$ is scaled to unit mean diagonal
before it is inverted, because the determinant of a node that keeps
$10^{-18}$ of its stiffness is below the range of single precision. The step
sees $G$ only: a gradient term, such as the floor of a cut body, and the
self-contact penalty do not enter it, so a soft node follows the nodes around
it that feel them, and `residual()` keeps their force on its row.

Then, where the solver truncates, the proposal of that iteration passes one
sweep of the volume projection of `CutVolumeGuard` over the cut fragments
(`IncrementalPotential.raise_volumes`) before it is truncated. A fragment
with $J=\det F<0.05$ asks

$$
\Delta X_i=\frac{(0.05-J)\,m_i^{-1}\,\partial J/\partial X_i}
{\sum_j m_j^{-1}\lvert\partial J/\partial X_j\rvert^2}
$$

of its four corners, which keeps $\sum_im_i\Delta X_i=0$ and reaches 0.05 to
first order, shortened by one factor so that no corner moves further than a
quarter of the longest edge of the fragment, now or at rest. The requests are
added per node in a fixed order and divided by the largest number of requests
at one node, so a sweep covers a part of the way: a third where the six
fragments at a node ask alike. A fragment with a small share of its
tetrahedron cannot resist the nodes that it shares with larger ones; the
sweep is a safeguard for it, no part of $G$ and no bound, and the truncation
remains what keeps $\det F$ positive. Both steps launch kernels on buffers of
the potential. A model without cut fragments launches neither. The
CPU comparison with the earlier solver found bitwise agreement on a box,
the Baymax drop over four frames and the uncut pool with its floor term
over six frames.

In a historical cutting study (Baymax dropped from
0.2 m, an incision at frame 30, slices at frames 90 and 150, 300 frames of two
substeps with five iterations, no self-contact, the balance on), 48 runs
without the two steps alternated with 47 runs with them in the same
processes. Each run measured $\det F$ after every frame:

| Over the 300 frames | Without | With |
|---|---|---|
| Smallest $\det F$ of the fragments below a hundredth of their tetrahedron (about 450) | $6\cdot10^{-5}$ to $7\cdot10^{-3}$ | 0.57 to 0.65 |
| Smallest $\det F$ of those from a hundredth to a half (about 1,250) | $3\cdot10^{-4}$ to $1.5\cdot10^{-2}$ | 0.05 in every run |
| Smallest $\det F$ of the larger ones | 0.15 to 0.16 | 0.15 to 0.16 |
| Largest $\det F$ of the fragments below a hundredth | 3.4 to 50 | 1.1 to 1.3 |
| Runs that end with a fragment below 0.01 | 16 | none |
| Median residual of frames 150 to 300 [N] | $6\cdot10^{-5}$ to $2.8\cdot10^{-2}$, median $1.4\cdot10^{-4}$ | $9\cdot10^{-5}$ to $1.4\cdot10^{-3}$, median $4.0\cdot10^{-4}$ |

No fragment was at or below zero after any frame of either series, and no run
of either had held elements with a residual of 0.1 N. In 67 further runs
with the steps the smallest $\det F$ of the first row lay in 0.58 to 0.65 in
65, at 0.33 in one and, read after every substep, at 0.024 in one.

That holds for these strokes. A second series, the two solvers alternated run
by run, moved the strokes and the budget: cuts while the body falls, at the
landing and at rest, cuts that end inside the body, crossing cuts, the
incision moved sideways, two substeps of ten and four of five iterations, and
"shifted" strokes (the incision in the plane z = 0.22 m from x = -0.05 to
0.2 m, the slices at x = -0.25 and 0.35 m). Held elements with a median
residual above 0.1 N between two strokes occurred in 52 of 166 runs without
the two steps (11 of 12 cut while falling, 7 of 12 at the landing, 12 of 12
with the incision moved sideways, 21 of 21 shifted, 1 of 10 at two substeps of
ten iterations) and in 14 of 238 with them, all 14 among the 38 shifted runs;
through `soft_baymax_neural --no-self-collision` the shifted strokes gave 6
of 8 with the steps and 8 of 8 without, and none of 8 with self-contact. In
such a run the
held elements are whole tetrahedra and fragments above a half beside the
closing incision, at $\det F$ of $4\cdot10^{-5}$ to $10^{-4}$, on rows that
are not soft: neither step serves them. No fragment was at or below zero in
the 238 runs with the steps; one run without them had one (-9.03, a cut at the
landing). Neither step is
enough alone: in 10 runs without the sweep the fragments from a hundredth to
a half fell to $6\cdot10^{-4}$ to $2.7\cdot10^{-2}$, and in 10 runs without
the Newton steps the largest $\det F$ was 3.5 to 15.
[test_neural_cut_slivers.py](../tests/test_neural_cut_slivers.py) holds both
steps against a float64 reference and a block with an incision $10^{-4}$ m
above a layer of nodes, whose slivers stay at $\det F$ of 0.78 to 1.10
through a drop of 5 cm and reached 1.4 to 3.2 in nine runs without the
Newton steps;
[test_neural_cut_model.py](../tests/test_neural_cut_model.py) bounds $\det F$
of the smallest fragments over the 60 frames after a cut of the resting
Baymax.

What is open: the weight $w_i$ is a heuristic, and soft nodes that share
fragments return slowly. On that block the twelve soft nodes, set 5 mm aside,
are 4.7, 3.5, 2.2, 1.5, 3.1, 3.7, 4.3 and 3.8 mm away after the first eight
steps and 0.24 mm after thirty, against 3.8 mm without the step; a sweep over
the soft nodes colour by colour, each at the positions the colours before it
left, brought them to 0.09 mm in six steps but changed nothing on the
benchmark in 14 runs each (smallest $\det F$ 0.59 and 0.05 against 0.58 and
0.05, largest 1.48 against 1.49) and was not built. The median residual of
frames 150 to 300 is about three times that without the steps, as the table
shows; over the last 30 frames it was $4.5\cdot10^{-4}$ to
$7.6\cdot10^{-4}$ N against $1.1\cdot10^{-5}$ N, 40 to 70 times, and 110
times at two substeps of ten iterations. The force of the floor on the soft
rows stays in it, and the embedded surface rests deeper: its lowest sample
was 0.54 mm under the floor against 0.27 mm. A variant with the sweep after
truncation inverted fragments (to $\det F$ of -0.23) in 4 of 8 runs, so the order in
`step` must be kept. The tenth was chosen before the steps
were built into the solver, on runs in which a hundredth left samples of the
embedded surface more than 1 mm under the floor at the end of 17 of 35 runs,
against none of 24 with a tenth and 2 of 35 without soft nodes; why is not
explained, and it was not measured again. Without the balance the smallest
$\det F$ was 0.03 to 0.17 in 8 runs, below the 0.05 of the sweep, against
$10^{-4}$ to $10^{-3}$ without the two steps.

A cut changes the model, so the solver is built anew for it at the state of
the cut body: the `state` of the constructor is the restart that
`reset(state)` makes, with one detection where the solver has self-contact. A
solver built without it restarts at `model.particle_q` and
`model.particle_qd` and takes another state with `reset`. The counts of
`contact_overflow()` and `pair_list_overflow()` start with the detection of
the construction: a solver built at a state counts its one detection there,
and one built without it and then `reset` also counts the detection at
`model.particle_q`, whose pairs the reset replaced.
`adopt_history(previous, clone_sources)` then hands the new solver the
history of the solver before the cut: the step scale, lowered to the cap of
the new solver where it lies above it, and for every row the last gradient,
the last update and the previous velocity, a clone taking those of its source;
the recorded pairs and `balance_gate` are not taken. The solver before must
have the step size of the new one, and a clone is named once and is a row of
the new solver. Its source is a row of the solver before and no clone of the
same cut. A clone may be a row that the solver before solved: a node copy that
the edit emptied and gave to other material takes the history of its source.
The history is optional: the restart alone is complete. Measured
on the Baymax that drops from 0.2 m, with the first stroke of the cutting
benchmark at frames 3 to 90 and two substeps of five iterations per frame, in
two series of 25 and of 13 cuts: the residual after the first substep is 0.69
of the one after `reset` alone in the geometric mean of the first series, 0.36
to 0.62 in the 18 cuts of the first 22 frames, while the body falls and lands,
and 0.86 to 1.11 in the 20 later ones. Over the seven substeps after it the
residual is 1.02 to 1.03 times that of `reset` (standard error 0.007 in the
first series), where a second solver after `reset` differs from the first by
0.2 % in the mean, and over the sixty frames after a cut at frame 30 the
medians of the residual agree to 0.4 % (ratio 0.999, 21 runs each). The
history thus helps the first substep after a cut during fast motion, costs
2 to 3 % in the next substeps and makes no measured difference after them.
Whether history affects how often the inversion guard holds elements
nearly flat remains open. In 300-frame runs with that cut, this happened
in 2 of 22 runs with history, 3 of 22 with `reset` alone and none of a
further 10 of each.

Building the solver is work on the host: the rows, the edges of the network
and the pieces of the balance are found with NumPy. A solver with
self-contact also rebuilds its detector. Measure cut and rebuild costs
separately from ordinary live steps.

`EmbeddedPlaneContact` adds the pushes of its samples on a node as whole
numbers of a fixed unit, and `CutModel` adds the node masses the same way, so
neither depends on the order of the contributions. In contrast, the
ordering of floating-point additions can matter for `MaterialHolds`,
`FreePieceBalance` and the compacted fragment lists. Two CPU runs with a
hold taken during the fall agreed over the 12 frames compared. Do not
assume that agreement across implementations: small differences in
positions can change which material the next stroke cuts.

### Self-contact of a cut body

The cutter publishes the boundary of a cut body as triangles whose corners
are embedded points $\sum_kw_kq_k$ on the four nodes of a fragment, and the
two lips of a cut coincide when it is made: there is no gap to divide. With
`contact_surface=` the solver therefore takes an
[EmbeddedContactSurface](../src/newton_solver_fem/_src/solvers/neural_soft_optimizer/contact/embedded_surface.py)
of the cut body and keeps that surface apart from itself, not the published
one. It must be built for the contact radius, the filter rings and the rest
exclusion radius of the `SelfContact` settings, or the solver refuses it.
Without `contact_surface` the solver builds what it built before: old and new
modules, loaded in one process, gave bit-equal positions, velocities, pair
counts, fractions and travel over 60 to 240 steps of a ring in self-contact
under the bundled weights and under two networks that ignore the gradient,
on the CPU.

**Contact proxies.** The surface welds published corners with one binding
into $S$ vertices. A vertex that carries no cut face is its own proxy. A
vertex on a cut face is replaced, for contact only, by a material point that
lies the depth $\delta=r_c/2$ behind the cut faces at the vertex in rest
coordinates, inside the material of its own side, bound to the four nodes of
the fragment that holds it with its barycentric weights there. Every proxy is
thus, in every configuration,

$$
s_j=\sum_kw_{jk}q_k,\qquad w_{jk}\ge0,\qquad\sum_kw_{jk}=1,
$$

and the proxies of two closed lips are $2\delta=r_c$ apart where the material
is at rest. The class documents where the depth is not reached
(`vertex_classes`, `proxy_depths`), the pair filters, whose hops are counted
through fragments and along the welded surface so that opposite lips are
pairs and neighbours on one lip are not, and how a later cut keeps the
proxies of an earlier one as material points (`previous`, `clone_sources`).
A surface with cut faces takes a rest exclusion below $\delta$ only.

**Embedding.** `ProxyEmbedding`
([embedded_contact.py](../src/newton_solver_fem/_src/solvers/neural_soft_optimizer/contact/embedded_contact.py))
evaluates $s_j=q_{j0}+\sum_{k\ge1}w_{jk}(q_{jk}-q_{j0})$ from the rows of the
solver, the nodes in the order of decreasing weight. Written so, a proxy
bound to one node is a copy of it bit for bit, a translation of the nodes
translates the proxy by the same vector whatever the rounding of the weights,
and the differences are rounded at the size of an element. The detector, the
division planes and the penalty read proxy positions; the solver moves nodes.

**Divide and Truncate in node space.** `EmbeddedDivideAndTruncate.project`
writes $q_k^+=q_k+\bar u+\tau_kt_k\tilde u_k$ for the rows, with the common
translation, the travel fraction and the inversion guard of
[Divide and Truncate](#divide-and-truncate): the seven planes of a
tetrahedron act on the node quadruple of a fragment. The planes of the
recorded pairs are placed between proxies, at the proxies of $q$ and with the
proxy displacements $\sum_kw_{jk}\tilde u_k$ in the rule that shares the gap.
For proxy $j$ in front of a plane through $p$ with the unit normal $n$, and
with $-n$ for one behind it,

$$
\rho_j=n\cdot(s_j-p)-\varepsilon,\qquad
a_k=\max(0,-n\cdot\tilde u_k),\qquad
A_j=\sum_kw_{jk}a_k .
$$

$\rho_j$ is the room of the proxy and $A_j$ the furthest it can approach the
plane whatever fractions in $[0,1]$ its nodes end with. If $A_j\le\rho_j$ the
plane shortens no node. Otherwise every node with $w_{jk}a_k>0$ receives

$$
t_k\le\gamma\,\frac{\rho_j}{A_j}\quad\text{if }\rho_j\ge0,\qquad
t_k=0\quad\text{if }\rho_j<0,
$$

and a node keeps the smallest fraction over the planes of all proxies it
supports and of its tetrahedra (`_limit_proxy`, `_truncate_proxy_pairs`, with
`wp.atomic_min` as before). For a proxy bound to one node $A_j$ is the
approach of the node, the rule is the truncation fraction above, and the
kernel calls `plane_truncation_t` for it.

Why the proxies stay apart, in exact arithmetic. Every node ends with a
factor $f_k=\tau_kt_k\in[0,1]$ on $\tilde u_k$. The weights of a proxy sum to
one, so the proxy moves by $\bar u+\sum_kw_{jk}f_k\tilde u_k$, and the plane
moves by $\bar u$. The proxy therefore approaches its plane by

$$
-n\cdot\sum_kw_{jk}f_k\tilde u_k\;\le\;\sum_kw_{jk}f_ka_k\;\le\;
\begin{cases}A_j\le\rho_j,&A_j\le\rho_j,\\
\gamma\rho_j,&A_j>\rho_j\ge0,\\
0,&\rho_j<0,\end{cases}
$$

because in the second case every node with $w_{jk}a_k>0$ has
$f_k\le\gamma\rho_j/A_j$ and in the third $f_k=0$. The middle term only falls
when a factor falls, so the bound holds whatever the planes of other pairs,
the tetrahedra and the travel ball take away afterwards, and it holds for
every point of the straight path, where the factors are $\sigma f_k$ with
$\sigma\in[0,1]$. Both primitives of a recorded pair, convex hulls of their
proxies, thus end at least $\varepsilon$ from the plane on their own sides,
or no closer to it than they were. The positive parts are needed. The net
approach $-n\cdot\sum_kw_{jk}\tilde u_k$ of a proxy can vanish while one of
its nodes approaches and another recedes; a plane of another pair may then
stop the receding node alone, and the proxy passes its plane. `TestProxyRule`
in [test_dat_cut_truncation.py](../tests/test_dat_cut_truncation.py) takes
one proxy and one plane and fixes the rule there: at a net approach of zero
the approaching node is shortened by its own approach, a node that does not
approach keeps its whole update, and an approach within the room is applied
whole.

**Travel.** The travel ball of radius $R=\gamma r_q/2$ bounds every node
with weight in a proxy. The travel of a proxy since the last detection is
$\sum_kw_{jk}$ times the travels of its nodes, no longer than the longest of
them, so an unrecorded, unfiltered pair of proxies stays $(1-\gamma)r_q$
apart and $r_c\le(1-\gamma)r_q$ serves as on an uncut body. A detection
embeds the iterate, detects at the proxies and restarts the travel of the
nodes.

**Penalty.** `EmbeddedSelfContactPenalty` is $E(q)=E_c(s(q))$ with the
penalty $E_c$ of the recorded pairs at the proxies, and

$$
\frac{\partial E}{\partial q_k}=\sum_jw_{jk}\frac{\partial E_c}{\partial s_j}.
$$

The gradient at the proxies is the integer sum of
[Self-contact detection and penalty](#self-contact-detection-and-penalty);
`ProxyEmbedding.add_transposed` then adds to every row the terms of its
proxies in ascending order in one thread, so the gradient at the nodes has
the same bits in every run. With $\sum_kw_{jk}=1$ and
$\sum_kw_{jk}q_k=s_j$ the nodal forces of a proxy have the force and the
moment of the force at the proxy: a pair still exerts neither net force nor
net torque. `residual()` includes this gradient.

**Limits.** The statements above are for the proxy surface, for pairs that
the filters leave, from a state in which those pairs are apart, and in exact
arithmetic; in FP32 a proxy is evaluated from rounded nodes with one more
rounding, $6\cdot10^{-8}$ m at coordinates below 1 m, inside
$\varepsilon/2$.

- *Filtered pairs.* Within its two filter rings the proxy surface can fold
  through itself, and it does so where fragments are pressed nearly flat: a
  proxy is bound to one fragment, so a neighbour can pass it without a
  tetrahedron losing its volume. A lip pair that the filters of the surface
  exclude is not kept apart either.
- *What the proxies leave open.* What the class lists as not guaranteed was
  seen in the measured cuts, each time at a small size: in one of 46 cuts, the
  test block cut while pulled up, one proxy 0.039 mm in front of the plane of
  a boundary face of its vertex; on Baymax cut while pulled up by 30 mm, two
  faces of one lip kinked against each other by up to 43 degrees at a
  crack-front vertex, one vertex enclosed at rest between turned-over proxy
  triangles 0.03 mm wide and once, with one lip pushed 12 mm into the other,
  two edges of 0.08 and 0.09 mm that ended through a triangle of the other
  lip; two filter rings excluded no vertex-triangle pair of opposite lips and
  2 of the 693 edge-edge lip pairs of the flat incision of the test block.
  The two thresholds of the construction stand between what was measured:
  coincident lips lay up to $10^{-7}$ m apart, against $10^{-6}$ m, and
  proxies folded over each other in one plane at most $3.4\cdot10^{-9}$ m,
  the closest pair that is no fold $6.5\cdot10^{-7}$ m, against
  $2\cdot10^{-7}$ m.
- *Close pairs lock.* A plane stands where its pair is at the start of a
  projection, so a pair that travels as one relative to $\bar u$ advances
  along its normal by less than its gap per projection: the primitive in
  front leaves, and the one behind keeps $\gamma$ of its room. A pair closer
  than $2\varepsilon$ has no room, and a node keeps the smallest fraction of
  all its planes. The nodes of pairs that lie micrometres apart therefore
  stay where they are relative to $\bar u$ while their piece moves, and
  $\bar u$ is the mean over all rows: where two pieces move differently,
  such nodes of either piece travel with the mean of both, stretch their
  fragments and leave gradients that are large beside those of all other
  rows. A cut leaves such pairs between primitives that no filter joins.
  Measured on Baymax sliced through its middle, without a rest exclusion: of
  371,000 listed pairs 3 lay closer than 2 µm, 182 closer than 10 µm and
  1,035 closer than 0.2 mm, the closest in clumps within one piece where the
  slice passes the arms. When a hold then raised the upper piece by 0.15 m,
  the twelve rows with the largest gradients, up to 22 N, lay at those
  clumps and kept 0 to 6 % of their updates, the hold carried 83 to 93 N for
  a piece of 34 N, the piece without a hold rose 17 to 113 mm with it, and
  in 5 of 13 runs the whole body left the scene, 20 to 92 m up after 2 s.
  The remedy is the rest exclusion of the surface. With 0.5 mm, two thirds
  of $\delta$, none of 48 runs with a hold showed either, whether the hold
  was raised at once or over 0.17 to 0.5 s, dragged sideways or left in
  place, and the nodes of the piece without a hold rose by at most 1.9 mm in
  the median.
- *Pairs inside the rest exclusion.* A pair whose proxies lie closer than
  the rest exclusion radius at rest is not kept apart, and neither are
  opposite lips whose proxies are both shallower than it. At 0.5 mm the
  surface of Baymax excluded 543 to 607 vertex-triangle and 1,280 to 1,436
  edge-edge pairs for that reason alone after a slice through the middle of
  the resting body, in four runs. In four runs of the strokes of the video
  scenario it excluded between none and 276 and between none and 616 after
  the first stroke, and 604 to 903 and 1,435 to 2,085 after the last one
  that was accepted. Such a pair can cross. In one run of those strokes,
  with rows of 192 and 288, which the fifth stroke filled in other runs, one
  edge lay through a triangle from the fifth stroke on, 0.66 to 0.80 mm
  deep, in 88 of the 100 frames that followed. At rest the edge is 0.23 and
  0.47 mm from two sides of that triangle, so two of its three edge pairs
  with the triangle are excluded, and its ends are 0.78 and 9.2 mm from the
  triangle, so `SurfaceAudit.crossings`, which classifies a crossing by the
  ends of its edge, counts it among the pairs that the filters leave;
  classified by the edge pairs as well, no crossing of a kept pair was
  found. Whether dropped pairs took part was not recorded in that run. Three
  runs with rows of 384 and 576, audited at every frame from the fifth
  stroke on, 289 audits, showed no crossing and dropped no pair.
- *The published surface.* It lies outside the proxy surface by the image
  of the recess under the deformation. Two published lips overlap by at most
  $2\delta=r_c$ where the fragments between the vertices and their proxies
  have their rest shape; a fragment stretched $c$ times along the recess
  lets its vertex stand $c\,\delta$ in front of its proxy.
- *Closed lips rest on the edge of the penalty.* At $2\delta=r_c$ the
  penalty of two closed lips is zero and answers any compression. In free
  fall the two halves of a sliced block drifted 0.3 mm apart in eight steps
  with no update shortened; with the upper half lifted by 1 mm at the start
  the fall equals the one without self-contact bit for bit.
- *Weakly held nodes.* A cut leaves fragments of $10^{-10}$ to $10^{-4}$ of
  their tetrahedron, with node copies that hold $10^{-13}$ to $10^{-8}$ g.
  The iterations move such a node far more than the others and stretch its
  fragment, with self-contact and without: on the cutting benchmark the
  largest $\det F$ among the fragments after 200 to 300 frames was 5.7 and
  23 in two runs without self-contact and 22, 40 and 141 in three with it, and
  in the two runs that were examined every fragment above 3 was of that
  kind. The penalty reaches these nodes with the weights of the proxies
  like any other node, and a published vertex bound to such a fragment
  stands off its proxy: the deepest vertices that were examined were 2.2 to
  5.2 mm from their proxies instead of 0.75 mm. These runs are from before
  the soft nodes took Newton steps of their own
  ([Inactive particles and cut bodies](#inactive-particles-and-cut-bodies)).
  Measured there, the network moves such a node no further than any other,
  so that it stays behind, and with the steps the largest $\det F$ of these
  fragments is 1.1 to 1.3 without self-contact; with self-contact it was not
  measured again.
- *No friction, and one balance for all pieces.* Pieces slide on each other
  and on the floor. Where two lips rest on each other their pair forces have
  a part along the floor that nothing opposes, 0.1 to 0.5 % of the carried
  weight on the test block at first, and it grows as the pieces shift. With
  self-contact the momentum balance holds the centre of all pieces only,
  because a translation of one piece would move its pairs, so the impulse
  that the iterations leave on one piece against another stays as well. And
  while the caller gates the balance off, as `soft_baymax_neural` does while
  a hold exists, no piece is balanced at all. Measured there on Baymax,
  sliced through its middle under a hold at its top: once the held piece was
  lifted off, the piece on the floor crept along it by 16 to 29 mm in 2 s, at
  7 to 14 mm/s against the mass damping of 5 /s, on the impulse of the
  iterations alone; while the held piece was left resting on it, it slid 189
  to 194 mm in 2 s, and there the pair forces gave eight times the impulse
  of the iterations, which opposed them; and when the hold pressed the held
  piece 0.13 m down, it took the place of the other, which slid 0.41 to
  0.49 m out from under it in 2 s, in seven runs without a crossing of a
  kept pair at their end.
- Uncertified pairs, full rows and the truncation, which conserves no
  momentum, are as on an uncut body ([Limits](#limits)).

**Measured on the test block.** A block of 4 by 3 by 3 cells is sliced
horizontally
([test_dat_cut_solver.py](../tests/test_dat_cut_solver.py), CPU).
Under a network with random weights that ignores the gradient, no edge of
the proxy surface passed through a triangle of a pair that the filters leave
in 300 steps, where the same network without self-contact, with the
inversion guard alone, gave 33,932 such crossings; the surface first folded
within its filter rings at step 131. At rest on the lower half, the centre of
the upper half settled 0.12 mm under its height at the cut, the pair forces
on it summed to 1.0002 of its weight on the CPU, and to
0.2 % of it along the floor, where nothing opposes them: at a mass damping
of 60 /s each half slid at 0.5 mm/s, away from the other. At 5 /s, the
damping of `soft_baymax_neural`, the centre of the upper half was 4.8, 14.4
and 78 mm off that of the lower one along the floor after 40, 120 and 240
steps of 1/120 s, at 6.5, 9.5 and 88 mm/s, and no pair acted between the
halves from step 320 on: the upper one had slid off. No update was
shortened and nothing crossed on the way. Over the first 120 steps the pair
forces gave 83 % of the impulse along the floor on the upper half and the
iterations the rest, in the same direction
(`TestSlidingPieces` bounds the way of the first second). Dropped from 5 cm
the halves showed no crossing, tracked or filtered, in 60 frames.

**Example settings.** Unless `--no-self-collision` is given,
`soft_baymax_neural` builds its contact surface from the published cut
boundary at startup and after each accepted cut. It passes the previous
surface and the node copies to the new surface, with a rest exclusion
radius of 0.5 mm and VT/EE row capacities of 384/576.

The following historical contact audit used two substeps of five
iterations with soft-node Newton steps in four scenarios: a cutting benchmark (an
incision at frame 30 and slices at frames 90 and 150 of 300, three runs);
the six strokes of `tools/video_scenarios.py` over 300 to 480 frames (twelve
runs, two of them with rows of 192 and 288 and two with 512 and 768); a
slice through the middle at frame 5, in the fall (two runs); and that slice
on the resting body under a hold at its top, which is raised by 0.15 m for a
second and released (two runs). The proxy surface was audited at every
accepted cut before its first step and every 15 frames, 69, 229, 22 and 30
times, and after every frame from the fifth stroke on in four of the runs of
the strokes. Of the twelve runs of the strokes the last stroke, the plane
z = 0.22 m, was accepted in 6 and passed above the body in 5, and in 1 the
cutter refused the fifth and the sixth stroke for want of node copies. Those
runs had four copies of each node and the last stroke before frame 255.
The [current example](usage.md#self-contact-of-the-neural-soft-optimizer)
reserves eight copies and makes the stroke before frame 240.

- No pair was dropped with rows of 384 and 576 or more, in ten runs of the
  strokes: the fullest rows that were recorded, in seven of them, held 187
  vertex-triangle and 272 edge-edge pairs. Rows of 192 and 288, which hold
  the benchmark with at most 69 and 92 pairs, were full when the fifth
  stroke was published in the two runs that counted them, one of these
  without a rest exclusion, and up to 27 and 78 pairs were dropped there. A
  topology of the benchmark listed 66,000 to 76,000 pairs in the median
  after the incision and at most 107,000, the last topologies of the strokes
  107,000 to 147,000 and at most 387,000.
- On the benchmark, in the fall and under the hold no edge of the proxy
  surface passed through a triangle of a pair that the filters leave. On
  the strokes `SurfaceAudit.crossings` counted one edge in 1 of the 229
  audits, which was not examined, and in one of the runs that were audited
  at every frame the edge of a pair inside the rest exclusion that the
  limits above describe.
- Among filtered pairs up to 10 edges passed through triangles on the
  benchmark, up to 60 on the strokes, up to 2 in the fall and up to 25 under
  the hold, and up to 10, 44, 1 and 15 of them when a cut was published on
  the deformed body. The deepest was 0.35 mm on the benchmark and 0.57 mm on
  the strokes, in the one run of each that measured it. The winding number
  of the audit, which presumes a surface without such folds, called no
  vertex enclosed on the benchmark, in the fall and under the hold, and up
  to 3 vertices in 58 of the 229 audits of the strokes.
- The published surface, measured as the depth of its vertices in material
  they are not part of, stayed within $2\delta$ in every sample. The deepest
  vertex was 0.58 mm on the benchmark, where up to 264 vertices lay deeper
  than 0.01 mm at a median depth of 0.06 to 0.15 mm; 1.2 mm on the strokes,
  with up to 60 vertices and at most 2 of them deeper than 1 mm; 1.03 mm
  while the halves of the slice in the fall landed on each other, with 36 to
  395 vertices and 13 of them deeper than 1 mm in one sample; and 1.02 mm
  after the lifted half was dropped, with up to 513 vertices and at most 6
  deeper than 1 mm. Without self-contact the deepest vertex reached 53 and
  75 mm for this solver and 50 and 114 mm for `SolverFEM` in one run of the
  benchmark and one of the strokes.
- Before the first cut no node kept less than half of its update in the
  last projection of a frame. After the incision of the benchmark some node
  did in 4 to 12 of the 60 frames, at most 13 nodes of 9,270, and none
  after the slices. On the strokes the median count over the frames of a
  topology was 0 in 47 of 51 topologies and at most 7 nodes of 11,000, and
  the largest count in a frame was 11. Without the rest exclusion, in one
  run of the strokes, the median of a topology was up to 40 nodes and the
  largest count 77. The centre of all pieces stayed within 1.2 µm along the
  floor in one run of the benchmark and one of the strokes.
- The pieces do not come to rest on each other (the limit above on
  friction). They moved along the floor at 0.1 to 4.6 mm/s at the end of the
  benchmark, 2.5 s after the last cut, and at 0.3 to 126 mm/s 1.25 s after
  the last stroke, where one to three of the seven to ten pieces were faster
  than 50 mm/s in each of seven runs; in the run of 480 frames two pieces
  still moved at 80 and 95 mm/s 3.7 s after the last stroke. Without self-contact, where every piece has its own balance,
  no piece was faster than 0.4 mm/s. The halves of the slice in the fall
  slid apart at up to 0.29 m/s while they landed and moved at 0.6 to
  0.8 mm/s 2.5 s after the cut.

### Cutting example

`soft_baymax_neural` steps the cutter's `CutModel` with the neural solver.
A frame is `--substeps` steps of
`--solver_iterations` network iterations, two of five by default.
Two gradient terms act beside the potential of the
fragments:

- The floor is `EmbeddedPlaneContact`,
  $E=\tfrac12\sum_s\tfrac{kA_s}{3}\min(w_s\cdot q_z,0)^2$ over the vertices
  $s$ of the embedded surface, with the surface stiffness $k$ of
  `--ground_stiffness` [N/m³], the rest area $A_s$ of the triangle of the
  vertex and its weights $w_s$ on the four nodes of its fragment. The example
  passes `EmbeddedPlaneContact.add_gradient`, which adds the gradient of this
  energy alone; the solver reads no energy of a gradient term. The momentum
  is balanced along the two axes of the floor and not along its normal,
  `balance_axes=(True, True, False)`.
- The holds add the energy of their springs
  (`MaterialHolds.add_energy_gradient`), and every substep first advances
  their targets (`advance_targets`) at the positions that it starts from. The
  term reads the current hold arrays at every evaluation. A hold of this
  pipeline has the force limit $F_{\max}=m\,(g+9.81\ \mathrm{m/s^2})$ with the
  mass $m$ of the uncut body, 147 N in the default scene: its target is drawn
  back to within $F_{\max}/k$ of its grip at those positions, $k$ being the
  stiffness of its springs together, so that there they pull with at most
  $F_{\max}$. The step then moves the grip: at the end of a frame the springs
  were up to 1.08 times that long in 20 runs with self-contact and up to 1.17
  times in eleven without, with the head of the
  body asked 1 m under the floor, a request that threw the body without the
  limit ([usage](usage.md#holds-of-the-neural-soft-optimizer)).
- While a hold exists the example keeps `balance_gate` at 0, because the
  balance would cancel the pull of the hold along the floor, and sets it to 1
  again when the last hold is released. A hold whose material an edit removes
  is released by that edit, with its marker; a grip that is being dragged then
  ends without one. The gate is one switch for all pieces,
  so in such a step the solver balances none. Without self-contact the example
  then gives every piece $c$ that carries no anchor of a hold the translation
  of [step 5](#step-order-and-momentum-balance) itself (`FreePieceBalance` of the
  examples): around every step it sums $m_j\tilde x_j$ and $m_jX_j$ over the
  piece in double precision, moves its positions by
  $-P\sum_{j\in c}m_j(X_j-\tilde x_j)/\sum_{j\in c}m_j$ and its velocities by
  that over $h$. The momentum of such a piece along the floor is then
  $e^{-ch}p_c+h\,m_c\,g$ after every step, as with the gate at 1.
  On the CPU, for a cube cut in two, the half without a hold ended a
  second of free fall within 3 µm of the fall of its centre while the
  other half was dragged 46 mm. The piece that a hold grips is
  balanced by neither, so nothing is guaranteed for its momentum: under the
  request 1 m below the floor the body slid 0.4 to 0.6 m along the floor in
  two seconds. With self-contact the pieces share one translation and the
  example adds none; see [Limits](#limits).

The floor term copies the surface it is built for, and the solver holds the
rows of its model. At every accepted cut the example therefore builds a floor
term and a solver for the published model, the solver at the live state
(`state`), hands it the history of the solver before with `adopt_history` and
the node copies of the cut. It builds these before the cutter commits the
cut and replaces the old solver only after a successful commit. A rejected
stroke leaves the solver in place. A hold made before a cut holds the same material after
it: on a cube cut under its hold the grip point did not move at the cut, and
without self-contact the piece cut off fell, in 0.2 s to within 0.2 µm of the
free fall of its centre, while the held one stayed
([test_cut_example_neural.py](../tests/test_cut_example_neural.py)). With
self-contact, where no piece is balanced by itself, the piece cut off ended
1.4 mm from that fall in one run.

The [six-cut workload](validation.md#parallel-cpu-contact-with-metal-inference)
measures simulation separately from topology edits. It checks finite
states, signed volumes and contact overflows. These checks cannot tell
whether a detached piece falls at the right rate; see [Limits](#limits).

### Training

[Trainer](../src/newton_solver_fem/_src/solvers/neural_soft_optimizer/training/training.py)
trains the network on its own iterates, without a reference solver and
without stored trajectories. The loss of a batch is the potential after the
network's own update,

$$
L(\theta)=\sum_b G_b\big(X_b+u_b(\theta)\big),
$$

where $G_b$ is the potential of episode $b$ in its current time step: $G$,
plus $E_c$ on the pairs detected at the start iterate of the time step, plus
the spring of its scene. One training step is one network iteration for
every episode of the batch and one optimizer step. The physics is not
differentiated: the Warp kernels evaluate the analytic gradient
$g=\partial G_b/\partial X$ at $X_b+u_b$, and the backward pass of the network
receives it as the upstream gradient of $u_b$. The four inputs of the network
are constants of that pass, so nothing flows across iterations or time steps.
Every episode then takes its proposal, and the gradient there becomes its
next input.

PyTorch differentiates the network, as in NeDO.
[TorchNetwork](../src/newton_solver_fem/_src/solvers/neural_soft_optimizer/training/torch_network.py)
is a torch module built from the declaration of the network: a `Linear` per
`"linear"` step and a `LayerNorm` per named `"layer_norm"`, under the names
of the weights file, and a `forward` that walks the stages of
[Predictor and network](#predictor-and-network) on the episodes of a batch,
packed one after the other. The trainer imports torch only when built.
The CPU Warp kernels use the same declaration for inference without torch.
The pool arrays reach torch through `wp.to_torch` without a copy:
the module reads the gradients the kernels wrote and writes the proposals
they evaluate.

The update of a free vertex is $u_i=e^{s}\odot d_i$ with the direction
$d_i$ and the new logarithm of the step scale $s=\max(s_0+\Delta,-20)$ per
axis. The backward pass is `update.backward(g)`, torch's derivative of that
function except at two places, where `NormalizeBackward` rescales the
gradient of every episode as it passes:

- at the direction, $a_i=e^{s}\odot g_i$ on free vertices and zero on fixed
  ones, divided by its Euclidean norm over all components of the episode;
- at the increment $\Delta$, $b=\sum_i g_i\odot u_i$ per axis, zero on an axis
  that the floor holds, $s_0+\Delta<-20$, divided by its Euclidean norm over
  the three axes.

The two divisions remove the scale of $G_b$, so the parameter gradients of
the episodes are summed and divided by the batch size; a gradient that is
zero stays zero. The module adds the two sums over the vertices of an
episode, the mean square of the gradient and the pooled row, in float64, as
the kernels do.

In [historical CPU checks](validation.md#training-on-pytorch-2026-12-13)
for the bundled weights, the
[second network](#a-variant-of-the-network) and drawn declarations with drawn
weights on meshes of up to 2,431 vertices: the module in float64 differs from
the float64 reference of the tests by at most $3.5\cdot10^{-15}$ of the step
scale, 48 bits; the module in FP32, in which it trains, and the FP32 kernels
of the solver differ by at most $1.9\cdot10^{-6}$ of the step scale, 19 bits,
and by one FP32 spacing of the logarithm of the scale, while each lies
within $1.7\cdot10^{-6}$ of the reference. Against the backward pass written
by hand in Warp kernels, which this trainer replaced, on the same FP32 inputs
of pools with up to 9,261 vertices per mesh, the parameter gradients differ
by at most $1.9\cdot10^{-6}$ of the largest entry of an array on the CPU;
torch in float64 lies within $1.1\cdot10^{-6}$
of that pass and within $2.4\cdot10^{-6}$ of the module in FP32.
[test_neural_soft_torch_network.py](../tests/test_neural_soft_torch_network.py)
checks the module against the reference and the FP32 kernels, the two rules,
and the parameter gradients against central differences behind the two
rescaled gradients; it is skipped where torch is not installed.

- **Optimizers.** `torch.optim.Muon` with `adjust_lr_fn="match_rms_adamw"`
  for the hidden weight matrices (seven at depth 1 of the bundled family) and
  `torch.optim.AdamW` for biases, LayerNorms and the last layer of both
  heads. Both use weight decay $10^{-6}$ and one learning rate, half a cosine
  from $10^{-4}$ to $10^{-7}$ over the run. Training is FP32 without gradient
  clipping. The decay factor $1-\eta\lambda$ is an FP32 number, which is
  exactly 1 while $\eta\lambda\le2^{-25}$, about $3\cdot10^{-8}$. The product
  of this schedule is at most $10^{-10}$, so its decay changes no parameter.
- **Initial weights.** `initial_weights` draws them with NumPy: weight and
  bias of a linear layer with $n$ inputs are uniform within $1/\sqrt n$ of
  zero, a LayerNorm is the identity, the last layer of the direction head is
  zero, and the last layer of the scale head has zero weights and the bias
  $\ln3$, at which the increment $2\tanh(z/2)-1$ vanishes. A new network
  proposes no update and keeps the step scale.
- **Pool and batch.** 12 episodes are kept running; every step draws 8 of
  them at random.
- **Budgets.** An episode draws 10, 20 or 30 iterations per time step. After
  that many accepted iterations the time step ends with $v=(X-x)/h$, and the
  next one starts from the adaptive predictor of VBD, without the factor
  that the solver puts on the drop, with the history kept.
- **Horizons.** An episode is replaced after 1, 2, 4, ..., 128 time steps.
  One more horizon is unlocked every `horizon_unlock_steps` training steps,
  episodes draw from the six longest unlocked ones, and at most two episodes
  hold the same horizon of 32 or more.
- **Ramp.** The floor stiffness and the self-contact stiffness of an episode
  are multiplied by a factor that grows linearly from 1/300 to 1 over
  `ramp_steps` training steps.
- **Replacement.** An episode with a non-finite proposal, gradient or step
  scale contributes nothing and is replaced; non-finite parameter gradients
  skip the optimizer step and replace the batch. A parameter that is not
  finite ends the run with an error at the next step, before an episode
  changes: both update rules keep such a parameter non-finite, so no later
  step mends it. At the end of a time step an episode is replaced when its
  horizon is reached, when more than 5 % of its
  edges differ from their rest length by more than a factor 4, when more than
  1 % of its tetrahedra are inverted, or when a coordinate exceeds 4 m. A
  mesh that cannot stay inside that region is refused when the trainer is
  built: its longest side plus the largest floor clearance of the scene
  ranges, 0.5 m, must not exceed the 4 m. A mesh given in millimetres is
  refused by this rule.
- **Checkpoint.** One `.npz` without pickles: the parameters as
  `network.<name>`, what the two optimizers hold per parameter as
  `optimizer.<optimizer>.<parameter>.<entry>` (the momentum of Muon, the step
  count and the two moments of AdamW), the generator and the pool. Its
  identity names the configuration, the scene ranges, the declaration of the
  network and the meshes; a trainer of another network refuses the file.

Muon keeps the momentum $B\leftarrow B+(1-\mu)(G-B)$, $\mu=0.95$, of a
gradient matrix $G$ with $m$ rows and $n$ columns and moves the parameter
along the orthogonalised Nesterov combination at the learning rate $\eta$
with the weight decay $\lambda$:

$$
P\leftarrow P(1-\eta\lambda)-0.2\sqrt{\max(m,n)}\;\eta\;
\mathrm{NS}\big(B-(1-\mu)(B-G)\big).
$$

$\mathrm{NS}$ divides its argument by its Frobenius norm and applies five
times $X\leftarrow aX+(bA+cA^2)X$ with $A=XX^\top$ and
$(a,b,c)=(3.4445,-4.7750,2.0315)$, on the transpose when the matrix has more
rows than columns, in bfloat16. AdamW uses $\beta=(0.9,0.999)$,
$\epsilon=10^{-8}$ and the same decoupled decay. These are the defaults of
`torch.optim.Muon` and `torch.optim.AdamW` in torch 2.10 and in torch 2.15.

The rounding of that iteration belongs to the method, and it makes a Muon
step sensitive to the order of its sums. At steps 2, 10, 30 and 60 of a run
on the original training pool, 62 to 75 of the 96 singular
values of what
the iteration starts from for the largest matrix lay below $2^{-9}$ of the
largest one, the bfloat16 rounding of that value, and one step of the
iteration multiplies a small singular value by about $a$. A Muon step in
bfloat16 differed there from the same step iterated in float64 without
rounding by 25 to 49 % of the move of the worst matrix in the 2-norm.
Small rounding differences can therefore grow over multiple training steps.

An earlier PyTorch trainer made the bundled weights in 140,000 steps
([asset provenance](../src/newton_solver_fem/examples/assets/README.md)).
The initialization and trainer have changed since that run.

The defaults of the schedule in `TrainingConfig` are the values of NeDO's
released training configuration, among them 500,000 steps, one horizon
unlocked every 5,000 and a ramp over 100,000. The limit on inverted
tetrahedra, the region of 4 m and the seed 20261210 are this package's own;
NeDO's configuration has the seed 317. The network is no part of the
schedule and has one name, the declaration that the trainer is given:
`Trainer(..., declaration=...)`, by default `NetworkDeclaration.bundled()`,
width 96 and depth 1, the size of NeDO's network. `Trainer` refuses a
mesh that does not fit the region and a self-contact slot whose rows are full
at rest. `SceneDistribution.draw` draws an episode's material, loads and
initial state from these default ranges:

| Quantity | Draw |
| --- | --- |
| Step size | 1/60, 1/120, 1/240 or 1/300 s |
| Young's modulus, Poisson ratio | log-uniform 5 kPa to 500 kPa; uniform 0.2 to 0.45 |
| Density, mass damping | log-uniform 50 to 2,000 kg/m³; uniform 0 to 8 1/s |
| Heterogeneous stiffness | 20 % of episodes: modulus times a smooth field between 1 and 100 |
| Gravity | 9.81 m/s² along $-z$; 10 % weightless; 20 % tilted by up to 30° |
| Orientation | half turned about $z$ only, half about a random axis |
| Start height and velocity | lowest vertex log-uniform 0.1 mm to 0.5 m above the floor; 0 to 4 m/s downward; $\pm3$ m/s along $x$ and $y$; spin 0 to 10 rad/s |
| Start shape | 30 % stretched by 0.6 to 1.6 per axis and bent by up to 10 % of the extent |
| Floor | penalty log-uniform $2\cdot10^6$ to $5\cdot10^7$ N/m³; 10 % without floor |
| Spring | 30 %: a surface patch pulled by $10^2$ to $10^4$ N/m towards a target moving at 0.1 to 2 m/s, released within 0.5 s |
| Fixed patch | 10 %; such a body starts at rest |
| Self-contact | $r_q=10$ mm, $r_c=1.5$ mm and a rest exclusion of 2.5 mm on a mesh whose median edge is at least 8 mm; on a finer mesh each of the three times its median edge over 8 mm; $k=1000$ N/m; 256 entries per row |

The three self-contact lengths follow the mesh below the reference edge of
8 mm (`contact_reference_edge`), so that the query radius stays at 1.25
median edges: with lengths that do not shrink, the rows of a fine mesh fill at
rest with pairs far outside the contact radius. On the patch around a slit of
a suture phantom pad, a mesh of another project that is not bundled here
(4,689 vertices, median edge 1.25 mm), a query radius of 10 mm
finds 7,651,530 pairs at rest, of which rows of 256 hold 2,888,622; with the
lengths that follow the mesh (1.56 mm, 0.23 mm, 0.39 mm) the fullest rows
hold 38 vertex-triangle and 50 edge-edge pairs, as many as those of Baymax at
half size (35 and 59). No mesh with self-contact in the original training
pool was finer than 8 mm in the 18 seeds examined (the smallest median
edge is 8.14 mm, which is also the smallest of the default seed 317), so the
default pool is trained with the three lengths as
they are set. `Trainer`
refuses a slot whose rows are full at a detection at rest, with the counts;
`contact_capacity` sets the rows. The default of 256 was sized on
Baymax at half size (median
edge 9 mm): its fullest rows, with 35 and 59 pairs at rest against 13 and 24
at full size, held 121 and 126 in the first 3,000 steps of a run on the
default pool, and crushed bodies still overflow them in bursts, 425,038 pairs
in a run of 6,000 steps, all in that slot during five consecutive time steps
of one episode.

Training and the solver differ in these known ways:

- Training uses no truncation, neither DAT nor the inversion guard, and
  starts a time step from the unprojected predictor. Its iterates may cross
  and invert: in a 6,000-step run on the default pool 18 % of the completed
  time steps ended with an inverted tetrahedron.
- Training detects the pairs once per time step, at the start iterate. The
  solver detects whenever the travel bound is used up.
- Training multiplies the floor and self-contact stiffness of an episode by
  the ramp factor of the step at which the episode was drawn and keeps that
  factor until the episode is replaced; NeDO applies the ramp at every step.
  The solver uses the stiffness it is given.
- Training does not cap the step scale; the solver caps it at $\ln R$ with
  self-contact and at $\ln L$ without. With weights from about step 35,000 of a 200,000-step run,
  the scale lay above the solver's cap in 7.9 % of the iterations of the
  self-contact slots.
- Training rows hold `contact_capacity` pairs, 256 by default, and a slot
  whose rows are full at rest is refused; the solver's rows hold
  `vt_capacity` and `ee_capacity` pairs.
- Training shortens the query radius, the contact radius and the rest
  exclusion on a mesh whose median edge is below 8 mm; the solver uses the
  lengths it is given.
- Training runs the PyTorch module in FP32 on the CPU. Inference uses
  FP32 Warp kernels by default. Opting into Metal introduces FP16 weights
  and activations with FP32 reductions.

A checkpoint is one uncompressed `.npz` archive, 10.9 MB for the default
pool. It is written under a `.partial` name, flushed to the disk and then
renamed over its predecessor, so an interrupted save leaves the earlier file
whole. It stores the parameters, the state of both optimizers, the step
count, the state of the generator, the convergence statistic and the pool:
for every episode its scene, its budget, horizon, time step and iteration,
the positions and velocities at the start of its time step, the velocities
before those, its iterate with the gradient there, the last gradient and
update, and the step scale. It also stores a version and the identity of its
run, which a resuming trainer must match before anything is restored: the
schedule, the scene ranges, the declaration of the network, the self-contact
slots and, per slot, the vertex
and tetrahedron counts of its mesh with a SHA-256 of the centred rest
positions and the tetrahedra. The scene ranges include `contact_capacity` and
`contact_reference_edge`: a checkpoint whose identity holds neither is
refused as one written for other scene ranges, with the two names. The
contact pairs of a running time step are
not stored; they are detected again at its start iterate, which follows from
the stored start state. An archive whose version or identity is missing or
malformed is refused with that reason, a file that `torch.save` wrote among
them. So is a damaged archive, one that `zipfile` or NumPy cannot read: the
reason names the cause. Every file with one byte removed, one zero byte
inserted, one byte set to zero or one bit flipped was refused or loaded the
values of the undamaged file, for the smallest weights file (11,422 bytes)
and the smallest checkpoint (39,694 bytes) of the tests; in the checkpoint
the bits were flipped in every byte outside the array data and in every 16th
byte of it (124,289 and 227,613 damaged files, CPU). That count was taken
on the checkpoint of the trainer in Warp kernels that preceded this one,
whose archive held the optimizers as three arrays, and was not repeated for
the entries per parameter. So is a state that no run of this trainer leaves:
a parameter that is not finite, an entry of an optimizer that is none of
those that torch holds for a parameter of that optimizer (the momentum of
Muon; the step count and the two moments of AdamW), that has another shape
or type or that holds a number no step of the optimizer leaves there (a
momentum or a first moment that is not finite, a second moment that is
negative or NaN, a step count that is negative, not whole or not finite), a
parameter with some of its optimizer entries and not all, a step count
outside the schedule, a
generator state of another kind, an episode outside its budget or horizon, or
a scene that its potential refuses. An infinite second moment is kept: a
gradient beyond the root of the FP32 range leaves one, and its parameter then
rests. A parameter without optimizer entries starts anew, as all do before
the first step. Where a refusal shows only after a part of the state
was taken over, the trainer restores the state it had before the call, the
way a checkpoint is restored, and continues as if the call had not been made.

Every draw of a run comes from one NumPy generator, every floating-point sum
of the episodes' kernels runs in a fixed order, and the self-contact pushes
are added as integers. In twelve historical CPU comparisons on small
pools, two identically initialized trainers agreed bit for bit after each
of 20 steps. The convergence statistic of a small CPU run ranged from
−1.21 to −1.07 across ten seeds. See
[test_neural_soft_training.py](../tests/test_neural_soft_training.py) for
the checkpoint and resume checks. Identical trajectories across machines
or library versions are not guaranteed.

**Further training in the example.** `soft_baymax_neural --train-steps N`
continues given weights with this trainer
([usage](usage.md#training-the-weights-further)). The loss and the two
optimizers are those above; the schedule and the scenes are not those of a
run from initial weights:

- The pool is twelve slots of the Baymax of the example, all with
  self-contact, and the one budget is the `--solver_iterations` of the run.
- The material, the damping, the gravity, the floor stiffness and the time
  step are those of the options of the run, each a single value; the pose,
  the start velocity, the stretched start and the springs are drawn from the
  ranges of `SceneDistribution`, with a spring in every fifth episode and
  without weightless, tilted, floorless, fixed or heterogeneous episodes.
- Every horizon is unlocked within the first seven steps
  (`horizon_unlock_steps=1`), and the floor and contact stiffness are not
  ramped (`ramp_start=1`). An episode of the longest horizon, 128 time steps,
  lasts about 960 training steps at five iterations, so a run of 200 steps
  trains on the first 27 time steps of its episodes.
- The learning rate falls from $3\cdot10^{-5}$ to $10^{-7}$ along half a
  cosine over the N steps. A weights file holds the network alone, so Muon
  and AdamW start with zero moments.

### Limits

- **Filtered pairs.** Pairs within two rings of each other, the default
  filter, are not protected from crossing. On a Baymax squashed under 2 cm of
  proposal noise, at a 15 mm query radius, up to about 170 boundary edges
  passed through triangles at once, all among filtered pairs and none among
  protected ones. `filter_rings=1` protects all but incident and rest-close
  pairs; at a 15 mm query radius it tracks 266,566 pairs on the rest Baymax
  instead of 5,707.
- **Full rows.** A pair dropped from a full detector row is neither truncated
  nor penalised, and a full row keeps its lowest ids, not its nearest pairs.
  `contact_overflow()` counts the dropped pairs; a nonzero count asks for
  larger row capacities.
- **Uncertified pairs.** A recorded pair for which no axis certifies a
  positive gap is left unconstrained. The method does not repair a state that
  already intersects.
- **Conservation.** Truncation shortens updates per vertex. It preserves
  neither momentum nor energy, and a truncated iterate is no longer the
  network's proposal.
- **Convergence.** The iteration count is fixed and the residual is not
  driven below a tolerance. `SolverFEM` takes one linearised Newton step of
  the same backward Euler equations per substep, with an approximate positive
  semidefinite tangent and the floor's active set frozen at the start of the
  substep, while this solver iterates on the nonlinear potential. The two
  integrate the same equations with different errors, and more CG iterations
  do not lower the residual of $G$: on the Baymax drop at $h=1/240$ s, with
  the tangent refreshed every substep and the stretch clamp off, the median
  residual after a `SolverFEM` step stayed at 0.53 to 0.69 of the predictor's
  for 30 to 1,000 CG iterations. Compare the solvers by their trajectories
  against a refined reference, and report the residual of $G$ as this
  solver's own convergence measure.
- **Lone small bodies.** A small body without interior nodes may fail
  to settle. Every update is accepted, and the bundled weights can raise
  the step scale to its cap. Dropped from 0.2 m with the settings of
  `soft_baymax_neural` over 720 steps of 1/120 s on the CPU, the total
  kinetic, gravitational, elastic and floor energy reached 47 times its
  initial value for a single 5 cm tetrahedron and 1,961 times for a 5 cm
  cube of six tetrahedra. For the same cube in 48 tetrahedra (27 nodes,
  including an interior node), the energy stayed at or below its initial
  value. `SolverFEM` lands and rests the six tetrahedra.
- **Repeatability.** The pair fractions are minima and the penalty sums
  are integers. This does not make the entire trajectory independent of
  rounding, especially across [Warp and Metal](validation.md#experimental-metal-physics-2026-12-16).
- **Cut bodies.** Without a `contact_surface` a cut body has no self-contact:
  the lips of a cut and the parts of the body pass through each other, and
  the momentum of each part is balanced by itself. With self-contact the parts
  share one translation, so each can drift along the floor as the iterations
  leave it; see [Step order and momentum balance](#step-order-and-momentum-balance).
  The Warp floor term sums pushes in integers. The inversion guard aims to
  keep fragment volumes positive, not to prevent severe compression.
  The nodes that a cut leaves with less than a
  tenth of their stiffness take a Newton step of their own in the last
  iteration of a step, followed by a volume sweep over cut fragments.
  The [historical cutting study](#inactive-particles-and-cut-bodies)
  found fewer collapsed fragments but larger residuals at rest. A sweep
  covers only part of the requested displacement, and soft nodes that
  share fragments can oscillate for tens of steps.

  Small pieces may hover or land late. The network normalizes by the
  gradient of all rows and uses one step scale per axis for the whole
  body. Truncation works about the mean displacement of all vertices,
  and momentum balance acts only along the floor. Nothing enforces a
  separate vertical momentum equation for each detached piece.
- **Scope.** One world, Tet4 only, a frictionless floor and frictionless
  self-contact. With self-contact the translation of the momentum balance is
  shared by all bodies of the world.
  The features are in world axes with one step scale per axis, so the network
  is not rotation-equivariant.
- **Gradients.** No differentiation through a step of this solver is
  claimed. The step keeps no tape, and training differentiates only the
  network, with the analytic
  $\partial G/\partial X$ as its upstream gradient.

## Float32 perceptrons inside a step

`Float32MLP(layers, activation="silu", device="cpu")` evaluates independent
rows with one Warp kernel per layer. Each layer is a pair of NumPy arrays,
a weight $W$ of shape `(outputs, inputs)` and a bias $b$ of shape `(outputs,)`.
For input row $x_i$ it computes $y_i=W x_i+b$ and applies the activation
elementwise except on the last layer. Hidden activations are kept in
float32 arrays and reused for later evaluations with the same row count.

`evaluate(inputs, outputs)` takes non-overlapping two-dimensional Warp
float32 arrays with the same number of rows. A caller can use
`particle_f.view(wp.float32)` to write three force components per particle
without copying. This is inference only, separate from the learned
optimizer's mesh-neighbour network and from the FEM adjoint.
