# FEM example assets

`tet_box`, `tet_sphere`, `tet_baymax`, `hex_cube`, `hex_pyramid`, and `hex_tire`
contain volume connectivity and authored boundary triangles for the showcase.
`bear.usd` contains 1,986 vertices and 5,354 tetrahedra for gait optimization.
These assets retain the Newton Developers' Apache-2.0 attribution.

`tet_grid`, `hex_grid`, and `tet_cantilever` are static numerical-test fixtures.
Materials are assigned by simulation code. Only interactive cutting changes
mesh topology during simulation; no asset generator runs at startup.

`neural_soft_optimizer.npz` holds the network weights of the neural soft
optimizer: 113,574 parameters at width 96 and depth 1, in the format of
`save_weights`. They were trained from scratch, without any released NeDO
weights, for 140,000 steps with the scene ranges, mesh pool and schedule of
the example `train_neural_soft_optimizer`, which are its defaults:
`--scenes baymax --steps 140000 --budgets 5 10 20 --seed 317`, on the bundled
tetrahedral meshes and on blocks that the example generates. That run used
the torch trainer of an earlier version; the present example trains with
torch autograd as well, from other initial weights, and does not repeat it
bit for bit (`docs/validation.md` has one run of it with these options).
These ranges are centred on the Baymax examples, and five of the
twelve mesh slots are its mesh: the weights are specialised to that scene and
were not tested on others. `soft_baymax_neural --train-steps` trains them
further on its own body and leaves this file as it is. They are licensed
Apache-2.0 like the code.

This package bundles only the generic FEM showcase meshes, the numerical-test
meshes and these weights.
