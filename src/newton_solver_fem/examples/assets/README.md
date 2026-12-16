# Neural Baymax assets

`tet_baymax.usda` contains the reference positions, volume connectivity and
boundary triangles of the Baymax mesh (8,965 vertices, 38,730 tetrahedra).
The mesh retains the Newton Developers' Apache-2.0 attribution. The solver
assigns materials and the cutter updates the topology at runtime.

`neural_soft_optimizer.npz` holds the network weights of the neural soft
optimizer: 113,574 parameters at width 96 and depth 1, in the format of
`save_weights`. They were trained from scratch, without any released NeDO
weights, for 140,000 steps with iteration budgets of 5, 10 and 20 and seed
317. The original PyTorch trainer used a mix of tetrahedral meshes and
blocks with five of twelve mesh slots dedicated to Baymax. The weights are
specialised to that scene and
were not tested on others. `soft_baymax_neural --train-steps` trains them
further on its own body and leaves this file as it is. They are licensed
Apache-2.0 like the code.
