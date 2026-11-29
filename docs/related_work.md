# Related work and implementation decisions

| Source | What informed this repository |
| --- | --- |
| [Karpathy, autoresearch](https://github.com/karpathy/autoresearch) | A human program, mutable algorithm source and fixed evaluation budget make autonomous changes comparable. AutoMODSIM measures engineering search algorithms across case/seed episodes. |
| [Flexcompute, autophotonicdesign](https://github.com/flexcompute/autophotonicdesign) | Separates geometry edits, simulation, design-rule checks and research bookkeeping. Its photonics workflow uses Tidy3D. Here a local structural solver provides the physical feedback. |
| [AutoSiMP](https://github.com/nbbllxx0/AutoSiMP) | Converts engineering specifications to passive masks and solver inputs, runs SIMP and checks physical properties. Fixed support/load pads serve a similar constraint role here. |
| [MechAgents](https://github.com/lamm-mit/MechAgents) | Studies agent collaboration for mechanics reasoning and computation. This small benchmark uses one controller to make simulation costs and decisions inspectable. |
| [AutoMS](https://github.com/tuple1126/AutoMS) | Studies evolutionary search for inverse microstructure design across physics tasks. AutoMODSIM restricts the measured claims to small elastic structures. |
| [DTU TopOpt](https://www.topopt.mek.dtu.dk/) | Classical topology optimization supplies the compliance/volume objective and motivates a conventional search baseline. Coordinate search here operates on a parameterized family. It does not implement SIMP sensitivities or filtering. |
| [TopoDiff](https://decode.mit.edu/projects/topodiff/) | Conditional diffusion and surrogate guidance can propose 2D layouts. Its outputs need separate feasibility and physics checks in a new benchmark. |
| [PhysicsNeMo](https://github.com/NVIDIA/physicsnemo) | Mesh tensors and geometric functionals offer an optional route for processing actual simplices. Its training and inference stack is independent of the CPU search loop. |

The related implementations supplied design references. The solver, generators and controller in this repository were implemented locally. [Pinned source inspection](source-audit.md)
