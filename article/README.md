# AutoMODSIM: An Autonomous Research Framework for Physics-Guided Generative 3D Design

**From Physics Prediction to Physics-Guided Generation — Inspired by Karpathy's autoresearch and Exploring NVIDIA PhysicsNeMo**

## Abstract

AutoMODSIM evaluates revisions to design-search code with a fixed CPU finite-element harness. In a five-experiment study, the controller tested 100 proposals and solved 80 geometries. A hybrid of random sampling and strain-energy-based voxel exchange lowered the mean normalized development compliance from 1.40880 to 1.29998. Conventional coordinate search gave the lowest compliance on the 3D development beam. We report both findings because the aggregate selects an algorithm while a designer cares about an individual part.

## 1. From response prediction to inverse design

A forward simulation maps geometry, loads and material to a response. In inverse design the response becomes feedback for choosing the next geometry. In algorithm research a further decision is required: whether to change the procedure that chooses the geometry. One unusually good part does not establish that a revised algorithm is useful across problems. AutoMODSIM therefore evaluates source revisions across a fixed suite.

## 2. Related work

Karpathy's autoresearch makes a research objective operational through a fixed harness and mutable source. Flexcompute applies a related pattern to photonic design. In mechanics, AutoSiMP translates specifications into SIMP optimization inputs and numerical checks, while MechAgents explores agent-assisted mechanics and AutoMS investigates evolutionary inverse design. Classical topology optimization motivates our volume-constrained compliance criterion. TopoDiff illustrates conditional generation of 2D layouts, and PhysicsNeMo offers mesh and physics-guided model tooling. The experiments here use procedurally generated geometry evaluated by a sparse elasticity solver. [Sources and pinned repositories](../docs/related_work.md)

## 3. Methodology

In an inner episode an algorithm receives the domain, preserved pads, seed and previous best result. Its proposal may change geometry parameters or exchange individual voxels. The controller validates face connectivity and pads, meshes occupied material and solves each fixed load case. It returns the best mask and cell strain energies for the next proposal.

In an outer experiment the controller repeats this procedure on both development cantilevers with seeds 11 and 29. Five proposals per episode fix the search opportunity. The acceptance statistic is the mean of the four best feasible compliances, each divided by the corresponding beam scale F²L³/(3EI). The material cap is 75%. Every complete algorithm revision, including a rejected one, remains traceable to its hypothesis and parent. [Evaluation protocol](../docs/evaluation_protocol.md)

## 4. Implementation and verification

The geometry engine partitions each occupied pixel into two triangles or each occupied voxel into six conforming tetrahedra. Sparse first-order elasticity gives nodal displacement, element stress and strain, support reaction and strain energy. The 3D calculation uses three translations per node. No inactive voxel contributes stiffness. The suite checks uniform strain, an analytical axial bar, energy balance, reactions and mesh refinement. The external coding-agent contract has been exercised with a local scripted editor. PhysicsNeMo and pretrained inference were investigated separately. [Numerical verification](../docs/numerical_methods.md) · [Optional integration evidence](../docs/technical_feasibility.md)

## 5. Controlled comparison

Each row below records one complete outer experiment. Columns for individual episodes show compliance in N mm. Seed-independent procedures produce identical results across seeds. Runtime includes proposal generation, Python startup, FEM and artifact writing on the reference host.

| Revision | 2D, 11 | 2D, 29 | 3D, 11 | 3D, 29 | FEM calls | Runtime, s | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Initial random | .165604 | .165604 | .014279 | .015191 | 15 | 3.06 | Keep |
| Coordinate poll | .150654 | .150654 | .014220 | .014220 | 14 | 3.56 | Keep |
| Energy-based hybrid | .145230 | .143482 | .014346 | .014631 | 16 | 3.47 | Keep |
| Fixed procedural | .151730 | .151730 | .014279 | .014279 | 20 | 4.51 | Discard |
| Random replay | .165604 | .165604 | .014279 | .015191 | 15 | 3.29 | Discard |

The fully solid 3D beam weighed 0.000540 kg and had compliance 0.011414 N mm. Its 100% volume fraction excludes it from algorithm selection. The corresponding 2D solid reference was 0.108898 N mm. [Trial records](../results/study/history.json) · [Solid references](../results/solid)

## 6. Geometry, fields and transfer

For seed 11 the hybrid returned a 150 mm³ beam weighing 0.000405 kg. Its maximum displacement was 0.001531 mm. Its 95th-percentile von Mises stress was 4.191 MPa and its strain energy was 0.007173 N mm. The clamp carried a 10 N vertical reaction. The fields shown below are reconstructed from the archived displacement vectors and tetrahedral stresses.

![Evaluated beam geometry, tetrahedra and FEM fields](../results/study/fields.png)

The frozen strategy found feasible designs on a stepped bracket and a two-load beam at seed 47. The bracket reached 0.034438 N mm in four FEM calls. The independent-load beam reached 0.017734 and 0.021200 N mm, giving a mean of 0.019467 N mm, in two calls. The hold-out run had ten proposal slots. Four invalid proposals consumed no solver calls. [Final assessment](../results/study/final/summary.json)

![Accepted and discarded revisions, convergence and cost](../results/study/research.png)

## 7. What the controller learned

The first revision that exploited structure in the parameter space improved on random search. The hybrid then gained more on the plane-stress beam than it lost on the 3D beam. Its aggregate improvement over coordinate search was about 1.31%. The seeds expose the trade-off: a researcher optimizing just the 3D cantilever would choose the coordinate search from this comparison. The fixed procedural geometry was feasible on every attempt but repeated the same candidate. Replaying random search reproduced the starting scores. All 20 failed development proposals were disconnected. No rejected revision replaced the accepted strategy.

## 8. Limits

Two development problems, two seeds and a coarse structured mesh constrain the inference. The two held-out outcomes demonstrate execution under changed conditions and do not compare all algorithms. Linear elasticity omits buckling, contact and material nonlinearity. The study has no industrial or experimental validation. A local trusted subprocess can access the host; isolation against hostile code requires an external execution boundary. No LLM or pretrained diffusion result enters the comparison.

## 9. Further work

A stronger test would freeze the algorithms before evaluating additional support positions, mesh resolutions and load directions with larger seed sets. A pretrained proposal generator would first need compatible licensed weights and correctly registered conditioning fields. Native 3D inference and differentiable physics-guided sampling would each require independent verification. Nonlinear simulation is a separate extension to the physical benchmark.

## 10. Conclusion

The measured outcome is a reproducible change in the algorithm that searches for parts. The archive shows which hypotheses improved the suite, which failed, and where a conventional optimizer still did better. [Implementation report](../docs/implementation_report.md)
