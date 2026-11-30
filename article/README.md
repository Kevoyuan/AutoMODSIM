# AutoMODSIM: Autonomous Research for Physics-Guided Generative 3D Design

**A CPU-first, reproducible investigation of frozen generative priors, differentiable mechanics and language-model algorithm discovery**

## Abstract

Engineering inverse design requires a generator, an independent evaluator, and an experimentally defensible way to decide whether changing the generator or optimizer is useful. AutoMODSIM implements these as an inner design loop and an outer algorithm-research loop with fixed physics, bounded evaluation budgets and archived decisions. We integrate conforming voxel tetrahedral elasticity, NVIDIA PhysicsNeMo implicit meshing and independent mesh measurement, pretrained OAT conditional 2D topology diffusion, and Point-E native 3D point diffusion with neural SDF reconstruction. A local pretrained Qwen coding model proposes restricted arithmetic strategies from observed results. In a paired two-seed OAT experiment, differentiable physics guidance reduced mean projected 3D compliance from 1.004684 to 0.890297 N mm at a roughly 5.4-fold sampling-time cost. In a single-seed native 3D experiment, point-coordinate guidance reduced mean dual-load compliance from 0.037288 to 0.030901 N mm. The OAT language-model revisions did not exceed the strongest human-designed reference; after two failed native 3D attempts, a focused material-swap contract completed three live revisions and improved the best reference by 0.61% on one development seed. These outcomes support feasibility of the architecture, not generalized superiority or production readiness.

## 1. Motivation and related work

A forward model predicts response from geometry and loading; inverse design changes geometry to improve response. Algorithm research changes the procedure used to generate or improve designs. The separation is inspired by Karpathy's [autoresearch](https://github.com/karpathy/autoresearch). Related work includes photonic design agents, AutoSiMP, MechAgents, AutoMS and conditional topology diffusion. See the [repository source audit and related work](../docs/related_work.md). The present contribution is an inspectable experimental integration, not a claim that the individual numerical or neural methods are new.

## 2. Architecture and immutable evaluation

```mermaid
flowchart TD
 B[Human research brief] --> A[Agent or fixed policy]
 A --> G[Generate or refine candidate]
 G --> V[Volume and connectivity checks]
 V --> F[Independent binary FEM]
 F --> R[Metrics and evidence]
 R --> D{Complete matched-budget improvement?}
 D -->|Yes| K[Keep revision]
 D -->|No| X[Discard or reject]
 K --> H[Research history]
 X --> H
 H --> A
```

The controller owns geometry constraints, material constants, loads, solver and scoring. Different experiments use different policy contracts: editable trusted-local code, restricted ranking/swap expressions, or bounded sampling control laws. Hashes, seed settings, checkpoint revisions and raw model responses support auditing, but are not a security sandbox or a cryptographic proof of third-party inference.

## 3. Physical methods

First-order triangular plane-stress or tetrahedral three-dimensional linear elasticity solves K u = F. The compliance is C = Fᵀu; independent loads are evaluated separately and their compliances averaged when the benchmark uses multiple load cases. The binary solver eliminates voids. Full end pads are retained and face connectivity is required. The initial benchmark uses E = 70 GPa, nu = 0.3 and 10 N resultant loads. The [numerical verification](../docs/numerical_methods.md) documents equilibrium, energy, analytical and mesh checks.

For cross-size single-load beam comparisons, we divide compliance by the analytical full rectangular beam scale F²L³/(3EI). This is an analytical normalization, not an additional solve. Feasibility in this project concerns geometry, volume and successful elastic solution; it is not a strength or safety certificate.

Soft differentiable FEM instead uses a full-domain mesh with SIMP stiffness E(rho)/E0 = 0.001 + 0.999 rho³. Fixed end pads retain density one. The 2D loss combines log(Csoft/Csolid) and a squared material-fraction penalty. The native 3D loss averages the corresponding two load ratios in log space. Automatic differentiation propagates through the linear solve. Final scores always come from the separate eliminated-void FEM, not the soft surrogate.

## 4. Generative methods

- **Procedural and implicit geometry.** Initial designs use voxels; later studies use CPU PhysicsNeMo implicit meshing for parametric and composable void geometry. The backend checks analytic volume, topology and FEM boundary faces. [Integration protocol](../docs/physicsnemo_integration.md).
- **OAT.** Official [Optimize Any Topology](https://github.com/ahnobari/OptimizeAnyTopology) LDM and NFAE checkpoints are frozen. The conditional 2D topology field is projected to a connected material cap and extruded for 3D FEM. This is not native 3D neural generation. The original source, revisions and hashes are preserved in [the integration protocol](../docs/pretrained_generation.md).
- **Guided OAT.** A soft FE gradient is propagated through the frozen decoder to the predicted clean latent; a bounded RMS-normalized correction modifies the next DDIM state. This is a heuristic correction, not an exact posterior-sampling derivation. [Protocol](../docs/physics_guided_sampling.md).
- **Native Point-E.** Official [Point-E](https://github.com/openai/point-e) generates 1,024 points and upsamples to 4,096 XYZ points. Its pretrained neural SDF is queried along all three axes and mapped to an engineering grid. A connected 3D projection enforces the material cap; actual tetrahedral mesh volume is checked with PhysicsNeMo. Point-E is a generic text-conditioned shape prior, not an engineering-conditioned topology optimizer. [Protocol](../docs/native_3d_generation.md).
- **Native 3D guidance.** The last two selected Heun upsampler denoiser calls apply a 3D soft-FEM gradient to clean predicted XYZ coordinates. The inner field is smooth Gaussian point support, not a calibrated solid occupancy or neural SDF derivative. The base point cloud and RGB channels are unchanged. Final neural SDF and binary FEM remain independent. [Protocol](../docs/native_3d_guidance.md).

## 5. Experiments and measured outcomes

All tables report separate studies. Their objectives, volumes and budgets differ; no pooled leaderboard is implied. Historical run links are primary evidence; artifact availability depends on GitHub retention.

### 5.1 Initial CPU algorithm research

Five algorithm revisions used 100 proposals and 80 charged FEM evaluations over two cantilevers and two seeds. Random initial aggregate normalized compliance was 1.40880 and hybrid was 1.29998, but numerical coordinate search performed better on the 3D development beam. Unequal actual solve counts limit this initial proposal-budget comparison. The subsequent comparison protocol separates proposal and FEM budgets. [Historical source and fields](../results/study/history.json), [evaluation protocol](../docs/evaluation_protocol.md).

![Recorded initial FEM fields](../results/study/fields.png)

### 5.2 OAT and language-model research

The first verified pretrained OAT sample was worse than random after projection (3D C 1.062324 vs 0.346638 N mm, 64.583% material). Six real neural samples subsequently fed a common candidate pool. Under four FEM evaluations per algorithm, mean best 3D compliance was:

| Policy | Mean C (N mm) |
| --- | ---: |
| Random | 0.276436 |
| Neural | 1.004684 |
| Mixed | 0.276436 |
| Hybrid | 0.220449 |
| Live LLM V1 | 0.221292 |
| Live LLM V2 | 0.596178 |

The first four reference policies and both valid LLM policies each completed four solves in the verified PR #8 run. Hybrid remained best; both model proposals were discarded. [Original OAT](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46313501640), [frozen-pool comparison](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46318999320), [live Qwen run](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46320688212).

The later public held-out study froze the fresh development policies before generating new pools, using two altered cantilever geometries and one held-out seed per case. Normalized scores for random, neural, mixed, hybrid, LLM V1 and LLM V2 were respectively 8.5614, 35.9565, 8.5614, 6.1280, 10.1725 and 11.5640 (four FEM calls per policy). Fresh LLM output may differ from the earlier study. This limited transfer test favors hybrid, not LLM discovery. [Held-out evidence](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46322693885).

### 5.3 Differentiable sampling and autonomous control

At five paired OAT DDIM steps per seed, mean final 3D compliance decreased from 1.004684 to 0.890297 N mm; each guided sample added five soft solves. Average sampling time increased from 22.07 to 119.53 seconds. The zero-guidance implementation reproduced the upstream output. [Paired study](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46326331786).

The next study compared two hand-designed schedules and real Qwen proposals using 10 soft solves and two final 3D solves per complete policy. Linear scored 0.890297, constant 0.828621 and the valid LLM formula 0.839370 N mm. The second model output duplicated the first and was rejected before FEM. The best accepted schedule was constant, not an LLM proposal. [Real autonomous sampler evidence](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46378968308).

### 5.4 Native 3D generation and guidance

A 10 × 5 × 4 mm multi-load domain is evaluated at 65% material (130 mm³). Point-E generated 4,096 points in 178.72 seconds in the original successful run, followed by 2.84 seconds for a 20 × 10 × 8 native neural SDF. These times exclude model loading; a later rerun reproduced final compliance but had a different runtime. The two independent load cases use Y and Z forces, not simultaneous loading.

| Candidate | Y-load C | Z-load C | Mean C (N mm) |
| --- | ---: | ---: | ---: |
| Random density | 0.039382 | 0.047473 | 0.043428 |
| Native Point-E | 0.039464 | 0.035113 | 0.037288 |
| Native Point-E with 3D guidance | 0.027964 | 0.033838 | 0.030901 |

The unguided native prior improves the mean by 14.14% compared with random in one sample, but is marginally worse in Y. Point-coordinate guidance improves the mean by 17.13% relative to unguided in a separate paired study with two extra soft multi-load solves. Both final designs are evaluated independently and the volume is checked. In the paired guidance run, sampling times were 194.48 s (unguided) and 194.72 s (guided); these measurements exclude checkpoint loading and the separate upstream parity replay. This single run is not a robust estimate of guidance overhead. The 95th-percentile von Mises stress decreased from 10.039 to 8.292 MPa; maximum displacement decreased from 0.004580 to 0.003775 mm. These are diagnostic metrics, not safety guarantees. [Native generation](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46382131422), [native guidance](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46382257055).

### 5.5 Native 3D autoresearch: verified focused material-swap discovery

The first two live workflows completed the four references but failed to evaluate an LLM revision, due to malformed/duplicate formulas and unavailable geometry features. [First failure](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46382274604), [second failure](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46387366666). The repaired contract freezes the initial selector and exposes measured section fractions and distance alongside strain energy.

| Policy | Mean best C (N mm) | FEM evaluations | Decision |
| --- | ---: | ---: | --- |
| Random | 0.04049250 | 2 | Keep |
| Unguided | 0.03661099 | 2 | Keep |
| Guided | 0.03031394 | 2 | Keep |
| Mixed | 0.03031394 | 2 | Discard |
| Qwen 1 | 0.03012942 | 2 | Keep |
| Qwen 2 | 0.03015325 | 2 | Discard |
| Qwen 3 | 0.03012865 | 2 | Keep |
| Qwen 4 | — | 0 | Reject |

The winner is the real generated swap formula `(remove_energy + add_energy) * abs(distance - 1)`. The first Qwen formula contains a canceling width factor and should not be interpreted as genuine width dependence. The fourth proposal failed the energy-feature requirement. The winner's approximately 0.61% reduction versus the strongest reference is small and uses only one development seed; it is not evidence of general superiority. All three evaluated live revisions produced different observed geometry trajectories. [Successful real CPU workflow](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46388201280). The [frozen seed hold-out](../docs/native_3d_heldout.md) subsequently evaluated all seven policies without LLM edits. The best reference scored 0.025585 N mm versus the frozen development winner's 0.027071 N mm on seed 47. [Verified held-out run](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46389366669).

### 5.6 Conventional SIMP and source-level discovery

The filtered SIMP reference uses cubic stiffness interpolation, a density filter, analytical sensitivity, and an optimality-criteria update. At six soft and six independent binary evaluations, its best projected compliance was 0.031096 N mm. Two stochastic random reference episodes with twelve binary evaluations each scored 0.033325 and 0.029211 N mm; energy-feedback references scored 0.034932 and 0.036869 N mm. Equal total solve counts do not equate solver costs or number of design candidates. These are small-budget results, not a fully converged SIMP comparison. [Experiment](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46398799944).

The separate source-level experiment asked the actual Qwen checkpoint to write multi-statement Python rank functions, allowing local assignments and conditional branches while protecting projection and evaluation. Of three attempts, one completed the six-evaluation budget across two seeds, matching the reference's 0.0222746922 N mm; two were rejected by the source contract. This demonstrates executable model-generated source, not a better algorithm or unrestricted source-editing autonomy. [Experiment](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46398341906).

### 5.7 Independent fine-mesh verification

We re-evaluated 23 archived geometry selections (19 unique binary masks) on three uniform mesh levels, charging 57 independent FEM solves. The original geometry, volume (130 mm³), loads and supports were frozen; coarse archived scores were reproduced. No fine-grid reoptimization or model inference was performed.

| Frozen geometry | Seed / source | C at 1 mm | C at 0.5 mm | C at 1/3 mm |
| --- | --- | ---: | ---: | ---: |
| Unguided Point-E | 11 | 0.037288 | 0.049723 | 0.055232 |
| Guided Point-E | 11 | 0.030901 | 0.041250 | 0.046278 |
| Guided reference swap | 11 | 0.030314 | 0.040410 | 0.045305 |
| LLM V1 | 11 | 0.030129 | 0.040085 | 0.044970 |
| Frozen winner LLM V3 | 11 | 0.030129 | 0.040088 | 0.044976 |
| Unguided/mixed reference | 47 | 0.025585 | 0.034374 | 0.038667 |
| Frozen winner LLM V3 | 47 | 0.027071 | 0.038694 | 0.045129 |
| SIMP | deterministic | 0.031096 | 0.044233 | 0.051118 |

All compliance values are N mm. The three meshes contain 780, 6,240 and 21,060 tetrahedra. The original development improvement from physics guidance persists at finer resolution; the tiny LLM V1/V3 ranking changes. On the held-out seed, the best reference remains ahead of the frozen LLM winner at all three levels. Significant changes between the last two levels do not establish numerical convergence. [Audit](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46403228171).

### 5.8 Frozen source-policy cross-problem transfer

Two new rectangular problems change physical dimensions, material fraction, applied force, and number of independent load cases (14 × 5 × 4 mm, 60%, 15 N single Y load; 9 × 6 × 6 mm, 70%, 8 N dual Y/Z loads). Seeds 47 and 83 were unseen during source-policy development. No editor or neural generator ran during transfer. Fifty-four comparison solves and two separate full-solid reference solves were performed. Each stochastic policy episode had three binary evaluations; deterministic SIMP had two soft and one final binary evaluation.

| Method | Mean normalized compliance |
| --- | ---: |
| SIMP | 18.659507 |
| Random | 2.312771 |
| Energy feedback | 2.415880 |
| Frozen Python reference | 1.669988 |
| Frozen Qwen source | 1.669988 |

The normalization is compliance divided by the same-case full-solid compliance. SIMP has only two updates and is not converged. The Qwen source matches the human reference on every observed test episode, so no additional generalization advantage is established. This is numerical source-policy transfer, not transfer of neural generator-specific formulas or arbitrary boundary-condition generalization. [Experiment](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46403395150).

## 6. Reproducibility and scientific visualization

The lightweight CPU path runs without model weights; optional integrations require the pinned upstream repositories and checkpoint downloads described in their protocols. Use the same seed, model revision, volume cap, projection and evaluator for a paired study; report actual denoiser, soft FEM and final FEM counts separately. A multi-load solve is one assembly with multiple right-hand sides under the documented counting convention. No model is retrained. The viewer exports actual NPZ/JSON data into a local interactive HTML document; see [research dashboard](../docs/research_dashboard.md). It distinguishes final stress/displacement from raw SDF and retains discarded and invalid revisions.

## 7. Limitations and future work

The coarse meshes, few development seeds, small public held-out cases and linear elasticity limit external validity. Stress is diagnostic rather than an optimized strength constraint. No fatigue, buckling, plasticity, contact, manufacturing constraint or experimental validation is established. General-purpose Point-E does not condition directly on engineering loads, and the coordinate-to-domain mapping and projection can substantially alter its generated geometry. Soft point support and final binary geometry differ; physical gradient corrections are heuristic and can increase runtime. Restricted Qwen formulas explore a bounded hypothesis space; no evidence establishes superiority over conventional algorithms. Official OAT3D code and weight metadata are available and the CPU condition preflight has been verified, but the optional CUDA neural adapter has not executed inference. No CPU diffusion port is planned for this preview. Longer-budget conventional optimization, fine-mesh reoptimization, broader geometry/load families and more expressive isolated source editing remain scientific extensions.

## 8. Conclusion

AutoMODSIM demonstrates an auditable pathway from pretrained shape generation through differentiable physical feedback to independent engineering simulation and experimental algorithm research. The measured positive results are modest, scoped improvements within specific comparisons. The negative and failed LLM studies are equally important: the controller must reject unsupported revisions rather than manufacture an improvement. The framework is an exploratory research prototype, not an industrial design or safety validation system.

## Independent coding-agent experiment

The [autonomous research study](../results/autonomous-study/README.md) records the live Codex trajectory, matched budget ceilings, independent cases and fine-mesh compliance. Its results describe a single autonomous research run.

The agent finished all 20 revisions without human algorithm selection. Seven revisions were retained and the final normalized development score improved from 1.40880 to 1.31177. The agent shifted from correcting disconnected candidates to evaluating material exchanges. Six consecutive discarded revisions followed the ninth revision. The sixteenth and seventeenth revisions then improved on its score.

Transfer depended on the problem. At a 25-solve ceiling, the frozen policy had 16.53% higher fine-mesh compliance than the initial heuristic on the slender beam and 5.43% lower compliance on the two-load beam. Relative to SIMP, its compliance was 15.17% lower and 2.75% higher, respectively. On the 3D development benchmark its fine-mesh advantage over SIMP shrank to 0.09% at the 100-solve ceiling, while the frozen policy scored 1.73% higher than the initial heuristic. These data support unattended adaptation in one trajectory and show mixed transfer.
