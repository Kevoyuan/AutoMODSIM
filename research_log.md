# Numerical algorithm research log

Protected harness base: ab0d186feb92f4cade9eb57ed82e8164469c72a5.
Fixed development suite: cantilever_2d and cantilever_3d, seeds 11 and 29,
five proposals each, 75% volume cap. Lower normalized mean is better.
Do not feed held-out evidence back into development.

| Experiment | Source commit | Development score | Feasible / proposals | Decision |
| --- | --- | ---: | ---: | --- |
| 01 | a0b68f5f6b1cabbfb5d250292236eb3b618b9e10 | 1.2950116082434548 | 20/20 | KEEP |
| 02 | de24b3ec90c631baee5c038fcfa29c06cfb7d63c | 1.2680810654644596 | 20/20 | KEEP |
| 03 | f311bbdc29986d889c3db940353f312d9c509b0d | 1.2613779138365355 | 20/20 | KEEP |
| 04 | d6d68cb74a2794cd8324d6a434ba7e3eb65ea05c | 1.2656492486910365 | 20/20 | DISCARD |
| 05 | edb5a5691713e5fe493a5cbf07face9237303edc | 1.2583924017909056 | 20/20 | KEEP |
| 06 | 7c6639e7b351b454253fee00072993729ee5d297 | 1.2620469268141206 | 20/20 | DISCARD |
| 07 | b05c576675c620d16cea8bb1a4c8b988dd52344e | 1.2670957844570827 | 20/20 | DISCARD |
| 08 | 180d4d47eb2d93e07a5cc9620cad3fe3a917ada1 | 1.2583924017909056 | 20/20 | DISCARD (tie) |
| 09 | af3c770fadbb2e481cf400e6f29a046f4e40f917 | 1.2695234997339917 | 20/20 | DISCARD |
| 10 | 07e45a30438111a1822d9a5963ababfad24454c7 | 1.2583924017908976 | 20/20 | DISCARD (tie) |

Experiment 01: [run](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46489618829),
[raw evidence](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46489618829/artifacts/15410043884).
Source SHA256: 9d2166f3e857fd5459aed50a22fcef58491b9258413282b718933cd3d7ed8d91.
Reproduced equal-proposal baseline scores: random 1.4088021628582552,
numerical 1.317260843353496, hybrid 1.2999772422131626, procedural 1.3248473017496205.
At equal FEM budget, numerical 1.317260843353496, random 1.3398217219604769,
procedural 1.3248473017496205. Hybrid completed only 3/4 episodes
(18/20 FEM calls); its aggregate is null. The comparison CLI correctly
returned nonzero for partial suite completion. Candidate complete in both modes.
No held-out evaluation has been used.

Experiment 02: [run](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46490247765),
[raw evidence](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46490247765/artifacts/15411546986).
Source SHA256: 1dd87e2bee4f6844d06d31703e6aa92931d8509453c9acfc96a3427e9d62191b.
Both modes: 20/20 candidate FEM calls, score 1.2680810654644596.
Hybrid remains incomplete at equal-FEM cap (18/20); no score imputed.
Both 2D seeds: proposal compliance 0.1517299330, 0.1475827947,
0.1403078019, 0.1921137920, 0.1631513810.
Both 3D seeds: 0.0142794577, 0.0142226362, 0.0142168955,
0.0141866216, 0.0143615654.
Late large exchanges hurt 2D and the final 3D proposal. No held-out evidence used.

Experiment 03: [run](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46508779449),
[raw evidence](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46508779449/artifacts/15422435988).
Source SHA256: 4c6f123c13dec39cb9e913db44aac9cd51cbc13d9e19ddcc64897db689d6c5fb.
Both modes: 20/20 candidate FEM calls, score 1.2613779138365355.
Hybrid remains incomplete at equal-FEM cap (18/20); no score imputed.
Both 2D seeds: proposal compliance 0.1517299330, 0.1475827947,
0.1403078019, 0.1398961237, 0.1385958751.
Both 3D seeds: 0.0142794577, 0.0142226362, 0.0142168955,
0.0142264625, 0.0142139615.
Small exchanges improved 2D but slightly worsened best 3D relative to Exp 02.
No held-out evidence used. CPU verification and experiment workflow passed.

Experiment 04: [run](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46510837329),
[raw evidence](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46510837329/artifacts/15422637364).
Source SHA256: 6a5afb8001c91f9b04165eaf092cb080b7e3e41ca87efe579a782213fe17e294.
20/20 candidate FEM calls, score 1.2656492486910365, worse than incumbent.
Both 2D seeds: proposal compliance 0.1517299330, 0.1475827947,
0.1403078019, 0.1401685758, 0.1413000177.
Both 3D seeds: 0.0142794577, 0.0142081348, 0.0141888783,
0.0141835371, 0.0141457212.
Dimension-specific tradeoff: 3D improved, 2D deteriorated. Discard overall;
restore Exp 03 design source before proposing Exp 05. No held-out evidence.

Experiment 05: [run](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46511702597),
[raw evidence](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46511702597/artifacts/15423537139).
Source SHA256: 67f4f86b5405daf7ac0c50cecf0a158bd4a9e8a9f9819f4a6dd302b1b60f65d3.
Both modes: 20/20 candidate FEM calls, score 1.2583924017909056.
2D traces identical to Exp 03; 3D traces identical to Exp 04.
The dimension-conditioned combination improves the development mean.
Hybrid remains incomplete at equal-FEM cap (18/20); no score imputed.
No held-out evidence used. CPU verification and experiment workflow passed.

Experiment 06: [run](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46512059245),
[raw evidence](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46512059245/artifacts/15421943639).
Source SHA256: ce90d67cbe9aff87643175611494ac17a594aa494f2ffd4b44438d6c180eef77.
Both modes: 20/20 candidate FEM calls, score 1.2620469268141206.
2D traces identical to Exp 05; both 3D seeds: 0.0142794577,
0.0142476404, 0.0142292532, 0.0142568108, 0.0142655064.
All four episodes complete in each mode, five proposals and solves each.
Hybrid equal-FEM incomplete (18/20); no score imputed.
Spatial penalty worsened 3D; discard and restore Exp 05. Both CI gates passed.
No held-out evidence used.

Experiment 07: [run](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46512572997),
[raw evidence](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46512572997/artifacts/15423298375).
Source SHA256: 56ce81f6c2ca7c4bfb181f6dd525f31618b25bcc1ddea4ffd87c675c45c34855.
20/20 candidate FEM calls, score 1.2670957844570827; both CI gates passed.
Both 2D seeds: proposal compliance 0.1517299330, 0.1475827947,
0.1403078019, 0.1405315053, 0.1401168467.
Both 3D seeds: 0.0142794577, 0.0142476404, 0.0142096336,
0.0141898913, 0.0141842407.
Neighborhood-aware removal worsened both dimensions; discard and restore Exp 05.
No held-out evidence used.

Experiment 08: [run](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46513799285),
[raw evidence](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46513799285/artifacts/15424066199).
Source SHA256: b2afa3664de571ae266c0bd07497fe45d82bf642ee80102141bd720667e3d4e6.
Both CI gates passed; 20/20 candidate FEM calls, score 1.2583924017909056.
All recorded compliance trajectories match Exp 05 exactly. No evidence that
editable-only scaling changes the outcome under this development budget.
Tie is not an improvement: discard and restore Exp 05. No held-out evidence.

Experiment 09: [run](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46515699671),
[raw evidence](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46515699671/artifacts/15424392289).
Source SHA256: db2528278af057ddde7cb2349814a9183cf88fe687b2c3e5fd1b93d739c5d88b.
Both CI gates passed; 20/20 candidate FEM calls, score 1.2695234997339917.
Both 2D seeds: proposal compliance 0.1517299330, 0.1468055110,
0.1479032991, 0.1427953713, 0.1406635452.
Both 3D seeds: 0.0142794577, 0.0142373676, 0.0142061705,
0.0142022310, 0.0141820717.
Earlier paired exchange worsened both dimensions; discard and restore Exp 05.
No held-out evidence used.

Experiment 10: [run](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46516900326),
[raw evidence](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46516900326/artifacts/15425822436).
Source SHA256: 883a359771a20c8991cb9377797b6edbece3a4faf2957cbbb0e08b31522a087f.
Both CI gates passed; 20/20 candidate FEM calls, score 1.2583924017908976.
Difference from Exp 05 is below the predetermined 1e-9 acceptance threshold.
Discard; restore exact Exp 05 source. Development ended after ten revisions.
200 candidate development FEM calls (not total compute; independent baseline,
repeated comparison and CI calls are additional). Four KEEP, six DISCARD.
Frozen source commit: edb5a5691713e5fe493a5cbf07face9237303edc; SHA256
67f4f86b5405daf7ac0c50cecf0a158bd4a9e8a9f9819f4a6dd302b1b60f65d3.
No further algorithm modifications or selection after held-out results.
