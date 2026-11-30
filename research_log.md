# Numerical algorithm research log

Protected harness base: ab0d186feb92f4cade9eb57ed82e8164469c72a5.
Fixed development suite: cantilever_2d and cantilever_3d, seeds 11 and 29,
five proposals each, 75% volume cap. Lower normalized mean is better.
Do not feed held-out evidence back into development.

| Experiment | Source commit | Development score | Feasible / proposals | Decision |
| --- | --- | ---: | ---: | --- |
| 01 | a0b68f5f6b1cabbfb5d250292236eb3b618b9e10 | 1.2950116082434548 | 20/20 | KEEP |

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
