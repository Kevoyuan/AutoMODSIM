# Autonomous engineering algorithm research

The controller ran 20 external editor opportunities. It kept 7 revisions. The accepted development score changed from 1.408802 to 1.311775 (6.89% decrease). The final accepted source was exp_017.

The table reports mean best binary compliance across assigned seeds. SIMP is deterministic. Search time excludes fine-mesh evaluation. The feasibility denominator includes rejected proposals.

|Case|FEM ceiling|Method|Mean calls|Feasible / proposals|Mean seconds|Coarse compliance|Fine compliance|
|---|---:|---|---:|---:|---:|---:|---:|
|biaxial|25|initial|25.0|50/50|17.11|0.00560542|0.00643933|
|biaxial|25|simp|24.0|12/12|1.52|0.00527665|0.00592664|
|biaxial|25|winner|25.0|50/50|8.27|0.0053194|0.00608958|
|development|10|initial|10.0|20/22|1.93|0.0142495|0.0158922|
|development|10|simp|10.0|5/5|0.44|0.0207153|0.0256634|
|development|10|winner|10.0|20/20|3.04|0.0141498|0.0161267|
|development|25|initial|25.0|50/55|5.04|0.0141563|0.0158754|
|development|25|simp|24.0|12/12|0.95|0.0162154|0.0199608|
|development|25|winner|25.0|50/50|7.13|0.0141498|0.0161267|
|development|50|initial|50.0|100/113|9.31|0.0141362|0.0158518|
|development|50|simp|50.0|25/25|2.23|0.014189|0.0162403|
|development|50|winner|50.0|100/100|14.29|0.0141498|0.0161267|
|development|100|initial|100.0|200/229|35.93|0.0141362|0.0158518|
|development|100|simp|100.0|50/50|4.50|0.014129|0.0161406|
|development|100|winner|100.0|200/200|26.83|0.0141498|0.0161267|
|slender|25|initial|25.0|50/57|21.03|0.0504321|0.0562379|
|slender|25|simp|24.0|12/12|1.12|0.059513|0.0772564|
|slender|25|winner|25.0|50/50|6.48|0.0556352|0.0655358|

## Budget dependence

- At 10 allowed solves, the frozen policy's mean fine compliance differed by +1.48% from the original heuristic and -37.16% from SIMP.
- At 25 allowed solves, the frozen policy's mean fine compliance differed by +1.58% from the original heuristic and -19.21% from SIMP.
- At 50 allowed solves, the frozen policy's mean fine compliance differed by +1.73% from the original heuristic and -0.70% from SIMP.
- At 100 allowed solves, the frozen policy's mean fine compliance differed by +1.73% from the original heuristic and -0.09% from SIMP.

![Development budget comparison](budget.png)

## Revision decisions

The first two edits targeted disconnected proposals and both were discarded. Revision 3 used shared-face stiffness and batched energy-guided swaps, and the controller retained it. Revision 6 targeted lateral balance in 3D. Revision 9 improved the ranking of complete 2D material exchanges. Revisions 10 through 14 tried several 3D updates from the same accepted parent without beating its score. These archived decisions show a switch in research direction and retention of the stronger parent after unsuccessful changes.

|Revision|Parent|Decision|Score|FEM calls|
|---|---|---|---:|---:|
|exp_000|None|keep|1.4088021628580274|15|
|exp_001|exp_000|discard|1.4278692922455012|20|
|exp_002|exp_000|discard|1.509733313200691|20|
|exp_003|exp_000|keep|1.3748755260138403|20|
|exp_004|exp_003|keep|1.3565174333315138|20|
|exp_005|exp_004|discard|1.3738780661360261|20|
|exp_006|exp_004|keep|1.3354077454688738|20|
|exp_007|exp_006|discard|1.3414513765146694|20|
|exp_008|exp_006|keep|1.3280280889004847|20|
|exp_009|exp_008|keep|1.3148525330887781|20|
|exp_010|exp_009|discard|1.3148525330887781|20|
|exp_011|exp_009|discard|1.322602690613265|20|
|exp_012|exp_009|discard|1.3288063382062087|20|
|exp_013|exp_009|discard|1.3156820674267853|20|
|exp_014|exp_009|discard|1.3176958694724337|20|
|exp_015|exp_009|discard|1.3164844364247916|20|
|exp_016|exp_009|keep|1.3126576770351657|20|
|exp_017|exp_016|keep|1.3117745503988263|20|
|exp_018|exp_017|discard|1.3282623208288378|20|
|exp_019|exp_017|discard|1.3117745503988263|20|
|exp_020|exp_017|discard|1.3221475488990373|20|

## Independent tests

- On slender, the frozen policy's mean fine-mesh compliance was +16.53% relative to initial.
- On slender, the frozen policy's mean fine-mesh compliance was -15.17% relative to simp.
- On biaxial, the frozen policy's mean fine-mesh compliance was -5.43% relative to initial.
- On biaxial, the frozen policy's mean fine-mesh compliance was +2.75% relative to simp.

Two fixed transfer domains and two stochastic seeds per domain support only a bounded test of transfer. The refined evaluation reuses the same physical model. One autonomous trajectory cannot measure between-run reliability or demonstrate general algorithm superiority.

## Reproduction

Use the controller parameters in config.json, the experiment instructions in protocol.md and the archived revision sources. After completing the controller run, invoke `PYTHONPATH=. python results/autonomous-study/study.py METHOD` for initial, simp and winner. Live agent output and execution times can vary.
