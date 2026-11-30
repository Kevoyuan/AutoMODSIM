# AutoMODSIM research program

Minimize mean load compliance with at most 75% of the design-domain volume.
Keep the complete mounting and loaded pads and a face-connected solid. Compare
algorithms on both development cases and seeds 11 and 29 with identical
per-case proposal limits. The controller retains a revision only for a feasible
result on every case/seed and a normalized mean improvement greater than 1e-9.

Read the accepted design.py and history.json. Write a testable hypothesis in
hypothesis.md. Edit only design.py. Implement propose_design(request) returning
a binary mask and optional JSON parameters. Use the current request's fields,
including the best design and cell energies. Every physics query goes through
the controller. Spending extra calls or running a private solver is outside the
protocol. Do not read final evaluation results, change fixed loads, supports,
materials, evaluator, budgets, constraints, or history. Preserve failures.

The controller runs the trials, journals decisions, and supplies the accepted
source to the next agent. Continue while experiment, time, stagnation and
simulation budgets allow. The solid body is a calibration reference.

The historical cantilever-v1 script uses propose(spec,trial,incumbent) with the
original centered 192-cell binary beam challenge. See docs/legacy.md.
