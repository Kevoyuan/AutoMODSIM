# Adapt 3D exchange size to measured compliance gains

Exp_011 evaluated all 20 proposals at 75% volume. In 3D, seed 11
improved from 0.01472636 in slot 2 to 0.01461961 in slot 3, then
regressed to 0.01466609 in slot 4. Seed 29 improved from 0.01505755
to 0.01492593 and then to 0.01438712 over the same slots. Exp_012
used the same opening designs and changed the exchange ranking, but
its 3D bests worsened to 0.01511925 and 0.01559233.

Hypothesis: smaller exchanges after weak measured gains will improve
mean best 3D compliance by making finer edits as the incumbent improves.
Keep the accepted carve and energy ranking. Record the entering score and
slot with each 3D exchange. When the preceding exchange became the
incumbent, scale the scheduled batch by its fractional score gain divided
by 1%, clipped to 50–100%, then round to at least one cell. When the
incumbent is an older recorded exchange, use half the scheduled batch.
Use the scheduled size when feedback is unavailable. The 1% threshold
and 50% floor are heuristics. Based on exp_011's gains, the first three
3D exchange sizes should match the parent and the fourth should shrink
for both seeds. Seed 29's strong fourth-slot result is a direct test of
whether that shrinkage sacrifices a productive move.

With five slots per case and seeds 11 and 29, predict 20 feasible
proposals, matching 3D openings and 2D traces, and mean best 3D
compliance below exp_011's 0.014503365 (rounded). Compare the fourth-slot
compliance against the entering incumbent and the parent for each seed.
The controller's normalized mean improvement threshold remains greater
than 1e-9 from 1.2732352966581244.
