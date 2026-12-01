# Preserve spanwise section area during 3D energy-guided exchanges

Exp_004 evaluated all 20 proposals at 75% volume and reached best 3D
compliances of 0.01602104 and 0.01600127. Seed 29 regressed from 0.01708288
at step 1 to 0.01714083 at step 2 despite identical total volume. Exp_007
changed the removal ranking and protected high-energy attachments, yet
seed 29 reached only 0.01662387. These traces motivate testing whether
unrestricted exchanges move material between sections in a way that
degrades the area distribution produced by the initial carve.

In 3D, process additions in descending incumbent-energy priority. At
the volume limit, pair each addition with the lowest-ranked available
donor in the same spanwise section that leaves the solid face-connected.
Skip additions without a feasible donor and continue down the frontier
until the existing exchange limit is met or candidates run out. At full
volume, each accepted pair preserves every section's occupied-cell count
while allowing material to move toward higher-energy regions within it.
This constraint may also prevent useful redistribution along the span.

With the same five proposal slots per case and seeds 11 and 29, predict
20 feasible proposals, matching opening 3D compliance and matching 2D
traces, mean best 3D compliance below 0.016011152785, and normalized mean
best compliance below 1.3392010094394216. Compare per-seed best compliance
and the number of improving exchange proposals with exp_004. A proposal
with fewer accepted exchanges may leave more of the incumbent intact,
so record the reported exchange count when interpreting the traces.
