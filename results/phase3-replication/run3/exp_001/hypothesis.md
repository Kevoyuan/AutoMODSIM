# Connectivity-preserving chord layout and energy-guided exchanges

The random baseline evaluated 15 of 20 proposals. Disconnected solids consumed
two proposal slots for each 2D seed and one for 3D seed 29. Both 2D seeds reached
the same best compliance, 0.1656035164, while the feasible 2D proposals ranged
up to 0.3044398973 at the same volume fraction. In 3D the seed-11 best was
0.0142794577, but seed 29 only reached 0.0151909352 despite four feasible trials.
The spread at fixed volume suggests that where material is placed matters
alongside recovering the lost proposal slots.

Start with a connected domain component and carve low-priority cells while
protecting the pads and checking face connectivity after each deletion. The
priority favors two outer chords near the support that converge toward the
loaded pad. Subsequent proposals use the incumbent's controller-supplied cell
energies to trade low-energy material for nearby void cells bordering
high-energy material. The geometric priority regularizes both sides of the
exchange. Vary the exchange size by proposal step.

Under the same five proposal slots per case and seeds 11 and 29, predict
20 feasible proposals, zero connectivity rejections, and normalized mean best
compliance below 1.4088021618580274, the baseline minus the acceptance margin.
Compare feasibility per proposal and best compliance per case/seed with
exp_000. The exchange guidance assumes occupied-cell energy indicates where
adjacent material may help, which must be tested by the controller.
