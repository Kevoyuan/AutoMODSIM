# Hypothesis

Ranking final 3D exchange donors by loss of local face connectivity will
lower step-4 compliance on at least one development seed and improve the
controller's normalized mean best compliance by more than 1e-9 from
exp_011's 1.3100162446321573. I predict all 20 proposals will remain feasible
under the existing five proposals per case and seed.

At 75% volume in exp_011, step 4 reduced 3D compliance from 0.014200580 to
0.014152597 on seed 11 and from 0.014425758 to 0.014219872 on seed 29. This
supports retaining the two contact-preserving additions. In exp_010, a
donor penalty based on occupied opposing faces improved the final seed-29
proposal relative to exp_007 (0.014206478 versus 0.014241248) but worsened
seed 11 (0.014237368 versus 0.014161324). An occupied face pair can still
have a short route around a donor, and contacts on different axes can
also lose their local connection when that donor is removed.

For each eligible donor, remove it from its one-cell halo and find which
of its occupied face neighbors can still reach each other within that
halo. Add the second-highest component peak strain energy to the donor's
own energy, with zero penalty when there is only one component or no
contacts. Rank donors against the current proposed geometry, including
the candidate addition, and keep the global face-connectivity check.

Compare both 3D step-4 compliance values and the normalized mean against
exp_011 at full precision. Use the 2D traces and 3D steps 0–3 as controls,
and record feasibility and occupied fraction for all proposals.
