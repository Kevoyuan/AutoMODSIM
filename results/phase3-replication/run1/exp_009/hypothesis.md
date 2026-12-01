# Hypothesis

Recomputing local support after each cell swap in the final 2D proposal
will lower final-proposal compliance on at least one development seed
without worsening best compliance on either 2D seed. I predict 20 feasible
proposals and a normalized mean best compliance below 1.3106747427779689,
using the existing five proposals per case and seed.

In exp_007, the last 2D exchange reduced compliance from 0.15465040 to
0.15057378 on seed 11 and from 0.15420305 to 0.14822551 on seed 29, all at
75% volume. The existing final exchange ranks the full batch once, so later
swaps use priorities computed before earlier changes to cell support.
The new exchange uses the same swap budget and the incumbent's measured
energies. After each successful swap, it recomputes occupied face counts.
A vacant cell gains priority when it borders energetic cells with few
occupied neighbors. A donor incurs a higher removal cost when its removal
would reduce support for those cells. Each addition keeps its strongest
original contact, and each deletion preserves face connectivity.

Compare per-proposal feasibility, occupied fraction, final-proposal
compliance and best compliance on both seeds against exp_007 at full
precision. The first four 2D proposals and all 3D proposals serve as
controls. The controller applies its existing retention rule.
