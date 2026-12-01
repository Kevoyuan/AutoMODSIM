# Hypothesis

When a sampled 3D design at step 2 is disconnected, use that proposal to
reinforce gaps in the evaluated incumbent. I predict that the resulting
seed-29 step-2 compliance will beat its entering incumbent of 0.01484461
and that the normalized mean best compliance will improve by more than
1e-9 from exp_005's 1.3115564420117378. I expect all 20 proposals to remain
feasible at the existing five proposals per case and seed.

At 75% volume in exp_005, the 3D step-2 proposal reached 0.01427946 on
seed 11 and 0.05765483 on seed 29. Seed 29's sampled layout was disconnected
in exp_000. In exp_005, the final two contact-preserving exchanges improved
the 3D seed-29 incumbent from 0.01440085 to 0.01428155. These traces motivate
using the disconnected exploration slot for a small exchange that joins
occupied material across gaps in the current layout.

Rank vacant frontier cells by the sum of the weaker occupied-face energy
across each opposing pair of faces. Break ties by the existing two-contact
energy score, which also ranks candidates when no opposing pair has positive
energy. Place up to two spatially separated additions and preserve their
occupied contacts while removing low-energy donors. Check face connectivity
after each deletion and preserve the pads and volume cap.

Use the controller on both development cases and seeds 11 and 29. Record the
step-2 operation, the entering incumbent and proposal compliance, feasibility
and volume at every step, and the final normalized mean. Compare the 2D
traces and the 3D seed-11 trace with exp_005 as controls. The step-2 prediction
requires the gap-reinforcement branch to trigger for seed 29 and beat its
entering incumbent. Overall retention follows the existing controller rule.
