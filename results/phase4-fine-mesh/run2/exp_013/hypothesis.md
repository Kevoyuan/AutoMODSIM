# Extend supported reinforcement across successive swaps

In accepted exp_008, the fifth 3D proposal at 75% volume lowered compliance
from 0.015828403 to 0.015828086 for seed 11 and from 0.016473987 to
0.016246359 for seed 29. Exp_010's mandatory two-cell receiver patches
improved seed 11 to 0.015817956, while seed 29's final best rose to
0.016363305. Its normalized mean increased to 1.56210073005311.
These results motivate testing adjacent additions when each cell earns
its own reinforcement score from the incumbent.

In the fifth 3D proposal, keep the first swap ranking from exp_008. After
each addition, record its base reinforcement score from the smoothed
energies on its occupied incumbent faces. Give later eligible receivers
a bonus equal to half the smaller of their own base score and the
strongest face-adjacent addition's base score. Each receiver still needs
two surviving incumbent faces and must pass the existing donor and
connectivity checks. The bonus lets a supported patch emerge over
successive swaps.

Test against exp_008 on both development cases and seeds 11 and 29 with
the same controller budgets. Predict a normalized mean improvement
greater than 1e-9 from 1.5597641324075944, with feasible results in all
four runs. Compare the final 3D compliance for each seed against its
exp_008 value and the final masks against the accepted proposals to
check whether the bonus changed the exchange sequence.
