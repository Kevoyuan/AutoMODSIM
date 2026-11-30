# Soft mirror symmetry during 3D trimming

At 75% occupancy, exp_014's mirror-paired deletions lowered opening 3D
compliance from 0.01551324 to 0.01476502 for seed 11 and from 0.01559392
to 0.01474054 for seed 29. Its best scores of 0.01425594 and 0.01421400
fell short of exp_009's 0.01414979 and 0.01419017. This suggests lateral
symmetry can help the opening geometry, while requiring paired deletions
may give up useful single-cell moves.

I hypothesize that charging for unmatched lateral mirror pairs during
single-cell trimming will lower both mean opening and mean best 3D
compliance relative to exp_009. When the pad-containing component and pads
are reflection-symmetric, add the change in unmatched-pair count weighted
by 0.5 divided by the domain section size to each deletion's existing
cut and web cost. A deletion can pay that cost to break symmetry or earn
it back by resolving an unmatched pair. The coefficient is a proposed
surrogate weight. Incumbent exchanges use the existing energy and cut
ranking so they can refine the opening independently of this penalty.

Using the same five proposals per run on seeds 11 and 29, predict a 3D
mean opening below 0.01555358 and mean best below 0.01416998, comparing
against the unrounded exp_009 traces. Predict the same 2D traces and 20
feasible proposals. Apply the existing acceptance gate, which requires
a feasible result on each run and a normalized mean best compliance
more than 1e-9 below 1.3148525330887781.
