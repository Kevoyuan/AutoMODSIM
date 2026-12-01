# Face-adjacent additions in final 3D refinement

In exp_011, the 3D step-4 exchanges reduced compliance from 0.01602079 to 0.01585562 for seed 11 and from 0.01621123 to 0.01590796 for seed 29. Both proposals were feasible at 75% volume. Exp_012 through exp_014 reproduced those compliance values while changing exchange scoring or first-move coverage. The observed gains motivate testing a different arrangement of added material.

I hypothesize that extending the first addition with a face-adjacent second cell will reduce final 3D compliance for at least one seed. The two added cells share a face, so they can extend the web or flange together and reach a vacancy beyond the incumbent frontier. From step 4 onward, the 3D search ranks connected first exchanges at distinct addition sites with a vacant face neighbor. It then restricts each second exchange to that neighborhood and ranks the pair using the existing energy, section inertia, and weighted axial face scores. Each intermediate layout must satisfy face connectivity.

Compare with exp_011 at five proposals per run on both development cases and seeds 11 and 29. Predict 20 feasible proposals, a lower step-4 3D compliance for at least one seed, and a normalized mean below 1.438109222182716 by more than 1e-9. The 2D reference best is 0.16108351936156276 for both seeds.
