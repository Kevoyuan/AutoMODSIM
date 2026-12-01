# Hypothesis

Replacing the final 3D exchange batch with at most two spatially separated, contact-preserving exchanges will reduce best compliance on at least one 3D seed and lower normalized mean best compliance by more than 1e-9 from exp_004's 1.3167501866753064. All 20 proposals should remain feasible under the existing five-proposal limit per case and seed.

In exp_004, the final 3D proposals had compliance 0.01490775 and 0.01572895 for seeds 11 and 29. Both were worse than their entering incumbents of 0.01427946 and 0.01440085. The same final exchange improved both 2D incumbents, from 0.15465040 to 0.15057378 and from 0.15420305 to 0.14822551. This motivates restricting the change to the final 3D proposal.

The revised exchange ranks void cells by the sum of their two strongest occupied face-contact energies. It retains an addition's occupied contacts while removing a low-energy non-pad donor, subject to a connectivity check. A second addition cannot share those contacts. The smaller batch tests whether concentrating changes on supported additions and limiting simultaneous deletions improves late refinement.

Use the controller on both development cases and seeds 11 and 29 with the existing budget. Compare final 3D proposal compliance with each entering incumbent, confirm feasibility and reproduction of the earlier proposals and 2D results, and compare normalized mean best compliance with exp_004.
