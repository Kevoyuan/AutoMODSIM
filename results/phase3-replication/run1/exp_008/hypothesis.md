# Hypothesis

At 3D step 3, filling two adjacent vacancies as a single exchange will
improve compliance on at least one development seed relative to exp_007's
step-3 proposal. I predict 20 feasible proposals and a normalized mean
best compliance below 1.3106747427779689 with five proposals per case and
seed (11 and 29).

In exp_007, both 3D step-3 proposals occupied 75% of the domain. Seed 11
regressed from 0.01427946 to 0.01454710, while seed 29 improved from
0.01453442 to 0.01428175. The final two contact-preserving exchanges
improved both incumbents to 0.01416132 and 0.01424125. The 2D step-3
exchange improved both seeds, so this experiment targets 3D step 3.

Independent frontier rankings can miss pairs of vacancies that together
connect energetic occupied regions. Each vacancy in the pair must have
its own occupied face contact. The weaker of the two strongest contact
energies ranks the pair. Both additions enter together, with their face
contacts protected while low-energy donors are removed. A failed
deletion sequence discards the entire pair. If no pair can be placed,
the existing step-3 exchange is used.

Use the controller to record the operation, feasibility, volume fraction
and compliance for each proposal, and compare the final normalized mean
against exp_007. The step-3 prediction requires a paired exchange to
beat 0.01454710 for seed 11 or 0.01428175 for seed 29, using the full
precision in evidence.json. The normalized mean and feasibility
predictions are evaluated separately under the existing retention rule.
