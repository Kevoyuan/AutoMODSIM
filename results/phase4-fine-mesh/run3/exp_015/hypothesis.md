# Hypothesis

At step 1 on the 3D development cantilever, a volume-neutral single-cell
swap that preferentially reinforces sparse spanwise interfaces will reduce
compliance below the incoming incumbent for at least one of seeds 11 and 29.
Over the existing five proposals per case and seed, require a feasible best
result for all four runs and a normalized mean best compliance improvement
greater than 1e-9 from exp_012's 1.4066259246499093.

In exp_012, the 3D step-1 energy exchanges scored 0.016282369 and 0.016297441
against incoming best scores of 0.015975288 and 0.015974794, respectively.
The step-3 axial bridges reached 0.015847990 and 0.015856038 at the same
75% volume fraction. In exp_014, an earlier gap repair improved the
seed-29 incumbent but produced a slightly worse final best than exp_012.
This motivates measuring both the immediate effect and the downstream best.

Enumerate single-cell additions with axial support and pair each with a
non-pad donor. Rank the swaps by contact energy, donor energy, geometric
prior, and the change in spanwise face counts. The logarithmic face-count
term favors a new face at a sparse interface over one at a dense interface.
Charge for the donor's lost faces, reject deletion of an interface's final
face, and verify face connectivity before proposing a swap. Return the
incumbent if no feasible swap has positive surrogate gain. Compare the
controller's step-1 compliance and final best with exp_012 for each seed,
and use the returned method to identify any incumbent fallback.
