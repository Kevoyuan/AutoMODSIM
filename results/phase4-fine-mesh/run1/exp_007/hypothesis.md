# Local material relocation in the final refinement

In exp_003, step 4 raised compliance from 0.16150134 to 0.17071998
in both 2D runs and from 0.01602079 to 0.01667461 in 3D seed 11.
It improved 3D seed 29 from 0.01621123 to 0.01596385. The single-cell
bridge move in exp_006 brought the 2D step-4 result to 0.16187951 and
improved the 3D seed-11 incumbent to 0.01598492, but reached only
0.01601194 in 3D seed 29. These outcomes suggest testing a small move
that keeps material close to its original load path. The traces show
the effect of whole proposals.

Keep exp_003 through step 3. At step 4, enumerate relocations from an
occupied non-pad cell to a boundary vacancy within two face steps
through the design domain. Rank pairs by the existing incumbent-energy
and geometric scores plus 0.35 times the normalized net bending cost
change. Evaluate removal after tentative addition so the pair accounts
for compensation within a section. Submit the highest-ranked connected
relocation. The two-step radius limits material transfer between
distant sections while allowing a cell to move around a local corner.

On both development cases and seeds 11 and 29 with five proposals per
run, predict 20 feasible proposals and a normalized mean below
1.444872855971495 by more than 1e-9. Compare the four best compliances
against 0.16150134092585297 for each 2D seed, 0.0160207941086628 for
3D seed 11 and 0.015963847348486996 for 3D seed 29. Also test whether
the worst step-4 regression relative to its incumbent falls below
exp_003's 5.71%. The controller measures compliance and applies the
existing acceptance rule.
