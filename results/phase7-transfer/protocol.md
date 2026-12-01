# Phase 7 frozen-strategy transfer protocol

The study tests the portability of the Phase 6 Run 1 strategy, selected by its development score. The source must match the SHA-256 of the kept development revision. No strategy is edited and no coding agent is called. The public calibration uses the existing long cantilever and L-bracket. Its cases and results stay separate from the final comparison.

## Comparisons and accounting

- The search uses the 1 mm design grid. The common budget is 24 charged FEM calls. A Phase 6 or hybrid proposal that fails geometry validation uses a proposal but no FEM call, up to 96 proposals per episode. One SIMP iteration uses one soft-density solve and one binary solve, for 12 iterations under the common budget. The main baseline on the rectangle is SIMP. The main baseline on the L-bracket is hybrid. The rectangle's hybrid results are secondary.
- For each winner, evaluate the same binary mask at 0.5 mm and approximately 0.333 mm in separate audits. Each audit charges one additional FEM call. A candidate qualifies for primary scoring only once the search reaches its fixed budget and both audits succeed. Keep partial rows and errors visible.
- Use one run per case for deterministic Phase 6 and SIMP. Use two fixed seeds, 53 and 83, for hybrid and summarize them by their median per case. Seeds are repeated searches within each case. The study has two geometries and two load configurations per geometry.
- For each case and audit spacing, report `100 × (baseline compliance − Phase 6 compliance) / baseline compliance`. Positive values favor Phase 6. Let the reporting margin be the largest absolute shift between the two audit levels in this paired percentage on the two public cases, rounded up to a whole percentage point, with a 2-point floor. Call an advantage robust to this mesh check only when both values exceed the margin. Apply the same rule with the opposite sign for a disadvantage. This margin is a numerical sensitivity check from two public examples.
- Report each case and all completion counts. Do not rank methods with a pooled score across domains. The comparisons are descriptive for these geometries, boundary conditions and budgets.

## Freeze and case selection

Freeze the exact settings, main baselines, strategy and evaluator hashes, public calibration references and measured margin before selecting the final case dimensions. For a preregistration SHA-256 written in hexadecimal, use the integer from digits 0–7 modulo 3 to index the rectangle options `(11,5,4), (12,4,4), (13,4,4)`. Use digits 8–15 modulo 3 to index the L-bracket options `(10,6,3), (10,7,3), (11,6,3)`. For each selected geometry evaluate a single transverse load along axis 2 and two independent transverse load cases along axes 1 and 2. Use the existing fixed x=0 end and opposing loaded end, with all other material and volume parameters inherited from the relevant built-in case. Final dimensions come from this rule once, with no case substitution based on results.

The changed dimensions and load combinations were excluded from the Phase 6 development and repeated A/B evaluations. The L-bracket still belongs to the existing cutout family. These cases are selected after freezing on the local machine and are reproducible from the archived protocol.
