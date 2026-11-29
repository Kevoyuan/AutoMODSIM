# Live LLM algorithm discovery

PR #7 executed real OAT inference and 16 3D solves at matched budgets. Random, neural-only, mixed ranking and hybrid scored 0.276436, 1.004684, 0.276436 and 0.220449 N mm respectively. The hybrid improved on the random baseline; this is one physical case with two development seeds. [Run](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46318999320).

The next optional workflow uses the real [Qwen2.5-Coder-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B-Instruct) checkpoint on CPU. It requires no API key or training. The checkpoint revision is pinned; actual output, input prompt, token counts, weight and response hashes, hypothesis, source and diff are retained. The model receives compact measured per-candidate evidence and accepted source. It invents two arithmetic rules: initial candidate ranking and material-swap ranking. The compiler permits a deliberately restricted arithmetic grammar. This is bounded algorithm discovery, not unrestricted code generation; the existing authenticated Codex adapter remains the option for full Python edits. The trusted controller owns projection, constraints, evaluation, comparison and rollback.

```sh
python -m pip install -e '.[generative,llm]'
automodsim-neural-research pool --upstream /tmp/oat --out runs/live-pool --count 3 --steps 5 --seeds 11 29
automodsim-neural-research research --pool runs/live-pool --out runs/live-research \
  --reference-suite --iterations 6 --budget 2 --total-fem 24 --seconds 1500 \
  --agent-env HOME --agent-env HF_HOME --agent-command automodsim-local-editor --threads 2 --max-tokens 180
```

All four original baselines run first, followed by two model-generated revisions. Each complete revision has four real FEM calls (two per seed), evaluated on the same frozen candidate pool. An invalid or unchanged formula is rejected rather than replaced with a canned rule. The workflow explicitly fails if no real model-generated revision completes the full budget. A valid but worse algorithm is a scientifically meaningful negative result. Do not equate successful model inference with an improved algorithm or held-out generalization. The small CPU model may fail to follow the output contract; download and generation time are not free even if no API bill is incurred. No secrets are passed and the dedicated workflow uses read-only repository permissions. The generic external editor and proposal worker remain trusted-local execution, not a security sandbox.

## First real model attempt and contract repair

The first live workflow actually loaded Qwen and generated two distinct formula responses (53 and 59 output tokens). Both used the undefined rank feature `max_width`, so the strict compiler rejected both; neither reached FEM. All four human-authored references completed 16 solves. The integration therefore correctly failed, rather than counting a baseline or replacing the output. [Failed live workflow](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46320239360).

The next revision explicitly computes and exposes the maximum interior section width, alongside minimum and mean interior widths, with the full-section roughness still including pad transitions. This avoids an identically full-width maximum caused by the mandatory end pads. Unknown features remain rejected and the validation result/error is archived in model.json. The prompt describes the feature and safe denominators. A regression fixture exercises the previously rejected expression, separately from live inference. The rerun must produce fresh model output and complete FEM independently; the old response is not a fallback. This is a development-contract repair, not held-out evaluation or evidence of improved compliance.

## Verified live results

PR #8 successfully ran both real Qwen-generated revisions with four FEM calls each. Hybrid remained best at 0.220449 N mm; the two LLM revisions scored 0.221292 and 0.596178 N mm and were discarded. All six revisions completed 24 FEM calls. [Verified workflow](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46320688212). See [independent held-out evaluation](neural_heldout.md) for the next protocol.
