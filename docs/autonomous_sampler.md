# Autonomous sampler discovery

PR #10 verified frozen OAT sampling with differentiable 2D elasticity. For seeds 11 and 29, mean final 3D compliance decreased from 1.004684 to 0.890297 N mm at five DDIM steps; mean sampling time increased from 22.07 to 119.53 seconds. The unguided implementation matched upstream exactly. [Actual workflow](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46326331786).

The next optional experiment allows the pinned local Qwen coding model to invent two bounded arithmetic control laws, not arbitrary executable code: the latent correction magnitude and the soft volume-penalty weight. The former can depend on current soft fraction, compliance ratio, gradient RMS and progress; the latter can depend on previous fraction, ratio and progress. The grammar is restricted and values are clipped to declared ranges; raw and applied controls are logged. The volume penalty is held fixed during each gradient computation. It is not differentiated through its previous-state control law.

Two human references use linear 0.05*progress and constant 0.03 strength, both with volume weight 30. At five steps these have equal sum of scalar strengths. Two subsequent revisions use actual LLM inference from measured development evidence. Each revision has two paired seeds, five denoiser calls and five soft 2D FEM solves per seed, and one independent final binary 3D FEM per seed. The full planned experiment has 40 denoiser calls, 40 soft FEM calls and eight final 3D FEM calls, plus one shared solid reference solve. Runtime and checkpoint loading are not equal by construction. The models are frozen; the coding model runs in a separate process between OAT evaluations. Duplicate or invalid formulas are discarded without fallback. Incomplete revisions cannot receive a score. Earlier results are not overwritten.

```sh
automodsim-sampler-research research --upstream /tmp/oat --out runs/sampler \
  --seeds 11 29 --steps 5 --revisions 2 --seconds 2700
```

The acceptance criterion is mean final projected 3D compliance, lower is better. The two formulas, raw model output, prompt, model hashes, actual applied controls, per-step gradients, final physical fields and decisions are retained. The workflow requires at least one actual model-generated control policy to complete the full budget. This is bounded algorithm discovery on development seeds, not held-out validation, native 3D diffusion, arbitrary loss-code synthesis, training, or evidence of improved performance before the run succeeds. The existing unguided and guided CLI remains compatible.

## First real attempt

Both fixed references completed (linear 0.890297, constant 0.828621 N mm). Qwen returned a semicolon-separated single line twice; both responses were rejected before FEM. The parser now accepts a known label after a semicolon without modifying formula text. Duplicate, unsafe and incomplete policies remain rejected; the CI requires fresh live output. [Original run](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46368993882).
