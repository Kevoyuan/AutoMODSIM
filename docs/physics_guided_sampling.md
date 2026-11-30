# Physics-guided diffusion sampling

The previous neural studies only use physical feedback after generation. This optional CPU sampler uses the pinned official OAT DDIM schedule, frozen diffusion model and frozen neural-field decoder. It differentiates through the decoder and a soft-density plane-stress FE solve, not through the denoiser. The full-domain triangular mesh uses the original P1 element matrices, fixed clamp, distributed load and SIMP stiffness interpolation E(rho)/E0 = 0.001 + 0.999 rho^3. End pads are fixed at density one.

The guidance objective is log(C_soft/C_solid) + 30 (mean(rho)-target)^2. The density is a smooth sigmoid of the aligned decoder output; it is not the final discrete geometry. At each step compute the gradient with respect to the estimated clean latent and subtract a bounded RMS-normalized correction from the next DDIM state, with a linear step taper. This is a heuristic latent correction, not an exact posterior score or guaranteed descent of final compliance. No weights are trained. The non-VQ decoder requirement is explicit.

```sh
automodsim-guided-oat --upstream /tmp/oat --out runs/guided --seeds 11 29 --steps 5 --strength 0.05
```

The study pairs seeds and sampling schedules with unguided OAT. The zero-guidance reimplementation must numerically reproduce the upstream sampler before guided results are credited. Both final raw outputs use identical connected volume projection and independent binary 2D/3D FEM. The extra soft FE solves and final solves are counted separately; the guided method is not compute-matched to unguided sampling. The upstream parity replay is additional unscored inference. The smoke run fixes the strength in advance, reports negative results as-is, and does not tune on held-out geometry. The final body is extruded 2D neural topology, not native 3D diffusion. PhysicsNeMo implicit meshing remains a separate verified backend.

Tests check full solid compliance against the original solver, autograd against finite differences, and density layout. The dedicated workflow requires actual checkpoint inference, nonzero latent gradients, different generated fields, baseline parity and independent final FEM. Until the workflow passes, runtime integration remains unverified. No superiority or industrial validation is implied.

## Verified result and next research stage

PR #10 completed the real paired CPU study. Mean final 3D compliance decreased from 1.004684 to 0.890297 N mm, with five extra soft solves per guided sample and roughly 5.4x sampling time. This is a two-seed development comparison, not generalization evidence. [Run](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46326331786). The [autonomous sampler protocol](autonomous_sampler.md) extends the same fixed evaluator to LLM-generated control laws.
