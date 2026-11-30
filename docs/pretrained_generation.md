# Pretrained topology generation: OAT inference-only

The first neural integration targets the official Optimize Any Topology (OAT, NeurIPS 2025) models, rather than assuming MIT TopoDiff weights can load into NVIDIA's port. OAT publishes the neural-field autoencoder and latent diffusion model on Hugging Face and its code documents pretrained loading. This is a **separate model backend**, not a PhysicsNeMo neural model.

- Code: https://github.com/ahnobari/OptimizeAnyTopology (pinned commit `dc5e817497eb7d5517f93b7c79ea463ab2761082`)
- Autoencoder: https://huggingface.co/OpenTO/NFAE
- Diffusion: https://huggingface.co/OpenTO/LDM
- Paper: https://arxiv.org/abs/2510.23667
- Model checkpoint metadata/terms: consult each original repository; the LDM card does not provide a complete license declaration. No upstream code or weights are redistributed by AutoMODSIM. Do not assume the repository MIT license extends to these assets.

## CPU quickstart (optional, separate environment)

```sh
git clone https://github.com/ahnobari/OptimizeAnyTopology.git /tmp/oat
git -C /tmp/oat checkout dc5e817497eb7d5517f93b7c79ea463ab2761082
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[generative,physicsnemo]'
automodsim-oat --upstream /tmp/oat --out runs/oat \
  --samples 1 --steps 5 --threads 2 --physicsnemo-check
```

The public weights are substantial (roughly 0.7B diffusion parameters plus 59M autoencoder parameters), so allow several GB of download, disk and RAM; CPU timing must be measured. This uses the official model classes and DDIM inference path, without training or loading training data. The adapter resolves precise Hub revisions, downloads only JSON and safetensors, records SHA-256 hashes, rejects mismatched diffusion weights, and does not fall back to random weights. Optional revision flags pin subsequent reproduction. The smoke run uses five denoising steps to limit CPU cost; it does not reproduce the paper's full sampling protocol.

## Physical interpretation

The generated problem is a rectangular 2D cantilever. Its conditioning consists of normalized aspect ratio, target 65% material fraction, fixed left nodes and right-edge distributed vertical load records. The independent physical solve uses a 10 N resultant and the repository's original material constants. The model's original training normalization and convention are followed by explicit row/column alignment and grid averaging; this new conditioning case is an exploratory adapter case rather than a reproduced published benchmark. No full OpenTO dataset is required.

The raw neural field is archived unchanged. A deterministic density-ranked shortest-path and connected growth projection preserves the support/load pads and exactly the discretized volume cap. This post-processing may change the topology, and the final FE metrics describe the **projected** design, not raw diffusion output. The same projection and evaluation apply to a seeded random density baseline.

The 2D mask is also extruded to a 3D voxel body, triangulated into real tetrahedra and solved using the existing 3D linear elastic FEM. If requested, PhysicsNeMo-Mesh independently measures the volume of those exact tetrahedra. This is **2D neural topology generation + 3D reconstruction and FEM**, not native 3D diffusion or PhysicsNeMo implicit meshing of the generated density. No differentiable physics guidance is claimed.

The output directory includes resolved checkpoint hashes, conditions, raw and aligned density arrays, projected masks, 2D/3D FEM fields and actual measured metrics. A matched random baseline is a smoke comparison only, not evidence of general superiority. The model-independent unit tests use non-neural fixtures and do not claim inference.

## Verification

The optional GitHub Actions workflow attempts an actual checkpoint download, strict model loading, conditional CPU sampling and independent FEM/PhysicsNeMo volume evaluation. It is not part of the lightweight core CI. Until its complete run succeeds, mark neural inference as runtime-unverified. Download, model API, license or memory problems must be reported rather than silently substituted. TopoDiff CPU inference, native 3D pretrained generation and integration into the mutable outer research loop remain future work.

## Verified PR #6 inference

The Linux CPU workflow loaded the real checkpoints (NFAE 58,977,926 parameters, LDM 677,910,147 parameters). One sample at five DDIM steps took 11.148 s, excluding model load. OAT vs random projected 3D compliance was 1.062324 vs 0.346638 N mm, respectively, at the same 64.583% discrete material fraction. Both had a 186 mm³ PhysicsNeMo mesh volume check. The neural sample was worse, not a positive result. [Verified workflow](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46313501640).

## Fixed-pool neural autoresearch

The next research task freezes both pretrained and seeded random candidates before any FEM evaluation. Official model revisions are pinned to the successful run. Generation and projection cost is recorded separately from the solver budget; every algorithm sees the same pool, and the same exact material cap and 3D solver. The engine allows selecting a candidate or a single material swap from a previously evaluated design. Raw model fields, aligned fields, masks and their checksums are retained. The loader rechecks hashes and reproduces alignment/projection. This is an integrity/reproducibility mechanism, not a secure proof of third-party inference.

```sh
automodsim-neural-research pool --upstream /tmp/oat --out runs/neural-pool \
  --count 3 --steps 5 --seeds 11 29
automodsim-neural-research research --pool runs/neural-pool --out runs/neural-research \
  --budget 2 --iterations 4 --total-fem 16
```

The four human-authored policies are random-density selection, neural-density selection, mixed-source approximate bending-stiffness ranking, and ranking followed by an energy-guided material swap. Every revision must complete the same FEM budget per seed and obtain a feasible result in every group to receive a score. A duplicate/invalid geometry consumes a proposal but not a solve and causes the fixed-budget episode to be incomplete. Mean best 3D compliance is minimized. The external coding-editor contract can change the selection/refinement algorithm; use `--agent-env HOME --agent-env CODEX_HOME --agent-command automodsim-codex-editor` after the research options. Live LLM invocation remains unverified.

The shared pool uses a single engineering problem with multiple development seeds, not independent held-out geometry. The proxy does not run FEM and is not guaranteed accurate. The fixed pool excludes new model sampling during the outer loop, so this is not diffusion-sampler research or physics-gradient guidance. All methods share the upfront neural generation cost for this comparison; a random-only standalone method need not incur it. No statistical superiority or native 3D neural generation is claimed. The optional CI executes a real multi-sample pool and all four policies; check the new run before claiming verified results.

## Live algorithm research

PR #7 successfully completed the four fixed-pool policies at equal FEM counts. The optional [local coding-model workflow](live_llm_discovery.md) now attempts genuine evidence-conditioned algorithm synthesis; consult its actual CI result before claiming a live model completed the physical evaluation.

The optional [physics-guided sampling experiment](physics_guided_sampling.md) now attempts latent corrections during DDIM denoising with a differentiable FE loss. It is distinct from the fixed-pool autoresearch and requires its own live verification.
