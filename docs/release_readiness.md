# Research Preview release readiness

Candidate version: 1.0.0rc2. This is a research preview, not production engineering software or a stable public package. No tag or registry publication is implied by candidate metadata.

## Release gates

1. CPU regression suite and fresh one-command flagship run (actual Point-E inference, Qwen revisions, frozen evaluation, report).
2. Compile and targeted static checks for syntax and undefined-name errors; local Markdown link validation; wheel and source distribution build.
3. Clean wheel-only installation outside the checkout, no model weights, actual numerical proposal and research smoke. Confirm bundled worker, research program and MIT license.
4. CPU regression coverage on the declared minimum Python 3.9 and previously verified Python 3.12. This matrix is for the lightweight core, not all optional dependencies. Optional model workflows are Linux/Python 3.12 unless otherwise documented.
5. Current claims distinguish verified inference, archived replay, optional integration, scientific negative results, and remaining limitations.

The original broad package bounds permit future dependency changes, while requirements.txt captures the CPU reference versions. The audit uses that reference environment. The full optional model environments and upstream checkpoints are not bundled. The targeted Ruff checks are not a full style or static type audit; no comprehensive security review or Windows/macOS optional-model verification is implied. Historical archived evaluator hashes and files remain unchanged; current controller fingerprints intentionally differ. Replay earlier evidence at its original revision.

The [article](../article/README.md) documents the original verified results. [Known limitations](limitations.md) are release-critical; stable LLM superiority and converged meshes have not been established. Actual release acceptance requires recorded successful workflows on the final candidate, not merely the existence of this checklist.

The historical rc.1 flagship run [46403819521](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46403819521) and release audit [46405980053](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46405980053) are not acceptance evidence for rc.2. The current candidate must repeat both gates on the final main commit. The audit and fresh flagship run on candidate version changes on main, or via manual dispatch; ordinary pushes do not publish. The flagship uses the recorded key Linux/Python 3.12 CPU reference constraints and exact CLIP pin. For publication, explicitly dispatch the release audit on main with publish=true and the successful exact-commit flagship run ID. The gate rejects other revisions, non-main runs, failed workflows and existing release tags. It archives the raw flagship evidence, offline report and SHA256SUMS. No PyPI publication is performed.
