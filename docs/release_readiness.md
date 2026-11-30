# Research Preview release readiness

Candidate version: 1.0.0rc1. This is a research preview, not production engineering software or a stable public package. No tag or registry publication is implied by candidate metadata.

## Release gates

1. CPU regression suite and fresh one-command flagship run (actual Point-E inference, Qwen revisions, frozen evaluation, report).
2. Compile and targeted static checks for syntax and undefined-name errors; local Markdown link validation; wheel and source distribution build.
3. Clean wheel-only installation outside the checkout, no model weights, actual numerical proposal and research smoke. Confirm bundled worker, research program and MIT license.
4. CPU regression coverage on the declared minimum Python 3.9 and previously verified Python 3.12. This matrix is for the lightweight core, not all optional dependencies. Optional model workflows are Linux/Python 3.12 unless otherwise documented.
5. Current claims distinguish verified inference, archived replay, optional integration, scientific negative results, and remaining limitations.

The original broad package bounds permit future dependency changes, while requirements.txt captures the CPU reference versions. The audit uses that reference environment. The full optional model environments and upstream checkpoints are not bundled. The targeted Ruff checks are not a full style or static type audit; no comprehensive security review or Windows/macOS optional-model verification is implied. Historical archived evaluator hashes are deliberately preserved by avoiding changes to protected controller files.

The [article](../article/README.md) documents the original verified results. [Known limitations](limitations.md) are release-critical; stable LLM superiority and converged meshes have not been established. Actual release acceptance requires recorded successful workflows on the final candidate, not merely the existence of this checklist.

The fresh flagship run [46403819521](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46403819521) passed, and the previous candidate audit [46405980053](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46405980053) passed on Python 3.9 and 3.12 (108 tests, 10 optional skips each). The final merged candidate must repeat the release audit. The one-time prerelease publication job is restricted to main, depends on both audit jobs, checks the exact verified flagship code/config, and preserves the verified report and package checksums. It does not overwrite existing releases. There is no PyPI publishing.
