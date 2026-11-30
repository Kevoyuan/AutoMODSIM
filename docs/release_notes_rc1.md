# AutoMODSIM v1.0.0-rc.1 — Research Preview

An autonomous research framework for physics-guided generative 3D design. The outer loop studies design algorithms; the inner loop generates and evaluates feasible structures with independent physics.

## What's included

- Versioned numerical and native-3D research profiles, fixed evaluation budgets, acceptance and rejection, frozen independent evaluation and offline scientific reports.
- Native Point-E generation, OAT 2D topology generation, differentiable physics guidance, and verified PhysicsNeMo geometry integration.
- Real local Qwen formula and bounded Python-source discovery, conventional filtered SIMP, three-level mesh sensitivity and cross-problem evaluation.
- Optional official OAT3D GPU integration interface (CPU conditioning verified; model inference **not verified**). No model weights bundled.

## Evidence

The fresh flagship CPU workflow [46403819521](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46403819521) executed actual Point-E and Qwen inference, completed three new LLM strategies and 14 development plus 14 held-out independent refinement FEM evaluations, then exported the report. The development winner improved the strongest human reference by 0.61%, but did not beat the strongest reference on seed 47. The [fine-mesh audit](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46403228171) and [cross-problem transfer](https://github.com/Kevoyuan/AutoMODSIM/actions/runs/46403395150) do not establish stable LLM superiority or mesh convergence. See the [research article](https://github.com/Kevoyuan/AutoMODSIM/blob/main/article/README.md).

The release includes the Python wheel, source distribution, offline HTML report and SHA-256 checksums. Install the wheel with pip on Linux using Python 3.9 or 3.12; optional neural workflows require their separately documented upstream dependencies and checkpoint downloads. No PyPI publication is implied.

This is a research prerelease for small linear-elastic engineering benchmarks, not certified industrial software. The bounded code validators and subprocess controls are not a security sandbox. No production, arbitrary boundary-condition, or model superiority claim is made. Original AutoMODSIM code is MIT-licensed; external models retain their own terms.
