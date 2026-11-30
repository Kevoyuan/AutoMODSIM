# Flagship fresh native research demo

The scope is an autonomous algorithm research framework, not model accumulation. The flagship uses the existing native 3D profile and pinned official Point-E and Qwen weights. It generates both development and held-out candidate fields from scratch, evaluates independent physics, performs live bounded material-swap discovery, freezes all completed policies and compares them without editor feedback on the held-out seed, and exports an offline scientific report.

Run from the repository root with the documented Point-E prerequisites and pinned checkout:

    git clone https://github.com/openai/point-e.git upstream-point-e
    git -C upstream-point-e checkout fc8a607c08a3ea804cc82bf1ef8628f88a3a5d2f
    pip install -e '.[physicsnemo,llm,dashboard]' -e ./upstream-point-e
    python -m pip install --no-deps --force-reinstall 'clip @ git+https://github.com/openai/CLIP.git@d05afc436d78f1c48dc0dbf8e5980a9d471f35f6'
    git -C upstream-point-e clean -fd
    automodsim research --config configs/flagship-demo.json --out runs/flagship

Install CPU PyTorch and torchvision first using the official CPU package index. The git clean command removes untracked installation artifacts; use it only in the dedicated upstream checkout. The report is at runs/flagship/report.html and pipeline.json records new/archived stage provenance. The config has one development seed (11), one disjoint held-out seed (47), four attempted LLM revisions, a fixed two-FEM refinement budget and two soft guidance calls per guided sample. It uses the fixed rectangular dual-load problem and generic Point-E prior; it does not offer arbitrary engineering-conditioned generation or OAT3D inference. A failed stage or zero completed LLM revisions fails the pipeline. No archived inference or reference-only fallback is allowed. Fresh inference can be computationally expensive on CPU; workflow artifacts exclude model checkpoint caches.

The dedicated CPU workflow checks new-stage provenance, actual 4096-point outputs, recorded checkpoint and raw model-response hashes, matched independent FEM budgets and HTML export. The workflow must complete before claiming a verified fresh flagship run; the earlier archive replay remains a separate reproducibility test. Scientific results in the article refer to their original measured runs, not to this new pending experiment.
