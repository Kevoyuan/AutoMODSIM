from dataclasses import asdict
import json
import sys
from unittest.mock import patch

import numpy as np

from toporesearch.baselines import REFERENCE_BESO_SOURCE
from toporesearch.outer_baselines import (
    DEFAULT_GENOME,
    PRIOR_FAMILIES,
    render_candidate_source,
    sample_random_genome,
)
from toporesearch.outer_study import run_outer_loop
from toporesearch.problems import (
    CASES,
    MountingBracketProblem,
    SimplySupportedProblem,
    validate,
)


def test_outer_genome_compiles_standalone_and_satisfies_all_bc_types():
    problems = [
        CASES["cantilever_3d"],
        SimplySupportedProblem("bridge", (10, 5, 3), fraction=0.65, load_axes=(1,)),
        MountingBracketProblem("mount", (9, 6, 3), fraction=0.70, load_axes=(1, 2)),
    ]
    for fam in PRIOR_FAMILIES:
        genome = dict(DEFAULT_GENOME, prior_family=fam)
        src = render_candidate_source(genome)
        assert "toporesearch" not in src
        ns = {}
        exec(compile(src, f"{fam}.py", "exec"), ns)
        fn = ns["propose_design"]
        for p in problems:
            dom = p.domain()
            req = dict(
                step=0,
                seed=11,
                domain=dom.tolist(),
                pads=p.pads().tolist(),
                target=int(dom.sum() * p.fraction),
                best=None,
                problem={**asdict(p), "bc_type": p.bc_type},
            )
            resp = fn(req)
            mask = validate(p, resp["mask"])
            assert mask.sum() <= req["target"]


def test_non_llm_outer_loops_keep_valid_improvements_and_match_budget(tmp_path):
    dev_cases = {
        "bridge": SimplySupportedProblem("bridge", (8, 4, 3), fraction=0.65, load_axes=(1,)),
        "mount": MountingBracketProblem("mount", (8, 5, 3), fraction=0.70, load_axes=(1,)),
    }
    for mode in ("evolution", "random_search"):
        out = tmp_path / mode
        summary = run_outer_loop(
            out,
            dev_cases=dev_cases,
            dev_seeds=(11,),
            iterations=3,
            episode_budget=3,
            initial_source=REFERENCE_BESO_SOURCE,
            editor_cmd=[sys.executable, "-m", "toporesearch.outer_baselines", "--mode", mode, "--seed", "77"],
            experiment_seconds=60,
        )
        assert summary["status"] == "complete"
        assert summary["fem_calls"] == 3 * 2 * 3  # iterations * cases * episodes
        assert summary["baseline_score"] == 1.0
        history = json.loads((out / "history.json").read_text())
        assert len(history) == 3
        assert history[0]["decision"] == "keep"
        assert (out / "accepted.py").is_file()


def test_outer_loop_rolls_back_invalid_editor_and_flags_evaluator_tampering(tmp_path):
    dev_cases = {"tiny": CASES["cantilever_2d"]}
    bad_editor = tmp_path / "bad_editor.py"
    bad_editor.write_text(
        "from pathlib import Path\n"
        "Path('hypothesis.md').write_text('Broken proposal')\n"
        "Path('design.py').write_text('def propose_design(r): return {\"mask\": []}')\n"
    )
    out = tmp_path / "run_bad"
    summary = run_outer_loop(
        out,
        dev_cases=dev_cases,
        dev_seeds=(11,),
        iterations=2,
        episode_budget=2,
        initial_source=REFERENCE_BESO_SOURCE,
        editor_cmd=[sys.executable, str(bad_editor)],
        experiment_seconds=30,
    )
    assert summary["winner"] == "exp_000"
    assert (out / "accepted.py").read_text() == REFERENCE_BESO_SOURCE
    history = json.loads((out / "history.json").read_text())
    assert history[1]["decision"] == "discard"

    # Under-budget revision (1 valid call then invalid masks) must never be kept even with low score
    under_editor = tmp_path / "under_editor.py"
    under_editor.write_text(
        "from pathlib import Path\n"
        "Path('hypothesis.md').write_text('Under-budget cheater')\n"
        "Path('design.py').write_text("
        "'def propose_design(r):\\n"
        "    if r[\"step\"] == 0:\\n"
        "        return {\"mask\": [[1 if y == 0 or y == 5 or x == 0 or x == 15 else 0 for y in range(6)] for x in range(16)]}\\n"
        "    return {\"mask\": []}\\n'"
        ")\n"
    )
    out_under = tmp_path / "run_under"
    under_summary = run_outer_loop(
        out_under,
        dev_cases=dev_cases,
        dev_seeds=(11,),
        iterations=2,
        episode_budget=3,
        initial_source=REFERENCE_BESO_SOURCE,
        editor_cmd=[sys.executable, str(under_editor)],
        experiment_seconds=30,
    )
    under_hist = json.loads((out_under / "history.json").read_text())
    assert under_hist[1]["decision"] == "discard"
    assert under_hist[1]["score"] is None
    assert "under-budget" in (under_hist[1]["error"] or "")
    assert under_summary["winner"] == "exp_000"

    out_tamper = tmp_path / "run_tamper"
    with patch("toporesearch.outer_study.study_fingerprints", side_effect=[{"a": "1"}, {"a": "2"}]):
        tampered = run_outer_loop(
            out_tamper,
            dev_cases=dev_cases,
            dev_seeds=(11,),
            iterations=1,
            episode_budget=1,
            initial_source=REFERENCE_BESO_SOURCE,
            editor_cmd=None,
            experiment_seconds=30,
        )
    assert tampered["stop"] == "protected evaluator changed"
    assert tampered["status"] == "failed"
