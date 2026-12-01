from toporesearch.ablation import get_ablation_variants, run_ablation_episode
from toporesearch.problems import CASES


def test_ablation_variants_produce_feasible_checkpoints():
    variants = get_ablation_variants()
    assert set(variants) == {
        "random",
        "ai_prior_only",
        "reference_beso",
        "ai_prior_plus_ref_beso",
        "phase6_iso_no_sym",
        "full_phase6",
    }
    problem = CASES["cantilever_2d"]
    for name, fn in variants.items():
        res = run_ablation_episode(
            problem,
            fn,
            fem_budget=6,
            checkpoints=(1, 3, 6),
            audit_checkpoints=(1, 6),
            seed=53,
        )
        assert res["fem_calls"] == 6, name
        assert res["best_compliance_r1"] is not None, name
        assert set(res["checkpoints"]) == {"1", "3", "6"}
        assert set(res["checkpoint_masks"]) == {1, 6}
        assert res["checkpoints"]["6"]["best_compliance_r1"] <= res["checkpoints"]["1"]["best_compliance_r1"]


def test_ai_prior_variants_share_identical_step1_geometry():
    variants = get_ablation_variants()
    problem = CASES["cantilever_3d"]
    r_prior = run_ablation_episode(problem, variants["ai_prior_only"], fem_budget=1, checkpoints=(1,), audit_checkpoints=(1,))
    r_ref = run_ablation_episode(problem, variants["ai_prior_plus_ref_beso"], fem_budget=1, checkpoints=(1,), audit_checkpoints=(1,))
    r_iso = run_ablation_episode(problem, variants["phase6_iso_no_sym"], fem_budget=1, checkpoints=(1,), audit_checkpoints=(1,))
    r_full = run_ablation_episode(problem, variants["full_phase6"], fem_budget=1, checkpoints=(1,), audit_checkpoints=(1,))
    sha = r_full["checkpoints"]["1"]["winner_mask_sha256"]
    assert r_prior["checkpoints"]["1"]["winner_mask_sha256"] == sha
    assert r_ref["checkpoints"]["1"]["winner_mask_sha256"] == sha
    assert r_iso["checkpoints"]["1"]["winner_mask_sha256"] == sha
