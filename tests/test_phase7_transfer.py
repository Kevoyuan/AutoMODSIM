import json
from pathlib import Path
import runpy
from unittest.mock import Mock, patch

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "results" / "phase7-transfer" / "evaluate.py"
SETTINGS = dict(budget=24, proposal_cap=96, seconds_per_stage=2,
                audit_refinement=2, check_refinement=3)


def test_simp_timeout_preserves_error_and_completed_solve_lower_bound(tmp_path):
    trial = runpy.run_path(str(SCRIPT))["trial"]
    trace = tmp_path / "trace.json"
    for contents, expected_calls in ((json.dumps([{}, {}]), 4), ("{", 0), (None, 0)):
        if contents is None:
            trace.unlink()
        else:
            trace.write_text(contents)
        optimize = Mock(side_effect=TimeoutError("search deadline"))
        audit = Mock()
        with patch.dict(trial.__globals__, optimize=optimize, audit_winner=audit):
            row = trial(tmp_path, "rectangle", None, "simp", 53, None, SETTINGS)
        assert row["complete"] is False
        assert row["error"] == "search deadline"
        assert row["fem_calls_lower_bound"] == expected_calls
        assert row["audit_status"] == "not_run"
        assert ("trace_error" in row) == (expected_calls == 0)
        audit.assert_not_called()


def test_incomplete_search_returns_original_evidence_without_audit(tmp_path):
    trial = runpy.run_path(str(SCRIPT))["trial"]
    search = Mock(return_value=dict(complete=False, error="worker timeout", fem_calls=3))
    audit = Mock()
    with patch.dict(trial.__globals__, comparison_row=search, audit_winner=audit):
        row = trial(tmp_path, "bracket", None, "phase6", 53, None, SETTINGS)
    assert row == dict(complete=False, error="worker timeout", fem_calls=3, audit_status="not_run")
    audit.assert_not_called()


def test_missing_checkpoint_trace_preserves_completed_audits(tmp_path):
    trial = runpy.run_path(str(SCRIPT))["trial"]
    search = Mock(return_value=dict(complete=True, error=None, fem_calls=24, compliance=0.2))
    audit = Mock(side_effect=[dict(audit_status="complete", audit_compliance=0.3),
                              dict(audit_status="complete", audit_compliance=0.4)])
    with patch.dict(trial.__globals__, comparison_row=search, audit_winner=audit):
        row = trial(tmp_path, "bracket", None, "phase6", 53, None, SETTINGS)
    assert row["complete"]
    assert row["audit_compliance"] == 0.3
    assert row["check_audit_compliance"] == 0.4
    assert row["search_checkpoints"] == {}
    assert "trace_error" in row


def test_frozen_plan_accepts_only_the_recorded_runner_revision():
    maintained = runpy.run_path(str(SCRIPT))
    frozen = runpy.run_path(str(SCRIPT.with_name("evaluate_frozen.py")))
    registered = json.loads(SCRIPT.with_name("preregistration.json").read_text())["evaluator_sha256"]
    assert frozen["evaluator_hashes"]()["phase7/evaluate.py"] == registered["phase7/evaluate.py"]
    runner = "phase7/evaluate.py"
    original = {"fem.py": "original fem", runner: registered[runner]}
    approved = {"fem.py": "original fem", runner: maintained["evaluator_hashes"]()[runner]}
    check = maintained["check_registered_evaluator"]
    check(original, original)
    check(original, approved)
    for changed in (dict(approved, **{"fem.py": "changed"}), dict(approved, **{runner: "changed"})):
        with pytest.raises(ValueError, match="evaluator changed"):
            check(original, changed)


def test_derive_cases_matches_archived_final_plan_and_rejects_tampering(tmp_path):
    mod = runpy.run_path(str(SCRIPT))
    reg_path = SCRIPT.with_name("preregistration.json")
    plan_path = SCRIPT.with_name("final-plan.json")
    reg = json.loads(reg_path.read_text())
    plan = json.loads(plan_path.read_text())
    assert mod["derive_cases"](reg) == plan["cases"]

    tampered = json.loads(plan_path.read_text())
    tampered["cases"]["rectangle_z"]["fraction"] = 0.80
    (tmp_path / "preregistration.json").write_text(reg_path.read_text())
    bad_plan = tmp_path / "final-plan.json"
    bad_plan.write_text(json.dumps(tampered))
    with pytest.raises(ValueError, match="preregistered selection rule"):
        mod["run"](bad_plan, tmp_path / "out", workers=1)


def test_run_completion_rejects_empty_missing_duplicate_or_underbudget_rows(tmp_path):
    mod = runpy.run_path(str(SCRIPT))
    is_complete = mod["is_run_complete"]
    expected = [("rectangle_z", "phase6", 53)]
    valid_row = dict(
        case="rectangle_z", strategy="phase6", seed=53, complete=True,
        fem_calls=24, audit_status="complete", check_audit_status="complete",
    )
    assert is_complete([valid_row], expected, SETTINGS) is True
    assert is_complete([], [], SETTINGS) is False
    assert is_complete([], expected, SETTINGS) is False
    assert is_complete([valid_row, valid_row], expected, SETTINGS) is False
    assert is_complete([dict(valid_row, fem_calls=16)], expected, SETTINGS) is False
    assert is_complete([dict(valid_row, check_audit_status="failed")], expected, SETTINGS) is False

    empty_plan = tmp_path / "empty-plan.json"
    empty_plan.write_text(json.dumps(dict(settings=SETTINGS, seeds=[53], cases={})))
    with pytest.raises(ValueError, match="at least one case"):
        mod["run"](empty_plan, tmp_path / "out", workers=1)
