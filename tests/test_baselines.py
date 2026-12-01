from dataclasses import asdict, dataclass
import json
import time

import numpy as np
import pytest
from scipy.ndimage import label

from toporesearch.baselines import (
    EXPERT_BESO_SOURCE,
    PARAMETRIC_SEARCH_SOURCE,
    GeneralSIMP,
    expert_beso_propose,
    optimize_general_simp,
    parametric_search_propose,
)
from toporesearch.engine import episode
from toporesearch.fem import evaluate
from toporesearch.problems import (
    CASES,
    MountingBracketProblem,
    Problem,
    SimplySupportedProblem,
    validate,
)
from toporesearch.strategies import generate


@dataclass(frozen=True)
class HoledProblem(Problem):
    def domain(self):
        domain = super().domain()
        domain[2:-2, 1:3, 1:3] = False
        return domain


def assert_target_mask(problem, candidate):
    mask = validate(problem, candidate)
    assert label(mask)[1] == 1
    assert mask.sum() == int(problem.domain().sum() * problem.fraction)
    return mask


def request_for(problem, *, best=None, step=0):
    domain = problem.domain()
    return dict(
        step=step, seed=11, domain=domain.tolist(), pads=problem.pads().tolist(),
        target=int(domain.sum() * problem.fraction), best=best, problem=asdict(problem),
    )


@pytest.mark.parametrize("name", ["cantilever_2d", "cantilever_3d", "bracket_3d", "multi_load"])
def test_beso_episode(name, tmp_path):
    problem = CASES[name]
    best, trace = episode(
        problem, 11, 8, EXPERT_BESO_SOURCE, tmp_path / name, time.monotonic() + 600,
    )
    target_fraction = int(problem.domain().sum() * problem.fraction) / problem.domain().sum()
    assert len(trace) == 8
    for row in trace:
        assert row["feasible"], row
        assert row["fem_calls"] == 1
        assert row["fraction"] == pytest.approx(target_fraction)
        assert len(row["by_load"]) == len(problem.load_axes)
    assert best["score"] == min(row["compliance"] for row in trace)
    assert best["score"] < 0.99 * trace[0]["compliance"]
    assert_target_mask(problem, best["mask"])


@pytest.mark.parametrize("name", ["cantilever_3d", "multi_load"])
def test_parametric_search_episode(name, tmp_path):
    problem = CASES[name]
    best, trace = episode(
        problem, 11, 14, PARAMETRIC_SEARCH_SOURCE, tmp_path / name, time.monotonic() + 600,
    )
    assert len(trace) == 14
    assert all(row["feasible"] and row["fem_calls"] == 1 for row in trace), trace
    assert len({row["compliance"] for row in trace[:8]}) > 1
    assert len({row["compliance"] for row in trace[8:]}) > 1
    assert best["score"] == min(row["compliance"] for row in trace)
    assert_target_mask(problem, best["mask"])
    np.testing.assert_array_equal(best["mask"], generate(request_for(problem), best["params"]))


def test_parametric_search_polls_coordinate_of_incumbent():
    request = request_for(CASES["cantilever_3d"])
    initial = parametric_search_propose(request)
    request.update(step=8, best=initial)
    local = parametric_search_propose(request)
    assert sum(a != b for a, b in zip(initial["params"], local["params"])) == 1
    np.testing.assert_array_equal(local["mask"], generate(request, local["params"]))
    assert local["mask"] != initial["mask"]


@pytest.mark.parametrize("source,helper", [
    (EXPERT_BESO_SOURCE, expert_beso_propose),
    (PARAMETRIC_SEARCH_SOURCE, parametric_search_propose),
])
def test_standalone_source_matches_callable(source, helper):
    assert "toporesearch" not in source
    namespace = {}
    exec(source, namespace)
    request = request_for(CASES["cantilever_3d"])
    proposal = helper(request)
    assert namespace["propose_design"](request) == proposal
    assert helper(request) == proposal
    assert_target_mask(CASES["cantilever_3d"], proposal["mask"])


def test_beso_reduces_swap_count_with_stagnation_in_holed_domain():
    problem = HoledProblem("holed", (9, 6, 4), load_axes=(2,))
    initial = expert_beso_propose(request_for(problem))
    original = assert_target_mask(problem, initial["mask"])
    _, fields = evaluate(problem, original)
    best = dict(**initial, energy=fields["cell_energy"].tolist())
    for step, expected_swaps in [(1, 4), (2, 2), (3, 1)]:
        proposal = expert_beso_propose(request_for(problem, best=best, step=step))
        mask = assert_target_mask(problem, proposal["mask"])
        assert np.count_nonzero(original & ~mask) == expected_swaps
        assert np.count_nonzero(mask & ~original) == expected_swaps
    np.testing.assert_array_equal(best["mask"], original)


@pytest.mark.parametrize("name", ["cantilever_3d", "bracket_3d"])
def test_general_simp_optimization(name, tmp_path, monkeypatch):
    problem = CASES[name]
    out = tmp_path / name
    soft_calls, binary_masks = [], []
    solve = GeneralSIMP.solve

    def counted_solve(solver, x):
        soft_calls.append(x.copy())
        return solve(solver, x)

    def counted_evaluate(problem, mask):
        binary_masks.append(assert_target_mask(problem, mask))
        return evaluate(problem, mask)

    monkeypatch.setattr(GeneralSIMP, "solve", counted_solve)
    monkeypatch.setattr("toporesearch.baselines.evaluate", counted_evaluate)
    iterations = 6
    result = optimize_general_simp(problem, out, iterations)
    trace = json.loads((out / "trace.json").read_text())
    assert len(soft_calls) == len(binary_masks) == len(trace) == iterations
    assert [row["step"] for row in trace] == list(range(iterations))
    assert all(row["soft_fem_calls"] == row["binary_fem_calls"] == 1 for row in trace)
    assert all(0 < row["soft_fraction"] <= problem.fraction + 1e-8 for row in trace)
    assert result["total_fem_calls"] == 2 * iterations
    assert result["soft_fem_calls"] == result["binary_fem_calls"] == iterations
    assert result["best"]["feasible"]
    compliances = [row["binary_compliance"] for row in trace]
    assert result["best"]["compliance"] == min(compliances)
    assert min(compliances) < 0.99 * compliances[0]
    assert json.loads((out / "best.json").read_text()) == result["best"]
    assert json.loads((out / "summary.json").read_text()) == result
    with np.load(out / "best.npz", allow_pickle=False) as archive:
        mask = assert_target_mask(problem, archive["mask"])
        np.testing.assert_array_equal(mask, binary_masks[np.argmin(compliances)])
    metrics, _ = evaluate(problem, mask)
    assert metrics["compliance"] == pytest.approx(result["best"]["compliance"])


def test_general_simp_holed_domain_filter_and_gradient():
    problem = HoledProblem("holed", (7, 5, 4), load_axes=(2, 1))
    solver = GeneralSIMP(problem)
    assert solver.ncells == problem.domain().sum()
    np.testing.assert_allclose(solver.H.sum(axis=1), 1)
    full_metrics, _ = evaluate(problem, problem.domain())
    _, _, _, full_loads = solver.solve(np.ones(solver.ncells))
    np.testing.assert_allclose(full_loads, full_metrics["by_load"], rtol=1e-9)
    x = solver.initial()
    _, dc, rho, _ = solver.solve(x)
    assert rho.mean() == pytest.approx(problem.fraction)
    idx = np.flatnonzero(solver.free_density)[20]
    delta = np.zeros_like(x)
    delta[idx] = 1e-5
    numerical = (solver.solve(x + delta)[0] - solver.solve(x - delta)[0]) / (2 * delta[idx])
    assert dc[idx] == pytest.approx(numerical, rel=1e-4, abs=1e-8)
    np.testing.assert_array_equal(dc[solver.pad], 0)
    updated = solver.update(x, dc)
    assert solver.physical(updated).mean() <= problem.fraction + 1e-8
    assert_target_mask(problem, solver.project(solver.physical(updated)))


@pytest.mark.parametrize(
    "problem",
    [
        SimplySupportedProblem("bridge_test", (10, 5, 3), fraction=0.65, load_axes=(1,)),
        MountingBracketProblem("mount_test", (9, 6, 3), fraction=0.70, load_axes=(1, 2)),
    ],
)
def test_general_simp_supports_non_cantilever_boundary_conditions(problem, tmp_path):
    solver = GeneralSIMP(problem)
    full_metrics, _ = evaluate(problem, problem.domain())
    _, _, _, full_loads = solver.solve(np.ones(solver.ncells))
    np.testing.assert_allclose(full_loads, full_metrics["by_load"], rtol=1e-9)
    x = solver.initial()
    _, dc, rho, _ = solver.solve(x)
    assert rho.mean() == pytest.approx(problem.fraction)
    idx = int(np.flatnonzero(solver.free_density)[len(np.flatnonzero(solver.free_density)) // 2])
    delta = np.zeros_like(x)
    delta[idx] = 1e-5
    numerical = (solver.solve(x + delta)[0] - solver.solve(x - delta)[0]) / (2 * delta[idx])
    assert dc[idx] == pytest.approx(numerical, rel=1e-4, abs=1e-8)
    result = optimize_general_simp(problem, tmp_path / problem.name, 4)
    assert result["total_fem_calls"] == 8
    assert result["best"]["feasible"]
