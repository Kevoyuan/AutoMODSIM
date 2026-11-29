"""Frozen pretrained candidate pools and fixed-FEM-budget algorithm research."""
import argparse
import csv
import difflib
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

from .engine import PACKAGE, invoke, save, time_limit
from .fem import evaluate
from .problems import validate
from .pretrained_oat import (
    AE_ID, LDM_ID, UPSTREAM_SHA, CASE_2D, CASE_3D, align_density,
    condition_spec, connected_projection, load_models, sample_oat, sha256_file,
)

AE_REVISION = "120c69fd0869e1180f6e552873e37a7acadf1f47"
LDM_REVISION = "59aca1e92d46173fa8d010036cd8374a10e2ec58"
POLICIES = {
    "random_pool": "Use the random-density baseline at a fixed FEM budget.",
    "neural_pool": "Use pretrained candidates in the same fixed order and budget.",
    "mixed_ranked": "Screen both sources using a sectional bending-stiffness proxy.",
    "hybrid": "Use the screened candidate and refine its material using FEM energy feedback.",
}
PROGRAM = """# Neural generation research
Minimize 3D linear-elastic compliance under the fixed projected material
budget. The controller owns the frozen OAT/random pool, FEM and scoring.
Edit only design.py and hypothesis.md. Implement propose_design(request).
Return either {"candidate": integer pool index} or
{"parent": prior successful trial step, "remove": [x,y], "add": [x,y]}.
The latter swaps exactly one occupied non-pad cell with an empty cell.
The result must preserve volume, connectedness and end pads. No private FEM,
checkpoint changes, evaluator changes, hidden-test access or invented results.
Request: step, seed, candidates (index, kind, mask, proxy), trials (previous
evaluations, errors, 2D masks and aggregated 3D cell energy).
Use history.json and evidence.json to devise a new algorithm. Record a
specific testable hypothesis; do not merely select a predefined policy.
The pool is shared; do not claim new neural inference per research revision.
This is trusted-local execution, not a security sandbox.
"""


def mask_hash(mask):
    return hashlib.sha256(np.asarray(mask, dtype=np.uint8).tobytes()).hexdigest()


def stiffness_proxy(mask):
    """Approximate bending resistance; not a FEM solve or guaranteed ranking."""
    y = np.arange(mask.shape[1], dtype=float) + 0.5
    moments = []
    for section in mask:
        ys = y[section]
        moments.append(float(((ys - ys.mean()) ** 2).sum() + len(ys) / 12))
    # Cantilever bending moment is larger near the fixed end.
    x = np.arange(mask.shape[0], dtype=float) + 0.5
    return float(np.sum((mask.shape[0] - x) ** 2 / np.maximum(moments, 1e-12)))


def build_pool(out, upstream, *, seeds=(11, 29), count=3, steps=5,
               scale=4, guidance=1.0, threads=2, problem=CASE_3D):
    import torch

    if (not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0
            or min(count, steps, scale, threads) < 1 or steps > 1000
            or not np.isfinite(guidance) or guidance < 0):
        raise ValueError("invalid pool configuration")
    if len(set(s + i for s in seeds for i in range(count))) != len(seeds) * count:
        raise ValueError("pool sample seeds must not overlap between groups")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(threads)
    planar = planar_problem(problem)
    spec = condition_spec(planar, scale)
    started = time.monotonic()
    pipeline, provenance = load_models(upstream, AE_REVISION, LDM_REVISION)
    manifest = dict(
        provenance=provenance, model_load_seconds=time.monotonic() - started,
        seeds=list(seeds), count_per_source=count, steps=steps, scale=scale,
        guidance=guidance, conditions=spec, problem=asdict(problem),
        generator_sha256=sha256_file(PACKAGE / "pretrained_oat.py"),
        groups={}, complete=False,
    )
    save(out / "manifest.json", manifest)
    for seed in seeds:
        group = out / str(seed)
        group.mkdir()
        entries = []
        manifest["groups"][str(seed)] = entries
        for kind in ("oat", "random"):
            for i in range(count):
                sample_seed = seed + i
                before = time.monotonic()
                stem = f"{kind}_{i:03d}"
                if kind == "oat":
                    raw = sample_oat(pipeline, spec, sample_seed, steps, guidance)
                    np.save(group / (stem + "_raw.npy"), raw)
                    density = align_density(raw, planar, scale)
                else:
                    density = np.random.default_rng(sample_seed).random(planar.shape)
                    raw = None
                mask = connected_projection(planar, density)
                np.save(group / (stem + "_density.npy"), density)
                np.save(group / (stem + "_mask.npy"), mask)
                files = [stem + "_density.npy", stem + "_mask.npy"]
                if raw is not None:
                    files.append(stem + "_raw.npy")
                entries.append(dict(
                    index=len(entries), kind=kind, seed=sample_seed,
                    mask_file=stem + "_mask.npy", mask_sha256=mask_hash(mask),
                    files={name: sha256_file(group / name) for name in files},
                    generation_seconds=time.monotonic() - before,
                ))
                save(out / "manifest.json", manifest)
    manifest["complete"] = True
    save(out / "manifest.json", manifest)
    return manifest


def planar_problem(problem):
    if (len(problem.shape) != 3 or min(problem.shape) < 1
            or problem.shape[0] < 3 or problem.shape[1] < 2
            or problem.name != CASE_3D.name or not problem.domain().all()):
        raise ValueError("expected rectangular single-load cantilever")
    return replace(CASE_2D, shape=problem.shape[:2], spacing=problem.spacing,
                   young=problem.young, poisson=problem.poisson, density=problem.density,
                   force=problem.force, fraction=problem.fraction)


def request_planar(request):
    if "problem" not in request:
        return CASE_2D
    data = dict(request["problem"])
    data["shape"] = tuple(data["shape"])
    return planar_problem(type(CASE_3D)(**data))


def load_pool(root, *, problem=CASE_3D):
    planar = planar_problem(problem)
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    p = manifest["provenance"]
    if (not manifest["complete"] or p["upstream_sha"] != UPSTREAM_SHA
            or p["autoencoder"]["repo_id"] != AE_ID
            or p["diffusion"]["repo_id"] != LDM_ID
            or p["autoencoder"]["revision"] != AE_REVISION
            or p["diffusion"]["revision"] != LDM_REVISION):
        raise ValueError("incomplete or incompatible pretrained pool")
    if manifest["generator_sha256"] != sha256_file(PACKAGE / "pretrained_oat.py"):
        raise ValueError("pool generator changed; regenerate at this revision")
    if manifest["problem"] != json.loads(json.dumps(asdict(problem))):
        raise ValueError("pool physical problem changed")
    if manifest["conditions"] != condition_spec(planar, manifest["scale"]):
        raise ValueError("pool conditions do not match the physical problem")
    groups = {}
    count = manifest["count_per_source"]
    if not manifest["seeds"] or count < 1:
        raise ValueError("empty pool")
    for seed in manifest["seeds"]:
        entries = manifest["groups"][str(seed)]
        if (len(entries) != count * 2 or
                [e["kind"] for e in entries] != ["oat"] * count + ["random"] * count):
            raise ValueError("incomplete candidate group")
        group = root / str(seed)
        candidates = []
        for i, e in enumerate(entries):
            if e["index"] != i or e["seed"] != seed + i % count:
                raise ValueError("invalid pool index or seed")
            stem = f"{e['kind']}_{i % count:03d}"
            files = {stem + "_density.npy", stem + "_mask.npy"}
            if e["kind"] == "oat":
                files.add(stem + "_raw.npy")
            if set(e["files"]) != files or e["mask_file"] != stem + "_mask.npy":
                raise ValueError("invalid candidate file manifest")
            if any(sha256_file(group / name) != checksum for name, checksum in e["files"].items()):
                raise ValueError("candidate file checksum mismatch")
            mask = validate(planar, np.load(group / e["mask_file"], allow_pickle=False))
            if (mask_hash(mask) != e["mask_sha256"] or
                    mask.sum() != int(planar.domain().sum() * planar.fraction)):
                raise ValueError("pool geometry integrity or volume violation")
            density = np.load(group / (stem + "_density.npy"), allow_pickle=False)
            if e["kind"] == "oat":
                raw = np.load(group / (stem + "_raw.npy"), allow_pickle=False)
                np.testing.assert_array_equal(density, align_density(raw, planar, manifest["scale"]))
            else:
                np.testing.assert_array_equal(density, np.random.default_rng(e["seed"]).random(planar.shape))
            if not np.array_equal(mask, connected_projection(planar, density)):
                raise ValueError("pool projection does not reproduce")
            candidates.append(dict(index=i, kind=e["kind"], mask=mask.tolist(),
                                   proxy=stiffness_proxy(mask)))
        groups[int(seed)] = candidates
    return manifest, groups


def material_swap(trial, remove, add, *, planar=CASE_2D):
    def index(value):
        if (not isinstance(value, list) or len(value) != 2 or
                any(type(v) is not int for v in value) or
                any(not 0 <= v < n for v, n in zip(value, planar.shape))):
            raise ValueError("invalid swap cell")
        return tuple(value)

    mask = np.array(trial["mask"], dtype=bool)
    r, a = index(remove), index(add)
    if not mask[r] or planar.pads()[r] or mask[a]:
        raise ValueError("swap must remove occupied non-pad and add empty material")
    mask[r], mask[a] = False, True
    return validate(planar, mask)


def decode(proposal, candidates, trials, *, planar=CASE_2D):
    if not isinstance(proposal, dict):
        raise ValueError("proposal must be an object")
    if set(proposal) == {"candidate"}:
        i = proposal["candidate"]
        if type(i) is not int or not 0 <= i < len(candidates):
            raise ValueError("invalid candidate index")
        c = candidates[i]
        return validate(planar, c["mask"]), c["kind"], i, None
    if set(proposal) == {"parent", "remove", "add"}:
        p = proposal["parent"]
        if type(p) is not int or not 0 <= p < len(trials) or not trials[p]["feasible"]:
            raise ValueError("invalid or infeasible parent")
        row = trials[p]
        return material_swap(row, proposal["remove"], proposal["add"], planar=planar), row["origin"], row["candidate"], p
    raise ValueError("unknown proposal schema")


def propose(request, method):
    planar = request_planar(request)
    candidates = request["candidates"]
    trials = request["trials"]
    used = {r["candidate"] for r in trials if "candidate" in r}
    if method in ("random_pool", "neural_pool"):
        kind = "random" if method == "random_pool" else "oat"
        ranked = [c for c in candidates if c["kind"] == kind]
    elif method in ("mixed_ranked", "hybrid"):
        ranked = sorted(candidates, key=lambda c: (c["proxy"], c["index"]))
    else:
        raise ValueError("unknown neural research strategy")
    if method == "hybrid":
        feasible = [r for r in trials if r["feasible"]]
        if feasible:
            best = min(feasible, key=lambda r: r["compliance"])
            mask = np.asarray(best["mask"], dtype=bool)
            energy = np.asarray(best["energy"])
            removed = sorted(zip(*np.where(mask & ~planar.pads())),
                             key=lambda p: (energy[p], p))
            def nearby_energy(p):
                x, y = p
                return max((energy[q] for q in ((x-1,y),(x+1,y),(x,y-1),(x,y+1))
                            if all(0 <= z < n for z,n in zip(q, mask.shape))), default=0.0)
            added = sorted(zip(*np.where(~mask)), key=lambda p: (-nearby_energy(p), p))
            seen = {r.get("mask_sha256") for r in trials}
            for r in removed:
                for a in added:
                    proposal = dict(parent=best["step"], remove=list(map(int,r)), add=list(map(int,a)))
                    try:
                        new = material_swap(best, proposal["remove"], proposal["add"], planar=planar)
                    except ValueError:
                        continue
                    if mask_hash(new) not in seen:
                        return proposal
    chosen = next((c for c in ranked if c["index"] not in used), None)
    if chosen is None:
        raise ValueError("candidate pool exhausted")
    return {"candidate": chosen["index"]}


def strategy_source(method):
    return ("from automodsim.neural_research import propose\n\n"
            f"def propose_design(request):\n    return propose(request, {method!r})\n")


def fingerprints():
    return {name: sha256_file(PACKAGE / name) for name in (
        "neural_research.py", "pretrained_oat.py", "fem.py", "problems.py",
        "engine.py", "worker.py", "codex_editor.py", "local_editor.py", "neural_heldout.py",
    )}


def episode(seed, candidates, source, out, budget, deadline, *, problem=CASE_3D):
    planar = planar_problem(problem)
    out.mkdir()
    trace, best = [], None
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "design.py").write_text(source)
        for step in range(budget):
            row = dict(step=step, fem_calls=0, feasible=False)
            try:
                request = dict(step=step, seed=seed, candidates=candidates, trials=trace,
                               problem=asdict(problem))
                raw = invoke([sys.executable, "-I", str(PACKAGE / "worker.py")],
                             work, deadline, json.dumps(request).encode())
                proposal = json.loads(raw)
                row["proposal"] = proposal
                mask, origin, idx, parent = decode(proposal, candidates, trace, planar=planar)
                if mask.sum() != int(planar.domain().sum() * planar.fraction):
                    raise ValueError("candidate must preserve exact discrete volume")
                digest = mask_hash(mask)
                if digest in {r.get("mask_sha256") for r in trace}:
                    raise ValueError("duplicate candidate geometry")
                row.update(mask=mask.tolist(), mask_sha256=digest, origin=origin,
                           candidate=idx, parent=parent)
                with time_limit(deadline):
                    row["fem_calls"] = 1
                    m, f = evaluate(problem, np.repeat(mask[...,None], problem.shape[2], axis=2))
                row.update(m)
                row["energy"] = f["cell_energy"].sum(axis=2).tolist()
                if row["feasible"] and (best is None or row["compliance"] < best["compliance"]):
                    best = dict(row)
                    np.savez_compressed(out / "best.npz", **f)
                    save(out / "best.json", best)
            except (TimeoutError, subprocess.TimeoutExpired) as exc:
                row["error"] = f"{type(exc).__name__}: {exc}"
                raise
            except (ValueError, TypeError, KeyError, ArithmeticError, RuntimeError) as exc:
                row["error"] = str(exc)
            finally:
                trace.append(row)
                save(out / "trace.json", trace)
    return best, trace


def run_research(pool, out, *, budget=2, iterations=4, total_fem=16,
                 seconds=300, agent=None, agent_env=(), reference_suite=False):
    if reference_suite and (not agent or iterations <= len(POLICIES)):
        raise ValueError("reference suite requires an editor and at least five iterations")
    manifest, groups = load_pool(pool)
    if (min(budget, iterations, total_fem, seconds) < 1 or
            budget > manifest["count_per_source"] or total_fem < budget * len(groups)):
        raise ValueError("invalid research budget")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    hashes = fingerprints()
    save(out / "config.json", dict(pool_manifest_sha256=sha256_file(Path(pool) / "manifest.json"),
        pool_provenance=manifest["provenance"], seeds=list(groups), budget=budget,
        total_fem=total_fem, iterations=iterations, protected_sha256=hashes,
        reference_suite=reference_suite, editor_enabled=bool(agent),
        shared_oat_samples=sum(c["kind"] == "oat" for g in groups.values() for c in g),
        shared_pool_generation_seconds=sum(e["generation_seconds"] for es in manifest["groups"].values() for e in es),
        model_load_seconds=manifest["model_load_seconds"]))
    (out / "program.md").write_text(PROGRAM)
    history, accepted = [], None
    charged = 0
    deadline = time.monotonic() + seconds
    stop = "experiment limit"
    baseline = list(POLICIES) if (not agent or reference_suite) else ["random_pool"]
    methods = baseline + (["external"] * max(0, iterations - len(baseline)) if agent else [])
    for i, method in enumerate(methods):
        if i >= iterations:
            break
        if charged + budget * len(groups) > total_fem:
            stop = "FEM budget"
            break
        if time.monotonic() >= deadline:
            stop = "wall-clock budget"
            break
        exp = out / f"exp_{i:03d}"
        exp.mkdir()
        source = strategy_source(method if method in POLICIES else "random_pool")
        hypothesis = POLICIES.get(method, "External editor did not declare a hypothesis.")
        cases, error = [], None
        editor_evidence = None
        previous_source = (out / "accepted.py").read_text() if accepted else ""
        try:
            if method == "external":
                if accepted is None:
                    raise ValueError("no accepted baseline")
                source = (out / "accepted.py").read_text()
                with tempfile.TemporaryDirectory() as tmp:
                    work = Path(tmp)
                    (work / "design.py").write_text(source)
                    (work / "program.md").write_text(PROGRAM)
                    save(work / "contract.json", {"kind": "neural_pool"})
                    save(work / "history.json", history)
                    evidence = [{ "id": r["id"], "traces": {
                        p.parent.name: json.loads(p.read_text())
                        for p in (out / r["id"]).glob("*/trace.json")}} for r in history]
                    save(work / "evidence.json", evidence)
                    try:
                        invoke(agent, work, deadline, extra_env=agent_env, redact_failure=True)
                    finally:
                        if (work / "design.py").is_file():
                            source = (work / "design.py").read_text()
                        if (work / "hypothesis.md").is_file():
                            hypothesis = (work / "hypothesis.md").read_text().strip() or hypothesis
                        for name in ("model.json", "response.txt", "prompt.txt"):
                            path = work / name
                            if path.is_file() and path.stat().st_size <= 256000:
                                (exp / name).write_bytes(path.read_bytes())
                        if (exp / "model.json").is_file():
                            editor_evidence = json.loads((exp / "model.json").read_text())
                    if not (work / "design.py").is_file() or not (work / "hypothesis.md").is_file() or not (work / "hypothesis.md").read_text().strip():
                        raise ValueError("editor must supply source and hypothesis")
                    if source == previous_source:
                        raise ValueError("editor did not change accepted algorithm")
            for seed, candidates in groups.items():
                best, trace = episode(seed, candidates, source, exp / str(seed), budget, deadline)
                calls = sum(r["fem_calls"] for r in trace)
                cases.append(dict(seed=seed, calls=calls, best=best,
                                  complete=calls == budget))
        except (OSError, ValueError, subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
            error = f"{type(exc).__name__}: {exc}"
        if fingerprints() != hashes:
            error = "protected evaluator changed"
        traces = [r for p in exp.glob("*/trace.json") for r in json.loads(p.read_text())]
        calls = sum(r["fem_calls"] for r in traces)
        charged += calls
        # A revision must use the same charged FEM count and find feasible
        # results in all groups to be eligible for a fixed-budget comparison.
        complete = (error is None and len(cases) == len(groups) and
                    all(c["complete"] and c["best"] is not None for c in cases))
        score = float(np.mean([c["best"]["compliance"] for c in cases])) if complete else None
        keep = score is not None and (accepted is None or score < accepted["score"] - 1e-12)
        record = dict(id=exp.name, parent=accepted["id"] if accepted else None,
                      strategy=method, score=score, decision="keep" if keep else "discard",
                      hypothesis=hypothesis, fem_calls=calls, proposals=len(traces),
                      cumulative_fem=charged, complete=complete, error=error,
                      cases=cases, source_sha256=hashlib.sha256(source.encode()).hexdigest(),
                      editor_evidence=editor_evidence)
        (exp / "design.py").write_text(source)
        (exp / "algorithm.diff").write_text("".join(difflib.unified_diff(
            previous_source.splitlines(keepends=True), source.splitlines(keepends=True),
            fromfile="accepted.py", tofile="proposal.py")))
        (exp / "hypothesis.md").write_text(hypothesis + "\n")
        save(exp / "metrics.json", record)
        history.append(record)
        save(out / "history.json", history)
        cols = ("id", "strategy", "score", "decision", "fem_calls", "proposals", "complete", "error")
        with (out / "results.tsv").open("a") as f:
            w = csv.DictWriter(f, cols, delimiter="\t", extrasaction="ignore")
            if i == 0:
                w.writeheader()
            w.writerow(record)
        if keep:
            accepted = record
            (out / "accepted.py").write_text(source)
        if error == "protected evaluator changed" or (error and "KeyboardInterrupt" in error):
            stop = error
            break
    result = dict(winner=accepted["id"] if accepted else None,
                  score=accepted["score"] if accepted else None,
                  fem_calls=charged, experiments=len(history), stop=stop)
    save(out / "summary.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pool = commands.add_parser("pool")
    pool.add_argument("--out", type=Path, required=True)
    pool.add_argument("--upstream", type=Path, required=True)
    pool.add_argument("--seeds", nargs="+", type=int, default=[11,29])
    pool.add_argument("--count", type=int, default=3)
    pool.add_argument("--steps", type=int, default=5)
    pool.add_argument("--threads", type=int, default=2)
    research = commands.add_parser("research")
    research.add_argument("--pool", type=Path, required=True)
    research.add_argument("--out", type=Path, required=True)
    research.add_argument("--budget", type=int, default=2)
    research.add_argument("--iterations", type=int, default=4)
    research.add_argument("--total-fem", type=int, default=16)
    research.add_argument("--seconds", type=int, default=300)
    research.add_argument("--reference-suite", action="store_true",
                          help="Evaluate all four fixed baselines before external research.")
    research.add_argument("--agent-env", action="append", default=[])
    research.add_argument("--agent-command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.command == "pool":
        result = build_pool(args.out, args.upstream, seeds=tuple(args.seeds),
                            count=args.count, steps=args.steps, threads=args.threads)
        print(json.dumps({"complete": result["complete"], "groups": list(result["groups"])}))
        return 0
    if (args.agent_env and not args.agent_command) or any(not v.isidentifier() for v in args.agent_env):
        parser.error("--agent-env requires an editor and variable names")
    result = run_research(args.pool, args.out, budget=args.budget, iterations=args.iterations,
                          total_fem=args.total_fem, seconds=args.seconds,
                          agent=args.agent_command, agent_env=args.agent_env,
                          reference_suite=args.reference_suite)
    print(json.dumps(result, indent=2))
    return 0 if result["winner"] is not None else 1


if __name__ == "__main__":
    raise SystemExit(main())
