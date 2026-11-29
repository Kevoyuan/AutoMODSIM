"""Freeze development algorithms, then evaluate on separate 3D cantilever pools."""
import argparse
import csv
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import time

import numpy as np

from .engine import save
from .neural_research import (
    CASE_3D, POLICIES, build_pool, episode, fingerprints, load_pool, strategy_source,
)
from .pretrained_oat import sha256_file

CASES = {
    "long_thin": replace(CASE_3D, shape=(20, 6, 2), fraction=0.60),
    "short_deep": replace(CASE_3D, shape=(12, 8, 4), fraction=0.70),
}
SEEDS = (47, 83)


def read(path):
    return json.loads(Path(path).read_text())


def digest(source):
    return hashlib.sha256(source.encode()).hexdigest()


def freeze(development_run, development_pool, out):
    """Use only previously completed revisions; do not select by held-out score."""
    run, pool, out = map(Path, (development_run, development_pool, out))
    config = read(run / "config.json")
    manifest, groups = load_pool(pool)
    if (config["protected_sha256"] != fingerprints()
            or config["pool_manifest_sha256"] != sha256_file(pool / "manifest.json")
            or config["seeds"] != list(groups)):
        raise ValueError("development artifacts do not match current evaluator and pool")
    history = read(run / "history.json")
    summary = read(run / "summary.json")
    if summary["experiments"] != len(history) or summary["stop"] != "experiment limit":
        raise ValueError("development research is not finished")
    if len({r["id"] for r in history}) != len(history):
        raise ValueError("duplicate development experiment ID")
    by_id = {}
    sources = {}
    entries = []
    calls = config["budget"] * len(groups)
    for row in history:
        if not re.fullmatch(r"exp_[0-9]+", row["id"]):
            raise ValueError("invalid experiment ID")
        by_id[row["id"]] = row
        folder = run / row["id"]
        source = (folder / "design.py").read_text()
        if digest(source) != row["source_sha256"] or read(folder / "metrics.json") != row:
            raise ValueError("development revision changed")
        if not row["complete"] or row["fem_calls"] != calls or row["score"] is None:
            continue
        if row["strategy"] in POLICIES:
            name = row["strategy"]
            if source != strategy_source(name) or name in sources:
                raise ValueError("baseline source changed or repeated")
        elif row["strategy"] == "external":
            name = row["id"]
            meta = row.get("editor_evidence")
            # This protocol deliberately accepts only audited local LLM output,
            # not arbitrary unaudited external code from a different contract.
            if not meta or meta.get("provider") != "local_transformers" or meta.get("validation") != "passed":
                continue
            from .local_editor import parse_response, render_source
            raw = (folder / "response.txt").read_text()
            if digest(raw) != meta["response_sha256"] or not meta.get("output_tokens", 0):
                raise ValueError("model response provenance mismatch")
            _, rank, swap = parse_response(raw)
            if render_source(rank, swap) != source:
                raise ValueError("source is not the archived model formula")
        else:
            continue
        sources[name] = source
        entries.append(dict(name=name, experiment=row["id"], source_sha256=digest(source),
                            development_score=row["score"], decision=row["decision"]))
    if not set(POLICIES).issubset(sources) or len(sources) <= len(POLICIES):
        raise ValueError("require all four complete baselines and at least one audited LLM revision")
    winner = by_id.get(summary["winner"])
    if (not winner or winner["decision"] != "keep"
            or digest((run / "accepted.py").read_text()) != winner["source_sha256"]
            or not any(e["experiment"] == winner["id"] for e in entries)):
        raise ValueError("accepted development revision mismatch")
    out.mkdir(parents=True, exist_ok=False)
    for name, source in sources.items():
        (out / (name + ".py")).write_text(source)
    record = dict(protected_sha256=fingerprints(), entries=entries,
                  development_config_sha256=sha256_file(run / "config.json"),
                  development_history_sha256=sha256_file(run / "history.json"),
                  development_pool_sha256=sha256_file(pool / "manifest.json"),
                  development_sample_seeds=sorted({e["seed"] for es in manifest["groups"].values() for e in es}),
                  development_seeds=list(groups), budget=config["budget"],
                  development_winner=summary["winner"], count=manifest["count_per_source"],
                  steps=manifest["steps"], scale=manifest["scale"], guidance=manifest["guidance"])
    save(out / "manifest.json", record)
    return record


def normalized(problem, compliance):
    length, height, thickness = np.asarray(problem.shape) * problem.spacing
    inertia = thickness * height**3 / 12
    reference = problem.force**2 * length**3 / (3 * problem.young * inertia)
    return float(compliance / reference)


def summarize(rows, names, expected):
    result = []
    for name in names:
        group = [r for r in rows if r["strategy"] == name]
        valid = [r for r in group if r["complete"] and r["normalized"] is not None]
        result.append(dict(strategy=name, episodes=len(group),
                           completed=len(valid), fem_calls=sum(r["fem_calls"] for r in group),
                           score=float(np.mean([r["normalized"] for r in valid]))
                           if len(group) == expected and len(valid) == expected else None))
    return result


def compare(development_run, development_pool, upstream, out, *, seeds=SEEDS, threads=2,
            episode_seconds=120):
    seeds = tuple(seeds)
    if not seeds or len(set(seeds)) != len(seeds) or min(seeds) < 0 or episode_seconds < 1:
        raise ValueError("invalid held-out seeds or timeout")
    out = Path(out)
    frozen_dir = out / "frozen"
    record = freeze(development_run, development_pool, frozen_dir)
    sample_seeds = [s+i for s in seeds for i in range(record["count"])]
    if (len(set(sample_seeds)) != len(sample_seeds) or
            set(sample_seeds) & set(record["development_sample_seeds"])):
        raise ValueError("held-out sample seeds overlap development or each other")
    sources = {e["name"]: (frozen_dir / (e["name"] + ".py")).read_text() for e in record["entries"]}
    save(out / "protocol.json", dict(cases={k: asdict(p) for k,p in CASES.items()},
        seeds=seeds, frozen_manifest_sha256=sha256_file(frozen_dir / "manifest.json"),
        budget=record["budget"], episode_seconds=episode_seconds,
        normalization="full rectangular Euler-Bernoulli reference, not a FEM solve"))
    rows = []
    for case, problem in CASES.items():
        pool = out / "pools" / case
        build_pool(pool, upstream, seeds=seeds, count=record["count"],
                   steps=record["steps"], scale=record["scale"], guidance=record["guidance"],
                   threads=threads, problem=problem)
        _, groups = load_pool(pool, problem=problem)
        for name, source in sources.items():
            parent = out / "evaluation" / case / name
            parent.mkdir(parents=True)
            for seed, candidates in groups.items():
                target = parent / str(seed)
                start = time.monotonic()
                error = None
                try:
                    best, trace = episode(seed, candidates, source, target,
                                         record["budget"], start+episode_seconds, problem=problem)
                except (TimeoutError, subprocess.TimeoutExpired) as exc:
                    trace = read(target / "trace.json") if (target / "trace.json").is_file() else []
                    best = read(target / "best.json") if (target / "best.json").is_file() else None
                    error = type(exc).__name__ + ": " + str(exc)
                calls = sum(r["fem_calls"] for r in trace)
                complete = calls == record["budget"] and best is not None and error is None
                row = dict(case=case, seed=seed, strategy=name, fem_calls=calls,
                           proposals=len(trace), complete=complete, error=error,
                           compliance=best["compliance"] if best else None,
                           normalized=normalized(problem, best["compliance"]) if best else None,
                           fraction=best["fraction"] if best else None,
                           origin=best["origin"] if best else None,
                           runtime_seconds=time.monotonic()-start)
                rows.append(row)
                save(out / "episodes.json", rows)
                if fingerprints() != record["protected_sha256"]:
                    raise ValueError("evaluator changed during held-out evaluation")
                if any(sha256_file(frozen_dir / (e["name"]+".py")) != e["source_sha256"] for e in record["entries"]):
                    raise ValueError("frozen algorithm changed")
    result = summarize(rows, sources, len(CASES)*len(seeds))
    save(out / "summary.json", result)
    for name, data in (("episodes", rows), ("summary", result)):
        with (out / (name+".tsv")).open("w") as f:
            writer = csv.DictWriter(f, fieldnames=data[0].keys(), delimiter="\t")
            writer.writeheader()
            writer.writerows(data)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development-run", type=Path, required=True)
    parser.add_argument("--development-pool", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    result = compare(args.development_run, args.development_pool, args.upstream, args.out,
                     seeds=args.seeds, threads=args.threads)
    print(json.dumps(result, indent=2))
    return 0 if all(r["score"] is not None for r in result) else 1


if __name__ == "__main__":
    raise SystemExit(main())
