"""Run bounded strategy experiments and record candidate and incumbent versions."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import shutil
import signal
import subprocess
import sys
import tempfile

import numpy
import scipy

from evaluator import evaluate
from prepare import SPEC

ROOT = Path(__file__).resolve().parent
PROTECTED = ("prepare.py", "evaluator.py", "research.py", "worker.py", "program.md", "requirements.txt")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def fingerprints():
    return {name: digest((ROOT / name).read_bytes()) for name in PROTECTED}


def execute(command, cwd, timeout, env):
    with subprocess.Popen(
        command, cwd=cwd, env=env, start_new_session=True,
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    ) as process:
        try:
            status = process.wait(timeout=timeout)
        finally:
            # Also clean up children left in the command's process group.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if status:
            raise ValueError(f"{Path(command[0]).name} exited with status {status}")


def experiment(trial, seed_source, incumbent, agent, timeout, protected):
    candidate = None
    source = seed_source
    metrics = None
    error = None
    env = dict(os.environ, PYTHONHASHSEED=str(SPEC["seed"]),
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    env.pop("PYTHONPATH", None)
    with tempfile.TemporaryDirectory(prefix="automodsim-") as temporary:
        work = Path(temporary)
        strategy = work / "design.py"
        strategy.write_bytes(source)
        write_json(work / "request.json", {"spec": SPEC, "trial": trial, "incumbent": incumbent})
        shutil.copyfile(ROOT / "program.md", work / "program.md")
        try:
            if trial and agent:
                execute(agent, work, timeout, env)
            with strategy.open("rb") as handle:
                source = handle.read(262145)
            if len(source) > 262144:
                raise ValueError("Strategy exceeds 256 KiB")
            shutil.copyfile(ROOT / "worker.py", work / "worker.py")
            execute([sys.executable, "-I", "worker.py"], work, timeout, env)
            output = work / "candidate.json"
            with output.open("rb") as handle:
                data = handle.read(65537)
            if len(data) > 65536:
                raise ValueError("Candidate exceeds 64 KiB")
            candidate = json.loads(data, parse_constant=reject_constant, parse_float=finite_float)
        except (OSError, ValueError, RecursionError, subprocess.TimeoutExpired) as exc:
            error = str(exc)
    if fingerprints() != protected:
        raise RuntimeError("Protected files changed during the run")
    if error is None:
        try:
            metrics = evaluate(candidate)
        except (ValueError, TypeError, ArithmeticError) as exc:
            error = str(exc)
    return source, candidate, metrics, error


def reject_constant(value):
    raise ValueError(f"Invalid JSON number {value}")


def finite_float(value):
    number = float(value)
    if not math.isfinite(number):
        reject_constant(value)
    return number


def run(out, trials=5, timeout=10, agent=None, design=None):
    if not 0 <= trials <= 1000 or not 1 <= timeout <= 3600:
        raise ValueError("Expected 0–1000 trials and a timeout of 1–3600 seconds")
    source = (design or ROOT / "design.py").read_bytes()
    protected = fingerprints()
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "run.json", {
        "spec": SPEC, "trials": trials, "timeout_seconds_per_process": timeout,
        "agent": agent, "protected_sha256": protected, "python": platform.python_version(),
        "numpy": numpy.__version__, "scipy": scipy.__version__,
    })
    incumbent = None
    for trial in range(trials + 1):
        proposed, candidate, metrics, error = experiment(
            trial, source, incumbent, agent, timeout, protected,
        )
        kept = metrics is not None and (
            incumbent is None or metrics["score"] < incumbent["metrics"]["score"] - 1e-9
        )
        if kept:
            source = proposed
            incumbent = {"trial": trial, "mask": candidate, "metrics": metrics}
        version = out / f"{trial:04d}"
        version.mkdir()
        (version / "design.py").write_bytes(proposed)
        record = {
            "trial": trial, "decision": "keep" if kept else "discard",
            "source_sha256": digest(proposed), "metrics": metrics, "error": error,
            "incumbent_trial": incumbent["trial"] if incumbent else None,
        }
        if candidate is not None:
            write_json(version / "candidate.json", candidate)
        write_json(version / "result.json", record)
        print(json.dumps(record), flush=True)
        if incumbent is None:
            raise ValueError(f"Baseline failed. See {version / 'result.json'}")
    winner = out / "best.json"
    write_json(winner, incumbent)
    return incumbent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/demo"))
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument("--timeout", type=int, default=10)
    parser.add_argument("--design", type=Path, help="Initial strategy file")
    parser.add_argument("--agent", nargs=argparse.REMAINDER, help="Optional command, supplied last")
    parser.add_argument("--score", type=Path, help="Re-evaluate a saved candidate mask")
    args = parser.parse_args()
    try:
        if args.score:
            print(json.dumps(evaluate(json.loads(args.score.read_text())), indent=2))
        else:
            run(args.out, args.trials, args.timeout, args.agent, args.design)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
