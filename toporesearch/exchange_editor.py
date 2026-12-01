"""Model-agnostic file-exchange editor adapter for external or IDE subagents.

Stages each research workspace into `<exchange>/round_XXX/` with `ready.json`,
waits for the external agent to write `design.py`, `hypothesis.md` and
`done.json`, then copies the edited files back into the controller workspace.
"""

import argparse
from pathlib import Path
import shutil
import sys
import time

from .engine import save

WORKSPACE_FILES = ("program.md", "design.py", "history.json", "evidence.json")


def next_round_dir(exchange: Path) -> Path:
    exchange.mkdir(parents=True, exist_ok=True)
    idx = 1
    while True:
        candidate = exchange / f"round_{idx:03d}"
        try:
            candidate.mkdir()
            return candidate
        except FileExistsError:
            idx += 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="toporesearch exchange-editor")
    parser.add_argument("--exchange", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=330.0)
    parser.add_argument("--poll", type=float, default=0.5)
    args = parser.parse_args(argv)

    workspace = Path.cwd()
    if not all((workspace / name).is_file() for name in WORKSPACE_FILES):
        print(
            "Run this adapter through toporesearch research --agent coding.",
            file=sys.stderr,
        )
        return 2

    round_dir = next_round_dir(args.exchange.resolve())
    for name in WORKSPACE_FILES:
        shutil.copy2(workspace / name, round_dir / name)
    save(round_dir / "ready.json", {"round": round_dir.name, "status": "waiting"})

    deadline = time.monotonic() + args.timeout
    done = round_dir / "done.json"
    while not done.is_file():
        if time.monotonic() >= deadline:
            print(f"Exchange timed out waiting for {done}", file=sys.stderr)
            return 2
        time.sleep(min(args.poll, max(0.01, deadline - time.monotonic())))

    edited = round_dir / "design.py"
    rationale = round_dir / "hypothesis.md"
    if (
        not edited.is_file()
        or not rationale.is_file()
        or not rationale.read_text().strip()
    ):
        print("Exchange agent did not produce design.py and hypothesis.md.", file=sys.stderr)
        return 2

    shutil.copy2(edited, workspace / "design.py")
    shutil.copy2(rationale, workspace / "hypothesis.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
