"""Candidate process entry point. The parent alone evaluates its output."""
import json
from pathlib import Path
import runpy

request = json.loads(Path("request.json").read_text())
propose = runpy.run_path("design.py")["propose"]
candidate = propose(**request)
Path("candidate.json").write_text(json.dumps(candidate, allow_nan=False))
