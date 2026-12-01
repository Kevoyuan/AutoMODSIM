"""Single proposal process. Only the trusted installation supplies tool helpers."""

import json
import runpy
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    request = json.load(sys.stdin)
    result = runpy.run_path("design.py")["propose_design"](request)
    print(json.dumps(result, allow_nan=False))
