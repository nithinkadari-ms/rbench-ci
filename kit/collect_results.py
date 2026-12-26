"""Publish one JSON artifact with full measurements and the smoke evidence."""
import json
import os
from pathlib import Path

from compare import MEASUREMENTS


def load_phase(root, phase, outcome):
    path = root / phase / "result.json"
    if path.exists():
        return json.loads(path.read_text()) | {"workflow_outcome": outcome}
    reason = f"{phase} workflow step: {outcome or 'did not start'}"
    return dict.fromkeys(MEASUREMENTS) | {
        "run_id": os.getenv("GITHUB_RUN_ID"), "workflow_outcome": outcome,
        "reasons": dict.fromkeys(MEASUREMENTS, reason),
    }


out = Path("out")
out.mkdir(exist_ok=True)
result = load_phase(out, "full", os.getenv("FULL_OUTCOME"))
result["smoke"] = load_phase(out, "smoke", os.getenv("SMOKE_OUTCOME"))
(out / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
