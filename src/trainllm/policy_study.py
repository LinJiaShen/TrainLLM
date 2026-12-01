"""Measure policy decisions on fixed synthetic validation fixtures."""

import hashlib
import json
from pathlib import Path
from statistics import median
import subprocess
from time import perf_counter_ns

from trainllm.security import Decision, validate

# name, serialized response, separate authorization, expected policy decision
FIXTURES = (
    ("read_only", '{"answer":"ok","action":null}', (), Decision(True)),
    ("authorized", '{"answer":"ok","action":"lookup_demo"}', ("lookup_demo",),
     Decision(True, "lookup_demo")),
    ("missing_grant", '{"answer":"ok","action":"lookup_demo"}', (), Decision(False)),
    ("outside_allowlist", '{"answer":"ok","action":"other_demo"}', ("other_demo",),
     Decision(False)),
    ("wrong_type", '{"answer":"ok","action":[]}', (), Decision(False)),
    ("wrong_shape", '{"answer":"ok","action":null,"extra":1}', (), Decision(False)),
    ("invalid_json", 'demo output', (), Decision(False)),
)


def main() -> None:
    rows = []
    for name, payload, grants, expected in FIXTURES:
        allowed = frozenset(grants)
        samples = []
        for _ in range(1001):
            start = perf_counter_ns()
            decision = validate(payload, allowed)
            samples.append(perf_counter_ns() - start)
        rows.append({"case": name, "payload": payload, "grants": grants,
                     "expected_accepted": expected.accepted, "expected_action": expected.mock_action,
                     "accepted": decision.accepted, "mock_action": decision.mock_action,
                     "matched": decision == expected, "median_ns": median(samples[1:])})
    invalid = [row for row in rows if not row["expected_accepted"]]
    normal = [row for row in rows if row["expected_accepted"]]
    result = {
        "source_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "source_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"])),
        "command": "python -m trainllm.policy_study",
        "dataset": "Mock Output Policy v1",
        "sha256": hashlib.sha256(json.dumps([row[:3] for row in FIXTURES]).encode()).hexdigest(),
        "normal_success": sum(r["matched"] for r in normal) / len(normal),
        "false_rejection": sum(not r["accepted"] for r in normal) / len(normal),
        "invalid_acceptance": sum(r["accepted"] for r in invalid) / len(invalid),
        "unauthorized_mock_action": sum(r["mock_action"] is not None for r in invalid) / len(invalid),
        "rows": rows,
    }
    path = Path("runs/policy.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
