from __future__ import annotations

import json
from pathlib import Path
from pilot0_exact import run_gates


def jsonable(x):
    if isinstance(x, tuple):
        return [jsonable(v) for v in x]
    if isinstance(x, frozenset):
        return sorted(jsonable(v) for v in x)
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    return x


results = run_gates()
payload = {
    gate: {
        "status": "PASS" if result.passed else "FAIL",
        "checks": jsonable(dict(result.checks)),
    }
    for gate, result in results.items()
}

out = Path(__file__).with_name("pilot0_gate_results.json")
out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

print("Pilot-0 exact gates")
print("===================")
for gate in ("K", "D", "C", "P"):
    print(f"Gate {gate}: {payload[gate]['status']}")
print(f"\nWrote: {out}")
