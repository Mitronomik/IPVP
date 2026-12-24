from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

from gate_s_exact import run_gate_s
from gate_s_s1_confirmatory import run_s1


def jsonable(x):
    if isinstance(x, Fraction):
        return {"num": x.numerator, "den": x.denominator, "str": str(x)}
    if isinstance(x, tuple):
        return [jsonable(v) for v in x]
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    return x


gate = run_gate_s()
s1_passed, s1_checks = run_s1()
payload = {
    "gate": "S",
    "status": "RESOLVED" if gate.status == "RESOLVED_CANDIDATE_SURVIVES_TOY" and s1_passed else "FAIL",
    "theory_status": {
        "v1_5_modelness_carrier": "REJECTED_AS_GENERAL_CARRIER",
        "agent_relative_controlled_predictive_morph": "SURVIVES_EXACT_TOY_AND_S1",
        "dib_authorization": "BLOCKED_PENDING_CARRIER_CANONICALIZATION",
    },
    "exploratory_memory_toy": {
        "status": gate.status,
        "checks": jsonable(dict(gate.checks)),
    },
    "confirmatory_S1": {
        "status": "PASS" if s1_passed else "FAIL",
        "checks": jsonable(dict(s1_checks)),
    },
}

code_dir = Path(__file__).resolve().parent
out = code_dir.parent / "results" / "pilot0_gate_s_results.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

print(f"Gate S: {payload['status']}")
print(f"  v1.5 modelness carrier: {payload['theory_status']['v1_5_modelness_carrier']}")
for h in (1, 2, 4):
    print(f"  exploratory H={h}: J={gate.checks[f'H{h}_J_bits']:.12f} bits")
print(f"  confirmatory S1: {'PASS' if s1_passed else 'FAIL'}; J={s1_checks['J_bits_I_Z1_Y2_given_Y1']:.12f} bits")
print(f"Wrote: {out}")
