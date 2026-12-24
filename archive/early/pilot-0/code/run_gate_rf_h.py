from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

from gate_rf_h_exact import run_gate_rf_h


def jsonable(x):
    if isinstance(x, Fraction):
        return {"num": x.numerator, "den": x.denominator, "str": str(x)}
    if isinstance(x, tuple):
        return [jsonable(v) for v in x]
    if isinstance(x, list):
        return [jsonable(v) for v in x]
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    return x


r = run_gate_rf_h()
payload = {
    "gate_R": "PASS" if r.gate_r_passed else "FAIL",
    "gate_F": "PASS" if r.gate_f_passed else "FAIL",
    "inert_history_control": "PASS" if r.history_control_passed else "FAIL",
    "checks": jsonable(dict(r.checks)),
}

code_dir = Path(__file__).resolve().parent
out = code_dir.parent / "results" / "pilot0_gate_rf_h_results.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

print(f"Gate R: {payload['gate_R']}")
rr = r.checks["gate_R"]
print(f"  FF E_probe(1): {rr['ff_E_probe_bits_exact']} bit")
print(f"  reciprocal E_probe(1): {rr['reciprocal_E_probe_bits_exact']} bit")

print(f"Gate F: {payload['gate_F']}")
for cut in ("pi1", "pi2"):
    prof = r.checks["gate_F"]["profiles"][cut]
    vals = []
    for t in (1, 2, 4):
        vals.append(f"T={t}: E={prof[f'T{t}']['E_probe_bits_per_step']:.12f}")
    print(f"  {cut}: " + "; ".join(vals))

h = r.checks["inert_history_control"]
print(f"Inert-history control: {payload['inert_history_control']}")
print(f"  J_tape: {h['J_tape_bits']:.12f} bits")
print(f"  E_probe(1): {h['recurrence']['E_probe_bits_exact']} bit")
print(f"Wrote: {out}")
