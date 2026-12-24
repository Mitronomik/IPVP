from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

from gate_r2x1_exact import run_gate_r2x1


def encode(obj):
    if isinstance(obj, Fraction):
        return {"num": obj.numerator, "den": obj.denominator}
    if isinstance(obj, tuple):
        return [encode(x) for x in obj]
    if isinstance(obj, list):
        return [encode(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): encode(v) for k, v in obj.items()}
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)


r = run_gate_r2x1()
root = Path(__file__).resolve().parents[1]
out = root / "results" / "pilot0_gate_r2x1_results.json"
out.parent.mkdir(parents=True, exist_ok=True)
payload = {"gate_R2X1": "PASS" if r.passed else "FAIL", "checks": encode(dict(r.checks))}
out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

h = r.checks["history_shift"]
l = r.checks["lfsr"]
print("Gate R2X1:", "PASS" if r.passed else "FAIL")
print("  identity: J=0; E=0")
print("  reset:    J=0; E=0")
print(f"  shift:    J={h['J_shift_bits']:.15f} bits; E=0")
print(f"  LFSR:     J={l['J_external_bits']:.15f} bits; E=1 bit")
print("Wrote:", out)
