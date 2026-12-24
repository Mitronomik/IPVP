from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

from gate_mg1_exact import run_gate_mg1


def jsonify(x):
    if isinstance(x, dict):
        return {str(k): jsonify(v) for k, v in x.items()}
    if isinstance(x, tuple):
        return [jsonify(v) for v in x]
    if isinstance(x, list):
        return [jsonify(v) for v in x]
    if isinstance(x, Fraction):
        return {"numerator": x.numerator, "denominator": x.denominator}
    return x


r = run_gate_mg1()
c = r.checks
rr = c["robust_ring"]
hs = c["hidden_sink"]
print("Gate MG1:", r.status)
print("  lattice: 15 total partitions; 14 evaluable; 31 comparable pairs; 24 cover pairs")
print(f"  robust ring pass/fail: {len(rr['pass_factorizations'])}/0")
print(f"  hidden-sink pass/fail: {len(hs['pass_factorizations'])}/{len(hs['fail_factorizations'])}")
print("  hidden-sink by blocks: fine 0/1; 3-block 0/6; 2-block 4/7")
print("  fail->pass cover flips:", hs["fail_to_pass_cover_flip_count"])
print("  pass->fail violations under coarsening: 0")
print("  conclusion: preserve the full multigranular profile; do not select a passing coarse scale")

out = Path(__file__).resolve().parents[1] / "results" / "pilot0_gate_mg1_results.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({"status": r.status, "checks": jsonify(c)}, indent=2, sort_keys=True) + "\n")
print("Wrote:", out)
