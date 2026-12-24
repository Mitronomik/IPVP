import json
from fractions import Fraction
from pathlib import Path

from gate_f3_exact import run_gate_f3


def enc(x):
    if isinstance(x, Fraction):
        return {"numerator": x.numerator, "denominator": x.denominator}
    if isinstance(x, tuple):
        return [enc(v) for v in x]
    if isinstance(x, dict):
        return {str(k): enc(v) for k, v in x.items()}
    if isinstance(x, list):
        return [enc(v) for v in x]
    return x


r = run_gate_f3()
print("Gate F3:", r.status)
ring = r.checks["robust_ring_control"]
sink = r.checks["hidden_sink_adversarial_system"]
print(f"  robust ring fine/paired verdict: {int(ring['fine_verdict'])}/{int(ring['paired_verdict'])}")
print(f"  hidden-sink fine/paired verdict: {int(sink['fine_verdict'])}/{int(sink['paired_verdict'])}")
print("  hidden-sink nonreciprocal fine cuts:", sink["fine"]["nonreciprocal_cuts"])
print("  shared paired-cut physical channels unchanged exact:", sink["shared_coarse_cut_channels_equal_exact"])
print("  conclusion: physical coarse grouping can hide fine-grained one-way appendages under the same micro-intervention budget")

out = Path(__file__).resolve().parents[1] / "results" / "pilot0_gate_f3_results.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({"status": r.status, "checks": enc(r.checks)}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print("Wrote:", out)
