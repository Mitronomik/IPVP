import json
from pathlib import Path

from gate_f2_exact import run_gate_f2


def conv(x):
    if isinstance(x, dict):
        return {str(k): conv(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [conv(v) for v in x]
    return x


r = run_gate_f2()
print("Gate F2:", r.status)
p = r.checks["predictive_profiles"]["1"]
x = r.checks["recurrence_factorization_dependence"]
print("  original predictive support:", p["original_predictive_supports"])
print("  transformed predictive support:", p["transformed_predictive_supports"])
print("  original full-support strong connectivity:", int(x["original_full_support_strongly_connected"]))
print("  transformed full-block strong connectivity:", int(x["transformed_full_block_strongly_connected"]))
print("  transformed q0|rest reciprocal probe:", int(x["transformed_q0_vs_rest_probe"]["reciprocal_exact"]))
print("  conclusion: I1 integrated-recurrence verdict is coordinate/factorization dependent")

out = Path(__file__).resolve().parents[1] / "results" / "pilot0_gate_f2_results.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({"status": r.status, "checks": conv(r.checks)}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print("Wrote:", out)
