import json
from pathlib import Path

from gate_a1_exact import run_gate_a1


def enc(x):
    if isinstance(x, tuple):
        return [enc(v) for v in x]
    if isinstance(x, dict):
        return {str(k): enc(v) for k, v in x.items()}
    if isinstance(x, list):
        return [enc(v) for v in x]
    return x


r = run_gate_a1()
print("Gate A1:", r.status)
p = r.checks["intervention_family_identifiability"]
print("  physical single-latch family size:", p["physical_single_z_latch_family_size"])
print("  coordinate q hard-do family size:", p["coordinate_q_harddo_family_size"])
print("  exact family overlap:", p["family_overlap_count"])
print("  same physical post-intervention dynamics under basis change:", r.checks["same_physics_under_coordinate_relabeling"]["post_intervention_full_closed_loop_rows_conjugate_exact"])
print("  conclusion: F2 is blocked only after fixing physical intervention semantics; Anchor Problem remains")

out = Path(__file__).resolve().parents[1] / "results" / "pilot0_gate_a1_results.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({"status": r.status, "checks": enc(r.checks)}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print("Wrote:", out)
