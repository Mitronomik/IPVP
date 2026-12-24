from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

from gate_x2_exact import run_gate_x2


def encode(x):
    if isinstance(x, Fraction):
        return {"numerator": x.numerator, "denominator": x.denominator}
    if isinstance(x, tuple):
        return [encode(v) for v in x]
    if isinstance(x, list):
        return [encode(v) for v in x]
    if isinstance(x, dict):
        return {str(k): encode(v) for k, v in x.items()}
    return x


if __name__ == "__main__":
    r = run_gate_x2()
    c = r.checks
    print("Gate X2:", r.status)
    for key in ("passive_shift", "independent_lfsr", "frankenstein_product", "integrated_recurrent_predictor"):
        s = c[key]
        print(
            f"  {key:30s} predictive={int(s['predictive_nontrivial_exact'])} "
            f"irreducible={int(s['probe_irreducible_all_cuts'])} "
            f"same-block={int(s['subject_core_candidate'])} "
            f"J={s['J_bits_display']:.15f}"
        )
    print(
        "  integrated predictive joint == passive shift:",
        c["integrated_predictive_joint_equals_passive_shift_exact"],
    )
    print(
        "  LFSR T=1 masking rescued by later preregistered horizon:",
        c["lfsr_has_T1_masking_but_reciprocity_at_later_preregistered_horizon"],
    )
    print("  conclusion: same physical block + full zero/nonzero cut profile survives X1")

    out = Path(__file__).resolve().parents[1] / "results" / "pilot0_gate_x2_results.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(encode({"status": r.status, "checks": c}), indent=2, ensure_ascii=False) + "\n")
    print("Wrote:", out)
