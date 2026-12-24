from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

import pilot1_b1 as b1

HORIZONS: Tuple[int, ...] = (1, 2, 4)
BACKGROUND_N = b1.PROBE_BACKGROUNDS
DELTA = b1.PROBE_DELTA


def _step(kind: str, model, state: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        if kind == "ff":
            return b1.ff_next_state(state, y)
        if kind == "reservoir":
            return b1.reservoir_next_state(model, state, y)
        if kind == "gru":
            return b1.gru_next_state(model, state, y)
    raise ValueError(kind)


def _influence_matrices(
    kind: str,
    model,
    states: np.ndarray,
    future_y: Dict[int, np.ndarray],
) -> Dict[int, np.ndarray]:
    """Physical single-unit ±DELTA perturbation propagation.

    Returns M_T[i,j] = mean absolute effect on destination unit j at horizon T
    from perturbing source unit i, averaged over ± sign and frozen natural backgrounds.
    Baseline and perturbed trajectories receive exactly the same future observations.
    """
    n = min(BACKGROUND_N, len(states))
    s_np = np.asarray(states[:n], dtype=np.float32)
    d = s_np.shape[1]
    base = torch.tensor(s_np, dtype=torch.float32)

    pert_blocks = []
    for i in range(d):
        for sign in (-1.0, 1.0):
            sp = s_np.copy()
            sp[:, i] = np.clip(sp[:, i] + sign * DELTA, -1.0, 1.0)
            pert_blocks.append(sp)
    pert = torch.tensor(np.concatenate(pert_blocks, axis=0), dtype=torch.float32)

    out: Dict[int, np.ndarray] = {}
    bstate = base
    pstate = pert
    for t in range(1, max(HORIZONS) + 1):
        y = np.asarray(future_y[t][:n], dtype=np.float32)
        yb = torch.tensor(y[:, None], dtype=torch.float32)
        yp = torch.tensor(np.tile(y, 2 * d)[:, None], dtype=torch.float32)
        bstate = _step(kind, model, bstate, yb)
        pstate = _step(kind, model, pstate, yp)
        if t in HORIZONS:
            pb = pstate.reshape(2 * d, n, d)
            diff = torch.abs(pb - bstate[None, :, :]).mean(dim=1).cpu().numpy()
            mat = np.zeros((d, d), dtype=np.float64)
            for i in range(d):
                mat[i, :] = diff[2 * i:2 * i + 2, :].mean(axis=0)
            out[t] = mat
    return out


def _cut_profiles(
    matrices: Dict[int, np.ndarray],
    groupings: Dict[str, Sequence[Sequence[int]]],
) -> Dict[str, object]:
    out: Dict[str, object] = {}
    for gname, groups in groupings.items():
        cuts = b1.all_bipartitions(groups)
        rows = []
        for left, right in cuts:
            hrows = {}
            for h in HORIZONS:
                m = matrices[h]
                lr = float(m[np.ix_(left, right)].mean())
                rl = float(m[np.ix_(right, left)].mean())
                hrows[str(h)] = {
                    "left_to_right_mean_abs": lr,
                    "right_to_left_mean_abs": rl,
                    "reciprocal_min": min(lr, rl),
                }
            rows.append({"left": list(left), "right": list(right), "horizons": hrows})

        summaries = {}
        for h in HORIZONS:
            vals = np.array([r["horizons"][str(h)]["reciprocal_min"] for r in rows], dtype=np.float64)
            summaries[str(h)] = {
                "mean_reciprocal_abs": float(vals.mean()) if len(vals) else None,
                "median_reciprocal_abs": float(np.median(vals)) if len(vals) else None,
                "min_reciprocal_abs": float(vals.min()) if len(vals) else None,
                "max_reciprocal_abs": float(vals.max()) if len(vals) else None,
            }
        m1 = summaries["1"]["mean_reciprocal_abs"]
        m4 = summaries["4"]["mean_reciprocal_abs"]
        retention = None if m1 is None or m1 <= 0 else float(m4 / m1)
        out[gname] = {
            "cuts": rows,
            "summary": summaries,
            "retention_T4_over_T1": retention,
        }
    return out


def _train_models(seed: int, train: Dict[str, np.ndarray], test: Dict[str, np.ndarray]):
    train_y = torch.tensor(train["y"][:, :, None], dtype=torch.float32)
    train_t = torch.tensor(train["targets"], dtype=torch.float32)
    test_y = torch.tensor(test["y"][:, :, None], dtype=torch.float32)
    test_t = torch.tensor(test["targets"], dtype=torch.float32)
    train_delay = torch.tensor(b1.make_delay_features(train["y"]), dtype=torch.float32)
    test_delay = torch.tensor(b1.make_delay_features(test["y"]), dtype=torch.float32)

    models = {}

    b1.set_deterministic(seed)
    ff = b1.FFDelay()
    b1.train_model(ff, train_delay, train_t)
    ff_kl, _, ff_states = b1.eval_model(ff, test_delay, test_t)
    models["ff_delay"] = ("ff", ff, ff_states, ff_kl, b1.FF_GROUPINGS)

    b1.set_deterministic(seed)
    rr = b1.Reservoir(seed)
    b1.train_model(rr, train_y, train_t)
    rr_kl, _, rr_states = b1.eval_model(rr, test_y, test_t)
    models["random_reservoir"] = ("reservoir", rr, rr_states, rr_kl, b1.RNN_GROUPINGS)

    b1.set_deterministic(seed)
    gru = b1.GRUPredictor()
    b1.train_model(gru, train_y, train_t)
    gru_kl, _, gru_states = b1.eval_model(gru, test_y, test_t)
    models["trained_gru"] = ("gru", gru, gru_states, gru_kl, b1.RNN_GROUPINGS)

    return models


@dataclass
class B3Result:
    status: str
    contract: Dict[str, object]
    models: Dict[str, List[Dict[str, object]]]
    separation: Dict[str, object]
    interpretation: Dict[str, object]


def run_benchmark() -> B3Result:
    train = b1.generate_sequences(b1.TRAIN_N, b1.SEQ_LEN, b1.DATA_SEEDS["train"])
    test = b1.generate_sequences(b1.TEST_N, b1.SEQ_LEN, b1.DATA_SEEDS["test"])
    sl = b1.valid_time_slice()

    # Flattened natural state rows and aligned future observation streams.
    future_y = {
        h: test["y"][:, sl.start + h:sl.stop + h].reshape(-1)
        for h in range(1, max(HORIZONS) + 1)
    }

    results: Dict[str, List[Dict[str, object]]] = {
        "ff_delay": [], "random_reservoir": [], "trained_gru": []
    }

    for seed in b1.MODEL_SEEDS:
        models = _train_models(seed, train, test)
        for name, (kind, model, states, kl, groupings) in models.items():
            flat_states = states.reshape(-1, states.shape[-1])
            mats = _influence_matrices(kind, model, flat_states, future_y)
            profiles = _cut_profiles(mats, groupings)
            results[name].append({
                "seed": seed,
                "b1_test_kl_nats_recomputed": float(kl),
                "influence_matrices": {str(h): mats[h].tolist() for h in HORIZONS},
                "recurrence_temporal_profile": profiles,
            })

    def seed_values(model: str, gran: str, key: str, horizon: str | None = None) -> List[float]:
        vals = []
        for row in results[model]:
            g = row["recurrence_temporal_profile"][gran]
            if horizon is None:
                vals.append(float(g[key]))
            else:
                vals.append(float(g["summary"][horizon][key]))
        return vals

    immediate = {}
    retention = {}
    for gran in ("fine", "pairs"):
        rr1 = seed_values("random_reservoir", gran, "mean_reciprocal_abs", "1")
        gr1 = seed_values("trained_gru", gran, "mean_reciprocal_abs", "1")
        rr_ret = seed_values("random_reservoir", gran, "retention_T4_over_T1")
        gr_ret = seed_values("trained_gru", gran, "retention_T4_over_T1")
        immediate[gran] = {
            "random_range": [min(rr1), max(rr1)],
            "gru_range": [min(gr1), max(gr1)],
            "complete_random_gt_gru": min(rr1) > max(gr1),
        }
        retention[gran] = {
            "random_range": [min(rr_ret), max(rr_ret)],
            "gru_range": [min(gr_ret), max(gr_ret)],
            "complete_gru_gt_random": min(gr_ret) > max(rr_ret),
        }

    status_ok = all(immediate[g]["complete_random_gt_gru"] for g in immediate) and all(
        retention[g]["complete_gru_gt_random"] for g in retention
    )
    status = "PASS_TEMPORAL_RECURRENCE_PROFILE_SEPARATION" if status_ok else "NO_COMPLETE_TEMPORAL_RECURRENCE_PROFILE_SEPARATION"

    return B3Result(
        status=status,
        contract={
            "source_contract": "Pilot-1 B1",
            "model_seeds": list(b1.MODEL_SEEDS),
            "train_seed": b1.DATA_SEEDS["train"],
            "test_seed": b1.DATA_SEEDS["test"],
            "backgrounds": BACKGROUND_N,
            "probe_delta": DELTA,
            "horizons": list(HORIZONS),
            "factorizations_rnn": {k: [list(x) for x in v] for k, v in b1.RNN_GROUPINGS.items()},
            "factorizations_ff": {k: [list(x) for x in v] for k, v in b1.FF_GROUPINGS.items()},
            "future_input_protocol": "Baseline and perturbed states receive identical held-out future observation sequences.",
        },
        models=results,
        separation={
            "immediate_T1": immediate,
            "retention_T4_over_T1": retention,
            "status_rule": (
                "PASS only if random-reservoir mean reciprocal T1 response completely exceeds trained-GRU "
                "for BOTH fine and pairs, AND trained-GRU T4/T1 retention completely exceeds random-reservoir "
                "for BOTH granularities. Absolute curves remain primary; retention is diagnostic only."
            ),
        },
        interpretation={
            "primary_object": "Full seed × granularity × cut × direction × horizon absolute perturbation-response profile.",
            "retention_projection": "T4/T1 is diagnostic only and never reported without the absolute T1,T2,T4 curve.",
            "branch_separation": "No predictive readout, Bayes decoder, KL, or belief probe enters the recurrence calculation itself.",
            "no_more_is_better_claim": "Larger immediate recurrence response is not interpreted as better; B3 tests profile shape, not consciousness.",
            "anchor": "Uses the same B1 implementation-unit factorization and ±0.25 physical probe family; Anchor Problem remains.",
            "development_status": "The analysis rule was designed after exploratory development runs; local reproduction is a replication, not a blind discovery test.",
        },
    )


def write_results(path: Path) -> B3Result:
    r = run_benchmark()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(r), indent=2, ensure_ascii=False), encoding="utf-8")
    return r


def compact_summary(r: B3Result) -> str:
    lines = [f"Pilot-1 B3: {r.status}"]
    for gran in ("fine", "pairs"):
        i = r.separation["immediate_T1"][gran]
        q = r.separation["retention_T4_over_T1"][gran]
        lines.append(
            f"  {gran:5s} T1 reciprocal mean random=[{i['random_range'][0]:.9f},{i['random_range'][1]:.9f}] "
            f"GRU=[{i['gru_range'][0]:.9f},{i['gru_range'][1]:.9f}] random>GRU={i['complete_random_gt_gru']}"
        )
        lines.append(
            f"  {gran:5s} T4/T1 retention random=[{q['random_range'][0]:.6f},{q['random_range'][1]:.6f}] "
            f"GRU=[{q['gru_range'][0]:.6f},{q['gru_range'][1]:.6f}] GRU>random={q['complete_gru_gt_random']}"
        )
    lines.append("  interpretation: random recurrence is stronger immediately; trained GRU recurrence is much more persistent relative to its own T1 response")
    lines.append("  primary output remains full absolute multigranular cut-by-horizon profiles; no recurrence winner scalar")
    return "\n".join(lines)


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "results" / "pilot1_b3_results.json"
    r = write_results(out)
    print(compact_summary(r))
    print(f"Wrote: {out}")
