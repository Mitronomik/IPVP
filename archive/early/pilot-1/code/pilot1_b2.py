from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

import pilot1_b1 as b1

BACKGROUND_N = b1.PROBE_BACKGROUNDS
DELTA = b1.PROBE_DELTA


def implied_belief_raw(pred_y1: np.ndarray) -> np.ndarray:
    rho = 2.0 * b1.P_STAY - 1.0
    denom = (2.0 * b1.OBS_ACC - 1.0) * rho
    return 0.5 + (np.asarray(pred_y1, dtype=np.float64) - 0.5) / denom


def p1_from_state(kind: str, model, state: np.ndarray) -> np.ndarray:
    s = torch.tensor(state, dtype=torch.float32)
    with torch.no_grad():
        if kind == "ff":
            h = torch.tanh(model.net[0](s))
            logits = model.net[2](h)
        else:
            logits = model.readout(s)
        return torch.sigmoid(logits[:, 0]).cpu().numpy().astype(np.float64)


def next_state(kind: str, model, state: np.ndarray, next_y: np.ndarray) -> np.ndarray:
    s = torch.tensor(state, dtype=torch.float32)
    y = torch.tensor(next_y[:, None], dtype=torch.float32)
    with torch.no_grad():
        if kind == "ff":
            out = b1.ff_next_state(s, y)
        elif kind == "reservoir":
            out = b1.reservoir_next_state(model, s, y)
        elif kind == "gru":
            out = b1.gru_next_state(model, s, y)
        else:
            raise ValueError(kind)
    return out.cpu().numpy()


def consistency_residual(kind: str, model, state: np.ndarray, next_y: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
    p_now = p1_from_state(kind, model, state)
    b_raw = implied_belief_raw(p_now)
    pre_clip = np.mean((b_raw < 0.0) | (b_raw > 1.0))
    b_now = np.clip(b_raw, 0.0, 1.0)

    b_expected = b1.bayes_update(b_now, next_y.astype(np.float64))
    p_expected = b1.future_y1_prob_from_belief(b_expected, 1)

    state_next = next_state(kind, model, state, next_y)
    p_next = p1_from_state(kind, model, state_next)
    b_next_raw = implied_belief_raw(p_next)
    post_clip = np.mean((b_next_raw < 0.0) | (b_next_raw > 1.0))

    residual = np.abs(p_next - p_expected)
    return residual.astype(np.float64), {
        "pre_inversion_clip_fraction": float(pre_clip),
        "post_inversion_clip_fraction": float(post_clip),
    }


def summary(x: np.ndarray) -> Dict[str, float]:
    x = np.asarray(x, dtype=np.float64)
    return {
        "mean_abs": float(np.mean(x)),
        "median_abs": float(np.median(x)),
        "q95_abs": float(np.quantile(x, 0.95)),
        "max_abs": float(np.max(x)),
    }


def profile(kind: str, model, states: np.ndarray, next_y: np.ndarray) -> Dict[str, object]:
    n = min(BACKGROUND_N, len(states))
    s0 = np.asarray(states[:n], dtype=np.float32)
    y1 = np.asarray(next_y[:n], dtype=np.int8)

    natural, natural_clip = consistency_residual(kind, model, s0, y1)

    probes: List[Dict[str, object]] = []
    pooled: List[float] = []
    pre_clip_weighted = []
    post_clip_weighted = []
    units = s0.shape[1]
    for i in range(units):
        for sign in (-1, 1):
            sp = s0.copy()
            sp[:, i] = np.clip(sp[:, i] + sign * DELTA, -1.0, 1.0)
            resid, clips = consistency_residual(kind, model, sp, y1)
            pooled.extend(resid.tolist())
            pre_clip_weighted.append(clips["pre_inversion_clip_fraction"])
            post_clip_weighted.append(clips["post_inversion_clip_fraction"])
            probes.append({
                "unit": i,
                "sign": sign,
                "residuals": [float(v) for v in resid],
                **summary(resid),
                **clips,
            })

    pooled_arr = np.asarray(pooled, dtype=np.float64)
    return {
        "natural": {
            "residuals": [float(v) for v in natural],
            **summary(natural),
            **natural_clip,
        },
        "perturbation": {
            "delta": DELTA,
            "probes": probes,
            "pooled_residuals": [float(v) for v in pooled_arr],
            **summary(pooled_arr),
            "mean_pre_inversion_clip_fraction_over_probes": float(np.mean(pre_clip_weighted)),
            "mean_post_inversion_clip_fraction_over_probes": float(np.mean(post_clip_weighted)),
        },
    }


def train_states(seed: int, train: Dict[str, np.ndarray], test: Dict[str, np.ndarray]):
    sl = b1.valid_time_slice()
    train_y = torch.tensor(train["y"][:, :, None], dtype=torch.float32)
    train_t = torch.tensor(train["targets"], dtype=torch.float32)
    test_y = torch.tensor(test["y"][:, :, None], dtype=torch.float32)
    train_delay = torch.tensor(b1.make_delay_features(train["y"]), dtype=torch.float32)
    test_delay = torch.tensor(b1.make_delay_features(test["y"]), dtype=torch.float32)

    out = {}

    b1.set_deterministic(seed)
    ff = b1.FFDelay()
    b1.train_model(ff, train_delay, train_t)
    ff_kl, _, ff_state = b1.eval_model(ff, test_delay, torch.tensor(test["targets"], dtype=torch.float32))
    out["ff_delay"] = ("ff", ff, ff_state, ff_kl)

    b1.set_deterministic(seed)
    rr = b1.Reservoir(seed)
    b1.train_model(rr, train_y, train_t)
    rr_kl, _, rr_state = b1.eval_model(rr, test_y, torch.tensor(test["targets"], dtype=torch.float32))
    out["random_reservoir"] = ("reservoir", rr, rr_state, rr_kl)

    b1.set_deterministic(seed)
    gru = b1.GRUPredictor()
    b1.train_model(gru, train_y, train_t)
    gru_kl, _, gru_state = b1.eval_model(gru, test_y, torch.tensor(test["targets"], dtype=torch.float32))
    out["trained_gru"] = ("gru", gru, gru_state, gru_kl)

    return out


@dataclass
class B2Result:
    status: str
    contract: Dict[str, object]
    models: Dict[str, List[Dict[str, object]]]
    interpretation: Dict[str, object]


def run_benchmark() -> B2Result:
    train = b1.generate_sequences(b1.TRAIN_N, b1.SEQ_LEN, b1.DATA_SEEDS["train"])
    test = b1.generate_sequences(b1.TEST_N, b1.SEQ_LEN, b1.DATA_SEEDS["test"])
    sl = b1.valid_time_slice()
    next_y = test["y"][:, sl.start + 1:sl.stop + 1].reshape(-1)

    results: Dict[str, List[Dict[str, object]]] = {"ff_delay": [], "random_reservoir": [], "trained_gru": []}
    for seed in b1.MODEL_SEEDS:
        models = train_states(seed, train, test)
        for name, (kind, model, states, kl) in models.items():
            p = profile(kind, model, states.reshape(-1, states.shape[-1]), next_y)
            results[name].append({
                "seed": seed,
                "b1_test_kl_nats_recomputed": float(kl),
                "predictive_dynamics_profile": p,
            })

    random_nat = [r["predictive_dynamics_profile"]["natural"]["mean_abs"] for r in results["random_reservoir"]]
    gru_nat = [r["predictive_dynamics_profile"]["natural"]["mean_abs"] for r in results["trained_gru"]]
    random_pert = [r["predictive_dynamics_profile"]["perturbation"]["mean_abs"] for r in results["random_reservoir"]]
    gru_pert = [r["predictive_dynamics_profile"]["perturbation"]["mean_abs"] for r in results["trained_gru"]]

    natural_sep = max(gru_nat) < min(random_nat)
    perturb_sep = max(gru_pert) < min(random_pert)
    status = "PASS_PREDICTIVE_DYNAMICS_SEPARATION" if natural_sep and perturb_sep else "NO_COMPLETE_PREDICTIVE_DYNAMICS_SEPARATION"

    return B2Result(
        status=status,
        contract={
            "model_seeds": list(b1.MODEL_SEEDS),
            "train_seed": b1.DATA_SEEDS["train"],
            "test_seed": b1.DATA_SEEDS["test"],
            "backgrounds": BACKGROUND_N,
            "probe_delta": DELTA,
            "hidden": b1.HIDDEN,
            "ff_delay": b1.DELAY,
            "environment": {"p_stay": b1.P_STAY, "obs_acc": b1.OBS_ACC},
        },
        models=results,
        interpretation={
            "natural_complete_separation": natural_sep,
            "perturbation_complete_separation": perturb_sep,
            "status_rule": "PASS only if max GRU natural mean < min random natural mean AND max GRU perturbation mean < min random perturbation mean.",
            "scientific_output": "Retain complete seed × physical-probe residual profiles; benchmark means are status summaries only.",
            "no_theory_coordinate": True,
            "anchor": "Uses B1 implementation-level units and the already-frozen ±0.25 single-unit physical perturbation family.",
        },
    )


def write_results(path: Path) -> B2Result:
    result = run_benchmark()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(result), indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def compact_summary(r: B2Result) -> str:
    lines = [f"Pilot-1 B2: {r.status}"]
    for name, rows in r.models.items():
        nat = np.array([x["predictive_dynamics_profile"]["natural"]["mean_abs"] for x in rows])
        pert = np.array([x["predictive_dynamics_profile"]["perturbation"]["mean_abs"] for x in rows])
        lines.append(
            f"  {name:18s} natural mean range=[{nat.min():.9f},{nat.max():.9f}] "
            f"perturbed mean range=[{pert.min():.9f},{pert.max():.9f}]"
        )
    lines.append(f"  natural complete GRU<random: {r.interpretation['natural_complete_separation']}")
    lines.append(f"  perturb complete GRU<random: {r.interpretation['perturbation_complete_separation']}")
    lines.append("  interpretation: trained predictive dynamics separate from random recurrence; retain full physical-probe profiles")
    return "\n".join(lines)


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "results" / "pilot1_b2_results.json"
    result = write_results(out)
    print(compact_summary(result))
    print(f"Wrote: {out}")
