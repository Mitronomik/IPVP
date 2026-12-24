from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch
from torch import nn

# -----------------------------------------------------------------------------
# Frozen Pilot-1 B1 contract
# -----------------------------------------------------------------------------
P_STAY = 15.0 / 16.0
OBS_ACC = 5.0 / 8.0
HORIZONS: Tuple[int, ...] = (1, 2, 4)
SEQ_LEN = 48
DELAY = 4
HIDDEN = 8
TRAIN_N = 1024
VAL_N = 256
TEST_N = 512
BATCH = 128
EPOCHS = 30
LR = 1e-2
MODEL_SEEDS: Tuple[int, ...] = (11, 23, 37, 41, 53)
DATA_SEEDS = {"train": 20260827, "val": 20260828, "test": 20260829}
RESERVOIR_RADIUS = 0.90
PROBE_DELTA = 0.25
PROBE_BACKGROUNDS = 128
RIDGE = 1e-6
EPS = 1e-12

# Physical granularity family. Units are implementation-level state variables.
# For RNN/GRU: 8 hidden units. For FF+delay: 4 physical delay slots.
RNN_GROUPINGS = {
    "fine": tuple((i,) for i in range(HIDDEN)),
    "pairs": tuple((i, i + 1) for i in range(0, HIDDEN, 2)),
}
FF_GROUPINGS = {
    "fine": tuple((i,) for i in range(DELAY)),
    "pairs": ((0, 1), (2, 3)),
}


def set_deterministic(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)


def bayes_update(b_prev: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Exact-in-model Bayesian posterior P(W_t=1 | y_0:t), float64."""
    prior = b_prev * P_STAY + (1.0 - b_prev) * (1.0 - P_STAY)
    like1 = np.where(y > 0.5, OBS_ACC, 1.0 - OBS_ACC)
    like0 = np.where(y > 0.5, 1.0 - OBS_ACC, OBS_ACC)
    num = prior * like1
    den = num + (1.0 - prior) * like0
    return num / den


def future_y1_prob_from_belief(b: np.ndarray, horizon: int) -> np.ndarray:
    rho = 2.0 * P_STAY - 1.0
    p_w1 = 0.5 + (b - 0.5) * (rho ** horizon)
    return (1.0 - OBS_ACC) + (2.0 * OBS_ACC - 1.0) * p_w1


def generate_sequences(n: int, length: int, seed: int) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    w = np.zeros((n, length), dtype=np.int8)
    y = np.zeros((n, length), dtype=np.int8)
    w[:, 0] = rng.integers(0, 2, size=n, dtype=np.int8)
    flip_obs = rng.random(n) >= OBS_ACC
    y[:, 0] = np.bitwise_xor(w[:, 0], flip_obs.astype(np.int8))
    for t in range(1, length):
        flip_w = rng.random(n) >= P_STAY
        w[:, t] = np.bitwise_xor(w[:, t - 1], flip_w.astype(np.int8))
        flip_obs = rng.random(n) >= OBS_ACC
        y[:, t] = np.bitwise_xor(w[:, t], flip_obs.astype(np.int8))

    belief = np.full((n,), 0.5, dtype=np.float64)
    beliefs = np.zeros((n, length), dtype=np.float64)
    for t in range(length):
        belief = bayes_update(belief, y[:, t])
        beliefs[:, t] = belief

    targets = np.zeros((n, length, len(HORIZONS)), dtype=np.float64)
    for j, h in enumerate(HORIZONS):
        targets[:, :, j] = future_y1_prob_from_belief(beliefs, h)

    return {"w": w, "y": y, "belief": beliefs, "targets": targets}


def valid_time_slice() -> slice:
    # Need DELAY observations and all preregistered future horizons to be valid.
    return slice(DELAY - 1, SEQ_LEN - max(HORIZONS))


def flatten_valid(arr: np.ndarray) -> np.ndarray:
    return arr[:, valid_time_slice(), ...].reshape(-1, *arr.shape[2:])


def make_delay_features(y: np.ndarray) -> np.ndarray:
    n, length = y.shape
    out = np.zeros((n, length, DELAY), dtype=np.float32)
    for t in range(DELAY - 1, length):
        out[:, t, :] = y[:, t - DELAY + 1:t + 1]
    return out


def bernoulli_kl(target: torch.Tensor, pred: torch.Tensor) -> torch.Tensor:
    t = target.clamp(EPS, 1.0 - EPS)
    p = pred.clamp(EPS, 1.0 - EPS)
    return t * torch.log(t / p) + (1.0 - t) * torch.log((1.0 - t) / (1.0 - p))


def oracle_entropy_nats(target: np.ndarray) -> float:
    t = np.clip(target, EPS, 1.0 - EPS)
    h = -(t * np.log(t) + (1 - t) * np.log(1 - t))
    return float(np.mean(h))


def reactive_predictions(y: np.ndarray) -> np.ndarray:
    # Agent sees only current y and resets its prior to 1/2 each step.
    b = np.where(y > 0.5, OBS_ACC, 1.0 - OBS_ACC).astype(np.float64)
    out = np.zeros((*y.shape, len(HORIZONS)), dtype=np.float64)
    for j, h in enumerate(HORIZONS):
        out[:, :, j] = future_y1_prob_from_belief(b, h)
    return out


class FFDelay(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(DELAY, HIDDEN), nn.Tanh(), nn.Linear(HIDDEN, len(HORIZONS)))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: [B,T,DELAY]
        h = torch.tanh(self.net[0](x))
        logits = self.net[2](h)
        return logits, x  # physical dynamic state is the delay line, not transient MLP activation


class Reservoir(nn.Module):
    def __init__(self, seed: int):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        win = torch.randn(HIDDEN, 1, generator=gen, dtype=torch.float64) * 0.8
        wrec = torch.randn(HIDDEN, HIDDEN, generator=gen, dtype=torch.float64)
        eig = torch.linalg.eigvals(wrec).abs().max().real
        wrec = wrec * (RESERVOIR_RADIUS / float(eig))
        self.register_buffer("win", win.to(torch.float32))
        self.register_buffer("wrec", wrec.to(torch.float32))
        self.readout = nn.Linear(HIDDEN, len(HORIZONS))

    def states(self, y: torch.Tensor) -> torch.Tensor:
        # y [B,T,1]
        b, t, _ = y.shape
        h = torch.zeros((b, HIDDEN), dtype=y.dtype, device=y.device)
        hs = []
        for k in range(t):
            h = torch.tanh(y[:, k, :] @ self.win.T + h @ self.wrec.T)
            hs.append(h)
        return torch.stack(hs, dim=1)

    def forward(self, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.states(y)
        return self.readout(h), h


class GRUPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.gru = nn.GRU(input_size=1, hidden_size=HIDDEN, batch_first=True)
        self.readout = nn.Linear(HIDDEN, len(HORIZONS))

    def forward(self, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h, _ = self.gru(y)
        return self.readout(h), h


def batches(x: torch.Tensor, target: torch.Tensor, batch_size: int) -> Iterable[Tuple[torch.Tensor, torch.Tensor]]:
    n = x.shape[0]
    for i in range(0, n, batch_size):
        yield x[i:i + batch_size], target[i:i + batch_size]


def train_model(model: nn.Module, train_x: torch.Tensor, train_t: torch.Tensor) -> None:
    # Reservoir: freeze everything but readout by construction.
    if isinstance(model, Reservoir):
        for name, p in model.named_parameters():
            p.requires_grad = name.startswith("readout")
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=LR)
    loss_fn = nn.BCEWithLogitsLoss()
    model.train()
    for _ in range(EPOCHS):
        for xb, tb in batches(train_x, train_t, BATCH):
            opt.zero_grad(set_to_none=True)
            logits, _ = model(xb)
            sl = valid_time_slice()
            loss = loss_fn(logits[:, sl, :], tb[:, sl, :])
            loss.backward()
            opt.step()


def eval_model(model: nn.Module, x: torch.Tensor, target: torch.Tensor) -> Tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    with torch.no_grad():
        logits, state = model(x)
        p = torch.sigmoid(logits[:, valid_time_slice(), :])
        t = target[:, valid_time_slice(), :]
        kl = float(bernoulli_kl(t, p).mean().item())
        return kl, p.cpu().numpy(), state[:, valid_time_slice(), :].cpu().numpy()


def ridge_probe_r2(features: np.ndarray, belief: np.ndarray, train_fraction: float = 0.5) -> float:
    x = features.reshape(-1, features.shape[-1]).astype(np.float64)
    y = belief.reshape(-1).astype(np.float64)
    cut = int(len(x) * train_fraction)
    xtr, xte = x[:cut], x[cut:]
    ytr, yte = y[:cut], y[cut:]
    # Standardize on training split; keep deterministic.
    mu = xtr.mean(axis=0, keepdims=True)
    sd = xtr.std(axis=0, keepdims=True)
    sd[sd < 1e-12] = 1.0
    xtr = (xtr - mu) / sd
    xte = (xte - mu) / sd
    xtr1 = np.concatenate([xtr, np.ones((len(xtr), 1))], axis=1)
    xte1 = np.concatenate([xte, np.ones((len(xte), 1))], axis=1)
    a = xtr1.T @ xtr1 + RIDGE * np.eye(xtr1.shape[1])
    coef = np.linalg.solve(a, xtr1.T @ ytr)
    pred = xte1 @ coef
    ss_res = float(np.sum((yte - pred) ** 2))
    ss_tot = float(np.sum((yte - yte.mean()) ** 2))
    return 1.0 - ss_res / ss_tot


def all_bipartitions(groups: Sequence[Sequence[int]]) -> List[Tuple[Tuple[int, ...], Tuple[int, ...]]]:
    # Unique A|B cuts of macro-groups. A contains group 0 to remove complement duplicates.
    m = len(groups)
    cuts = []
    for mask in range(1, 1 << m):
        if not (mask & 1):
            continue
        if mask == (1 << m) - 1:
            continue
        left = tuple(sorted(i for g in range(m) if mask & (1 << g) for i in groups[g]))
        right = tuple(sorted(i for g in range(m) if not (mask & (1 << g)) for i in groups[g]))
        cuts.append((left, right))
    return cuts


def ff_next_state(state: torch.Tensor, next_y: torch.Tensor) -> torch.Tensor:
    # state order oldest -> newest
    return torch.cat([state[:, 1:], next_y], dim=1)


def reservoir_next_state(model: Reservoir, state: torch.Tensor, next_y: torch.Tensor) -> torch.Tensor:
    return torch.tanh(next_y @ model.win.T + state @ model.wrec.T)


def gru_next_state(model: GRUPredictor, state: torch.Tensor, next_y: torch.Tensor) -> torch.Tensor:
    # PyTorch GRU one-step using actual implementation.
    out, h = model.gru(next_y.unsqueeze(1), state.unsqueeze(0))
    return out[:, 0, :]


def cut_response_profile(
    kind: str,
    model: nn.Module | None,
    states: np.ndarray,
    next_y: np.ndarray,
    groupings: Dict[str, Sequence[Sequence[int]]],
) -> Dict[str, List[Dict[str, object]]]:
    # Finite probe profile. No binary scientific threshold; retain response strengths.
    n = min(PROBE_BACKGROUNDS, len(states))
    s0 = torch.tensor(states[:n], dtype=torch.float32)
    y1 = torch.tensor(next_y[:n, None], dtype=torch.float32)

    def step(s: torch.Tensor) -> torch.Tensor:
        if kind == "ff":
            return ff_next_state(s, y1)
        if kind == "reservoir":
            assert isinstance(model, Reservoir)
            return reservoir_next_state(model, s, y1)
        if kind == "gru":
            assert isinstance(model, GRUPredictor)
            return gru_next_state(model, s, y1)
        raise ValueError(kind)

    baseline = step(s0)
    out: Dict[str, List[Dict[str, object]]] = {}
    for gname, groups in groupings.items():
        rows = []
        for left, right in all_bipartitions(groups):
            lr = []
            rl = []
            for src_side, dst_side, bucket in [(left, right, lr), (right, left, rl)]:
                for i in src_side:
                    for sign in (-1.0, 1.0):
                        sp = s0.clone()
                        sp[:, i] = torch.clamp(sp[:, i] + sign * PROBE_DELTA, -1.0, 1.0)
                        pert = step(sp)
                        diff = torch.abs(pert[:, list(dst_side)] - baseline[:, list(dst_side)])
                        bucket.append(float(diff.mean().item()))
            rows.append({
                "left": list(left),
                "right": list(right),
                "left_to_right_mean_abs": float(np.mean(lr)) if lr else 0.0,
                "right_to_left_mean_abs": float(np.mean(rl)) if rl else 0.0,
                "left_to_right_max_abs": float(np.max(lr)) if lr else 0.0,
                "right_to_left_max_abs": float(np.max(rl)) if rl else 0.0,
            })
        out[gname] = rows
    return out


def mortality_eval_from_belief_predictions(pred_belief: np.ndarray, w: np.ndarray) -> Dict[str, float]:
    # Downstream evaluation only. Start R=2; correct action resets to 2; wrong decrements.
    # Policy is MAP based on provided belief estimate.
    n, length = w.shape
    alive = np.ones(n, dtype=bool)
    resource = np.full(n, 2, dtype=np.int8)
    death_time = np.full(n, length, dtype=np.int32)
    for t in range(length):
        action = (pred_belief[:, t] >= 0.5).astype(np.int8)
        correct = action == w[:, t]
        resource = np.where(correct, 2, resource - 1)
        died = alive & (resource <= 0)
        death_time[died] = t + 1
        alive[died] = False
        resource[~alive] = 0
    return {
        "survival_to_end": float(np.mean(death_time >= length)),
        "mean_survival_steps": float(np.mean(death_time)),
    }


def reactive_belief(y: np.ndarray) -> np.ndarray:
    return np.where(y > 0, OBS_ACC, 1.0 - OBS_ACC).astype(np.float64)


def belief_from_future_prediction_first_horizon(pred_y1: np.ndarray) -> np.ndarray:
    # Invert p(Y_{t+1}=1 | b_t) for h=1. Used only to define downstream MAP policy.
    rho = 2.0 * P_STAY - 1.0
    denom = (2.0 * OBS_ACC - 1.0) * rho
    b = 0.5 + (pred_y1 - 0.5) / denom
    return np.clip(b, 0.0, 1.0)


@dataclass
class ModelSeedResult:
    seed: int
    test_kl_nats: float
    belief_probe_r2: float
    mortality_survival_to_end: float
    mortality_mean_survival_steps: float
    recurrence_profile: Dict[str, List[Dict[str, object]]]


@dataclass
class BenchmarkResult:
    status: str
    contract: Dict[str, object]
    analytic_memory_witness: Dict[str, object]
    baselines: Dict[str, object]
    models: Dict[str, List[Dict[str, object]]]
    interpretation: Dict[str, str]


def analytic_memory_witness() -> Dict[str, object]:
    # Exact rational witness from preregistration: history 001 yields action 0 although current y=1.
    from fractions import Fraction
    stay = Fraction(15, 16)
    acc = Fraction(5, 8)
    b = Fraction(1, 2)
    seq = (0, 0, 1)
    for yy in seq:
        prior = b * stay + (1 - b) * (1 - stay)
        if yy == 1:
            num = prior * acc
            den = num + (1 - prior) * (1 - acc)
        else:
            num = prior * (1 - acc)
            den = num + (1 - prior) * acc
        b = num / den
    return {
        "history": list(seq),
        "posterior_W1": f"{b.numerator}/{b.denominator}",
        "posterior_float": float(b),
        "bayes_action": int(b >= Fraction(1, 2)),
        "current_observation": seq[-1],
        "history_changes_action": bool(int(b >= Fraction(1, 2)) != seq[-1]),
    }


def run_benchmark() -> BenchmarkResult:
    # Dataset is fixed across model seeds.
    train = generate_sequences(TRAIN_N, SEQ_LEN, DATA_SEEDS["train"])
    val = generate_sequences(VAL_N, SEQ_LEN, DATA_SEEDS["val"])
    test = generate_sequences(TEST_N, SEQ_LEN, DATA_SEEDS["test"])

    train_y_seq = torch.tensor(train["y"][:, :, None], dtype=torch.float32)
    val_y_seq = torch.tensor(val["y"][:, :, None], dtype=torch.float32)
    test_y_seq = torch.tensor(test["y"][:, :, None], dtype=torch.float32)
    train_t = torch.tensor(train["targets"], dtype=torch.float32)
    val_t = torch.tensor(val["targets"], dtype=torch.float32)
    test_t = torch.tensor(test["targets"], dtype=torch.float32)
    train_delay = torch.tensor(make_delay_features(train["y"]), dtype=torch.float32)
    val_delay = torch.tensor(make_delay_features(val["y"]), dtype=torch.float32)
    test_delay = torch.tensor(make_delay_features(test["y"]), dtype=torch.float32)

    sl = valid_time_slice()
    target_test = test["targets"][:, sl, :]
    oracle_ent = oracle_entropy_nats(target_test)
    react_pred = reactive_predictions(test["y"])[:, sl, :]
    react_kl = float(np.mean(
        np.clip(target_test, EPS, 1-EPS) * np.log(np.clip(target_test, EPS, 1-EPS) / np.clip(react_pred, EPS, 1-EPS))
        + (1-np.clip(target_test, EPS, 1-EPS)) * np.log((1-np.clip(target_test, EPS, 1-EPS))/(1-np.clip(react_pred, EPS, 1-EPS)))
    ))

    # Downstream mortality baselines on a separate fixed test set.
    mortality = generate_sequences(TEST_N, SEQ_LEN, 20260830)
    oracle_mort = mortality_eval_from_belief_predictions(mortality["belief"], mortality["w"])
    react_mort = mortality_eval_from_belief_predictions(reactive_belief(mortality["y"]), mortality["w"])

    results: Dict[str, List[Dict[str, object]]] = {"ff_delay": [], "random_reservoir": [], "trained_gru": []}

    for seed in MODEL_SEEDS:
        # FF+delay
        set_deterministic(seed)
        ff = FFDelay()
        train_model(ff, train_delay, train_t)
        kl, pred, state = eval_model(ff, test_delay, test_t)
        belief = test["belief"][:, sl]
        r2 = ridge_probe_r2(state, belief)
        # mortality predictions require running full sequence
        with torch.no_grad():
            logits, _ = ff(torch.tensor(make_delay_features(mortality["y"]), dtype=torch.float32))
            p1 = torch.sigmoid(logits[..., 0]).cpu().numpy()
        b_est = belief_from_future_prediction_first_horizon(p1)
        mort = mortality_eval_from_belief_predictions(b_est, mortality["w"])
        rec = cut_response_profile(
            "ff", ff, state.reshape(-1, state.shape[-1]),
            test["y"][:, sl.start + 1:sl.stop + 1].reshape(-1), FF_GROUPINGS,
        )
        results["ff_delay"].append(asdict(ModelSeedResult(seed, kl, r2, mort["survival_to_end"], mort["mean_survival_steps"], rec)))

        # Random reservoir + trained readout
        set_deterministic(seed)
        rr = Reservoir(seed)
        train_model(rr, train_y_seq, train_t)
        kl, pred, state = eval_model(rr, test_y_seq, test_t)
        r2 = ridge_probe_r2(state, belief)
        with torch.no_grad():
            logits, _ = rr(torch.tensor(mortality["y"][:, :, None], dtype=torch.float32))
            p1 = torch.sigmoid(logits[..., 0]).cpu().numpy()
        b_est = belief_from_future_prediction_first_horizon(p1)
        mort = mortality_eval_from_belief_predictions(b_est, mortality["w"])
        rec = cut_response_profile(
            "reservoir", rr, state.reshape(-1, state.shape[-1]),
            test["y"][:, sl.start + 1:sl.stop + 1].reshape(-1), RNN_GROUPINGS,
        )
        results["random_reservoir"].append(asdict(ModelSeedResult(seed, kl, r2, mort["survival_to_end"], mort["mean_survival_steps"], rec)))

        # Trained GRU
        set_deterministic(seed)
        gru = GRUPredictor()
        train_model(gru, train_y_seq, train_t)
        kl, pred, state = eval_model(gru, test_y_seq, test_t)
        r2 = ridge_probe_r2(state, belief)
        with torch.no_grad():
            logits, _ = gru(torch.tensor(mortality["y"][:, :, None], dtype=torch.float32))
            p1 = torch.sigmoid(logits[..., 0]).cpu().numpy()
        b_est = belief_from_future_prediction_first_horizon(p1)
        mort = mortality_eval_from_belief_predictions(b_est, mortality["w"])
        rec = cut_response_profile(
            "gru", gru, state.reshape(-1, state.shape[-1]),
            test["y"][:, sl.start + 1:sl.stop + 1].reshape(-1), RNN_GROUPINGS,
        )
        results["trained_gru"].append(asdict(ModelSeedResult(seed, kl, r2, mort["survival_to_end"], mort["mean_survival_steps"], rec)))

    random_kls = [float(r["test_kl_nats"]) for r in results["random_reservoir"]]
    gru_kls = [float(r["test_kl_nats"]) for r in results["trained_gru"]]
    random_r2 = [float(r["belief_probe_r2"]) for r in results["random_reservoir"]]
    gru_r2 = [float(r["belief_probe_r2"]) for r in results["trained_gru"]]
    complete_kl_separation = max(gru_kls) < min(random_kls)
    complete_r2_separation = min(gru_r2) > max(random_r2)

    return BenchmarkResult(
        status="PASS_PREDICTIVE_SEPARATION" if (complete_kl_separation and complete_r2_separation) else "NO_COMPLETE_PREDICTIVE_SEPARATION",
        contract={
            "p_stay": P_STAY,
            "obs_acc": OBS_ACC,
            "horizons": list(HORIZONS),
            "seq_len": SEQ_LEN,
            "delay": DELAY,
            "hidden": HIDDEN,
            "train_n": TRAIN_N,
            "val_n": VAL_N,
            "test_n": TEST_N,
            "epochs": EPOCHS,
            "lr": LR,
            "model_seeds": list(MODEL_SEEDS),
            "data_seeds": DATA_SEEDS,
            "reservoir_radius": RESERVOIR_RADIUS,
            "probe_delta": PROBE_DELTA,
            "probe_backgrounds": PROBE_BACKGROUNDS,
            "factorizations_rnn": {k: [list(x) for x in v] for k, v in RNN_GROUPINGS.items()},
            "factorizations_ff": {k: [list(x) for x in v] for k, v in FF_GROUPINGS.items()},
        },
        analytic_memory_witness=analytic_memory_witness(),
        baselines={
            "oracle_target_entropy_nats": oracle_ent,
            "reactive_excess_kl_nats": react_kl,
            "oracle_mortality": oracle_mort,
            "reactive_mortality": react_mort,
        },
        models=results,
        interpretation={
            "predictive": "Lower held-out KL to exact controlled-future probabilities is better; retain all seed values.",
            "belief_probe": "Ridge R^2 is diagnostic only, not a theory coordinate.",
            "recurrence": "Publish full finite perturbation cut-response profiles at fine and paired granularities; no binary threshold or scalar summary.",
            "kill_rule": "Do not declare success from architecture labels. If random reservoir and trained GRU are practically indistinguishable in predictive and recurrence profiles, treat as a strong negative and do not add a post-hoc coordinate.",
            "anchor": "Implementation units and single-unit perturbations are an explicit A1-style anchor for this benchmark, not a solution of the physical Anchor Problem.",
            "predeclared_separation_rule": "Predictive separation is called complete only if every trained-GRU seed beats every random-reservoir seed in held-out KL AND every GRU seed exceeds every random-reservoir seed in belief-probe R^2. No margin is fit after results.",
            "complete_kl_separation": str(complete_kl_separation),
            "complete_r2_separation": str(complete_r2_separation),
        },
    )


def write_results(path: Path) -> BenchmarkResult:
    result = run_benchmark()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(result), indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def compact_summary(result: BenchmarkResult) -> str:
    lines = [f"Pilot-1 B1: {result.status}"]
    w = result.analytic_memory_witness
    lines.append(f"  memory witness history={w['history']} posterior={w['posterior_W1']} bayes_action={w['bayes_action']} current_y={w['current_observation']}")
    lines.append(f"  reactive excess KL: {result.baselines['reactive_excess_kl_nats']:.9f} nats")
    lines.append(f"  mortality oracle/reactive survival: {result.baselines['oracle_mortality']['survival_to_end']:.4f}/{result.baselines['reactive_mortality']['survival_to_end']:.4f}")
    for name, rows in result.models.items():
        kls = np.array([r['test_kl_nats'] for r in rows], dtype=float)
        r2 = np.array([r['belief_probe_r2'] for r in rows], dtype=float)
        surv = np.array([r['mortality_survival_to_end'] for r in rows], dtype=float)
        lines.append(f"  {name:18s} KL median={np.median(kls):.9f} range=[{kls.min():.9f},{kls.max():.9f}] belief-R2 median={np.median(r2):.6f} survival median={np.median(surv):.4f}")
    lines.append("  interpretation: retain seed-wise predictive + multigranular recurrence profiles; no post-hoc winner scalar")
    return "\n".join(lines)


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "results" / "pilot1_b1_results.json"
    r = write_results(out)
    print(compact_summary(r))
    print(f"Wrote: {out}")
