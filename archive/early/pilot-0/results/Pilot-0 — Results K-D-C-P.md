# Pilot-0 exact gates K/D/C/P — first run

## Status

| Gate | Status | Exact result |
|---|---|---|
| K | PASS | Generated `P0`, `P1`, `PR`, `KI`, `KC` exactly match preregistered matrices/block formula; every row sums exactly to 1. |
| D | PASS | Exact `D_K` detector reproduces Reactive/Inert/Coin targets and all appendage controls. |
| C | PASS | Inert and Explicit Coin have exactly the same marginalized external kernel and identical external trajectory marginals through `t=32`. |
| P | PASS | For `H={1,2,4}`, controlled morphs are independent of current RNG bit and are exactly equal between Inert and Explicit Coin; exact conditional independence holds and `J_H^Z=0`. |

## Gate D exact sets

- Reactive: `{e2, e4, dagger}`.
- Inert: `{(z=0,dagger), (z=1,dagger)}`.
- Explicit Coin: `{(z=0,e4), (z=0,e6), (z=0,dagger), (z=1,e0), (z=1,e2), (z=1,dagger)}`.

Therefore the preregistered red-team fact is reproduced exactly:

`external process(Inert) == external process(Explicit Coin)` while `D_K(Inert) != D_K(Explicit Coin)`.

This is **not counted as Gate D failure**, because the preregistration explicitly predicts it. It remains a theoretical pressure point on the scope/description dependence of the viability anchor.

## Gate P

For every action codeword in `{0,1}^H`, every supported accessible boundary state `(Y,R)`, and both values of `Z`:

- `M_H^Z(z=0,b,u) == M_H^Z(z=1,b,u)` exactly for Inert;
- the same equality holds exactly for Explicit Coin;
- the Inert and Explicit Coin morphs are exactly identical;
- `Z ⟂ F_H | (B_acc,U)` is verified by exact rational equalities, including structural-zero cells;
- `J_1^Z = J_2^Z = J_4^Z = 0.0 bits` for both systems.

## Implementation boundary

This tranche does **not** implement Gate S, recurrence Gates R/F, `C*`, viability profiles, DIB, FF/RNN/GRU, or any psychophysical inference.
