# Gate F2 — coordinate/factorization attack on I1

F2 is an additive adversarial test after `pilot0-i1-v1`.

It applies an exact invertible GF(2) state-coordinate transformation to the I1 recurrent controller. The transformed controller is closed-loop isomorphic to I1, preserves native behavior and whole-state predictive content, but changes the physical-component decomposition used by the predictive-support and recurrence diagnostics.

Expected local result:

```text
Gate F2: EXPOSED
  original predictive support: ((0, 1, 2),)
  transformed predictive support: ((0,),)
  original full-support strong connectivity: 1
  transformed full-block strong connectivity: 0
  transformed q0|rest reciprocal probe: 0
```

`EXPOSED` is a successful red-team result. It does not add a new scalar and does not modify v1.5 or Sandbox-M0.

The interpretation is deliberately narrow: I1's integrated-recurrence verdict is coordinate/factorization dependent unless a physically privileged component basis and corresponding local intervention semantics are supplied.
