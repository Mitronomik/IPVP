# Pilot-0 Gate X2 patch

Additive structural subject-integrity diagnostic after X1.

X2 does **not** introduce a new integration scalar. It uses exact zero/nonzero finite-channel rows over every physical bipartition and the frozen horizons `T={1,2,4}`.

Preregistered outcome:

```text
Gate X2: PASS
  passive_shift                  predictive=1 irreducible=0 same-block=0 J=0.001885629047071
  independent_lfsr               predictive=0 irreducible=1 same-block=0 J=0.000000000000000
  frankenstein_product           predictive=1 irreducible=0 same-block=0 J=0.001885629047071
  integrated_recurrent_predictor predictive=1 irreducible=1 same-block=1 J=0.001885629047071
  integrated predictive joint == passive shift: True
  LFSR T=1 masking rescued by later preregistered horizon: True
```

The intended scientific interpretation is narrow: the same-block full cut-profile defeats the exact disconnected Frankenstein control while admitting a matched predictive recurrent twin. It is not a solved subject-boundary theory.
