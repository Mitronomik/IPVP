# Pilot-0 Gate X1 patch

Additive exact adversarial control: **predictive history tape × independent recurrent LFSR**.

The patch tests a structural failure mode before any positive predictive-recurrent controller is admitted: a disjoint product can have positive predictive relevance and positive recurrence somewhere in the same declared system.

Expected result after the pre-run snapshot is committed:

```text
Gate X1: EXPOSED
  Frankenstein J_product: 0.001885629047071 bits
  predictive tape J:       0.001885629047071 bits
  independent LFSR J:      0.000000000000000 bits
  cut tape|LFSR E:         0 bit
  cut L1|rest E:           1 bit
  conclusion: naive J>0 AND some E>0 is insufficient
```

`EXPOSED` is the preregistered success state of this red-team test: it means the intended counterexample was reproduced.
