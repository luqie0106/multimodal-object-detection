# ECDet-X paired E2 short transfer: actual #197 finished

The true contextual intervention was tested, not a scratch fixture. Both arms independently started from the same frozen Train1400 ECDet-X E50 EMA and completed 1,400 AdamW updates / 1,400 EMA updates, then generated one 600-image native H600 candidate bank per arm. Ordinary endpoint SHA starts 741d7931d8e9; context endpoint starts 109f20a9c99b. There was no Test1000, new production package, or selection on H600. The two mature-pool references were exactly replayed.

## Result

| Fixed variant | P2E2 AP (%) | Δ to own REF (pp) | P13E2 AP (%) | Δ to own REF (pp) |
| --- | ---: | ---: | ---: | ---: |
| REF | 60.37647 | 0 | 60.46408 | 0 |
| Ordinary all12 | 60.40979 | +0.03332 | 60.54543 | +0.08135 |
| Context all12 | 60.39507 | +0.01860 | 60.51710 | +0.05302 |
| Ordinary target3 | 60.38528 | +0.00881 | 60.49629 | +0.03221 |
| Context target3 | 60.36846 | −0.00801 | 60.49320 | +0.02912 |

The standalone full-H600 score was **56.01246%** ordinary and **56.18668%**
context (+0.17422 pp); held-scene diagnostic (separately identified 145
images) **48.57194%** and **48.69297%**, respectively. The contextual
effect did not transfer to stronger mature-pool AP. Against the exactly
matched ordinary arm, context all12 was −0.01472 pp in P2E2 (95% paired
interval [−0.07763, +0.03211]) and −0.02833 pp in P13E2
([−0.08278, +0.04873]). Target3 was −0.01682 pp and −0.00309 pp
respectively, with P2E2's interval [−0.03659, −0.00277]. All all12 deltas
versus the references also have intervals crossing zero. This is not a
recommendation for contextual production or a post-hoc new assembly.
Preserve both outputs and the historical original cost stop unchanged.

## Actual lifecycle and accounting

- One fully authorized revised attempt, source
  a3a54fd2062eb7987078bc4b3016497b64253330 (actual deferred hot-host
  admission exact). Original #193 first-cost stop was independently kept,
  with 29.502617 s GPU accounted, not silently resumed or omitted.
- Cumulative GPU lease **1,260.488 s**, cumulative active service wall
  **2,056.197 s**, cumulative CPU **2,424.496 core seconds** including the
  recorded old costs. GPU warm 24-step p75 ordinary 0.38830 s, context
  0.38895 s; both actual guarded first-32 gates passed. Train GPU peak
  reserved was 5,135,925,248 B; protected host peak was 9 GiB, swap zero.
- Independent systemd CPU scoring: 200 replay blocks, exit0 with scope
  sealed, 787.074 core seconds and 2,613,551,104 B peak memory. Score
  terminal SHA 717f1e959817953e6d2f715df8592a03eaac334c5b0615c384715900e639ae31
  signs the [formal result](score-result.json) manifest. Original #198
  manual barrier independently ran; afterward both real locks were free,
  display driver 12 MiB with no CUDA apps, and no unrelated GPU
  experiment started. No raw prediction rows or weight files in this
  archive.
