# Two historic geometry transfers: sealed H600 S0

Both isolated research services completed and exited zero. Both read the unchanged sealed nominal 600-image Clean1400 and Mixed25 inputs. Official E05 direct scores agree with the independent one-to-one matching/AP witnesses, including nominal scores. These are exposed historical H600 S0 results, not independent confirmation, the RealHS production pipeline, or Test1000 results.

| Arm | S0 context | mAP50–95, baseline → arm | Δ pp, scene-paired 95% | Δ AP50 / 75 / 90 / 95, pp |
|---|---|---:|---:|---:|
| R20 half, fixed score and seats | Clean1400-25 | 60.48056 → 59.81237 | −0.66819 [−1.13449, −0.34857] | +.0452 / −1.5043 / −.8529 / +1.1022 |
| R20 half, fixed score and seats | Mixed25 | 68.05357 → 65.62657 | −2.42700 [−3.38032, −2.05070] | −.3260 / −4.3750 / −3.2390 / +.5336 |
| R16 S11, fixed .03 tail competition | Clean1400-25 | 60.48056 → 60.60222 | +0.12166 [+.01383, +.22715] | −.2396 / +.1160 / +.5080 / +.4213 |
| R16 S11, fixed .03 tail competition | Mixed25 | 68.05357 → 68.60001 | +0.54644 [+.43556, +.66634] | −.0640 / +.2243 / +1.8032 / +1.4189 |

R20 changed 48,753 Clean and 48,115 Mixed seat coordinates across all 600 frames. Its AP95 increase does not compensate for the mAP loss; all five folds were negative in each context. Do not pursue as tested.

R16 context transport (same original RT / old-D / RF roles, but actually archived Clean or Mixed endpoints) changed 592 frames in each context. Clean: 5,683 near duplicates against the original S0 removed (same class IoU ≥.98); 12,685 new competitors kept, 12,682 original seats displaced. Mixed: corresponding 5,722 / 12,621 / 12,616. These separate new and displaced seats include the few previously unfilled slots. Formal AP95 one-to-one GT hit differences were 200 new / 2 lost on Clean, 412 new / 3 lost on Mixed; the actual AP deltas are much smaller than a naïve TP count conversion because added rows have fixed low scores. The rule has five positive mAP folds in each context; historical shared/new scene mAP deltas were +.2142/+.0528 Clean and +.5090/+.4990 Mixed. Retain R16 as a candidate for a separate competition engineering assessment; not a production decision. Any future fixed replay must verify the identical original production anchor, run changed prompts rather than attach old SAM outputs to different proposals, and track new seats through Agree20 and HS. No reweighting or variant search is implied.

The paired Clean-minus-Mixed differences of deltas were +1.75881 pp for R20 [1.40623, 2.62740] and −0.42478 pp for R16 [−.57211, −.29199]. Differences include changed parent endpoints and pool behavior, not a causal estimate of training-overlap or maturity. No combined R20+R16 arm was run; do not add effects.

## Resource and training protection

| Unit | CPU core seconds | Service elapsed s | cgroup peak GiB | Swap / GPU |
|---|---:|---:|---:|---:|
| R20 | 6.576632 | 8.923 | 0.410 | 0 / 0 |
| R16 | 17.617124 | 20.360 | 0.264 | 0 / 0 |

First32 were pre-label and reused. The original watcher was rearmed; only these two units used opt-in admission on CPU6, witnessed idle sibling14, single numerical thread, nice19, idle I/O, 2.5GiB max, zero swap. The protected B leaf was already using near one core and throttling against its own quota; its ancestors had no CPU cap. Host observed aggregate utilization was <7%; CPU6/14 at most 4.03%/0.50% before start. After reserve for B's full unused leaf ceiling and each sidecar ceiling, projected available was 3.30 / 3.24 GiB. During execution memory PSI remained 0 and max I/O full PSI 0.59% / 0.22%. Neither guard triggered and B's quotas and FIFO were untouched. The jobs were shorter than a same-epoch 150-update interval; the adjacent observed 25-step period around R16 was 0.91547 s/step versus the prior 50-update period 0.85134 s/step. The post-epoch-start 150-update mixed window (E15 9,851→10,001, spanning both short services and the gaps) averaged 0.86061 s/step, and the following 75 updates after R16 (9,926→10,001) averaged 0.84849 s/step. No checkpoint or epoch boundary fell within those windows. No slowdown was sustained in the observed period; these are not clean 150-update with/without-treatment windows.

The companion metrics JSON preserves official per-threshold scores, fold and scene summaries, paired intervals, exact output and deployment seals, and compact resource counters. Raw predictions stay on the training host. No GPU, fitting, sweeps, SAM, Test1000, production package or edits to prior scientific decisions.
