# R42: observable C3 reliability

The amended user goal takes precedence over the initial global-weight study.
Identify C3's actual relative strengths using existing H600 outputs before
implementing a new fusion rule. V26's user-reported 59.7% is a production record,
not an optimization target.

**Closed:** conditional reliability was insufficient, and the separately
authorized fixed-budget study did not retain C3-unique high-IoU information
better than current. No V28 candidate is frozen. Full results and limits:
[`docs/MMD_R42_C3_family_budget.md`](../../docs/MMD_R42_C3_family_budget.md).

`protocol.json` fixes the first, minimal diagnostic before execution. `audit.py`
runs on Windows CPU, using four low-priority processes with one numerical thread
each. It reuses R38/Round8 actual cluster memberships, GT alignment, stage arrays,
scores and no-C3 predictions. It reads the admitted candidates only to compute
new **observable** agreement/relative-support conditions. It does not repeat the
raw localization census, fuse predictions, score AP or fit a head.

## Definitions

- Candidate population: every C3 NMS70 row with confidence > .001, including
  wrong-class/background rows. Confidence, predicted pixel area, old-X agreement
  and coarse cross-family support are available at inference time.
- Six coarse witness groups: all YOLO views together, RT, DEIM, RF, complete W,
  and R6/R7/Best together. Old X and Full are excluded. Correlated members do not
  become independent observations merely by being assigned to different groups.
- Coordinate population: saved C3-containing CB-V16 / CB-V20 real WBF clusters.
  The earlier archive stores only GT-relevant clusters. Within a cluster the C3
  member is chosen by **native confidence**, never by GT IoU. The evaluation
  target is fixed to the fused box's best same-class GT; compare on the same GT.
- Each cluster is counted once. Distinct clusters can share a GT; these counts
  are not recall, TP counts or AP. Conditional matched-cluster geometry cannot
  estimate unconditional precision or deployment false positives.
- Relative support compares mean same-class IoU to the same six witness groups
  for C3 and the current fused box. Absolute support can identify an easy object
  without identifying a member that improves an already good fused coordinate.
- Full-containing CB-V20 is the V26 H600 proxy and overlaps detector training.
  CB-V16 omits Full and uses historical Train1400 proxy streams. Both retain
  repeated-selection/shared-scene biases; the novel slice is not a new blind set.

After accepting the negative conditional audit, the user explicitly requested
the previously proposed finite global family-budget comparisons. This separate
authorization is recorded in `budget_protocol.json`; conditional failure is not
a veto on budget sharing. `budget.py` compares current/A/B/C/noC3/oldX6 in the
Full-containing and Full-free contexts. Current/noC3 replay the sealed outputs
and reuse their scores; only eight new AP evaluations are required. Best1280x4,
all non-X-family sources and the original RealCredit interface remain fixed.

`summarize.py` only summarizes the saved conditional-audit row tables. There is
no further signal/threshold search. R23-R27 generic learned selection, synthetic
boundary refinement, distribution weighting and calibration rescue remain
closed; R40 unconditional parent-coordinate protection and anchor union are not
repeated.

## Execution

From the Windows project root, choose a new attempt:

```powershell
pwsh -NoProfile -File research/r42/launch.ps1 -Attempt audit-new
pwsh -NoProfile -File research/r42/wait.ps1 -Attempt audit-new
# Separately authorized fixed budget stage; use another new directory:
pwsh -NoProfile -File research/r42/launch_fixed.ps1 -Stage budget -Attempt budget-new
pwsh -NoProfile -File research/r42/wait.ps1 -Attempt budget-new
```

The scheduled task persists independently of SSH. Workload stdout/stderr are
redirected directly to separate files; the launcher returns status/paths and
persists the final exit code. Output is under ignored
`runs/research/mmd-r42/<attempt>/`. Existing production/training files are read
only. No detector forward, Test1000 reads, dependency installation or agents.
