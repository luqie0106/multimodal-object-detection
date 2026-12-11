# Tianxuan serial training queue

Persistent user service `mmd-training-queue.service`, ordinary user luqie, existing linger=yes.
Remote controller: `/home/luqie/projects/mmd/runs/ops/training-queue/q`.
State, ordered task specs and stage index are atomically persisted in `state.json` under a control flock. The worker has a separate singleton lock. Every task holds the existing `mmd-next-stage-20261209.gpu.lock` across training, export, scoring and recording, and releases it before idle. Child trainers inherit the same lock descriptor; other participating research jobs use the same file.

Commands from Mac (each command is independent):

```sh
ssh tx '~/projects/mmd/runs/ops/training-queue/q status'
ssh tx 'journalctl --user -u mmd-training-queue -n 30 --no-pager'
ssh tx '~/projects/mmd/runs/ops/training-queue/q add /absolute/path/approved-next-parent.json'
ssh tx '~/projects/mmd/runs/ops/training-queue/q cancel NEXT_EXPERIMENT_ID'
ssh tx '~/projects/mmd/runs/ops/training-queue/q pause'
ssh tx '~/projects/mmd/runs/ops/training-queue/q resume'
ssh tx '~/projects/mmd/runs/ops/training-queue/q pause-current'
ssh tx '~/projects/mmd/runs/ops/training-queue/q retry ecdet-x-long150-20261211a'
ssh tx '~/projects/mmd/runs/ops/training-queue/q skip FAILED_EXPERIMENT_ID'
```

`pause` prevents subsequent tasks starting and leaves the active task alone. `pause-current` additionally requests ECDet to save and stop at the next epoch boundary (usually within five minutes); wait for status `interrupted` before `retry`. It does not claim mid-epoch recovery. Other trainers must implement their own approved safe-pause request before advertising this command for them. `resume` alone does not clear a failed/interrupted task. `retry ID` removes the pause request, explicitly retries its earliest incomplete stage and unpauses the queue. `skip ID` marks it skipped, never successful, and unpauses. Cancel only works for queued tasks that have never started.

On service/host interruption, prepared `resume_argv` is used for the first incomplete stage. One automatic recovery is allowed per stage; repeated interruption pauses for manual action. Explicit command failures never auto-retry. Completed stage receipts are reused; each prepared stage must tolerate interruption after writing its result but before queue acknowledgement. ECDet stages reuse Final, H600 exports and pool results, and train recovery uses original `last.pth`. Without an epoch checkpoint, interrupted initialization requires manual inspection. `systemctl --user stop mmd-training-queue` is an emergency stop, not a graceful checkpoint request: the whole process group stops and recovery rolls back to the most recent complete epoch.

Each stage has separate stdout/stderr, immutable attempt receipts, latest result receipt, exit code, checkpoint reference and failure stage. Normal completed experiments, including negative scientific results, return zero. Queue metadata failures are paused with `error` in state and journal. The GPU lock is cooperative; programs that ignore the existing project lock are outside its guarantees.

## Preparing the next authorized task

Prepare a JSON file on TX using the schema in `tasks/ecdet-x-long150-20261211a.json` (deployed example). Use a new experiment ID, independent absolute `directory`, existing `cwd`, `authorized: true`, and a frozen list of stages with `name`, `argv`, and idempotent `resume_argv`. Include its actual training, export/inference, unified scoring, fixed-pool evaluation if required, and recording commands. `checkpoint` identifies native recovery state. No shell interpolation or model/parameter selection occurs in the queue. `gpu: false` is only for truly CPU-only tasks.

For example, after the next parent and its recipe have separately been authorized and its complete task description saved on TX:

```sh
ssh tx '~/projects/mmd/runs/ops/training-queue/q add /home/luqie/projects/mmd/runs/ops/training-queue/tasks/approved-next-parent.json'
ssh tx '~/projects/mmd/runs/ops/training-queue/q status'
```

Appending needs no service restart. No second parent is authorized or added by this delivery.

`smoke.py` performs short, no-GPU subprocess integration checks; it is not a new scheduling test framework. It exercises append/FIFO, normal negative completion, failure pause, manual skip, cancellation, completed-task restart, safe-pause/retry and active-service interruption/recovery.
