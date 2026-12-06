# R47 frozen-weight interventions

The Linux CPU entry is `diagnose.py`; it does not modify the archived production model or any checkpoint. It verifies the pinned Final100/Best79 identities, loads EMA inference weights, computes detector candidates without gradients, and exports one or several interventions. CPU runs require empty `CUDA_VISIBLE_DEVICES`, use `R47_CPU_THREADS=1..4`, and record the independent CPU affinity and math-thread settings. The entry also accepts `--device cuda` for a later explicitly scheduled GPU stage; the current systemd plan fixes CPU mode.

Supported arms:

- `actual`: original frozen forward.
- `off8`, `off16`, `off32`: return the RGB tensor at only the requested fusion scale.
- `biasfix`: retain the existing weighted, effective-validity-masked sampled feature and apply `W·sum(w·v·f) + b·sum(w·v)` at every scale.

Use `--selection fixed8` for the R46 H600 ordinals `[0,75,150,225,300,375,450,525]`, or `--selection h600` for all 600 manifest rows. The normal plan runs Final100 first. Each arm writes candidates, per-image time records, source/input/checkpoint hashes, and a role-scoped completion receipt under a new output directory. `score_subset.py` scores one completed arm against the frozen V30 pool and includes native AP, replacement-pool AP, AP75/AP90/AP95 GT coverage and post-fusion retention. For intervention arms pass the prior same-role actual score with `--actual-score` to record paired metric differences and reuse its historical actual/zero/prev control scores. `summarize.py --run RUN_DIR` collects finished reports and marks only planned, not-yet-scored arms as pending.

The model backbone feature cache is optional and persistent. Pass `--cache-dir`; cache records are bound to role, checkpoint backbone hash, image hashes, transform and source hashes, device, dtype, PyTorch version, and configured numeric thread count. The runner checks free disk space before writing the estimated remainder. For the full 600-image CPU sequence, reuse the same cache directory across actual/off/bias arms; the cache stays outside the R45 training disk. If preflight refuses the cache for lack of space, either expand the cache filesystem or omit the cache and let each arm recompute the backbone. Do not reuse a cache after changing the numerical-thread family or device.

Example CPU invocation on Tianxuan (run through the R47 systemd supervisor in the scheduled workflow):

```bash
CUDA_VISIBLE_DEVICES='' R47_CPU_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2 NUMBA_NUM_THREADS=2 \
  taskset -c 6,7 nice -n 19 ionice -c3 .r45-envs/ltdetr/bin/python -B research/r47/diagnose.py \
  --root /home/luqie/projects/mmd --output runs/ops/r47-prep-01/admission-final/results \
  --selection fixed8 --role Final100 --modes actual,off8,off16,off32,biasfix
```

The CPU watchdog records host memory, R45 update times and the task's RSS. It exits the R47 process after five R45 updates all exceed 125% of the initial median, available memory falls below 3 GiB, process RSS exceeds 4 GiB, or the stage budget expires. R47 leaves R45 process, affinity, environment, recipe and checkpoints untouched. Historical zero and previous-IR predictions are read from the existing Round8 bank; they are not regenerated.

The GPU switch is a prepared entry option only. It uses FP32 model parameters, disables TF32 matmul and cuDNN, and disables cuDNN benchmarking; those flags are recorded. Use a separate GPU cache directory from the CPU cache. No current task launches CUDA. R47 outputs remain diagnostic until a separate review approves any production decision. No Test1000 asset is read.
