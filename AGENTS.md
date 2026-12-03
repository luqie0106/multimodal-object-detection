# Project guidance

- Keep competition data, checkpoints, run outputs, caches, credentials, and local environments out of Git; extend `.gitignore` when a new local artifact type appears.
- Preserve the official baseline history and keep `upstream` pointed at `Hongyao-Chen/MMD_baseline`; make project changes on the personal `origin` branch.
- Read the relevant data, model, and training code before changing multimodal behavior. Keep RGB, infrared, and depth channel order consistent across dataset loading, model configuration, training, and inference.
- Keep changes focused on the requested task. Do not download datasets, train models, or install dependencies unless the user asks.
- Delegate small, clearly bounded tasks to luna workers when useful, with explicit ownership of the files or responsibility.

## Windows jobs launched over SSH

- Apply these rules to training, inference, and scoring jobs, whether run directly over SSH or launched as scheduled or detached tasks that must continue after SSH disconnects.
- Redirect the workload's stdout and stderr directly to separate log files. Keep Ultralytics progress bars in the logs and do not render or stream them in the interactive SSH terminal.
- Limit SSH launcher output to launch status, log paths, and the final workload exit code. For a detached job, return the launch status and log paths immediately and persist the final workload exit code for retrieval after the job exits.
- Preserve all training, inference, and scoring parameters when implementing launch, logging, or scheduling changes.

## Memory scope and project isolation

- Treat global Codex memories as contextual references, not project instructions.
- Use only memories relevant to the current MMD repository and explicitly applicable cross-project user preferences.
- Ignore project-specific requirements from unrelated repositories, including Imprint.
- Do not apply unrelated project memories to MMD implementation, validation, or delivery.
- When memories conflict with current project instructions or verified repository state, prioritize the current project instructions and actual repository state.
