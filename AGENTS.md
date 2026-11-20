# Project guidance

- Keep competition data, checkpoints, run outputs, caches, credentials, and local environments out of Git; extend `.gitignore` when a new local artifact type appears.
- Preserve the official baseline history and keep `upstream` pointed at `Hongyao-Chen/MMD_baseline`; make project changes on the personal `origin` branch.
- Read the relevant data, model, and training code before changing multimodal behavior. Keep RGB, infrared, and depth channel order consistent across dataset loading, model configuration, training, and inference.
- Keep changes focused on the requested task. Do not download datasets, train models, or install dependencies unless the user asks.
- Delegate small, clearly bounded tasks to luna workers when useful, with explicit ownership of the files or responsibility.
