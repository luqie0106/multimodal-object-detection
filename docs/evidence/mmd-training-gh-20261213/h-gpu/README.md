# H: bounded Depth residual exploration
This independent GPU exploration was authorized after the frozen CPU screen failed. It does not change the earlier CPU verdict. Source: d273ab2dcc546a879697167150048a1c5dab7d60.

Frozen RPSB60 EMA parent; equal-capacity zero-initialized stride-16 projections; A uses native Depth validity only, B adds true 4×4 relative Depth. Train1400, 1,000 effective updates and EMA updates per arm; H600 single-model and fixed equal-slot V36-dual22-addRGB2 ± ECDet2 evaluation. No Test1000, production changes, or further runs.

| Variant | H600 single mAP | Fixed pool without ECDet2 | Fixed pool with ECDet2 |
| --- | ---: | ---: | ---: |
| Parent | 55.938472% | 60.356089% | 60.457970% |
| A | 55.983113% | 60.362052% | 60.446268% |
| B | 55.987704% | 60.358029% | 60.442590% |
| B−A | +0.004591 pp | −0.004023 pp | −0.003678 pp |

B's single-model AP90/AP95 were lower than the parent by 0.079732/0.052374 pp. True Depth added no meaningful improvement over mask-only at this budget, and was slightly below A in both pools. Close this exact configuration without further training or a parameter sweep; this does not rule out Depth in general. Preserve both arms for any separately authorized production decision.

Exit 0 for all stages; GPU stages 1305.79 s, total wall 1838.00 s, training peak reserved 2160 MiB each. Residual checkpoints and raw candidate caches retained on TX under `runs/research/hdepth-residual-20261213-h1/{A,B}/`; not uploaded.
