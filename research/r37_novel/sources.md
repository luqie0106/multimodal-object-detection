# R37 novel detector source ledger

Retrieved 2026-12-03. Primary papers, official implementations, official project license clarification and the competition requirements file only. No model weights or external datasets were downloaded.

| Topic | Source | What it supports |
|---|---|---|
| EdgeCrafter paper | [arXiv:2603.18739](https://arxiv.org/abs/2603.18739) | Compact task-distilled ViT detector, DINOv3 teacher lineage, COCO-only result scope, architecture and reported results. |
| EdgeCrafter official model zoo | [Intellindust-AI-Lab/EdgeCrafter README](https://github.com/Intellindust-AI-Lab/EdgeCrafter/blob/main/README.md) | ECDet S/M/L/X checkpoints, 640 resolution, COCO-only vs Objects365 AP and parameter counts. |
| EdgeCrafter official training/config | [ecdetseg README](https://github.com/Intellindust-AI-Lab/EdgeCrafter/blob/main/ecdetseg/README.md) | Custom COCO-format training guidance, ViT adapter config and four-GPU reproduction command. |
| EdgeCrafter license | [LICENSE.md](https://github.com/Intellindust-AI-Lab/EdgeCrafter/blob/main/LICENSE.md) | Weights and code limited to non-commercial purposes; license defines academic research, education and benchmarking as non-commercial; third-party DINOv3 terms remain separate. |
| DINOv3 detection paper | [Meta paper, arXiv HTML](https://arxiv.org/html/2508.10104v1) | Detection training recipe uses Objects365 at 1536/2048 then COCO at 2048; frozen-backbone detector results and evaluation setup. |
| DINOv3 official detector factory | [facebookresearch/dinov3 detectors.py](https://github.com/facebookresearch/dinov3/blob/main/dinov3/hub/detectors.py) | Published detector factory maps only ViT-7B/16 and ViT-L/16plus; 1500 one-to-one and one-to-many queries, six decoder layers, 91 COCO categories. |
| DINOv3 model availability | [facebookresearch/dinov3 README](https://github.com/facebookresearch/dinov3/blob/main/README.md) | Official model table lists COCO2017 detector for ViT-7B/16 with LVD-1689M pretraining. |
| DINOv3 license | [facebookresearch/dinov3 LICENSE.md](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md) | DINO Materials (including code and trained weights) are under a separate license agreement. |
| Co-DETR paper implementation | [Sense-X/Co-DETR](https://github.com/Sense-X/Co-DETR) | Collaborative one-to-many auxiliary heads and positive-query transfer; R50 and large-backbone model zoo/datasets. |
| Align-DETR paper implementation | [FelixCaae/AlignDETR](https://github.com/FelixCaae/AlignDETR) | IoU-aware classification/alignment mechanism, R50 COCO AP/AP75 model-zoo values, 8-GPU example and Apache-2.0 code license. |
| D-FINE checkpoint source clarification | [Peterande/D-FINE issue 357](https://github.com/Peterande/D-FINE/issues/357) | Maintainer distinguishes Apache-2.0 code/COCO-only checkpoints from Objects365-derived checkpoints; Objects365 lineage is not commercially cleared by repository license. |
| Competition scope | [docs/COMPETITION_REQUIREMENTS.md](../../docs/COMPETITION_REQUIREMENTS.md) | Only official competition train/test datasets may be used; external data expansion is prohibited; pretrained-weight eligibility is not explicitly resolved. |

## Local sources read

- `docs/MMD_R30_astra_research.md` (full report, especially final Appendix A, detector directions, resource comparisons, and evidence levels).
- `docs/MMD_R28_implementation_report.md`, `docs/MMD_R28_execution_report.md`, `docs/MMD_R29_astra_research.md`, `docs/MMD_R29B_astra_research.md`, `docs/MMD_R31_astra_research.md`, `docs/MMD_R31_codex_research.md`, `docs/MMD_R32_astra_research.md`, `docs/MMD_R31_R32_final_report.md`.
- `origin/route2-teammate` at `52ce139d5852688437e17dd70fd576b82cb4567f`: `docs/MMD_route2_rgbir_dfine_L_results.md`, `docs/MMD_route2_deimv2l_rgbir_1024_results.md`, related training evidence.
- `origin/research/r31-codex-route2` at `58ebe9d6699a5d0382549518a8d20dff0e1444d0`: `docs/MMD_R31_codex_research.md`.

No outside annotation files, pretrained checkpoints, COCO/Objects365/LVIS datasets, or Test1000 material were read or downloaded.
