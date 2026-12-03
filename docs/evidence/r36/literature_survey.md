# R36 literature / source / weights survey (raw subagent report, retrieved 2026-12-03)

Provenance: produced by a delegated general-purpose subagent. WebFetch summaries come from a small model; the subagent read READMEs, LICENSE files and paper pages but **no source code files**. "verified-in-source" therefore means README/LICENSE/paper page was read, not code. Nothing was trained, downloaded, installed or run over SSH.

Labels: [verified-in-source] README/LICENSE/paper page read; [paper-claim] reported by a paper; [unverified] seen only in snippets or not confirmed.

## Headline
- Top 3 candidates: (1) training-only depth distillation from a frozen monocular depth teacher into the DEIMv2 parent; (2) sensor depth re-encoded as 16-bit-derived depth + validity mask; (3) modality dropout + per-modality auxiliary losses on any extra branch.
- Biggest uncertainty: no controlled evidence found for any of the three. Nothing shows that 8-bit quantisation of 16-bit depth hurts 2D detection, and no 2D box detector that distils a monocular depth model and runs RGB-only was found.

## A. Findings per question

### Q1 Depth encoding and holes
- HHA (disparity, height above ground, gravity angle) beat raw depth when fine-tuning ImageNet CNNs on small RGB-D sets [paper-claim: arXiv 1407.5736]. Needs intrinsics + gravity alignment; availability of intrinsics here not checked [unverified].
- For recognition (not detection) a depth-jet colourisation was marginally better than HHA, 83.8 vs 83.0 [paper-claim: Eitel 2015].
- An RGB-D ViT paper clips raw depth to a fixed maximum, maps to 0-255 and stacks to 3 channels; ablation numbers not seen [paper-claim: arXiv 2210.00843].
- DFormerv2 page states no depth normalisation, bit depth or hole handling; no depth-encoding ablation; ImageNet pretraining uses pseudo-depth [verified-in-source for page content].
- Controlled evidence that 8-bit quantisation of 16-bit depth hurts detection: **none found**. A review only says 16->8-bit conversion loses information, for thermal AGC, not depth [paper-claim: arXiv 2305.11427]. The `>>8` choice is untested either way.
- Hole convention: 0 for missing + binary validity-mask channel (2-channel depth input) [paper-claim: arXiv 1803.09326]; alternatives are partial/gated convolution [paper-claim: AGG-Net, arXiv 2309.01624].
- A manipulation-policy paper reports the policy stops using depth where the mask marks holes and that filling holes with a correct mask does not help [paper-claim: arXiv 2611.33352, seen via search only].
- No detection paper that ablates the mask channel found [unverified].

### Q2 Depth as auxiliary supervision
- MonoDTR (CVPR 2022, 3D): auxiliary depth supervision is training-only, inference RGB-only [paper-claim].
- MonoDINO-DETR (arXiv 2502.00315, monocular 3D): DINOv2 backbone + DPT depth head feeding depth-aware queries; depth module ~+1.2 AP3D (Easy) on KITTI (3,712 train images) [paper-claim]. Repo github.com/JihyeokKim/MonoDINO-DETR not opened [unverified].
- BMF-DETR (2026): Deformable-DETR-style, Depth Anything 3 Mono-Large pseudo-depth through two ResNet-50 streams with cross-attention; 60.8 vs 49.1 AP on a 17k-image VOC-derived split; controls dual-RGB 52.8, shuffled depth 50.7, concatenation 54.6. Single runs, validation split also used for checkpoint choice, no public code, **pseudo-depth needed at inference** [paper-claim, weak].
- GeoDistill (RGB-D salient object detection, arXiv 2609.03378): frozen Depth Anything V2 teacher, training only, dropped at inference; reported better than raw-depth fusion, not parameter-matched, code not released [paper-claim].
- Gap: no 2D YOLO/DETR box detector with distilled monocular-depth auxiliary head and RGB-only inference found [unverified]. Small-data evidence is only on 1-4k-image 3D or saliency tasks.

### Q3 Query-level fusion and imbalance
- MS-DETR (github.com/YinghuiXing/MS-DETR): Apache-2.0, PyTorch on DAB-Deformable-DETR; visible/fusion/thermal decoder branches share cross-attention; needs compiled MSDA CUDA op (make.sh); one pretrained Google Drive file; no commit hash visible; README logs code release 2024-07-12; build on current PyTorch/CUDA untested [verified-in-source for README].
- DAMSDet (github.com/gjj45/DAMSDet): Apache-2.0, PaddlePaddle 2.5 / CUDA 11.7 / Python 3.8 only; Google Drive weights (COCO, M3FD, FLIR_align, LLVIP, VEDAI); README FLIR/VEDAI commands point at other datasets' weights; no PyTorch port linked [verified-in-source]. Mechanism: modality-competitive query selection + multispectral deformable cross-attention for misalignment [paper-claim].
- Imbalance remedies seen: base+auxiliary detector with pseudo-degradation (arXiv 2505.22154, no code link); Mixed Patch (WACV 2025); gradient modulation/blending (mostly classification); unimodal supervision with gradient deconfliction (SAMSOD); learnable irrelevant-modality dropout (CVPR 2022). No detection paper combining dropout + gradient modulation + DETR, and no verified official code [unverified].

### Q4 Backbones / adapters (VRAM fits are estimates)
| Asset | Repo / licence | Weights | 8GB @1024 | Side branch on DEIMv2? |
|---|---|---|---|---|
| DFormerv2 | github.com/VCIP-RGBD/DFormer; sidebar says MIT, README says non-commercial -> check file; segmentation only | HF bbynku/DFormerv2: S 26.7M / B 53.9M / L 95.5M params; FLOPs at 480x640 33.9/67.2/124.1G | S probably fits as side branch under AMP | Possible; strides/stages differ from ViT/16+STA; depth prior assumes dense depth |
| DFormer / DFormer++ | same repo; DFormer++ T/S/B 17.3/37.2/66.7M, weights "coming soon" | GDrive/OneDrive/Baidu | same | same |
| CMNeXt / DELIVER | github.com/jamycheung/DELIVER, Apache-2.0, contact authors for commercial | HF InSAI-Lab/CMNeXt; MiT-B2/B4, depth as HHA, 25.8-58.7M | B2 fits (estimate) | reuse fusion modules only |
| MMPedestron | github.com/BubblyYi/MMPedestron | licence/weights/backbone/resolution all unverified | unknown | not shortlisted |
| DINOv3 ViT-S/S+/B | github.com/facebookresearch/dinov3, custom licence | gated; 21M/29M/86M | already in parent | already used |

- DEIMv2 licence: non-commercial; third-party parts (DINOv3) keep own licences; L and X use DINOv3-S and S+ via DINOv3STAs [verified-in-source].
- DINOv3 licence (paraphrase, not legal advice): worldwide royalty-free, redistribution only under same agreement, no military/ITAR/nuclear end use, no reverse engineering, terminates if suing Meta over the materials [verified-in-source].
- RF-DETR: core `rfdetr` Apache-2.0; XL/2XL and larger under PML 1.0 in `rfdetr[plus]`; README resolutions up to 704 for Large [verified-in-source].
- No IR-pretrained or depth-pretrained ViT weights found beyond the DFormer family [unverified].

### Q5 Monocular depth models
| Model | Params | Licence | Notes |
|---|---|---|---|
| Depth Anything V2 Small | 24.8M | Apache-2.0 | relative depth, HF |
| DA-V2 Base | 97.5M | README CC-BY-NC-4.0; an HF metric-Hypersim-Base card shows apache-2.0 -> unresolved | |
| DA-V2 Large | 335.3M | CC-BY-NC-4.0 | relative |
| DA-V2 metric | S/B-based | unresolved | indoor max 20 m, outdoor 80 m per snippets |
| Depth Anything 3 Small/Base | 0.08B/0.12B | Apache-2.0 | github.com/ByteDance-Seed/depth-anything-3 |
| DA3 Large | 0.35B | CC BY-NC 4.0 | |
| DA3 Metric-Large / Mono-Large | 0.35B | Apache-2.0 | metric = focal * net_output / 300, needs focal in px |
| DA3 Giant/Nested | 1.15B/1.40B | CC BY-NC 4.0 | |
- DA3 latency not given; no commit/tag visible. DINOv3 pretrained depth head exists only for ViT-7B (gated); for S/B one trains own head [verified-in-source]. Metric3D, UniDepth, Marigold not surveyed. Densifying holes needs scale-and-shift alignment against valid sparse pixels (the subagent's suggestion, not a source). No depth model documented for IR input [unverified].

### Q6 Depth added to a strong RGB detector on small RGB+thermal data
- No direct evidence found [unverified]. Related: GeoDistill argues unreliable sensor depth (holes, blurry boundaries) can leave RGB-D worse than RGB-only [SOD, paper-claim]; RGBDT500 tracking benchmark (~160K frames) shows RGB+D+T helping but with far more data [paper-claim]; BMF-DETR gains from pseudo-depth on a large set [weak]. Shortcut/imbalance literature is classification-heavy.

## B. Ranked shortlist (subagent's ranking; not yet adjusted by our own data)
1. Training-only depth distillation into RGB(+IR) DEIMv2 parent. Frozen DA-V2-S / DA3-S/B teacher, offline cached dense relative depth, auxiliary loss via light head; no depth at inference. Must add aux head + scale-shift-invariant loss; optionally sensor depth where valid. Risk: no 2D-detector evidence; teacher trained on RGB not thermal; likeliest outcome null.
2. Full-range sensor depth + validity mask replacing `>>8`. Must change loader, stem channels, channel order everywhere. Risk: no evidence quantisation hurts; small distant objects have no valid depth. Run quantisation A/B first.
3. Modality dropout + per-modality auxiliary heads. No verified official code; evidence mostly classification/segmentation.
4. Hole densification with pseudo-depth + mask. Needs offline cache and a teacher or cache for Test1000. Risk: filled holes did not help in one paper.
5. MS-DETR-style decoder cross-attention fusion (Apache-2.0, PyTorch; heavy port; MSDA op).
6. DAMSDet modality-competitive query selection (Paddle only; full re-implementation).
7. DFormerv2-S as depth side branch (licence ambiguity; segmentation only).
8. CMNeXt/DELIVER fusion modules (reuse modules only).

## C. Sources
Fetched directly: github.com/VCIP-RGBD/DFormer; arxiv.org/html/2504.04701; github.com/gjj45/DAMSDet; github.com/YinghuiXing/MS-DETR; github.com/ByteDance-Seed/depth-anything-3; github.com/DepthAnything/Depth-Anything-V2; github.com/Intellindust-AI-Lab/DEIMv2 (+ LICENSE.md); github.com/facebookresearch/dinov3 (+ LICENSE.md); github.com/roboflow/rf-detr; github.com/jamycheung/DELIVER; arxiv.org/abs/2407.10125; mdpi.com/2673-2688/7/9/384; arxiv.org/html/2502.00315v1; arxiv.org/html/2609.03378v1; arxiv.org/html/2305.11427; arxiv.org/abs/2505.22154.

Seen only through search summaries ([unverified]): arxiv 1407.5736, 1810.00818, 1507.06821, 2210.00843, 2509.24741, 2203.10981, 1803.09326, 2008.07861, 2309.01624, 2611.33352, 2510.03689, 2403.00326, 2302.00290; WACV2025 Mixed Patch paper; HF depth-anything-V2-Metric-Hypersim-Base; HF bbynku/DFormerv2.

## D. Could not verify
- Any controlled evidence that 8-bit vs 16-bit depth changes 2D detection accuracy.
- Any 2D detector with distilled monocular-depth auxiliary head and RGB-only inference.
- Any direct study of adding depth to a strong pretrained RGB detector on a small RGB+thermal set.
- MMPedestron licence/weights/backbone/resolution; Metric3D/UniDepth/Marigold (not surveyed); DA-V2 metric licences (README vs HF card conflict); DA3 speed and behaviour on IR; DFormerv2 supplementary depth preprocessing, MIT vs non-commercial conflict, weight sizes.
- Code/licence/numbers of 2505.22154 and MonoDINO-DETR; BMF-DETR numbers rest on one page summary.
- Commit hashes/tags: none visible on any fetched repo page.
- DAMSDet last-commit date and any PyTorch port; whether MS-DETR builds on current PyTorch/CUDA.
- All 8GB-at-1024 fit statements are estimates.
- Several 2026-dated arXiv IDs (e.g. 2609.03378, 2611.33352) were not cross-checked.
- Newer multispectral DETRs seen in search results but not opened: AT-DETR, DPDETR, Admoab-DETR, dual sparse aggregation, sparse cross-modality fusion.
