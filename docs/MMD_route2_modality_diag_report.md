# Modality reliability diagnostics (Train2000, 2000 images, 14417 boxes)

## 1. Depth invalid fraction per image (value 0 after the loader's 16-bit >> 8)

| group | invalid fraction |
|---|---|
| 1080p | n=1851 mean=0.278 p5/25/50/75/95=0.033/0.101/0.252/0.422/0.627 |
| 360p | n=149 mean=0.779 p5/25/50/75/95=0.621/0.728/0.770/0.831/0.999 |
| all | n=2000 mean=0.315 p5/25/50/75/95=0.034/0.112/0.275/0.467/0.771 |

Histogram of invalid fraction, bins of 0.1 from 0 to 1: 459 320 309 243 250 150 91 100 59 19

Between-sequence share of variance (eta^2) over named sequences with >=5 images (1 sequences, 5 images): 0.000
Image-level depth invalid fraction by style: named_sequence: median 0.271; numeric6: median 0.228; numeric8: median 0.770

## 2. Depth validity inside the box, at its border and in the background

| region | valid fraction |
|---|---|
| box core (central 60%) | n=14417 mean=0.536 p5/25/50/75/95=0.000/0.000/0.722/0.966/1.000 |
| box inner border ring | n=14417 mean=0.516 p5/25/50/75/95=0.000/0.000/0.635/0.923/1.000 |
| outer ring (+20%) | n=14417 mean=0.510 p5/25/50/75/95=0.000/0.011/0.562/0.913/1.000 |
| far background (images with GT) | n=1997 mean=0.682 p5/25/50/75/95=0.225/0.516/0.718/0.892/0.974 |
| whole image (images with GT) | n=2000 mean=0.685 p5/25/50/75/95=0.229/0.533/0.725/0.888/0.966 |

Paired per box: median(core - outer ring) = +0.000; core valid < 0.5 for 0.420 of boxes; outer ring < 0.5 for 0.458; core < 0.8 for 0.552.

## 3. By class

| group | GT | depth valid core (med) | core<0.5 | depth valid outer ring (med) | RGB contrast (med) | IR contrast (med) | IR>RGB contrast | IR/RGB grad (med) |
|---|---|---|---|---|---|---|---|---|
| person | 5499 | 0.562 | 0.486 | 0.435 | 0.052 | 0.038 | 0.407 | 0.440 |
| boat | 135 | 0.046 | 0.607 | 0.182 | 0.062 | 0.055 | 0.467 | 0.325 |
| animal | 3061 | 0.933 | 0.255 | 0.867 | 0.053 | 0.048 | 0.466 | 0.466 |
| seat | 621 | 0.946 | 0.164 | 0.895 | 0.086 | 0.045 | 0.293 | 0.362 |
| sign | 809 | 0.350 | 0.524 | 0.282 | 0.076 | 0.029 | 0.219 | 0.306 |
| bicycle | 666 | 0.000 | 0.653 | 0.108 | 0.043 | 0.023 | 0.351 | 0.359 |
| car | 1571 | 0.840 | 0.395 | 0.674 | 0.090 | 0.028 | 0.253 | 0.302 |
| ball | 89 | 0.988 | 0.315 | 0.926 | 0.036 | 0.013 | 0.258 | 0.436 |
| light | 1455 | 0.584 | 0.447 | 0.797 | 0.129 | 0.026 | 0.171 | 0.238 |
| garbage can | 282 | 0.923 | 0.387 | 0.537 | 0.048 | 0.029 | 0.326 | 0.372 |
| uav | 204 | 0.000 | 0.725 | 0.000 | 0.037 | 0.039 | 0.529 | 0.902 |
| tricycle | 25 | 0.937 | 0.120 | 0.594 | 0.082 | 0.035 | 0.280 | 0.402 |

## 3b. By target size (sqrt of pixel area: small <32, medium 32-96, large >=96)

| group | GT | depth valid core (med) | core<0.5 | depth valid outer ring (med) | RGB contrast (med) | IR contrast (med) | IR>RGB contrast | IR/RGB grad (med) |
|---|---|---|---|---|---|---|---|---|
| small | 1768 | 0.000 | 0.919 | 0.000 | 0.039 | 0.018 | 0.324 | 0.342 |
| medium | 6882 | 0.341 | 0.534 | 0.375 | 0.058 | 0.029 | 0.335 | 0.358 |
| large | 5767 | 0.898 | 0.131 | 0.817 | 0.075 | 0.053 | 0.402 | 0.431 |

## 3c. By resolution group and scene-style proxy

| group | GT | depth valid core (med) | core<0.5 | depth valid outer ring (med) | RGB contrast (med) | IR contrast (med) | IR>RGB contrast | IR/RGB grad (med) |
|---|---|---|---|---|---|---|---|---|
| 1080p | 13913 | 0.742 | 0.406 | 0.583 | 0.063 | 0.036 | 0.354 | 0.383 |
| 360p | 504 | 0.000 | 0.802 | 0.000 | 0.033 | 0.035 | 0.538 | 0.929 |

| group | GT | depth valid core (med) | core<0.5 | depth valid outer ring (med) | RGB contrast (med) | IR contrast (med) | IR>RGB contrast | IR/RGB grad (med) |
|---|---|---|---|---|---|---|---|---|
| named_sequence | 5455 | 0.760 | 0.413 | 0.564 | 0.062 | 0.032 | 0.314 | 0.374 |
| numeric6 | 8458 | 0.733 | 0.402 | 0.598 | 0.064 | 0.039 | 0.380 | 0.391 |
| numeric8 | 504 | 0.000 | 0.802 | 0.000 | 0.033 | 0.035 | 0.538 | 0.929 |

## 4. RGB vs IR local contrast by RGB brightness tertile (does IR help where RGB is weak?)

| RGB brightness | GT | RGB contrast (med) | IR contrast (med) | IR>RGB |
|---|---|---|---|---|
| dark | 4800 | 0.054 | 0.039 | 0.396 |
| mid | 4814 | 0.054 | 0.038 | 0.403 |
| bright | 4803 | 0.082 | 0.031 | 0.282 |

IR gray-equal (all three IR channels identical) in 0.060 of images.

## 5. Registration (best shift of the gradient map inside +-16 work px; pixels at original scale)

| pair | group | n | median |shift| px | |shift|>4 px | >16 px | median peak NCC | median gain (peak-zero shift) |
|---|---|---|---|---|---|---|---|
| RGB-IR | 1080p | 1851 | 2.0 | 0.455 | 0.253 | 0.199 | 0.0001 |
| RGB-IR | 360p | 149 | 2.2 | 0.114 | 0.027 | 0.341 | 0.0352 |
| RGB-Depth | 1080p | 1798 | 30.0 | 0.993 | 0.865 | 0.053 | 0.0279 |
| RGB-Depth | 360p | 0 | - | - | - | - | - |

A small |shift| with a high peak means the edge maps agree. A low peak means the check is uninformative for that image. RGB-Depth edges are physically different signals, so this is only a coarse alignment check.

## 6. Own holdout data: where does adding IR and Depth change per-image results?

Per-image recall@IoU.75 (conf>=0.25) difference, 600 holdout images with ground truth. The two NULL rows compare the same configuration across seeds and give the scale of pure seed noise.

| pair | mean d recall75 | SD of per-image d | mean d FP@.5 | n |
|---|---|---|---|---|
| RGBDT-RGB seed0 | +0.0022 | 0.203 | -0.25 | 600 |
| RGBDT-RGB seed1 | -0.0037 | 0.188 | -0.12 | 600 |
| NULL RGB seed1-seed0 | +0.0103 | 0.208 | -0.12 | 600 |
| NULL RGBDT seed1-seed0 | +0.0045 | 0.196 | +0.01 | 600 |

Spearman correlation of the per-image delta with image features (RGBDT-RGB averaged over two seed pairs vs the averaged null; |rho| of the null shows what noise alone produces):

| feature | rho (RGBDT-RGB) | p | rho (null) | p |
|---|---|---|---|---|
| depth_invalid | -0.031 | 0.454 | +0.006 | 0.878 |
| rgb_lum | +0.106 | 0.010 | -0.017 | 0.681 |
| ir_std | -0.098 | 0.016 | +0.002 | 0.953 |
| ir_sat | -0.066 | 0.104 | +0.023 | 0.575 |
| n_gt | -0.030 | 0.466 | +0.004 | 0.922 |
| ir_shift | -0.015 | 0.707 | -0.056 | 0.168 |
| ir_gain | -0.025 | 0.549 | -0.074 | 0.070 |
| ir_grad_ratio | +0.049 | 0.233 | -0.020 | 0.633 |

Mean per-image delta by feature tertile (RGBDT-RGB, two seed pairs averaged; null in brackets, SE about SD/sqrt(n)):

| feature | tertile | n | mean delta (null) | SE |
|---|---|---|---|---|
| depth_invalid | low | 200 | +0.0016 (+0.0076) | 0.0097 |
| depth_invalid | mid | 200 | -0.0162 (-0.0010) | 0.0112 |
| depth_invalid | high | 200 | +0.0124 (+0.0156) | 0.0086 |
| rgb_lum | low | 200 | -0.0091 (+0.0174) | 0.0106 |
| rgb_lum | mid | 200 | -0.0068 (+0.0061) | 0.0091 |
| rgb_lum | high | 200 | +0.0136 (-0.0014) | 0.0099 |
| ir_std | low | 200 | +0.0140 (+0.0135) | 0.0092 |
| ir_std | mid | 200 | -0.0107 (-0.0007) | 0.0098 |
| ir_std | high | 200 | -0.0055 (+0.0093) | 0.0106 |
| ir_shift | low | 0 | +nan (+nan) | nan |
| ir_shift | mid | 399 | +0.0041 (+0.0164) | 0.0066 |
| ir_shift | high | 201 | -0.0103 (-0.0104) | 0.0110 |
| ir_gain | low | 0 | +nan (+nan) | nan |
| ir_gain | mid | 400 | +0.0043 (+0.0171) | 0.0071 |
| ir_gain | high | 200 | -0.0108 (-0.0120) | 0.0096 |
