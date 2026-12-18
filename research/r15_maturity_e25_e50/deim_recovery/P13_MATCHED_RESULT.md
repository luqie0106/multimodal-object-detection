# DEIM maturity in the exact P13E2 S0 pool

Status: **completed the one approved seven-arm H600 experiment**. Reference is R12 DEIM ×2, not R15 E100. All arms use the original WBF75, RealCredit, bypasses, NMS90 and Top100. At replacement 25 sources / 42.5 weight; at append 26 sources / 44.5, all original sources kept. Each arm changes just one R15 endpoint.

| S0 arm | mAP-% | Δ vs REF pp [95% paired] | AP50 | AP75 | AP90 | AP95 | Δ vs same recipe E100 pp [95% paired] |
|---|---:|---|---:|---:|---:|---:|---|
| REF | 60.46408 | +0.00000 [+0.00000, +0.00000] | 85.17716 | 66.15723 | 28.54931 | 9.87161 | — |
| replace-E100 | 60.54497 | +0.08090 [-0.24035, +0.27382] | 85.12077 | 66.17575 | 28.54793 | 10.97930 | — |
| replace-E025 | 60.27633 | -0.18774 [-0.42348, -0.00509] | 85.15268 | 65.86762 | 28.58762 | 9.24614 | -0.26864 [-0.46511, +0.00133] |
| replace-E050 | 60.39465 | -0.06942 [-0.35011, +0.08486] | 85.07882 | 65.74991 | 28.45644 | 10.15021 | -0.15032 [-0.31008, +0.01386] |
| append-E100 | 60.39921 | -0.06486 [-0.23976, +0.06141] | 85.12807 | 66.19602 | 28.57915 | 9.84789 | — |
| append-E025 | 60.26651 | -0.19757 [-0.35440, -0.03585] | 85.10566 | 65.93862 | 28.44800 | 9.78703 | -0.13271 [-0.25061, +0.02827] |
| append-E050 | 60.39457 | -0.06951 [-0.18322, +0.04197] | 85.20544 | 66.01317 | 28.32264 | 9.80633 | -0.00465 [-0.14216, +0.16660] |

The paired intervals use 600 scene-bootstrap draws over 364 H600 groups. The whole REF matched the original rows before scoring; no alternative pool was substituted. This is a locked H600 result, not an online result.

| S0 arm | Δ vs REF five folds (pp) | AP90 match gains/losses | AP95 gains/losses | Δ vs E100 five folds (pp) |
|---|---|---:|---:|---|
| REF | +0.000 / +0.000 / +0.000 / +0.000 / +0.000 | 0/0 | 0/0 | — |
| replace-E100 | +0.046 / -0.013 / -0.102 / -0.007 / +0.097 | 28/24 | 14/14 | — |
| replace-E025 | -0.091 / -0.111 / +0.010 / -0.098 / -0.284 | 29/26 | 9/10 | -0.137 / -0.098 / +0.112 / -0.091 / -0.382 |
| replace-E050 | +0.026 / +0.015 / -0.189 / -0.182 / -0.111 | 24/23 | 11/17 | -0.020 / +0.029 / -0.087 / -0.175 / -0.209 |
| append-E100 | +0.014 / -0.073 / -0.224 / +0.056 / -0.011 | 16/17 | 8/11 | — |
| append-E025 | -0.071 / -0.177 / -0.144 / -0.063 / -0.208 | 17/21 | 7/13 | -0.085 / -0.105 / +0.080 / -0.120 / -0.197 |
| append-E050 | -0.049 / -0.010 / -0.196 / -0.149 / -0.034 | 13/17 | 4/15 | -0.063 / +0.063 / +0.028 / -0.205 / -0.023 |

- Strongest replace point estimate: **replace-E100** (60.54497%).
- Strongest append point estimate: **append-E100** (60.39921%).

No joint early+late R15 fusion, no RF, no fitting or new candidate generation, no Test1000, no SAM/HS or production claim. Divergence between native endpoint order and pool marginal effect must be distinguished from a new training-quality claim or an independent confirmation. No automatic follow-up.

Authorized service used 610.342 CPU-core s / 613.717 s wall, peak 2.129 GiB, swap 0 B, GPU 0. First 32 exact 30.363 CPU-core s for scoring seven replays, full projected 748.877 core s including margin. Invocation `5920ebaee8074900962aa77440e802f7`.

- Original REF SHA256: `21a645b25f94d324d23c1e4cb213c709d511d945eae00b23e01967a927876db2`.
- Aggregate execution receipt SHA256: `11e15d0e0ecc36e2d6ab6a10afc17c4d306384192af8c90caaabfb0b194ecbe7`.
- Scoped source guard SHA256: `7dc00bc2dea521712b9954ac877434cbb17dd80942bef241516c88497c4160ae`.
- Prelaunch protected same-epoch B window 150 updates at 0.84862 s/update; projected remaining host memory 3.378 GiB after all tails.

Derivative asset index (each SHA256 verifies its sealed standalone S0 artifact; files are intentionally not in Git):

- REF: `21a645b25f94d324d23c1e4cb213c709d511d945eae00b23e01967a927876db2`
- replace-E100: `aa055303ad57113079d0bf026377a7b893ea6ffdb99ddb3d7957ed91991196cd`
- replace-E025: `00a91b00d7ac838961df9f7ae3179df21780a3d4fd2d5f51c326406210983714`
- replace-E050: `8cbe459c3c8daaa9c78debcdda539450ffb3a5717e2c40382ee40f192fbfc516`
- append-E100: `c841e9d25f7dfc24b4b939ff9498fcd5048b3a3b15d47b8a665d0ade1ec8d862`
- append-E025: `eb1c9d0d88d7838b0a68dbf8da5a32a144dbcd35491b22236d48a9b247f78ea5`
- append-E050: `00e441a1919ec6fd0073d0a9dda52c97506018753a5bbc576672da7901b52ac2`

## Interpretation

- Neither E25 nor E50 beat REF in either recipe. E25 is negative relative to
  REF even at each paired upper 95% bound. E50 and E100 append both have
  intervals crossing zero.
- E100 replacement is the only positive point estimate (+0.08090 pp), with
  an interval crossing zero. All four early-vs-E100 comparisons also cross
  zero, so this does not prove that lower maturity intrinsically removes
  useful diversity. It gives no reason to promote early checkpoints here.
- The estimated late in-run same-epoch B windows were 0.88298 and 0.88355
  s/update over 150 updates each versus pre-run 0.84862 s/update. No scoped
  slowdown stop fired, and no B quota or work was altered.
- All source/archive hashes and derivative outputs were verified before
  releasing the shared replay lock. The service reached inactive, PID 0,
  and true exit 0. Exactly the DEIM reservation was released. Scientific
  evidence ends at S0; do not infer results for SAM/HS or Test1000.
