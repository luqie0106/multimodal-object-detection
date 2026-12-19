# Visual audit codebook

Inspect original RGB and IR, whole-frame context and the local candidate.
Use the randomized ID; hide score, IoU and case/control stratum to limit
anchoring. Yellow candidate, green matching-class GT, blue other GT.
Mark one primary assessment; modality can additionally be a co-factor.

- background: target clearly absent; background/fixture/texture.
- missing: identifiable in-scope object without a matching label. This is
  suspected omission, not changed ground truth.
- style: target identifiable; annotation extent/convention plausibly differs.
- class: visible but category differs or is convention-sensitive; note which.
- modality: observable IR/RGB misregistration/artifact best explains the case;
  no assignment solely because another modality is dark.
- loc: identifiable target with GT, displacement not explained by style.
- ok: target matches an annotation and extent appears appropriate.
- uncertain: ambiguity of size, optics or class policy prevents stronger claim.

Join decisions by randomized ID to the frozen stratum only after inspecting.
Report controls and remote candidates separately, within this sampled high
class-relative score domain. Never use H600 cases for fitting or adjustment.
