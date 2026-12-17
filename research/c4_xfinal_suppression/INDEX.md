# C4 / XFinal suppression audit handoff

- [Actual result](RESULT.md), [sanitized aggregate](aggregate.json), [resource receipt and original hashes](RECEIPT.json).
- [Byte-identical replay source](audit.py). Requires the original verified mature-pool files and the same historical evaluator; no inference, alternative NMS configuration or new method scoring. [Local summarizer](summarize_local.py) is for the protected full ledger and the original official matching snapshots.
- Full pair/GT-level ledger, original service logs and prediction assets remain in the authorized local research directory; this branch contains no raw predictions, annotation rows, image identifiers or credentials.
- [PBJ follow-up](../pbj/REVIEW.md) and [synthetic geometry contract](../pbj/contract.py) are an **unapproved design appendix only**. No data fitting, GPU work, scoring or production handoff for PBJ.
