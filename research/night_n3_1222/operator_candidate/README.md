# N3 local continuation: validated staging, not live

The existing R5 service remains the only GPU scheduler. A proposed local event
continuation authoritatively re-reads the native queue and immutable scorer
outputs, derives the higher-priority N1/N2 plan, and invokes only the original R5
add entry after genuine admission. Its independent CPU unit never inherits the
GPU lease. No PSI, training timer, expiry interruption, or other scheduler is
introduced. #250 and Test1000 are not accessed.

TX validation used the deployed R5 source 8fefcaa7 in private temporary state
and real user systemd processes, with synthetic scientific results in the exact
receipt format. Tests covered automatic group closure only after both true-format
receipts, missing/bad/ambiguous outcomes, positive and negative O−C/strict-source
branches, insufficient whole-group budget, a native append followed by forced
exit77 and a separate run adopting exactly one B row. An independently operated
isolated production-arrival test used the existing control-lock contract and
the exact trainer guard, with a true token-bound exit76 pre-update defer for
both scratch and formal lanes. A production request before the serialized
first-update start must run first; one arriving after the start does not stop
the running arm. Plan duration only decides whether to nominate a new whole
group. Event tests also verified gap-free journal cursor subscription and
restart after only the private journal reader exits.

A real systemd read-only configuration on TX recognized #354 official T as
SCORED (GPU SHA 2508a5a2 and CPU SHA 7864bd9f), #356 C as still running, and
all group closure as HOLD. No N3 row or live service was written. Test artifacts
contain no native model outputs, dataset rows, raw GPU tokens, or weights.
