# R16 production enrollment receipt

**#169**, r16-lb-realhs-20261218a, queued once through original native FIFO, behind #166 Swin-B E20, #167 P2 MEDOID, #168 Swin-L E24. Actual readback saw #166 running and #167, #168, #169 queued, worker active. No earlier row reordered, no preemption, no Test1000 read or measurement, no new verification or training stage. Chronology is observed before service dispatch, not a guarantee of a finish time.

- Owner-approved protocol 5113c4ec76ca33b9ff5809c51077f0ca0fda8012; immutable actual code fba9b966b3a12f30833b781f5e8f52900f3a9b74.
- Source manifest SHA 87f492c5186eca1afc8fcccbe7f9029999e56c5a0188e417c50fa9a86029a71d; FIFO spec 646bbe68fc7c7bb3783055ad32c589480d52f1b30f2aa1ba1a0205991ba2fe06; enrollment 5cb033fb0f61d3611c601db2bee65d834a03e1fa9b33a52aaa2c4505cc509b67.
- Data-free synthetic contract passed (incumbent tie priority, same-class duplicate check, class distinction, true donor ordinal, one native NMS70, strict cutoff, actual Top100 turnover): 0.06 CPU core seconds, 0.16 wall seconds, 35,528 KiB max RSS, zero GPU. The runner conservatively debits 3 seconds from CPU and service-wall ceilings.
- Subsequent independent user systemd unit has the approved SAM-only 540 GPU s, 840 CPU core s, 1,200 elapsed s, 8 GiB RAM, .40 GiB disk and zero swap envelope; CUDA reserved 4.6 GiB is monitored rather than enforced as allocator limit. The original guards remain. Queued only: no execution outcome, archive, or verified score claimed by this receipt.
