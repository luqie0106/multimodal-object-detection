"""CPU-only, bounded R26 native -> compact R27 query view. Never runs a detector."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np
import torch


def read(p):
    p = Path(p)
    return json.loads(gzip.decompress(p.read_bytes()) if p.suffix == ".gz" else p.read_bytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs/val/mmd-r26")
    ap.add_argument("--output", default="runs/research/mmd-r27-codex/native_view.npz")
    args = ap.parse_args()
    torch.set_num_threads(1)
    root, output = Path(args.root), Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    index = read(root / "A/native/index.json")
    started = time.monotonic()
    keys, vectors, lqe, categories, dims, source = [], [], [], [], [], {}
    raw_keys, query_keys = [], []
    for stem, digest in index["shards"].items():
        p = root / "A/native" / (stem + ".pt")
        source[stem] = dict(bytes=p.stat().st_size, sha256=digest)
        data = torch.load(str(p), map_location="cpu", weights_only=False)
        association = read(root / "A/associations" / (stem + ".json.gz"))
        raw_ids = sorted({rid for r in association["rows"] for rid in r["raw_ids"] if rid >= 0})
        for rid in raw_ids:
            raw_keys.append(stem+":"+str(rid))
            query_keys.append(stem+":"+str(int(data["top300_query"][data["candidate_top300_index"][rid]])))
        queries = sorted({int(data["top300_query"][data["candidate_top300_index"][rid]]) for rid in raw_ids})
        for q in queries:
            prob = data["logits"][q].double().softmax(-1).numpy()
            support = data["support"].double().numpy().reshape(-1)
            mu = (prob * support).sum(-1)
            sd = np.sqrt((prob * (support-mu[:, None])**2).sum(-1))
            z = (support-mu[:, None]) / np.maximum(sd[:, None], 1e-12)
            # Signs convert asymmetry to physical xyxy coordinates.
            skew = (prob*z**3).sum(-1)*[-1,-1,1,1]
            kurt = (prob*z**4).sum(-1)
            cdf = np.cumsum(prob, axis=-1)
            quant = np.array([support[np.minimum((cdf < t).sum(-1),len(support)-1)] for t in (.1,.5,.9)])
            asym = ((quant[2]+quant[0]-2*quant[1]) / np.maximum(quant[2]-quant[0], 1e-12))*[-1,-1,1,1]
            stats = data["stats"]
            vector = np.concatenate([stats[k][q].numpy() for k in
                ("std","width80","entropy","concentration","max_probability")] + [skew,kurt,asym])
            keys.append(stem+":"+str(q)); vectors.append(vector)
            lqe.append(data["lqe_delta"][q].numpy())
            categories.append(int(data["pred_logits"][q].argmax()))
            box = data["pred_boxes"][q].numpy()
            dims.append(box[2:])
    np.savez_compressed(output, keys=np.asarray(keys), features=np.asarray(vectors,np.float32),
                        lqe=np.asarray(lqe,np.float32), category=np.asarray(categories), wh=np.asarray(dims),
                        raw_keys=np.asarray(raw_keys), query_keys=np.asarray(query_keys))
    report = dict(images=len(index["shards"]), unique_queries=len(keys), feature_dim=32,
        feature_names=[f"{k}_{e}" for k in ("std","width80","entropy","concentration","max_probability","skew","kurtosis","quantile_asymmetry") for e in range(4)],
        native_bytes=sum(v["bytes"] for v in source.values()), output_bytes=output.stat().st_size,
        output_sha256=hashlib.sha256(output.read_bytes()).hexdigest(), seconds=time.monotonic()-started,
        sources=source, script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        protocol="Unique original stem/query; only queries present in V10 top100 actual members; no GT, no detector, CPU1; original per-class LQE retained.", exit_code=0)
    output.with_suffix(".json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps({k:v for k,v in report.items() if k not in ("sources","feature_names")}))


if __name__ == "__main__":
    main()
