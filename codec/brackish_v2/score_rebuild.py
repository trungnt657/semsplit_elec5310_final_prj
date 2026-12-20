"""New clean-prefix baseline on official BrackishMOT test midpoints after model selection."""
import csv
import json
import math

import numpy as np
import torch
import torch.nn.functional as F

from cache_baseline import RUN
from common_video import ROOT, ARCHIVE_SHA256, SPLIT_SHA256, digest, verify_source
import train_linear_pair as pair
from unranked_order import shared_order
from verify_brackish import check_headline


def write(path, data):
    with path.open("x", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def summarize(rows):
    summary = []
    rng = np.random.default_rng(42)
    draws = rng.integers(0, 20, size=(10000, 20))
    for arm in sorted({r["arm"] for r in rows}):
        for k in range(1,9):
            group = [r for r in rows if r["arm"] == arm and r["packets"] == k]
            if len(group) != 20 or len({r["sequence"] for r in group}) != 20:
                raise ValueError("Incomplete or duplicated test cases")
            mse = np.array([r["mse"] for r in group])
            lo, hi = np.percentile(-10*np.log10(mse[draws].mean(1)), [2.5,97.5])
            weight = sum(r["roi_weighted_rgb_samples"] for r in group)
            sse = sum(r["roi_squared_error_sum"] for r in group)
            summary.append(dict(arm=arm, packets=k, bytes=k*128, clips=20,
                                pooled_psnr_db=-10*math.log10(mse.mean()),
                                ci95_clip_lower=lo, ci95_clip_upper=hi,
                                roi_psnr_db=-10*math.log10(sse/weight) if weight else "",
                                no_box=sum(r["roi_weighted_rgb_samples"] == 0 for r in group)))
    return summary


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    verify_source()
    table = RUN / "current_checkpoints.csv"
    selected = check_headline(table)
    pair.PARENTS = RUN / "backbones"
    out = RUN / "test"
    if out.exists():
        raise FileExistsError(out)
    data = pair.Frames("test")
    keys = [(s["seq"], s["length"]//2) for s in data.seqs]
    images, boxes = data.batch([(i,f,False) for i,(_,f) in enumerate(keys)])
    images = F.avg_pool2d(images,2)
    roi = F.interpolate(boxes, size=128, mode="nearest")
    results = []
    for row in selected:
        arm = row["arm"]
        tier, family = arm.split("-")
        model = pair.Sender(tier, family=="semantic").eval()
        pair.restore(model,torch.load(ROOT / row["path"],weights_only=True,map_location="cpu"))
        for i in range(0, len(keys), 4):
            x, w = images[i:i+4], roi[i:i+4]
            payload = model.encode_wire(x)
            if payload.shape != (len(x),8,128) or payload.dtype != torch.uint8:
                raise ValueError("Invalid wire payload")
            orders = np.stack([shared_order(*key) if family=="unranked" else np.arange(8) for key in keys[i:i+4]])
            positions = torch.as_tensor(orders.argsort(1),device=x.device)
            for k in range(1,9):
                mask = positions < k
                received = torch.where(mask[:,:,None], payload, 0)
                decoded = model.decode_wire(received,mask.float())
                error = (decoded-x).square()
                for j,(seq,fid) in enumerate(keys[i:i+4]):
                    results.append(dict(arm=arm,sequence=seq,frame=fid,packets=k,
                                        mse=float(error[j].mean()), roi_squared_error_sum=float((error[j]*w[j]).sum()),
                                        roi_weighted_rgb_samples=float(w[j].sum()*3)))
        print("Scored", arm, flush=True)
        del model
    summary = summarize(results)
    out.mkdir()
    write(out/"clean_prefix_captures.csv",results)
    write(out/"clean_prefix_summary.csv",summary)
    config = dict(protocol="New BrackishMOT-only baseline, clean prefix, no acoustic channel",
                  seed=42, checkpoint_inventory_sha256=digest(table),
                  checkpoints={r["arm"]:r["sha256"] for r in selected},
                  split_sha256=SPLIT_SHA256, archive_sha256=ARCHIVE_SHA256, test_midpoints=keys,
                  scored_at=128, bootstraps=10000, resampling="clips, paired across arms",
                  foreground="Training loader box occupancy at 16x16, expanded to 128x128",
                  source_sha256=digest(__file__))
    (out/"config.json").write_text(json.dumps(config,indent=2))


if __name__ == "__main__":
    main()
