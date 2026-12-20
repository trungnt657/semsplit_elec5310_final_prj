"""Score all receipt masks in physical order, preserving the original V1 run."""
import csv
import json
import sys
import numpy as np
import torch
import torch.nn.functional as F

from common_video import ROOT, digest, ARCHIVE_SHA256, SPLIT_SHA256
from train_v2 import V1, V2, read_model, DEVICE
import train_linear_pair as pair
from verify_brackish import check_headline
from unranked_order import shared_order
from score_rebuild import summarize, write


def midpoints(role):
    data = pair.Frames(role)
    keys = [(s["seq"], s["length"]//2) for s in data.seqs]
    if role == "training":
        keys = keys[:8]
    x,w = data.batch([(i,f,False) for i,(_,f) in enumerate(keys)])
    return keys,F.avg_pool2d(x,2),F.interpolate(w,size=128,mode="nearest")


def load(version, arm):
    tier,family = arm.split("-")
    if version == "v1":
        selected = check_headline(V1/"current_checkpoints.csv")
        row = next(r for r in selected if r["arm"]==arm)
        pair.PARENTS = V1/"backbones"
        model = pair.Sender(tier,family=="semantic").eval()
        pair.restore(model,torch.load(ROOT/row["path"],weights_only=True,map_location="cpu"))
        return model,row["sha256"]
    if version!="v2":
        raise ValueError(version)
    model,meta = read_model(tier,family)
    return model,meta["sha256"]


@torch.no_grad()
def score(version,arm):
    out = V2/"p4"/version/arm
    out.mkdir(parents=True,exist_ok=True)
    model,sha = load(version,arm)
    flags = (torch.arange(256,device=DEVICE)[:,None] >> torch.arange(8,device=DEVICE)) & 1
    rows = []
    for role in ("training","test"):
        keys,images,boxes = midpoints(role)
        if version=="v1":
            file = V2/"v1-cpu"/f"{arm}-{role}.npy"
            info = json.loads(file.with_suffix(".json").read_text())
            assert sha==info["checkpoint"] and digest(file)==info["sha"] and list(map(tuple,info["keys"]))==keys
            payloads = torch.tensor(np.load(file),device=DEVICE)
        else:
            payloads = torch.cat([model.encode_wire(b) for b in images.split(4)])
        for i,(seq,fid) in enumerate(keys):
            x,w = images[i:i+1],boxes[i:i+1]
            order = np.arange(8) if model.semantic else shared_order(seq,fid)
            payload = payloads[i:i+1]
            assert payload.dtype==torch.uint8 and payload.shape==(1,8,128)
            np.save(out/f"{arm}-{seq}.npy",payload[0,order].cpu().numpy())
            errors = []
            for f in flags[:,order.argsort()].float().split(32):
                y = model.decode_wire(torch.where(f[:,:,None].bool(),payload,0),f)
                e = (y-x).square()
                errors.append(torch.stack([e.mean((1,2,3)),(e*w).sum((1,2,3))],1))
            errors = torch.cat(errors).cpu().tolist()
            assert np.isfinite(errors).all()
            (out/f"{arm}-{seq}.json").write_text(json.dumps({m:v[0] for m,v in enumerate(errors)}))
            weight = float(w.sum()*3)
            for m,(err,roi) in enumerate(errors):
                rows.append(dict(arm=arm,role=role,sequence=seq,frame=fid,mask=m,packets=m.bit_count(),
                                 mse=err,roi_squared_error_sum=roi,roi_weighted_rgb_samples=weight))
        print(version,arm,role,len(keys),flush=True)
    write(out/"masks.csv",rows)
    prefix = [r for r in rows if r["role"]=="test" and r["mask"] and r["mask"]==2**r["packets"]-1]
    summary = summarize(prefix)
    if version=="v1":
        with (V1/"test/clean_prefix_summary.csv").open() as f:
            old = [float(r["pooled_psnr_db"]) for r in csv.DictReader(f) if r["arm"]==arm]
        np.testing.assert_allclose([r["pooled_psnr_db"] for r in summary],old,atol=.001)
    write(out/"clean.csv",summary)
    config = dict(version=version,arm=arm,checkpoint=sha,source=digest(__file__),archive=ARCHIVE_SHA256,
                  split=SPLIT_SHA256,masks=digest(out/"masks.csv"),seed=42)
    (out/"ready.json").write_text(json.dumps(config,indent=2))


if __name__=="__main__":
    torch.set_num_threads(2)
    for arm in sys.argv[2:]:
        score(sys.argv[1],arm)
