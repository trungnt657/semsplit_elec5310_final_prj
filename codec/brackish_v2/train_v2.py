"""Continue each verified V1 backbone on all training frames and select V2 on validation only."""
import csv
import json
import math
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from cache_v2 import V2
from codec_v2 import CodecV2, DEVICE
from common_video import (ROOT, ARCHIVE_SHA256, SPLIT_SHA256, MAPS, SITES, seqs,
                          verify_source, digest)
from train_linear_pair import atomic, verify_parent, load_backbone
from unranked_order import shared_order
from verify_brackish import check_headline

V1 = ROOT/"results/brackish-baseline-v1"
BATCH = 16
SEED = 42
STAGES = {"parent":32, "semantic":12, "unranked":12}


def training_set():
    meta = json.loads((V2/"training.json").read_text())
    if (meta["archive_sha256"],meta["split_sha256"]) != (ARCHIVE_SHA256,SPLIT_SHA256):
        raise ValueError("Unverified training cache")
    assert [(r["sequence"],r["frames"]) for r in meta["clips"]] == [(c["seq"],c["length"]) for c in seqs("training")]
    xs, ys = [], []
    for row in meta["clips"]:
        path = V2/"cache"/(row["sequence"]+".npz")
        assert digest(path)==row["sha256"]
        with np.load(path) as f:
            xs.append(torch.tensor(f["pixels"].astype(np.float32),device=DEVICE).permute(0,3,1,2)/1020)
            ys.append(torch.tensor(f["labels"].astype(np.float32),device=DEVICE)[:,None]/1024)
    return torch.cat(xs),torch.cat(ys)


def fit_masks():
    banks = []
    for site,path in MAPS.items():
        masks = []
        with np.load(path) as data:
            assert data["powers"].tolist()==[.5,1.,2.]
            for record,values in zip(data["records"],data["accepted"]):
                if record in SITES[site]:
                    continue
                for trace in values[...,1,:].reshape(-1,values.shape[-1]):
                    for row in np.lib.stride_tricks.sliding_window_view(trace,8):
                        if np.isfinite(row).all() and row.any():
                            masks.append(row)
        banks.append(torch.tensor(np.stack(masks),device=DEVICE).float())
    return banks


def make_flags(n, family, banks, step):
    # Sample unit-power fit-record windows, clean prefixes and partial deliveries without P1.
    bank = banks[step%2]
    f = bank[torch.randint(len(bank),(n,),device=DEVICE)].clone()
    sizes = torch.tensor([1,3,4,8,8],device=DEVICE)[torch.randint(5,(n,),device=DEVICE)]
    prefix = (torch.arange(8,device=DEVICE)[None] < sizes[:,None]).float()
    f = torch.where(torch.rand(n,1,device=DEVICE)<.60,prefix,f)
    f[::8] = f.new_tensor([0,1,1,0,0,0,0,0])
    if family!="semantic":
        f = f.gather(1,torch.rand_like(f).argsort(1))
    return f


def validation_set():
    p = V1/"validation.npz"
    meta = json.loads(p.with_suffix(".json").read_text())
    assert digest(p)==meta["sha256"] and meta["split_sha256"]==SPLIT_SHA256
    assert {k[0] for k in meta["keys"]}=={c["seq"] for c in seqs("validation")}
    with np.load(p) as f:
        return torch.tensor(f["images"],device=DEVICE),meta["keys"]


@torch.no_grad()
def evaluate(model,val,family):
    x, keys = val
    order = np.stack([np.arange(8) if family=="semantic" else shared_order(*k).argsort() for k in keys])
    ranks = torch.as_tensor(order,device=DEVICE)
    model.eval()
    p = torch.cat([model.encode_wire(batch) for batch in x.split(BATCH)])
    assert p.shape==(48,8,128)
    errors = []
    for k in (1,3,8,-1):
        flags = (ranks<k) if k>0 else ((ranks>0)&(ranks<3))
        y = torch.cat([model.decode_wire(a,b) for a,b in zip(p.split(BATCH),flags.split(BATCH))])
        errors.append(float((y-x).square().mean()))
        if k==8:
            ratio = float((y.roll(4,0)-x).square().mean())/errors[-1]
    return float(np.dot(errors,[.2,.3,.35,.15])),(-10*np.log10(errors)).tolist(),ratio


def model_path(tier,family):
    return V2/"backbones"/f"{tier}-best.pt" if family=="parent" else V2/f"{tier}-{family}-best.pt"


@torch.no_grad()
def restore_sender(model,parent,sender):
    # Both backbone.encoder and wire.backbone.encoder point to the same tensors.
    # Loading the entire parent after merging just one name resets the encoder.
    missing,extra = model.load_state_dict(parent.state_dict(),strict=False)
    params = dict(model.named_parameters())
    expected = {k for k in params if k.startswith(("backbone.encoder.","sal.","splitter."))}
    if extra or any(not k.startswith(("sal.","splitter.")) for k in missing) or set(sender)!=expected:
        raise ValueError("Unexpected parent or sender parameters")
    for key,value in sender.items():
        if value.shape!=params[key].shape:
            raise ValueError(key)
        params[key].copy_(value)
    for key,value in sender.items():
        if not torch.equal(params[key],value.to(params[key].device)):
            raise ValueError(f"Sender restore mismatch: {key}")


def read_model(tier,family):
    path = model_path(tier,family)
    meta = json.loads(path.with_suffix(".json").read_text())
    if (meta["sha256"]!=digest(path) or meta["split_sha256"]!=SPLIT_SHA256
            or meta["archive_sha256"]!=ARCHIVE_SHA256 or meta["seed"]!=SEED):
        raise ValueError(path)
    state = torch.load(path,map_location="cpu",weights_only=True)
    model = CodecV2(tier,family=="semantic")
    if family=="parent":
        assert meta["parent_sha256"]==verify_parent(V1/"backbones"/path.name)["sha256"]
        load_backbone(model,state["model"])
    else:
        parent, base_meta = read_model(tier,"parent")
        assert meta["parent_sha256"]==base_meta["sha256"]
        restore_sender(model,parent,state["sender"])
    return model.eval(),meta


def train(tier, family, data, val, banks):
    parent = family=="parent"
    path = model_path(tier,family)
    meta = path.with_suffix(".json")
    if meta.exists():
        read_model(tier,family)
        return
    torch.manual_seed(SEED)
    model = CodecV2(tier, family=="semantic")
    if parent:
        origin = V1/"backbones"/path.name
        parent_hash = verify_parent(origin)["sha256"]
        state = torch.load(origin,map_location="cpu",weights_only=True)["model"]
        state["detail_levels"] = model.detail_levels.detach()
        state["offsets"] = model.offsets
        load_backbone(model,state)
        del state
    else:
        base, report = read_model(tier,"parent")
        parent_hash = report["sha256"]
        missing,extra = model.load_state_dict(base.state_dict(),strict=False)
        assert not extra and all(k.startswith(("sal.","splitter.")) for k in missing)
        del base
        model.requires_grad_(False)
        model.backbone.encoder.requires_grad_(True)
        if family=="semantic":
            model.sal.requires_grad_(True)
            model.splitter.requires_grad_(True)
    params = [p for p in model.parameters() if p.requires_grad]
    lr = 7e-5 if parent else 1.5e-5
    opt = torch.optim.AdamW(params,lr=lr,fused=True)
    x, boxes = data
    cal = x[::83]
    score_best, start = math.inf,1
    resume = path.with_suffix(".resume")
    common = dict(seed=SEED, parent_sha256=parent_hash, archive_sha256=ARCHIVE_SHA256,
                  split_sha256=SPLIT_SHA256, tier=tier, family=family)
    if resume.exists():
        state = torch.load(resume,map_location=DEVICE,weights_only=True)
        assert all(state[k]==v for k,v in common.items())
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        score_best, start = state["best"],state["epoch"]+1
        del state
    elif path.exists():
        raise FileExistsError(path)
    print("Starting",tier,family,start,flush=True)
    steps = STAGES[family]
    for epoch in range(start,steps+1):
        begin = time.monotonic()
        # Each cycle of 16 epochs exposes all 11,120 frames once.
        g = torch.Generator(device=DEVICE).manual_seed(SEED+(epoch-1)//16)
        ids = torch.randperm(len(x),device=DEVICE,generator=g)[(epoch-1)%16::16]
        torch.manual_seed(5000+epoch)
        model.train(parent)
        model.backbone.encoder.train()
        opt.param_groups[0]["lr"] = lr*(.1+.9*math.cos((epoch-1)/steps*math.pi/2)**2)
        for step, idx in enumerate(ids.split(BATCH)):
            batch, box = x[idx], boxes[idx]
            if (step+epoch)%2:
                batch, box = batch.flip(-1),box.flip(-1)
            flags = make_flags(len(batch),family,banks,step)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                _,_,latent,logits = model.encode(batch)
                y = model.reconstruct(latent,flags)
                error = (y.float()-batch).square()
                importance = 1+F.interpolate(box,size=128,mode="nearest")
                loss = (error*importance).mean()
                if logits is not None:
                    loss = loss + .0002*F.binary_cross_entropy_with_logits(logits,box,pos_weight=box.new_tensor([4.]))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
            opt.step()
        model.eval()
        if parent:
            model.calibrate_v2(cal)
        score,db,ratio = evaluate(model,val,family)
        print(tier,family,epoch,"validation",score,"PSNR",db,"shuffle",ratio,"seconds",round(time.monotonic()-begin,1),flush=True)
        if score < score_best and ratio>1.05:
            score_best = score
            saved = dict(**common,epoch=epoch,validation=score,db=db,ratio=ratio)
            if parent:
                saved["model"] = model.state_dict()
            else:
                saved["sender"] = {k:p.detach().cpu() for k,p in model.named_parameters() if p.requires_grad}
            atomic(saved,path)
        atomic(dict(**common,epoch=epoch,best=score_best,model=model.state_dict(),optimizer=opt.state_dict()),resume)
    best = torch.load(path,map_location="cpu",weights_only=True)
    result = {k:v for k,v in best.items() if k not in ("model","sender")}
    result.update(sha256=digest(path),epochs=steps,source="BrackishMOT training clips",
                  initialization="V1 BrackishMOT parent" if parent else "V2 BrackishMOT parent")
    meta.write_text(json.dumps(result,indent=2))
    resume.unlink()
    print("Selected",tier,family,best["epoch"],flush=True)


def main():
    assert DEVICE=="cuda"
    verify_source()
    check_headline(V1/"current_checkpoints.csv")
    torch.set_num_threads(2)
    (V2/"backbones").mkdir(exist_ok=True)
    config = dict(protocol="V2",seed=SEED,epochs=STAGES,batch=BATCH,training_hash=digest(V2/"training.json"),
                  sources={k:digest(Path(__file__).with_name(k)) for k in ("train_v2.py","codec_v2.py","cache_v2.py")},
                  git=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                  links={s:digest(path) for s,path in MAPS.items()},excluded_records=SITES)
    cfg = V2/"config.json"
    if cfg.exists():
        assert json.loads(cfg.read_text())==config
    else:
        cfg.write_text(json.dumps(config,indent=2))
    data, val, banks = training_set(), validation_set(), fit_masks()
    rows = []
    for tier in ("base","large"):
        for family in STAGES:
            train(tier,family,data,val,banks)
            model,m = read_model(tier,family)
            del model
            if family!="parent":
                path = model_path(tier,family)
                rows.append(dict(protocol="headline",arm=tier+"-"+family,path=path.relative_to(ROOT),
                                 sha256=m["sha256"],parent=model_path(tier,"parent").relative_to(ROOT),
                                 parent_sha256=m["parent_sha256"],best_epoch=m["epoch"],trained_epochs=m["epochs"],seed=SEED))
    with (V2/"current_checkpoints.csv").open("x",newline="") as out:
        writer = csv.DictWriter(out,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
