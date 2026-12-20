"""Train from random initialization on real development clips and validate through packet bytes."""
from common_video import ARCHIVE, ROOT, OUT, seqs, digest, verify_source
from routed_codec import RoutedCodec, SpatialGainCodec
from swinjscc.semsplit import positive_spatial_gain
import os, hashlib
from PIL import Image
from io import BytesIO
from zipfile import ZipFile
import torch
from torch.nn import functional as F
import numpy as np
import json
import csv
import sys
import subprocess
from pathlib import Path

GAIN=os.environ.get('BRACKISH_SPATIAL_GAIN')=='1'
DEST=ROOT/'results'/('brackish-spatial-gain' if GAIN else 'brackish-scratch')
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
SEED=42
EPOCHS=150 if GAIN else 30
BATCH=2


class Frames:
    def __init__(self,role):
        self.seqs=seqs(role)
        verify_source()
        self.zip=ZipFile(ARCHIVE)
        self.boxes={}
        for s in self.seqs:
            boxes={}
            for line in self.zip.read(s['member']+'/gt/gt.txt').decode().splitlines():
                fid,_,x,y,w,h,valid,*_=map(float,line.split(','))
                if valid:boxes.setdefault(int(fid),[]).append((x-1-420,y-1,w,h))
            self.boxes[s['seq']]=boxes

    def batch(self,items):
        images=[]; masks=[]
        for i,fid,flip in items:
            s=self.seqs[i]
            raw=self.zip.read(f"{s['member']}/img1/{fid:06}.jpg")
            im=Image.open(BytesIO(raw)).convert('RGB').crop((420,0,1500,1080)).resize((256,256),Image.Resampling.BOX)
            pixels=np.asarray(im)
            mask=np.zeros((256,256),np.float32)
            for x,y,w,h in self.boxes[s['seq']].get(fid,[]):
                a,b=np.maximum(0,np.floor(np.array([x,y])*256/1080)).astype(int)
                c,d=np.maximum(0,np.ceil(np.array([x+w,y+h])*256/1080)).astype(int)
                mask[b:d,a:c]=1
            images.append(pixels[:,::-1] if flip else pixels)
            masks.append(mask[:,::-1] if flip else mask)
        x=torch.from_numpy(np.stack(images)).to(DEVICE).permute(0,3,1,2).float()/255
        target=torch.from_numpy(np.stack(masks)).to(DEVICE)[:,None]
        return x,F.avg_pool2d(target,16)

    def schedule(self,epoch):
        rng=np.random.default_rng(SEED+epoch)
        items=[]
        for i,s in enumerate(self.seqs):
            edges=np.linspace(0,s['length'],33 if GAIN else 9,dtype=int)
            for a,b in zip(edges,edges[1:]):
                items.append((i,int(rng.integers(a+1,b+1)),bool(rng.integers(2))))
        rng.shuffle(items)
        return items


def atomic(state,path):
    tmp=path.with_suffix('.tmp')
    torch.save(state,tmp)
    tmp.replace(path)


@torch.no_grad()
def validate(model,val):
    model.eval()
    rows=[]
    for i,s in enumerate(val.seqs):
        items=[(i,int(f),False) for f in np.linspace(1,s['length']-1,4,dtype=int)+1]
        for start in (0,2):
            x,_=val.batch(items[start:start+2])
            payload=model.encode_wire(x)
            for k in (1,4,8):
                mask=(torch.arange(8,device=DEVICE)<k).float().expand(len(x),-1)
                out=model.decode_wire(payload,mask)
                for item,error in zip(items[start:start+2],(out-x).square().mean((1,2,3)).tolist()):
                    rows.append((s['seq'],item[1],k,error))
    mse=np.array([np.mean([r[-1] for r in rows if r[2]==k]) for k in (1,4,8)])
    return float(mse@[.5,.25,.25]),(-10*np.log10(mse)).tolist(),rows


@torch.no_grad()
def verify_content(model,val,epoch):
    model.eval()
    payloads=set()
    routes=set()
    matched=shuffled=0.
    for group in range(0,12,2):
        for sample in range(4):
            items=[(i,int(np.linspace(1,val.seqs[i]['length']-1,4,dtype=int)[sample])+1,False)
                   for i in (group,group+1)]
            x,_=val.batch(items)
            p=model.encode_wire(x)
            mask=torch.ones((2,8),device=DEVICE)
            for raw in p.cpu().numpy():
                payloads.add(hashlib.sha256(raw.tobytes()).digest())
                routes.add((raw[0,::2]&2).tobytes())
            matched+=(model.decode_wire(p,mask)-x).square().mean().item()
            shuffled+=(model.decode_wire(p.flip(0),mask)-x).square().mean().item()
    print('validation payload audit',epoch,len(payloads),len(routes),matched/24,shuffled/24,flush=True)
    if not (matched<shuffled and len(payloads)>1):
        raise RuntimeError('payload gate failed')
    model.train()


def fit(arm):
    torch.manual_seed(SEED)
    model=(SpatialGainCodec if GAIN else RoutedCodec)(arm,DEVICE)
    train=Frames('training');val=Frames('validation')
    items=train.schedule(0)
    model.eval()
    with torch.no_grad():
        zs=[]
        for i in range(0,32,BATCH):
            x,_=train.batch(items[i:i+BATCH])
            zs.append(model.encode_intermediate(x)[0])
        model.calibrate(torch.cat(zs))
        z,_,_,_=model.quantize(x)
        p=model.encode_wire(x)
        assert p.shape==(BATCH,8,512)
        for bits in ([1]*8,[0]*8,[1,0,1,0,0,1,0,1]):
            mask=torch.tensor(bits,device=DEVICE).float().expand(BATCH,-1)
            a=model.decode_from_latent(z,mask,x.shape)
            corrupt=torch.where(mask[:,:,None].bool(),p,255-p)
            torch.testing.assert_close(model.decode_wire(corrupt,mask),a,rtol=2e-5,atol=2e-6)
        # Explicitly exercise opposite route bits on the same token's groups.
        if arm=='routed':
            original=model.levels[1].clone()
            model.levels[1].add_(.3)
            v,_,_,_=model.quantize(x)
            torch.testing.assert_close(model.decode_wire(model.encode_wire(x),mask),model.decode_from_latent(v,mask,x.shape))
            model.levels[1].copy_(original)
    print('wire checks passed',arm,flush=True)
    path=DEST/f'{arm}-resume.pt';best=float('inf');begin=0
    opt=torch.optim.AdamW(model.parameters(),lr=1e-4)
    if path.exists():
        ck=torch.load(path,map_location=DEVICE,weights_only=False)
        model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer'])
        best=ck['best'];begin=ck['epoch'];del ck
    for epoch in range(begin+1,EPOCHS+1):
        torch.manual_seed(SEED+epoch)
        rng=np.random.default_rng(1000+epoch)
        items=train.schedule(epoch)
        model.train()
        for j in range(0,len(items),BATCH):
            x,box=train.batch(items[j:j+BATCH])
            z,_,route,logits=model.quantize(x)
            ks=rng.choice([1,2,4,8,0],size=BATCH,p=[.30,.10,.20,.25,.15])
            mask=np.arange(8)[None,:]<ks[:,None]
            for n in np.where(ks==0)[0]:
                mask[n]=rng.random(8)<.65
                mask[n,rng.integers(8)]=True
            flags=torch.tensor(mask,device=DEVICE).float()
            pred=model.decode_from_latent(z,flags,x.shape)
            rgb=(pred-x).square().mean()
            loss=rgb+.005*F.binary_cross_entropy_with_logits(logits,box,pos_weight=torch.tensor(4.,device=DEVICE))
            if GAIN:
                # Apply the existing spatial gain statistic to a sampled accepted
                # packet, with the local decoder held deterministic for both masks.
                with torch.no_grad():
                    model.eval()
                    before=flags.clone()
                    for n in range(len(x)):
                        pos=int(rng.choice(np.flatnonzero(mask[n])))
                        before[n,pos]=0
                    prior=model.decode_from_latent(z,before,x.shape)
                    post=model.decode_from_latent(z,flags,x.shape)
                    gain=positive_spatial_gain((prior-x).square().mean(1,keepdim=True),
                                               (post-x).square().mean(1,keepdim=True))
                    importance=F.avg_pool2d(gain,16)
                    importance=(importance/importance.mean((2,3),keepdim=True).clamp_min(1e-6)).clamp(max=3)
                    weight=1+importance*(.5+logits.detach().sigmoid())
                    model.train()
                loss=loss+.35*(F.avg_pool2d((pred-x).square().mean(1,keepdim=True),16)*weight).mean()/weight.mean()
                loss=loss+.002*F.binary_cross_entropy_with_logits(logits,(importance/3+box).clamp(max=1))
            opt.zero_grad();loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            if GAIN and j==BATCH*40:
                verify_content(model,val,epoch)
            if j%(BATCH*40)==0:print(arm,epoch,j//BATCH+1,'rgb',rgb.item(),'fg',route.float().mean().item(),flush=True)
        score,db,rows=validate(model,val)
        if score<best:
            best=score
            atomic(dict(model=model.state_dict(),arm=arm,epoch=epoch,score=score),DEST/f'{arm}-best.pt')
            with (DEST/f'{arm}-best-validation.csv').open('w') as stream:
                writer=csv.writer(stream);writer.writerow(['sequence','frame','prefix','mse']);writer.writerows(rows)
        atomic(dict(model=model.state_dict(),optimizer=opt.state_dict(),epoch=epoch,best=best),path)
        print('validation',arm,epoch,score,db,flush=True)
    if GAIN:
        (DEST/f"{arm}-150.complete").touch()
    path.unlink()


if __name__=='__main__':
    if DEVICE!='cuda':raise RuntimeError('GPU required for training')
    assert digest(ARCHIVE)==json.loads((OUT/'splits.json').read_text())['archive_sha256']
    torch.set_num_threads(2)
    # The already running shell starts "single" after its legacy 30-epoch arm.
    # Finish routed first, then return to that shell's original control order.
    if GAIN and sys.argv[1] in ('routed','single') and not (DEST/'routed-150.complete').exists():
        resume=DEST/'routed-resume.pt'
        retained=DEST/'routed-continuation.pt'
        if not resume.exists() and retained.exists():
            retained.replace(resume)
        if sys.argv[1]=='single':
            if not resume.exists():
                raise RuntimeError('Expected retained routed optimizer state before continuation')
            import contextlib
            with (DEST/'routed.log').open('a',buffering=1) as stream, contextlib.redirect_stdout(stream):
                print('Continuing routed to 150 epochs with optimizer state',flush=True)
                fit('routed')
    if not (GAIN and (DEST/f'{sys.argv[1]}-150.complete').exists()):
        fit(sys.argv[1])
