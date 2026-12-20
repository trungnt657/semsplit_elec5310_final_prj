"""Compare two sender designs with an identical frozen linear receiver within each tier."""
import argparse
import csv
import json
import numpy as np
import torch
from torch.nn import functional as F
from train_routed import Frames, atomic, ROOT, DEVICE, SEED, validate
from common_video import digest, SPLIT_SHA256, ARCHIVE_SHA256, verify_source
from swinjscc import ModelConfig, build_model
from swinjscc.blocks import QuantizedBlockCodec
from swinjscc.packet_order import PacketOrder
from swinjscc.semsplit import SemanticPacketSplitter, SaliencyHead
from unranked_order import shared_order

DEST=ROOT/'results/brackish-linear-pair'


PARENTS = ROOT / 'results/brackish-backbone'
PACKET_ORDER = PacketOrder(tuple(range(1, 9)))


def parent_path(tier):
    return PARENTS / f'{tier}-best.pt'


def verify_parent(path):
    manifest = json.loads(path.with_suffix('.json').read_text())
    if (manifest.get('source') != 'BrackishMOT training clips'
            or manifest.get('initialization') != 'random'
            or manifest.get('sha256') != digest(path)):
        raise ValueError(f'Unverified BrackishMOT backbone: {path}')
    # The original base predates explicit archive and split fields.
    if manifest['sha256'] != '91f23f3676a04aaf66eb23f65101af2de96c1b98f4e7cab75db3026b8ae39fbe':
        if manifest.get('archive_sha256') != ARCHIVE_SHA256 or manifest.get('split_sha256') != SPLIT_SHA256:
            raise ValueError(f'Unverified training split: {path}')
    return manifest


def load_backbone(model, state):
    # Validation saves 256px window masks. Rebuild these buffers at the current
    # resolution, retaining strict key and shape checks on all learned tensors.
    state = state.copy()
    for key, buffer in model.named_buffers(remove_duplicate=False):
        if key.endswith('.attn_mask') and key in state:
            state[key] = buffer
    model.load_state_dict(state, strict=True)


class Sender(torch.nn.Module):
    def __init__(self, tier, semantic, *, fresh=False):
        super().__init__()
        self.semantic = semantic
        self.backbone = build_model(ModelConfig(model_size=tier, image_size=128,
                                                channels=(64,), pass_channel=False), DEVICE)
        self.wire = QuantizedBlockCodec(self.backbone, blocks=8, fragments=1, layout='channel',
                                        bits=2, per_channel=True)
        self.register_buffer('mean', torch.zeros(64, device=DEVICE))
        self.register_buffer('weights', torch.zeros(256, 64, 64, device=DEVICE))
        self.register_buffer('place_values', 1 << torch.arange(8, device=DEVICE))
        self.levels = torch.nn.Parameter(torch.zeros(64, 4, device=DEVICE))
        self.inverse = [PACKET_ORDER.groups.index(j) for j in range(1, 9)]
        self.parent_hash = None
        if not fresh:
            parent = parent_path(tier)
            self.parent_hash = verify_parent(parent)['sha256']
            state = torch.load(parent, map_location='cpu', weights_only=True)
            load_backbone(self, state['model'])
            self.q = {'minimum': self.levels[:, 0].tolist(),
                      'step': (self.levels[:, 1] - self.levels[:, 0]).tolist(),
                      'bits': 2, 'layout': 'channel', 'fragments': 1, 'per_channel': True}
            self.requires_grad_(False)
            self.backbone.encoder.requires_grad_(True)
            self.levels.requires_grad_(semantic)
        if semantic:
            self.sal = SaliencyHead().to(DEVICE)
            self.splitter = SemanticPacketSplitter().to(DEVICE)

    def decode_from_latent(self, z, flags, image_shape):
        flags = flags[:, self.inverse]
        mask = (flags.long() * self.place_values).sum(dim=1)
        known = flags.repeat_interleave(8, dim=1)[:, None, :].bool()
        centered = torch.where(known, z - self.mean, 0.0)
        complete = torch.where(known, z, self.mean + torch.bmm(centered, self.weights[mask]))
        return self.wire._decode(complete, flags, image_shape)

    @torch.no_grad()
    def calibrate(self, batches, *, initialize=False):
        if initialize:
            z = torch.cat([self.wire._encode(x).reshape(-1, 64) for x in batches])
            lo, hi = torch.quantile(z.float(), torch.tensor([.001, .999], device=DEVICE), dim=0)
            step = (hi - lo).clamp_min(1e-5) / 3
            self.levels.copy_(lo[:, None] + step[:, None] * torch.arange(4, device=DEVICE))
        z = torch.cat([self.codes(x)[0].reshape(-1, 64) for x in batches]).double()
        mean = z.mean(0)
        cov = (z - mean).T @ (z - mean) / (len(z) - 1)
        # Observed dimensions pass through unchanged. Solve all conditional means
        # together, with zero rows and columns for unavailable features.
        known = ((self.place_values[None, :] & torch.arange(256, device=DEVICE)[:, None]) != 0)
        known = known.repeat_interleave(8, dim=1)
        ridge = (cov.diag().mean() * .001).clamp_min(1e-8)
        lhs = cov * (known[:, :, None] & known[:, None, :])
        lhs = lhs + torch.diag_embed(torch.where(known, ridge, 1.0))
        rhs = cov * (known[:, :, None] & ~known[:, None, :])
        self.mean.copy_(mean)
        self.weights.copy_(torch.linalg.solve(lhs, rhs))

    def codes(self,x):
        enc=self.backbone.encoder
        height,width=x.shape[-2:]
        enc.update_resolution(height,width)
        h=enc.patch_embed(x)
        for layer in enc.layers:h=layer(h)
        h=enc.norm(h)
        z=enc.head_list(h)
        logits=None
        if self.semantic:
            logits,_,attention=self.sal(h,(height//16,width//16))
            # The splitter defines its tiers in wire order; the linear receiver uses canonical channels.
            order=[i-1 for i in PACKET_ORDER.groups]
            wire=z.reshape(len(x),-1,8,8)[:,:,order].flatten(2)
            wire=self.splitter(h,wire,attention,self.mean)
            z=wire.reshape(len(x),-1,8,8)[:,:,self.inverse].flatten(2)
        ids=(z.unsqueeze(-1)-self.levels).abs().argmin(-1)
        hard=self.levels[torch.arange(64,device=DEVICE),ids]
        return hard+(z-z.detach()),ids,logits

    def encode_wire(self,x):
        _,ids,_=self.codes(x)
        groups=ids.reshape(len(x),-1,8,8).transpose(1,2).reshape(len(x),8,-1)
        return PACKET_ORDER.transmit(self.wire._pack(groups,2))

    def decode_wire(self,p,flags):
        assert p.shape[1]==8 and p.shape[2] in (128,512) and p.dtype==torch.uint8
        tokens=p.shape[2]//2
        side=128 if tokens==64 else 256
        ids=self.wire._unpack(p[:,self.inverse],2).long().reshape(len(p),8,tokens,8).transpose(1,2).reshape(len(p),tokens,64)
        z=self.levels[torch.arange(64,device=DEVICE),ids]
        return self.decode_from_latent(z,flags,(len(p),3,side,side))


def trained(m):
    return {k:p.detach().cpu() for k,p in m.named_parameters() if p.requires_grad}


@torch.no_grad()
def restore(m, checkpoint):
    if not m.parent_hash or checkpoint.get('parent_sha256') != m.parent_hash:
        raise ValueError('Sender does not match the verified BrackishMOT backbone')
    weights = checkpoint['sender']
    if set(weights) != {k for k, p in m.named_parameters() if p.requires_grad}:
        raise ValueError('Sender parameters do not match this arm')
    for k,p in m.named_parameters():
        if p.requires_grad:p.copy_(weights[k])


@torch.no_grad()
def validate_unranked(model,val):
    model.eval()
    errors = {k: [] for k in (1,4,8)}
    for i,clip in enumerate(val.seqs):
        frames = np.linspace(1,clip['length']-1,4,dtype=int)+1
        for start in (0,2):
            ids = frames[start:start+2]
            x,_ = val.batch([(i,int(f),False) for f in ids])
            payload = model.encode_wire(x)
            positions = np.stack([np.argsort(shared_order(clip['seq'],int(f))) for f in ids])
            for k in errors:
                flags = torch.tensor(positions<k,device=DEVICE).float()
                decoded = model.decode_wire(payload,flags)
                errors[k].extend((decoded-x).square().mean((1,2,3)).tolist())
    mse = np.array([np.mean(values) for values in errors.values()])
    return float(mse@[.5,.25,.25]),(-10*np.log10(mse)).tolist(),errors


def fit(tier,arm,*,priority_erasures=None,max_epochs=None):
    tag=tier+'-'+arm
    final=DEST/(tag+'-result.json')
    if final.exists():
        meta = json.loads(final.read_text())
        if meta['parent_sha256'] != verify_parent(parent_path(tier))['sha256'] or meta['checkpoint'] != digest(DEST/(tag+'-best.pt')):
            raise ValueError(f'Checkpoint provenance mismatch for {tag}')
        return
    torch.manual_seed(SEED)
    m=Sender(tier,arm=='semantic')
    unranked=arm=='unranked'
    dev,val=Frames('training'),Frames('validation')
    x,_=dev.batch([(0,1,False),(1,1,False)])
    m.eval()
    with torch.no_grad():
        p=m.encode_wire(x)
        z=m.codes(x)[0]
        for k in (0,1,4,8):
            f=(torch.arange(8,device=DEVICE)<k).expand(len(x),-1).float()
            torch.testing.assert_close(m.decode_wire(p,f),m.decode_from_latent(z,f,x.shape))
    print('initial Priority wire parity verified',tag,flush=True)
    opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=2.5e-5)
    bestpath=DEST/(tag+'-best.pt');resume=DEST/(tag+'-resume.pt')
    epoch=0;best=float('inf');anchor=best;stale=0
    if resume.exists():
        s=torch.load(resume,map_location=DEVICE,weights_only=False)
        if s['parent_sha256'] != m.parent_hash:
            raise ValueError(f'Parent checkpoint changed for {tag}')
        restore(m,s);opt.load_state_dict(s['optimizer'])
        epoch,best,anchor,stale=s['progress'];del s
    while stale < 8 and (max_epochs is None or epoch < max_epochs):
        epoch+=1
        torch.manual_seed(SEED+epoch)
        rng=np.random.default_rng(1000+epoch)
        order_rng=np.random.default_rng(2000+epoch)
        items=dev.schedule(epoch)
        m.eval();m.backbone.encoder.train()
        for j in range(0,len(items),2):
            x,box=dev.batch(items[j:j+2])
            if j % 8:
                x, box = F.avg_pool2d(x, 2), F.avg_pool2d(box, 2)
            z,_,logits=m.codes(x)
            if priority_erasures is None:
                k=rng.choice([1,2,4,8,0],size=len(x),p=[.30,.10,.20,.25,.15])
                mask=np.arange(8)<k[:,None]
                for n in np.flatnonzero(k==0):
                    mask[n]=rng.random(8)<.65;mask[n,rng.integers(8)]=True
            else:
                clean = rng.random(len(x)) < .25
                mask = (rng.random((len(x),8)) >= priority_erasures) | clean[:,None]
            if unranked:
                mask=np.stack([order_rng.permutation(row) for row in mask])
            flags=torch.tensor(mask,device=DEVICE).float()
            y=m.decode_from_latent(z,flags,x.shape)
            loss=(y-x).square().mean()
            if logits is not None:loss=loss+.005*F.binary_cross_entropy_with_logits(logits,box)
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step()
        score,db,_=(validate_unranked if unranked else validate)(m,val)
        if score<best:
            best=score
            atomic(dict(sender=trained(m),parent_sha256=m.parent_hash,epoch=epoch),bestpath)
        if score<anchor*.998:
            anchor=score;stale=0
        else:stale+=1
        print(tag,'epoch',epoch,'validation',score,db,'patience',stale,flush=True)
        atomic(dict(sender=trained(m),optimizer=opt.state_dict(),parent_sha256=m.parent_hash,progress=(epoch,best,anchor,stale)),resume)
    ck=torch.load(bestpath,map_location=DEVICE,weights_only=False);restore(m,ck);m.eval()
    test=Frames('test')
    with torch.no_grad(),(DEST/(tag+'-test.csv')).open('w') as stream:
        w=csv.writer(stream);w.writerow(['sequence','frame','packets','mse'])
        for i,s in enumerate(test.seqs):
            for fid in np.linspace(1,s['length']-1,4,dtype=int)+1:
                x,_=test.batch([(i,int(fid),False)])
                p=m.encode_wire(x)
                for k in range(1,9):
                    positions=np.argsort(shared_order(s['seq'],int(fid))) if unranked else np.arange(8)
                    f=torch.tensor(positions<k,device=DEVICE)[None].float()
                    w.writerow([s['seq'],fid,k,float((m.decode_wire(p,f)-x).square().mean())])
    final.write_text(json.dumps(dict(epoch=epoch,best_epoch=ck['epoch'],best_validation=best,checkpoint=digest(bestpath),parent_sha256=m.parent_hash,termination='validation plateau' if stale>=8 else 'epoch limit',seed=SEED,unranked_training=unranked,priority_erasures=None if priority_erasures is None else list(priority_erasures)),indent=2))
    resume.unlink()


def fit_backbone(tier, epochs):
    path = parent_path(tier)
    manifest = path.with_suffix('.json')
    if manifest.exists():
        row = verify_parent(path)
        if row['epochs'] != epochs:
            raise ValueError(f'Backbone budget or checkpoint changed for {tier}')
        return
    torch.manual_seed(SEED)
    model = Sender(tier, False, fresh=True)
    model.levels.requires_grad_(False)
    dev, val = Frames('training'), Frames('validation')
    calibration = dev.schedule(0)[:64]
    batches = [dev.batch(calibration[i:i+2])[0] for i in range(0, len(calibration), 2)]
    model.eval()
    model.calibrate(batches, initialize=True)
    opt = torch.optim.AdamW(model.backbone.parameters(), lr=1e-4)
    best, best_epoch, start = float('inf'), 0, 0
    resume = PARENTS / f'{tier}-resume.pt'
    if resume.exists():
        saved = torch.load(resume, map_location=DEVICE, weights_only=True)
        if saved.get('split_sha256') != SPLIT_SHA256 or saved.get('archive_sha256') != ARCHIVE_SHA256:
            raise ValueError('Unverified backbone resume data')
        load_backbone(model, saved['model'])
        opt.load_state_dict(saved['optimizer'])
        best, best_epoch, start = saved['best'], saved['best_epoch'], saved['epoch']
        del saved
    for epoch in range(start + 1, epochs + 1):
        torch.manual_seed(SEED + epoch)
        rng = np.random.default_rng(SEED + epoch)
        model.train()
        items = dev.schedule(epoch)
        for i in range(0, len(items), 2):
            x, _ = dev.batch(items[i:i+2])
            count = rng.choice([1, 2, 4, 8], len(x), p=[.25, .15, .25, .35])
            mask = rng.random((len(x), 8)).argsort(axis=1) < count[:, None]
            # Train at the waveform benchmark resolution and retain native support.
            if i % 8:
                x = F.avg_pool2d(x, 2)
            z, _, _ = model.codes(x)
            y = model.decode_from_latent(z, torch.from_numpy(mask).to(x), x.shape)
            opt.zero_grad(set_to_none=True)
            (y - x).square().mean().backward()
            torch.nn.utils.clip_grad_norm_(model.backbone.parameters(), 1., error_if_nonfinite=True)
            opt.step()
        model.eval()
        model.calibrate(batches)
        score, db, _ = validate_unranked(model, val)
        if score < best:
            best, best_epoch = score, epoch
            atomic(dict(model=model.state_dict(), epoch=epoch), path)
        atomic(dict(model=model.state_dict(), optimizer=opt.state_dict(), best=best,
                    split_sha256=SPLIT_SHA256, archive_sha256=ARCHIVE_SHA256,
                    best_epoch=best_epoch, epoch=epoch), resume)
        print('backbone', tier, 'epoch', epoch, 'validation', score, db, flush=True)
    manifest.write_text(json.dumps(dict(sha256=digest(path), source='BrackishMOT training clips',
                                        initialization='random', archive_sha256=ARCHIVE_SHA256,
                                        split_sha256=SPLIT_SHA256, seed=SEED, epochs=epochs,
                                        best_epoch=best_epoch, best_validation=best), indent=2))
    resume.unlink()


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backbone-epochs', type=int, default=3)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--tier', choices=('base', 'large'))
    args = parser.parse_args()
    if min(args.backbone_epochs, args.epochs) < 1:
        parser.error('training budgets must be positive')
    if DEVICE != 'cuda':
        raise RuntimeError('GPU required for training')
    torch.set_num_threads(2)
    verify_source()
    PARENTS.mkdir(exist_ok=True)
    for tier in ((args.tier,) if args.tier else ('base', 'large')):
        fit_backbone(tier, args.backbone_epochs)
        for root, arms, erasures in (
            ('brackish-linear-pair', ('priority', 'semantic'), None),
            ('unranked-controls/main-checkpoints', ('unranked',), None),
            ('headline-priority-erasure/training', ('semantic',), [i * .05 for i in range(8)]),
            ('unranked-controls/protected-checkpoints', ('unranked',), [i * .05 for i in range(8)]),
        ):
            DEST = ROOT / 'results' / root
            DEST.mkdir(parents=True, exist_ok=True)
            for arm in arms:
                fit(tier, arm, priority_erasures=erasures, max_epochs=args.epochs)
