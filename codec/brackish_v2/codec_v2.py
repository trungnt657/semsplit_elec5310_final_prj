"""Feedback-free 128-byte descriptions with in-band adaptive quantizers."""
import torch
import torch.nn.functional as F

from train_linear_pair import Sender, DEVICE


def pack(header, codes):
    """8 bytes of ranges, then 64 tokens of Y4 U2 V2 H2 V2 D2 and one region bit."""
    if codes.shape[1:] != (64, 8, 7) or header.shape != (len(codes), 8):
        raise ValueError("Unexpected code geometry")
    c = codes.long().transpose(1, 2)
    shifts = c.new_tensor([0,4,6,8,10,12,14])
    words = (c << shifts).sum(-1)
    bits = (words[...,None] >> torch.arange(15,device=c.device)) & 1
    payload = (bits.reshape(len(c),8,120,8) << torch.arange(8,device=c.device)).sum(-1)
    return torch.cat((header[:,None,:].expand(-1,8,-1), payload),-1).byte()


def unpack(packets, flags):
    """Only accepted packets may supply the common header or codes."""
    if packets.dtype != torch.uint8 or packets.shape[1:] != (8,128) or flags.shape != packets.shape[:2]:
        raise ValueError("Expected eight 128-byte packets and their receipt flags")
    valid = flags.bool()
    clean = torch.where(valid[:,:,None],packets,0)
    header = clean[torch.arange(len(clean),device=clean.device),valid.long().argmax(1),:8]
    bits = (clean[:,:,8:,None].long() >> torch.arange(8,device=clean.device)) & 1
    words = (bits.reshape(len(clean),8,64,15) << torch.arange(15,device=clean.device)).sum(-1)
    codes = (words[...,None] >> words.new_tensor([0,4,6,8,10,12,14])) & words.new_tensor([15,3,3,3,3,3,1])
    return header, codes.transpose(1,2)


def patch_stats(x):
    # Each token covers 2 x 2 cells of 8 x 8 pixels.
    cells = F.pixel_unshuffle(F.avg_pool2d(x,8),2).flatten(2).transpose(1,2).reshape(len(x),64,3,4)
    r,g,b = cells.unbind(2)
    y = (r+2*g+b)/4
    base = torch.stack([y.mean(-1), (r-g).mean(-1)+.5, (b-g).mean(-1)+.5],-1)
    transform = x.new_tensor([[-1,1,-1,1],[-1,-1,1,1],[1,-1,-1,1]])
    return base, (y @ transform.T)/4


@torch.no_grad()
def make_book(base, detail, previous=None, importance=None):
    """Minimize weighted patch error over current and reusable quantizer ranges."""
    low, high = base.amin(1), base.amax(1)
    amplitude = detail.abs().amax(2)
    small = amplitude.mean(1).clamp(.003,.12)
    large = amplitude.amax(1).clamp(.01,.24)
    ranges = []
    mid = (low+high)/2
    for shrink, fine, coarse in ((1.,1.,1.),(.97,.7,.7),(1.,1.3,.8),(.9,.5,.5)):
        radius = (high-low)*shrink/2+.003
        scales = torch.stack([fine*small,coarse*large],1)*4
        ranges.append(torch.cat((mid-radius,mid+radius,scales),1))
    if previous is not None:
        prev = previous.float()/255
        ranges.extend([prev, .5*(prev+ranges[0])])
    candidates = (torch.stack(ranges,1).clamp(0,1)*255).round()/255
    lo,hi = candidates[:,:,None,:3],candidates[:,:,None,3:6]
    bins = base.new_tensor([15.,3.,3.])
    delta = (hi-lo).clamp_min(1/255)/bins
    # Evaluate three representative offsets, mixing standalone and combined decoding.
    phase = base.new_tensor([0.,-.375,.375])[:,None,None,None,None]
    idx = ((base[:,None]-lo)/delta-phase).round().clamp_min(0).minimum(bins)
    color = lo + delta*(idx+phase)
    error = .5*(color-base[:,None]).square().mean(0) + .5*(color.mean(0)-base[:,None]).square()
    scales = candidates[:,:,None,6:8,None].clamp_min(1/255)/4
    target = detail[:,None,:,None,:]
    levels = ((target/scales+1)*1.5).round().clamp(0,3)/1.5-1
    dist = (levels*scales-target).square().sum(-1).amin(-1)
    w = 1 if importance is None else 1+2*importance[:,None]
    score = (w*((error*base.new_tensor([1.,.25,.25])).sum(-1)+dist)).mean(-1)
    chosen = candidates[torch.arange(len(base),device=base.device),score.argmin(1)]
    return (chosen*255).round().byte()


class CodecV2(Sender):
    def __init__(self, tier, semantic):
        super().__init__(tier, semantic, fresh=True)
        self.levels.requires_grad_(False)
        # Three two-bit detail quantizers per group, initialized by a shared four-level grid.
        self.detail_levels = torch.nn.Parameter(torch.linspace(-1,1,4,device=DEVICE).repeat(8,3,1))
        self.register_buffer("offsets",torch.tensor([0,4,2,6,1,5,3,7],device=DEVICE).float()/8-.4375)

    def features(self,x):
        enc = self.backbone.encoder
        h = enc.patch_embed(x)
        for layer in enc.layers:
            h = layer(h)
        h = enc.norm(h)
        z = enc.head_list(h)
        logits = None
        if self.semantic:
            logits,_,attention = self.sal(h,(8,8))
            z = self.splitter(h,z,attention,self.mean)
        return z.reshape(len(x),64,8,8).float(), logits

    def grids(self,book):
        lo,hi = book[:,:3].float()/255,book[:,3:6].float()/255
        step = (hi-lo).clamp_min(1/255)/lo.new_tensor([15.,3.,3.])
        return lo[:,None,None,:],step[:,None,None,:],self.offsets[None,None,:,None]

    def expand(self,book,codes):
        lo,step,off = self.grids(book)
        color = lo + (codes[...,:3].float()+off)*step
        region = codes[...,6:7].float()
        scale = (book[:,None,None,6:7].float()*(1-region)+book[:,None,None,7:8].float()*region)/1020
        levels = self.detail_levels[None,None].expand(*codes.shape[:3],3,4)
        residual = levels.gather(-1,codes[...,3:6,None].long()).squeeze(-1)
        detail = (residual + off*2/3)*scale
        return torch.cat((color,detail,region,scale),-1)

    def encode(self,x,previous=None,fixed=None):
        base, detail = patch_stats(x)
        z,logits = self.features(x)
        importance = None if logits is None else logits.float().flatten(1).sigmoid()
        book = make_book(base,detail,previous,importance) if fixed is None else fixed.expand(len(x),-1)
        lo,step,off = self.grids(book)
        # A bounded learned displacement can change a quantizer decision by at most half a bin.
        color = base[:,:,None,:] + .45*step*z[...,:3].tanh()
        color_ids = ((color-lo)/step-off).round().clamp_min(0).minimum(x.new_tensor([15.,3.,3.]))
        # One bit per token chooses the lower-error of two detail codebooks.
        choices = book[:,None,None,6:8,None].float().clamp_min(1)/1020
        actual = detail[:,:,None,None,:]
        value = actual + .32*choices*z[...,None,3:6].tanh()
        grid = self.detail_levels[None,None,:,None,:,:]
        err = ((value/choices-off[...,None]*2/3)[...,None]-grid).abs()
        both = err.argmin(-1)
        quant = grid.expand_as(err).gather(-1,both[...,None]).squeeze(-1)
        distortion = ((quant+off[...,None]*2/3)*choices-actual).square().sum(-1)
        region = distortion.argmin(-1,keepdim=True)
        select = region[...,None].expand(-1,-1,-1,1,3)
        idx = both.gather(3,select).squeeze(3)
        value = value.gather(3,select).squeeze(3)
        codes = torch.cat((color_ids,idx,region),-1).long()
        hard = self.expand(book,codes)
        soft = torch.cat((color,value),-1)
        latent = torch.cat((hard[...,:6]+(soft-soft.detach()), hard[...,6:]),-1)
        return book, codes, latent, logits

    def encode_wire(self,x,previous=None,fixed=None):
        book, codes, _, _ = self.encode(x,previous,fixed)
        return pack(book,codes)

    @torch.no_grad()
    def calibrate_v2(self,x):
        latent = torch.cat([self.encode(batch)[2].reshape(-1,64) for batch in x.split(16)]).double()
        mean = latent.mean(0)
        cov = (latent-mean).T @ (latent-mean)/(len(latent)-1)
        known = ((torch.arange(256,device=x.device)[:,None] & self.place_values)!=0).repeat_interleave(8,1)
        lhs = cov*(known[:,:,None] & known[:,None,:])
        ridge = (cov.diag().mean()*.0001).clamp_min(1e-8)
        lhs = lhs + torch.diag_embed(torch.where(known,ridge,1.))
        self.weights.copy_(torch.linalg.solve(lhs,cov*(known[:,:,None] & ~known[:,None,:])))
        self.mean.copy_(mean)

    def reconstruct(self,latent,flags):
        valid = flags[:,None,:,None].float()
        features = (latent*valid).sum(2)/valid.sum(2).clamp_min(1.)
        y,u,v,h,t,d,_,_ = features.unbind(-1)
        u,v = u-.5,v-.5
        g = y-(u+v)/4
        rgb = torch.stack([g+u,g,g+v],2)
        luma = torch.stack([-h-t+d,h-t-d,-h+t-d,h+t+d],-1)
        cells = (rgb[...,None]+luma[:,:,None,:]).flatten(2).transpose(1,2).reshape(len(flags),12,8,8)
        coarse = F.interpolate(F.pixel_shuffle(cells,2),size=128,mode="bicubic",align_corners=False)
        known = flags.repeat_interleave(8,dim=1)[:,None,:].bool()
        flat = latent.flatten(2)
        index = (flags.long()*self.place_values).sum(1)
        centered = torch.where(known,flat-self.mean,0.)
        completed = torch.where(known,flat,self.mean+torch.bmm(centered,self.weights[index]))
        delta = self.backbone.decoder(completed,0,self.backbone.model).float()
        image = (coarse+.05*delta.tanh()).clamp(0,1)
        return torch.where(flags.any(1)[:,None,None,None],image,.5)

    def decode_wire(self,p,flags):
        book,codes = unpack(p,flags)
        return self.reconstruct(self.expand(book,codes),flags)
