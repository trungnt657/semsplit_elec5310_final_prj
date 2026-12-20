"""Native 256-pixel SemSplit with independently decodable in-band codebook selection."""
import torch
from torch import nn
from swinjscc.semsplit import SemSplitBlockCodec


class RoutedCodec(SemSplitBlockCodec):
    def __init__(self, arm, device):
        super().__init__(model_size='large', image_size=256, device=device)
        self.arm = arm
        self.levels = nn.Parameter(torch.zeros(2, 64, 4, device=device), requires_grad=arm != 'affine')
        self.set_quantizer(dict(minimum=[-1.5]*64, step=[1.]*64))

    @torch.no_grad()
    def calibrate(self, z):
        lo, hi = torch.quantile(z.reshape(-1,64), torch.tensor([.01,.99],device=z.device),dim=0)
        centers = lo[:,None] + (hi-lo).clamp_min(.001)[:,None]*torch.arange(4,device=z.device)/3
        self.levels.copy_(centers.expand_as(self.levels))

    def quantize(self, image):
        z, logits, _, attention, _ = self.encode_intermediate(image)
        # An absolute threshold can starve one codebook on sparse-object clips.
        foreground = attention.topk(attention.shape[1]//8, dim=1).indices
        route = torch.zeros_like(attention,dtype=torch.long).scatter_(1,foreground,1)
        bank = route if self.arm == 'routed' else torch.zeros_like(route)
        channel = torch.arange(64,device=z.device)
        levels = self.levels[bank,channel]
        delta = (levels-z.unsqueeze(-1)).abs()
        if self.arm != 'affine':
            # One bit in each token/group carries its route. The first channel
            # uses only the two outer reconstruction values.
            delta = delta.clone()
            delta[:,:,::8,1:3] = float('inf')
        idx = delta.argmin(-1)
        hard = levels.gather(-1,idx.unsqueeze(-1)).squeeze(-1)
        quantized = hard + (z-z.detach())
        return quantized, idx, route, logits

    def encode_wire(self, image):
        _, ids, route, _ = self.quantize(image)
        codes = ids.reshape(len(image),256,8,8).transpose(1,2).contiguous()
        if self.arm != 'affine':
            codes[:,:,:,0] = (codes[:,:,:,0]==3).long() + 2*route.transpose(1,2)
        return self.wire_adapter._pack(codes.flatten(2),2)

    def decode_wire(self, payload, mask):
        if payload.dtype != torch.uint8 or payload.shape[1:] != (8,512):
            raise ValueError('expected eight 512-byte payloads')
        codes = self.wire_adapter._unpack(payload,2).long().reshape(-1,8,256,8).transpose(1,2).contiguous()
        bank = (codes[:,:,:,0]//2).repeat_interleave(8,-1)
        if self.arm != 'affine':
            codes[:,:,:,0] = (codes[:,:,:,0]%2)*3
        if self.arm != 'routed':
            bank = torch.zeros_like(bank)
        z = self.levels[bank,torch.arange(64,device=payload.device),codes.flatten(2)]
        return self.decode_from_latent(z,mask,(len(z),3,256,256))


class SpatialGainCodec(RoutedCodec):
    """Transmit coarse patch color and learn residuals under the same packet budget."""
    def encode_intermediate(self, images, *args, **kwargs):
        z, logits, sal, attention, h = super().encode_intermediate(images, *args, **kwargs)
        color = torch.nn.functional.avg_pool2d(images,16).flatten(2).transpose(1,2)
        groups = z.reshape(len(z),256,8,8)
        # Offsets 1:4 carry RGB in every packet. Offset 0 carries the route bit.
        base = color.unsqueeze(2) + .08*groups[...,1:4].tanh()
        groups = torch.cat((groups[...,:1],base,groups[...,4:]),-1)
        return groups.flatten(2),logits,sal,attention,h

    def decode_from_latent(self, z, mask, image_shape):
        groups = z.reshape(len(z),256,8,8)
        observed = mask[:,None,:,None]
        color = (groups[...,1:4]*observed).sum(2)/observed.sum(2).clamp_min(1)
        color = color.transpose(1,2).reshape(len(z),3,16,16)
        base = torch.nn.functional.interpolate(color,size=(256,256),mode='bilinear',align_corners=False)
        refined = self.refiner(z,mask)
        self.backbone.decoder.update_resolution(16,16)
        residual = self.backbone.decoder(refined,0,self.backbone.model)
        pred = (base + .1*residual.tanh()).clamp(0,1)
        return torch.where(mask.any(1)[:,None,None,None],pred,.5)
