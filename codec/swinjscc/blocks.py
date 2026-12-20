"""Separate Stage-2 quantized/mask adapter around the complete fixed-rate codec.

This changes the original continuous-symbol channel. A frozen training-only
affine quantizer maps the entire latent to eight equal uint8 blocks of four
fragments each; fragment f of block b is bytes [256f, 256f+256) of that block,
exactly as the packet transport sends it. No latent values are omitted.

Layouts assign latent elements to (block, fragment) units:
  stripe    contiguous raster tokens (original; a lost unit blanks an image band)
  channel   block b = channel group b over every token; fragment = 2x2 token phase
  polyphase block b = (row%2, col%4) token coset;     fragment = coarser token phase
With fragments=1 (one packet per block, the paper's format) the channel layout
puts channel group b of every token in block b.
Interleaved layouts make every received unit cover the whole image, so a lost
unit lowers detail everywhere instead of erasing a region.

Quantizer: `bits` in {2, 4, 8} per latent value, packed 8/bits values per byte.
Payload bytes = tokens*C*bits/8, so C=16 at 8 bits and C=32 at 4 bits both give
1 KB at 128x128. A per-channel quantizer stores one
affine range per latent channel (fixed at both ends, never transmitted).
"""
from functools import lru_cache

import torch
from torch import nn

LAYOUTS = ("stripe", "channel", "polyphase")
MASK_POLICIES = ("legacy", "base-first", "ordered", "replay")
BITS = (2, 4, 8)


def replay_packet_partners(distribution):
    """Pair packets to minimize joint loss of adjacent tokens, on design masks only."""
    p = torch.as_tensor(distribution, dtype=torch.float64)
    if p.shape != (256,) or not p.isfinite().all() or (p < 0).any() or p.sum() <= 0:
        raise ValueError("expected 256 finite, nonnegative mask weights with positive mass")
    lost = 1 - ((torch.arange(256)[:, None] >> torch.arange(8)) & 1).double()
    joint = lost.T @ ((p / p.sum())[:, None] * lost)

    @lru_cache(None)
    def match(slots):
        if not slots:
            return 0., ()
        a = slots[0]
        candidates = []
        for b in slots[1:]:
            tail = tuple(i for i in slots[1:] if i != b)
            cost, pairs = match(tail)
            candidates.append((float(joint[a, b]) + cost, ((a, b),) + pairs))
        return min(candidates)

    partners = list(range(8))
    for a, b in match(tuple(partners))[1]:
        partners[a], partners[b] = b, a
    return partners


def element_order(height, width, channels, layout, blocks=8, fragments=4, partners=None):
    """Flat latent indices (token*C+channel), sorted block-major then fragment."""
    if layout not in LAYOUTS:
        raise ValueError("unknown block layout {}".format(layout))
    total = height*width*channels
    if total % (blocks*fragments):
        raise ValueError("full latent length must be divisible by the unit count")
    i = torch.arange(height)[:, None, None].expand(height, width, channels)
    j = torch.arange(width)[None, :, None].expand(height, width, channels)
    c = torch.arange(channels)[None, None, :].expand(height, width, channels)
    flat = (i*width+j)*channels+c
    if partners is not None and (layout != "channel" or blocks != 8 or fragments != 1
                                 or sorted(partners) != list(range(8))):
        raise ValueError("packet pairing requires eight single-packet channel groups")
    if layout == "stripe":
        return flat.reshape(-1)
    if blocks != 8 or fragments not in ((1, 4) if layout == "channel" else (4,)):
        raise ValueError("interleaved layouts are defined for 8 blocks (channel: 1 or 4 fragments; polyphase: 4)")
    if layout == "channel":
        if channels % blocks or height % 2 or width % 2:
            raise ValueError("channel layout needs C divisible by 8 and an even token grid")
        block = c//(channels//blocks)
        if partners is not None:
            # Each spatial neighbor within a channel group experiences a different slot.
            block = torch.where((i+j) % 2 == 1, torch.tensor(partners)[block], block)
        fragment = (i % 2)*2+(j % 2) if fragments == 4 else torch.zeros_like(c)
    else:
        if height % 4 or width % 8:
            raise ValueError("polyphase layout needs token grid rows%4==0 and cols%8==0")
        block, fragment = (i % 2)*4+(j % 4), ((i//2) % 2)*2+((j//4) % 2)
    key = (block*fragments+fragment)*total+flat
    return flat.reshape(-1)[torch.argsort(key.reshape(-1))]


class QuantizedBlockCodec(nn.Module):
    def __init__(self, backbone, blocks=8, fragments=4, layout="stripe", bits=8, per_channel=False):
        super().__init__()
        if backbone.settings.variant != "SwinJSCC_w/o_SAandRA":
            raise ValueError("the Stage-2 adapter uses fixed-rate SwinJSCC without oracle SNR conditioning")
        if layout not in LAYOUTS:
            raise ValueError("unknown block layout {}".format(layout))
        if bits not in BITS:
            raise ValueError("bits must be one of {}".format(BITS))
        self.backbone, self.blocks, self.fragments, self.layout = backbone, blocks, fragments, layout
        self.bits, self.per_channel = bits, per_channel

    def _encode(self, images):
        _, _, h, w = images.shape
        self.backbone.encoder.update_resolution(h, w)
        self.backbone.decoder.update_resolution(h//16, w//16)
        return self.backbone.encoder(images, 0, self.backbone.settings.channels[0], self.backbone.model)

    def _order(self, image_shape, latent_shape, quantizer, device):
        h, w = image_shape[-2:]
        tokens, channels = latent_shape[-2:]
        if tokens != (h//16)*(w//16):
            raise ValueError("latent token count does not match the image grid")
        layout = quantizer.get("layout", "stripe")
        return element_order(h//16, w//16, channels, layout, self.blocks, self.fragments,
                             quantizer.get("packet_partners")).to(device)

    @staticmethod
    def _levels(quantizer):
        return 2**quantizer.get("bits", 8)-1

    @staticmethod
    def _affine(quantizer, order, channels, device):
        """(minimum, step) per ordered latent element; scalars for a global quantizer."""
        lo, step = quantizer["minimum"], quantizer["step"]
        if isinstance(lo, (int, float)):
            return lo, step
        index = order % channels
        return (torch.as_tensor(lo, device=device, dtype=torch.float32)[index],
                torch.as_tensor(step, device=device, dtype=torch.float32)[index])

    def _fill(self, quantizer, lo=None, step=None):
        # Checkpoints without a recorded fill were trained with the edge value.
        if quantizer.get("fill", "edge") == "zero":
            return 0.
        lo = quantizer["minimum"] if lo is None else lo
        return lo-(quantizer["step"] if step is None else step)

    def unit_mask(self, received_mask):
        """Expand per-block flags [N,8] to per-fragment flags [N,32]; pass [N,32] through."""
        units = self.blocks*self.fragments
        if received_mask.ndim != 2 or received_mask.shape[1] not in (self.blocks, units):
            raise ValueError("expected one flag per block [N,8] or per fragment [N,32]")
        if not torch.all((received_mask == 0) | (received_mask == 1)):
            raise ValueError("received flags must be binary")
        if received_mask.shape[1] == self.blocks:
            return received_mask.repeat_interleave(self.fragments, dim=1)
        return received_mask

    def _restore(self, units, received_mask, quantizer, order, latent_shape):
        n = units.shape[0]
        flags = self.unit_mask(received_mask)
        lo, step = self._affine(quantizer, order, latent_shape[-1], units.device)
        fill = torch.as_tensor(self._fill(quantizer, lo, step), device=units.device, dtype=units.dtype)
        fill = fill.expand(units.reshape(n, -1).shape).reshape(n, self.blocks*self.fragments, -1)
        units = units.reshape(n, self.blocks*self.fragments, -1)
        units = torch.where(flags[:, :, None].bool(), units, fill)
        latent = torch.empty_like(units.reshape(n, -1))
        latent[:, order] = units.reshape(n, -1)
        return latent.reshape(n, *latent_shape), flags

    def _decode(self, latent, flags, image_shape):
        h, w = image_shape[-2:]
        self.backbone.decoder.update_resolution(h//16, w//16)
        reconstruction = self.backbone.decoder(latent, 0, self.backbone.model).clamp(0, 1)
        empty = (flags.sum(1) == 0)[:, None, None, None]
        return torch.where(empty, torch.full_like(reconstruction, .5), reconstruction)

    def _fit(self, lo, hi, provenance):
        levels = 2**self.bits-1
        if isinstance(lo, (int, float)):
            step = max((hi-lo)/levels, 1e-12)
        else:
            step = [max((h-l)/levels, 1e-12) for l, h in zip(lo, hi)]
        self.quantizer = {"minimum": lo, "step": step, "layout": self.layout, "bits": self.bits,
                          "fragments": self.fragments,
                          "fill": "zero" if self.layout != "stripe" else "edge", "provenance": provenance}
        return self.quantizer

    def calibrate(self, images):
        """Fit once on explicitly provided training/calibration source images."""
        self.backbone.eval()
        with torch.no_grad():
            latent = self._encode(images)
        return self._fit(float(latent.min()), float(latent.max()),
                         "explicit calibration images; freeze before test encode")

    def calibrate_batches(self, batches, provenance=None, clip=1e-3):
        """Global min/max range, or per-channel [clip, 1-clip] quantiles when per_channel."""
        self.backbone.eval()
        lo, hi, values = float("inf"), -float("inf"), []
        with torch.no_grad():
            for images in batches:
                latent = self._encode(images.to(next(self.backbone.parameters()).device))
                lo, hi = min(lo, float(latent.min())), max(hi, float(latent.max()))
                if self.per_channel:
                    values.append(latent.reshape(-1, latent.shape[-1]).float().cpu())
        if not lo <= hi:
            raise ValueError("empty quantizer calibration set")
        if self.per_channel:
            values = torch.cat(values)
            lo = torch.quantile(values, clip, dim=0).tolist() if len(values) < 2**24 else values.min(0).values.tolist()
            hi = torch.quantile(values, 1-clip, dim=0).tolist() if len(values) < 2**24 else values.max(0).values.tolist()
        return self._fit(lo, hi, provenance or {"kind": "explicit training images"})

    def _pack(self, codes, bits):
        """[N,8,m] integer codes -> [N,8,m*bits/8] uint8, low bits first."""
        if bits == 8:
            return codes.to(torch.uint8)
        per = 8//bits
        n, b, m = codes.shape
        if m % per:
            raise ValueError("block length must be divisible by values per byte")
        shifts = torch.arange(per, device=codes.device)*bits
        return (codes.long().reshape(n, b, m//per, per) << shifts).sum(-1).to(torch.uint8)

    def _unpack(self, blocks, bits):
        if bits == 8:
            return blocks.float()
        per = 8//bits
        shifts = torch.arange(per, device=blocks.device)*bits
        codes = (blocks.long()[..., None] >> shifts) & (2**bits-1)
        return codes.reshape(*blocks.shape[:2], -1).float()

    def encode_blocks(self, images, quantizer=None):
        quantizer = quantizer or getattr(self, "quantizer", None)
        if quantizer is None:
            raise ValueError("a frozen calibration quantizer is required")
        latent = self._encode(images)
        n = latent.shape[0]
        if latent[0].numel() % (self.blocks*self.fragments):
            raise ValueError("full latent length must be divisible by the unit count")
        order = self._order(images.shape, latent.shape[1:], quantizer, latent.device)
        lo, step = self._affine(quantizer, order, latent.shape[-1], latent.device)
        levels = self._levels(quantizer)
        scaled = (latent.reshape(n, -1)[:, order]-lo)/step
        quantized = self._pack(scaled.clamp(0, levels).round().reshape(n, self.blocks, -1), quantizer.get("bits", 8))
        metadata = {"latent_shape": list(latent.shape[1:]), "image_shape": list(images.shape[1:]),
                    "quantizer": quantizer, "blocks": self.blocks, "fragments": self.fragments,
                    "variant": self.backbone.settings.variant,
                    # Only values whose rounded byte is changed by clipping count as saturated.
                    "saturation_fraction": float(((scaled < -.5) | (scaled > levels+.5)).float().mean()),
                    "codec_kind": "full_swinjscc_uint8_mask_adapter_v2"}
        return quantized, metadata

    def decode_blocks(self, blocks, received_mask, metadata):
        if blocks.dtype != torch.uint8 or blocks.ndim != 3 or blocks.shape[1] != self.blocks:
            raise ValueError("expected uint8 [N,8,bytes_per_block]")
        if received_mask.shape[0] != blocks.shape[0]:
            raise ValueError("one mask row per encoded image required")
        q = metadata["quantizer"]
        order = self._order(metadata["image_shape"], metadata["latent_shape"], q, blocks.device)
        lo, step = self._affine(q, order, metadata["latent_shape"][-1], blocks.device)
        values = self._unpack(blocks, q.get("bits", 8)).reshape(blocks.shape[0], -1)*step+lo
        latent, flags = self._restore(values, received_mask, q, order, metadata["latent_shape"])
        return self._decode(latent, flags, metadata["image_shape"])

    def differentiable_reconstruction(self, images, received_mask, quantizer):
        """Straight-through quantizer simulation for erasure fine-tuning."""
        latent = self._encode(images)
        n = latent.shape[0]
        order = self._order(images.shape, latent.shape[1:], quantizer, latent.device)
        lo, step = self._affine(quantizer, order, latent.shape[-1], latent.device)
        scaled = ((latent.reshape(n, -1)[:, order]-lo)/step).clamp(0, self._levels(quantizer))
        quantized = scaled+(scaled.round()-scaled).detach()
        values = quantized*step+lo
        restored, flags = self._restore(values, received_mask, quantizer, order, latent.shape[1:])
        return self._decode(restored, flags, images.shape)


def sample_training_masks(batch, device, policy="legacy", blocks=8, fragments=4, distribution=None):
    """Random erasure patterns for fine-tuning.

    legacy:     block flags [N,8]; 10% empty, 10% full, 40% independent, 40% burst.
    base-first: fragment flags [N,32]; block 1 (the base packet, protected by the
                protocol) always arrives, later fragments drop intermittently:
                20% full, 45% independent losses at p~U(0,0.7), 35% one fade burst
                over later fragments plus light independent loss at p~U(0,0.2).
    ordered:    unit flags [N,blocks*fragments] for importance-ordered streaming
                without ACKs: a CUT keeps a prefix of k blocks (30% k=K, else k~U{1..K}),
                then erasures inside the prefix: 45% none, 35% independent with
                p~U(0,0.5) (block 1 at p/2, sent at the highest power), 20% one fade
                burst. Block 1 can be lost, so every subset must stay decodable.
    replay:     joint design; 75% of masks are drawn from `distribution` (probability of
                each of the 2^blocks block masks, bit j = block j+1, measured by channel
                replay under the chosen power profile), 25% follow `ordered` (CUTs).
    """
    if policy not in MASK_POLICIES:
        raise ValueError("unknown mask policy {}".format(policy))
    if policy == "legacy":
        masks = torch.ones(batch, blocks, device=device)
        kinds = torch.rand(batch, device=device)
        for i in range(batch):
            if kinds[i] < .1:
                masks[i] = 0
            elif kinds[i] < .2:
                pass
            elif kinds[i] < .6:
                probability = torch.rand((), device=device)*.8
                masks[i] = (torch.rand(blocks, device=device) > probability).float()
            else:
                length = int(torch.randint(1, blocks+1, (1,), device=device))
                start = int(torch.randint(0, blocks+1-length, (1,), device=device))
                masks[i, start:start+length] = 0
        return masks
    if policy == "replay":
        if distribution is None or len(distribution) != 2**blocks:
            raise ValueError("replay masks need a distribution over all block masks")
        probability = torch.as_tensor(distribution, dtype=torch.float32)
        drawn = torch.multinomial(probability/probability.sum(), batch, replacement=True).to(device)
        masks = ((drawn[:, None] >> torch.arange(blocks, device=device)) & 1).float()
        cut = torch.rand(batch, device=device) < .25
        if cut.any():
            masks[cut] = sample_training_masks(int(cut.sum()), device, "ordered", blocks, 1)
        return masks.repeat_interleave(fragments, dim=1)
    if policy == "ordered":
        masks = torch.zeros(batch, blocks, device=device)
        for i in range(batch):
            k = blocks if torch.rand(()) < .3 else int(torch.randint(1, blocks+1, (1,)))
            keep = torch.ones(k, device=device)
            kind = float(torch.rand(()))
            if .45 <= kind < .8:
                probability = torch.full((k,), float(torch.rand(()))*.5, device=device)
                probability[0] *= .5
                keep = (torch.rand(k, device=device) > probability).float()
            elif kind >= .8:
                length = int(torch.randint(1, k+1, (1,)))
                start = int(torch.randint(0, k+1-length, (1,)))
                keep[start:start+length] = 0
            masks[i, :k] = keep
        return masks.repeat_interleave(fragments, dim=1)
    units, later = blocks*fragments, blocks*fragments-fragments
    masks = torch.ones(batch, units, device=device)
    kinds = torch.rand(batch, device=device)
    for i in range(batch):
        if kinds[i] < .2:
            continue
        if kinds[i] < .65:
            probability = torch.rand((), device=device)*.7
            masks[i, fragments:] = (torch.rand(later, device=device) > probability).float()
        else:
            length = int(torch.randint(1, later+1, (1,), device=device))
            start = fragments+int(torch.randint(0, later+1-length, (1,), device=device))
            probability = torch.rand((), device=device)*.2
            masks[i, fragments:] = (torch.rand(later, device=device) > probability).float()
            masks[i, start:start+length] = 0
    return masks
