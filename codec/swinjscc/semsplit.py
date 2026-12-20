"""Explainable Semantic-Splitting Core JSCC Architecture (SemSplit-Large).

Adds an interpretable intermediate semantic-splitting layer and a mask-conditioned
Transformer latent refiner around the large SwinJSCC backbone while preserving
the exact 8 x 128-byte = 1,024-byte uint8 wire format and full-delivery bypass:

  P1        (ch 0:8)  : Global scene coarse base (h_norm)
  P2, P3, P4(ch 8:32) : Foreground / bounding-box target branch ((0.25 + 0.75 * A_eff) * h_norm)
  P5, P6    (ch 32:48): Scene & background context branch ((0.25 + 0.75 * (1 - A_eff)) * h_norm)
  P7, P8    (ch 48:64): Fine full-image residual refinement (h_norm)

where A_eff in [0, 1] is either the predicted intermediate saliency map A_hat (zero
ground truth at test time) or an optional external bounding-box occupancy mask
for box-labeled datasets.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
from scipy import ndimage
import torch
from torch import nn
import torch.nn.functional as F

from .blocks import QuantizedBlockCodec
from .model import ModelConfig, build_model


def positive_spatial_gain(before, after):
    """Positive spatial distortion reduction between two squared-error maps."""
    return (before - after).clip(0, None)


class SaliencyHead(nn.Module):
    """Predicts an 8x8 spatial target saliency map from intermediate Swin features."""

    def __init__(self, in_dim: int = 320, hidden_dim: int = 128) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.token_proj = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.GELU())
        self.spatial_head = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, 64, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 1, kernel_size=1),
        )

    def forward(
        self,
        h: torch.Tensor,
        grid_hw: Tuple[int, int] = (8, 8),
        box_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (logits [B,1,H,W], A_hat [B,N,1], A_eff [B,N,1])."""
        bsz, n_tok, _ = h.shape
        gh, gw = grid_hw
        if n_tok != gh * gw:
            raise ValueError(f"Expected {gh*gw} tokens, got {n_tok}")
        feat = self.token_proj(self.norm(h))
        feat_2d = feat.transpose(1, 2).reshape(bsz, -1, gh, gw)
        logits = self.spatial_head(feat_2d)  # [B, 1, H, W]
        a_hat = torch.sigmoid(logits).reshape(bsz, n_tok, 1)
        if box_mask is not None:
            bm = box_mask.to(device=h.device, dtype=a_hat.dtype)
            if bm.ndim == 4:
                if bm.shape[-2:] != grid_hw:
                    bm = F.adaptive_avg_pool2d(bm, grid_hw)
                bm = bm.reshape(bsz, n_tok, 1)
            elif bm.ndim == 3:
                pass
            else:
                raise ValueError(f"Unsupported box_mask shape: {tuple(bm.shape)}")
            a_eff = bm.clamp(0.0, 1.0)
        else:
            a_eff = a_hat
        return logits, a_hat, a_eff


class SemanticPacketSplitter(nn.Module):
    """Routes intermediate 320-d features to explainable semantically specialized 8-packet tiers.

    Unlike multiplicative latent-space attenuation (which crushes 2-bit quantization
    entropy on full delivery), Feature-Space Semantic Routing modulates intermediate
    transformer features before four zero-initialized tier projections:
      - P1    (0:8)  : Global scene coarse base (unmasked h_norm)
      - P2-P4 (8:32) : Foreground / box-gated branch ((0.25 + 0.75 * A_eff) * h_norm)
      - P5-P6 (32:48): Scene & background context branch ((0.25 + 0.75 * (1 - A_eff)) * h_norm)
      - P7-P8 (48:64): Fine full-image residual (unmasked h_norm)
    Added directly onto head_out, this preserves 100% 2-bit entropy at full delivery.
    """

    def __init__(self, in_dim: int = 320, channels: int = 64, hidden_dim: int = 128) -> None:
        super().__init__()
        if channels != 64:
            raise ValueError("SemanticPacketSplitter expects 64 channels (8 packets x 8 channels)")
        self.norm = nn.LayerNorm(in_dim)

        def _branch(out_dim: int) -> nn.Sequential:
            fc1 = nn.Linear(in_dim, hidden_dim)
            fc2 = nn.Linear(hidden_dim, out_dim)
            nn.init.zeros_(fc2.weight)
            nn.init.zeros_(fc2.bias)
            return nn.Sequential(fc1, nn.GELU(), fc2)

        self.proj_base = _branch(8)
        self.proj_fg = _branch(24)
        self.proj_bg = _branch(16)
        self.proj_res = _branch(16)

    def forward(
        self,
        h: torch.Tensor,
        head_out: torch.Tensor,
        a_eff: torch.Tensor,
        mu_q: torch.Tensor,
        gate_strength: float = 1.0,
    ) -> torch.Tensor:
        del mu_q  # Preserved in signature for backwards compatibility
        h_norm = self.norm(h)
        h_fg = (0.25 + 0.75 * a_eff) * h_norm
        h_bg = (0.25 + 0.75 * (1.0 - a_eff)) * h_norm
        delta_z = torch.cat(
            [
                self.proj_base(h_norm),
                self.proj_fg(h_fg),
                self.proj_bg(h_bg),
                self.proj_res(h_norm),
            ],
            dim=-1,
        )
        return head_out + float(gate_strength) * delta_z


class MaskLatentRefiner(nn.Module):
    """Mask-conditioned Transformer refiner predicting only missing latent channels."""

    def __init__(
        self,
        channels: int = 64,
        n_packets: int = 8,
        n_tokens: int = 64,
        d_model: int = 320,
        nhead: int = 8,
        num_layers: int = 4,
    ) -> None:
        super().__init__()
        self.channels = channels
        self.n_packets = n_packets
        self.n_tokens = n_tokens
        self.e_miss = nn.Parameter(torch.zeros(1, 1, channels))
        self.in_proj = nn.Linear(channels * 2, d_model)
        self.pos_embed = nn.Parameter(torch.randn(1, n_tokens, d_model) * 0.02)
        self.mask_mlp = nn.Sequential(
            nn.Linear(n_packets, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model * 2),
        )
        # Zero-init FiLM final layer so identity scale=1, shift=0 at initialization
        nn.init.zeros_(self.mask_mlp[-1].weight)
        nn.init.zeros_(self.mask_mlp[-1].bias)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d_model)
        self.out_proj = nn.Linear(d_model, channels)
        # Zero-init output projection for smooth epoch-0 convergence
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    @torch.no_grad()
    def init_missing_from_mean(self, mean_vec: torch.Tensor) -> None:
        self.e_miss.copy_(mean_vec.reshape(1, 1, self.channels).to(self.e_miss.dtype))

    def forward(self, z_obs: torch.Tensor, mask_8: torch.Tensor) -> torch.Tensor:
        """Predict missing channels cleanly; exact bypass on all-ones mask_8."""
        if torch.all(mask_8 >= 0.5):
            return z_obs

        bsz, n_tok, chans = z_obs.shape
        m_chan = mask_8.repeat_interleave(chans // self.n_packets, dim=1)[:, None, :].expand(bsz, n_tok, chans)
        obs_bool = m_chan > 0.5
        e_miss = self.e_miss.to(device=z_obs.device, dtype=z_obs.dtype).expand(bsz, n_tok, chans)
        z_init = torch.where(obs_bool, z_obs, e_miss)

        x_in = torch.cat([z_init, m_chan.to(z_obs.dtype)], dim=-1)
        tok = self.in_proj(x_in) + self.pos_embed[:, :n_tok, :].to(z_obs.dtype)
        film = self.mask_mlp(mask_8.to(z_obs.dtype))
        scale, shift = film.chunk(2, dim=-1)
        tok = tok * (1.0 + scale[:, None, :]) + shift[:, None, :]

        feat = self.out_norm(self.encoder(tok))
        delta = self.out_proj(feat)
        z_pred = z_init + delta
        return torch.where(obs_bool, z_obs, z_pred)


class SemSplitBlockCodec(nn.Module):
    """Complete 52.84M-parameter (52,839,537) Explainable Semantic-Splitting JSCC Codec (8x128 B = 1,024 B)."""

    def __init__(
        self,
        model_size: str = "large",
        image_size: int = 128,
        channels: int = 64,
        refiner_layers: int = 4,
        device: str = "cpu",
    ) -> None:
        super().__init__()
        cfg = ModelConfig(
            variant="SwinJSCC_w/o_SAandRA",
            model_size=model_size,
            channels=(channels,),
            snrs=(13,),
            channel_type="awgn",
            distortion="MSE",
            image_size=image_size,
            pass_channel=False,
        )
        self.backbone = build_model(cfg, device=device)
        # Keep existing QuantizedBlockCodec machinery for exact wire-byte packing/unpacking
        self.wire_adapter = QuantizedBlockCodec(
            self.backbone, blocks=8, fragments=1, layout="channel", bits=2, per_channel=True
        )
        self.saliency_head = SaliencyHead(in_dim=320, hidden_dim=128).to(device)
        self.splitter = SemanticPacketSplitter(in_dim=320, channels=channels).to(device)
        self.refiner = MaskLatentRefiner(
            channels=channels, n_packets=8, n_tokens=(image_size // 16) ** 2, num_layers=refiner_layers
        ).to(device)
        self.image_size = image_size
        self.channels = channels
        self.quantizer: Optional[dict] = None

    def set_quantizer(self, quantizer: dict) -> dict:
        q = dict(quantizer)
        q["layout"] = "channel"
        q["bits"] = 2
        q["fragments"] = 1
        q["fill"] = "zero"
        self.quantizer = q
        self.wire_adapter.quantizer = q
        return q

    def _quantizer_tensors(self, quantizer: dict, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        lo = torch.as_tensor(quantizer["minimum"], device=device, dtype=torch.float32).reshape(1, 1, self.channels)
        step = torch.as_tensor(quantizer["step"], device=device, dtype=torch.float32).reshape(1, 1, self.channels)
        mu_q = lo + 1.5 * step
        return lo, step, mu_q

    def encode_intermediate(
        self,
        images: torch.Tensor,
        quantizer: Optional[dict] = None,
        box_mask: Optional[torch.Tensor] = None,
        gate_strength: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run Swin encoder + SaliencyHead + SemanticPacketSplitter."""
        q = quantizer or self.quantizer
        if q is None:
            raise ValueError("A calibrated quantizer is required")
        _, _, h_img, w_img = images.shape
        gh, gw = h_img // 16, w_img // 16
        self.backbone.encoder.update_resolution(h_img, w_img)
        self.backbone.decoder.update_resolution(gh, gw)

        enc = self.backbone.encoder
        x = enc.patch_embed(images)
        for layer in enc.layers:
            x = layer(x)
        h = enc.norm(x)  # [B, gh*gw, 320]
        head_out = enc.head_list(h)  # [B, gh*gw, 64]

        logits, a_hat, a_eff = self.saliency_head(h, grid_hw=(gh, gw), box_mask=box_mask)
        _, _, mu_q = self._quantizer_tensors(q, h.device)
        z_sem = self.splitter(h, head_out, a_eff, mu_q, gate_strength=gate_strength)
        return z_sem, logits, a_hat, a_eff, head_out

    def encode_latent_ste(
        self,
        images: torch.Tensor,
        quantizer: Optional[dict] = None,
        box_mask: Optional[torch.Tensor] = None,
        gate_strength: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-pass encoder + straight-through 2-bit per-channel quantization."""
        q = quantizer or self.quantizer
        if q is None:
            raise ValueError("A calibrated quantizer is required")
        z_sem, logits, a_hat, a_eff, _ = self.encode_intermediate(
            images, q, box_mask=box_mask, gate_strength=gate_strength
        )
        lo, step, _ = self._quantizer_tensors(q, z_sem.device)
        levels = 3.0  # 2-bit levels 0..3
        raw_scaled = (z_sem - lo) / step
        clamped = raw_scaled.clamp(0.0, levels)
        quant_idx = clamped + (clamped.round() - clamped).detach()
        z_q = quant_idx * step + lo
        return z_q, raw_scaled, logits, a_eff

    def decode_from_latent(
        self,
        z_obs: torch.Tensor,
        mask_8: torch.Tensor,
        image_shape: Tuple[int, int, int, int],
    ) -> torch.Tensor:
        """Mask-conditioned Transformer latent completion + Swin decoder."""
        if mask_8.ndim != 2 or mask_8.shape[1] != 8:
            raise ValueError("mask_8 must have shape [B, 8]")
        h_img, w_img = image_shape[-2:]
        self.backbone.decoder.update_resolution(h_img // 16, w_img // 16)
        z_hat = self.refiner(z_obs, mask_8)
        recon = self.backbone.decoder(z_hat, 0, self.backbone.model).clamp(0.0, 1.0)
        empty = (mask_8.sum(dim=1) == 0)[:, None, None, None]
        if empty.any():
            recon = torch.where(empty, torch.full_like(recon, 0.5), recon)
        return recon

    def encode_blocks(
        self,
        images: torch.Tensor,
        quantizer: Optional[dict] = None,
        box_mask: Optional[torch.Tensor] = None,
        gate_strength: float = 1.0,
    ) -> Tuple[torch.Tensor, dict]:
        """Quantize and pack semantic-split latent into exact [B, 8, 128] uint8 wire packets."""
        q = quantizer or self.quantizer
        if q is None:
            raise ValueError("A calibrated quantizer is required")
        z_sem, logits, a_hat, a_eff, _ = self.encode_intermediate(
            images, q, box_mask=box_mask, gate_strength=gate_strength
        )
        n = z_sem.shape[0]
        order = self.wire_adapter._order(images.shape, z_sem.shape[1:], q, z_sem.device)
        lo, step = self.wire_adapter._affine(q, order, self.channels, z_sem.device)
        levels = self.wire_adapter._levels(q)
        scaled = (z_sem.reshape(n, -1)[:, order] - lo) / step
        quantized = self.wire_adapter._pack(
            scaled.clamp(0.0, levels).round().reshape(n, 8, -1), bits=2
        )
        meta = {
            "latent_shape": list(z_sem.shape[1:]),
            "image_shape": list(images.shape[1:]),
            "quantizer": q,
            "blocks": 8,
            "fragments": 1,
            "variant": self.backbone.settings.variant,
            "saturation_fraction": float(((scaled < -0.5) | (scaled > levels + 0.5)).float().mean()),
            "saliency_probs": a_hat.detach().cpu(),
            "saliency_logits": logits.detach().cpu(),
            "effective_attention": a_eff.detach().cpu(),
            "codec_kind": "semsplit_large_uint8_v1",
        }
        return quantized, meta

    def decode_blocks(
        self,
        blocks: torch.Tensor,
        mask_8: torch.Tensor,
        metadata: dict,
    ) -> torch.Tensor:
        """Unpack [B, 8, 128] uint8 wire packets and reconstruct RGB image in [0, 1]."""
        if blocks.dtype != torch.uint8 or blocks.ndim != 3 or blocks.shape[1] != 8:
            raise ValueError("expected uint8 [N, 8, bytes_per_block]")
        if mask_8.shape[0] != blocks.shape[0] or mask_8.shape[1] != 8:
            raise ValueError("mask_8 must match batch size and have 8 packet flags")
        q = metadata["quantizer"]
        order = self.wire_adapter._order(metadata["image_shape"], metadata["latent_shape"], q, blocks.device)
        lo, step = self.wire_adapter._affine(q, order, self.channels, blocks.device)
        values = self.wire_adapter._unpack(blocks, bits=2).reshape(blocks.shape[0], -1) * step + lo
        # Restore [B, N_tok, 64] directly via permutation inverse
        bsz = blocks.shape[0]
        arrived = torch.where(mask_8[:, :, None].bool(), values.reshape(bsz, 8, -1), torch.zeros_like(values.reshape(bsz, 8, -1)))
        latent = torch.empty_like(arrived.reshape(bsz, -1))
        latent[:, order] = arrived.reshape(bsz, -1)
        z_obs = latent.reshape(bsz, *metadata["latent_shape"])
        h_img, w_img = metadata["image_shape"][-2:]
        return self.decode_from_latent(z_obs, mask_8, (bsz, 3, h_img, w_img))


def mask_to_bbox_mask(fg_mask: np.ndarray, min_area: int = 16) -> Tuple[np.ndarray, List[Tuple[int, int, int, int]]]:
    """Derive tight axis-aligned bounding-box binary mask and boxes (y0, x0, y1, x1) from foreground mask."""
    fg = np.asarray(fg_mask, dtype=bool)
    bbox_mask = np.zeros_like(fg, dtype=bool)
    boxes: List[Tuple[int, int, int, int]] = []
    if not fg.any():
        return bbox_mask, boxes
    lbl, n_cc = ndimage.label(fg)
    for cid in range(1, n_cc + 1):
        ys, xs = np.where(lbl == cid)
        if len(ys) < min_area:
            continue
        y0, x0, y1, x1 = int(ys.min()), int(xs.min()), int(ys.max()) + 1, int(xs.max()) + 1
        bbox_mask[y0:y1, x0:x1] = True
        boxes.append((y0, x0, y1, x1))
    if not boxes:
        ys, xs = np.where(fg)
        y0, x0, y1, x1 = int(ys.min()), int(xs.min()), int(ys.max()) + 1, int(xs.max()) + 1
        bbox_mask[y0:y1, x0:x1] = True
        boxes.append((y0, x0, y1, x1))
    return bbox_mask, boxes
