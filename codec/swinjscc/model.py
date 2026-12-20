"""Published architecture configurations and strict checkpoint handling.

The source/channel mathematics live in the pinned upstream network files.
This wrapper replaces only hardcoded paths, device selection and run control.
"""
from dataclasses import asdict, dataclass
from types import SimpleNamespace

import torch
from torch import nn

from .net.network import SwinJSCC

VARIANTS = ("SwinJSCC_w/o_SAandRA", "SwinJSCC_w/_SA", "SwinJSCC_w/_RA", "SwinJSCC_w/_SAandRA")


@dataclass
class ModelConfig:
    variant: str = "SwinJSCC_w/o_SAandRA"
    dataset: str = "BrackishMOT"
    model_size: str = "base"
    channels: tuple = (32,)
    snrs: tuple = (13,)
    channel_type: str = "awgn"
    distortion: str = "MSE"
    image_size: int = 256
    pass_channel: bool = True

    def validate(self):
        if self.variant not in VARIANTS or self.dataset != "BrackishMOT":
            raise ValueError("unknown published model variant or dataset")
        if self.model_size not in ("small", "base", "large") or self.channel_type not in ("awgn", "rayleigh"):
            raise ValueError("unknown model size or channel")
        if self.distortion not in ("MSE", "MS-SSIM") or not self.channels or not self.snrs:
            raise ValueError("distortion, rates and SNRs must be specified")
        if any(int(c) != c or not 0 < c <= 320 for c in self.channels):
            raise ValueError("bottleneck dimensions must be integer values in 1..320")
        if self.variant in VARIANTS[:2] and len(self.channels) != 1:
            raise ValueError("models without Rate ModNet require one fixed bottleneck dimension")
        if self.image_size < 128 or self.image_size % 128:
            raise ValueError("high-resolution images must be positive multiples of 128")


def build_model(settings=None, device="cpu"):
    settings = settings or ModelConfig()
    settings.validate()
    device = torch.device(device)
    dims = [128, 192, 256, 320]
    depths = {"small": [2, 2, 2, 2], "base": [2, 2, 6, 2], "large": [2, 2, 18, 2]}[settings.model_size]
    heads = [4, 6, 8, 10]
    channel_count = settings.channels[0] if settings.variant in VARIANTS[:2] else None
    common = dict(model=settings.variant, img_size=(settings.image_size, settings.image_size), C=channel_count,
                  window_size=8, mlp_ratio=4., qkv_bias=True, qk_scale=None,
                  norm_layer=nn.LayerNorm, patch_norm=True)
    encoder = dict(common, patch_size=2, in_chans=3, embed_dims=dims, depths=depths, num_heads=heads)
    decoder = dict(common, embed_dims=list(reversed(dims)), depths=list(reversed(depths)), num_heads=list(reversed(heads)))
    config = SimpleNamespace(encoder_kwargs=encoder, decoder_kwargs=decoder, downsample=4,
                             logger=None, pass_channel=settings.pass_channel, norm=False,
                             CUDA=device.type == "cuda", device=device)
    args = SimpleNamespace(model=settings.variant, trainset=settings.dataset,
                           distortion_metric=settings.distortion, channel_type=settings.channel_type,
                           C=",".join(str(c) for c in settings.channels),
                           multiple_snr=",".join(str(s) for s in settings.snrs))
    model = SwinJSCC(args, config).to(device)
    model.settings = settings
    return model


def load_checkpoint(model, path, *, optimizer=None):
    """Restore a saved BrackishMOT model and optional optimizer."""
    payload = torch.load(str(path), map_location="cpu", weights_only=True)
    if payload.get("settings", {}).get("dataset") != "BrackishMOT":
        raise ValueError("Expected a BrackishMOT checkpoint")
    model.load_state_dict(payload["state_dict"], strict=True)
    if optimizer is not None and isinstance(payload, dict) and "optimizer" in payload:
        optimizer.load_state_dict(payload["optimizer"])
        for values in optimizer.state.values():
            for key, value in values.items():
                if torch.is_tensor(value):
                    values[key] = value.to(next(model.parameters()).device)
    return payload


def save_checkpoint(model, path, *, optimizer=None, step=0, extra=None):
    payload = {"state_dict": model.state_dict(), "settings": asdict(model.settings), "step": int(step),
               "torch_rng": torch.get_rng_state(), "extra": extra or {}}
    if torch.cuda.is_available():
        payload["cuda_rng"] = torch.cuda.get_rng_state_all()
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    torch.save(payload, str(path))


def restore_rng(payload):
    if "torch_rng" in payload:
        torch.set_rng_state(payload["torch_rng"])
    if "cuda_rng" in payload and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(payload["cuda_rng"])
