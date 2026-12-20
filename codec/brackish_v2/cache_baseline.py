"""Prepare native 128-pixel inputs separately for training, validation and midpoint scoring."""
import json
import numpy as np
from common_video import ROOT, ARCHIVE_SHA256, SPLIT_SHA256, digest
from train_routed import Frames
from torch.nn import functional as F

RUN = ROOT / "results/brackish-baseline-v1"


def build(role):
    src = Frames(role)
    images, boxes, keys = [], [], []
    for i, clip in enumerate(src.seqs):
        n = clip["length"]
        if role == "training":
            indices = 1 + (np.arange(32) * 2 + 1) * n // 64
        elif role == "validation":
            indices = np.linspace(1, n - 1, 4, dtype=int) + 1
        else:
            indices = [n // 2]
        batch = [(i, int(f), False) for f in indices]
        x, mask = src.batch(batch)
        images.append(F.avg_pool2d(x, 2).cpu().numpy())
        boxes.append(F.avg_pool2d(mask, 2).cpu().numpy())
        keys.extend([[clip["seq"], int(f)] for f in indices])
    path = RUN / f"{role}.npz"
    with path.open("xb") as stream:
        np.savez(stream, images=np.concatenate(images), boxes=np.concatenate(boxes))
    info = dict(keys=keys, sha256=digest(path), archive_sha256=ARCHIVE_SHA256, split_sha256=SPLIT_SHA256)
    path.with_suffix(".json").write_text(json.dumps(info, indent=2))
    print(role, len(keys), path, flush=True)


if __name__ == "__main__":
    RUN.mkdir(exist_ok=True)
    for role in ("validation", "training"):
        build(role)
