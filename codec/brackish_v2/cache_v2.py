"""Build one byte-exact 128-pixel cache from all training clips, with no test inputs."""
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
import json
from zipfile import ZipFile

import numpy as np
from PIL import Image

from common_video import ROOT, ARCHIVE, ARCHIVE_SHA256, SPLIT_SHA256, seqs, digest, verify_source
from train_tracking_detector import clip_boxes

V2 = ROOT/"results/brackish-baseline-v2"


def read_clip(clip):
    path = V2/"cache"/(clip["seq"]+".npz")
    with ZipFile(ARCHIVE) as z:
        boxes = clip_boxes(z, clip)
        pixels, labels = [], []
        for fid in range(1,clip["length"]+1):
            raw = z.read(f'{clip["member"]}/img1/{fid:06}.jpg')
            with Image.open(BytesIO(raw)) as im:
                crop = im.convert("RGB").crop((420,0,1500,1080))
                img = np.asarray(crop.resize((256,256),Image.Resampling.BOX))
            # Preserve the exact 2x2 sums for the quarter-integer RGB averages used in v1.
            pixels.append(img.reshape(128,2,128,2,3).sum((1,3),dtype=np.uint16))
            mask = np.zeros((256,256),np.uint8)
            for x,y,u,v in boxes.get(fid,{}).values():
                a,b = np.floor(np.array([x,y])*256/1080).astype(int)
                c,d = np.ceil(np.array([u,v])*256/1080).astype(int)
                mask[b:d,a:c]=1
            labels.append(mask.reshape(8,32,8,32).sum((1,3),dtype=np.uint16))
    with path.open("xb") as f:
        np.savez(f, pixels=pixels, labels=labels)
    return dict(sequence=clip["seq"], frames=clip["length"], sha256=digest(path))


if __name__ == "__main__":
    verify_source()
    (V2/"cache").mkdir(parents=True)
    with ProcessPoolExecutor(6) as pool:
        clips = list(pool.map(read_clip,seqs("training")))
    meta = dict(clips=clips, archive_sha256=ARCHIVE_SHA256, split_sha256=SPLIT_SHA256, source_sha256=digest(__file__))
    (V2/"training.json").write_text(json.dumps(meta,indent=2))
    print("Prepared",len(clips),"clips",sum(c["frames"] for c in clips),"frames")
