"""Train a single-class BrackishMOT detector on the project's development split."""
import hashlib
import json
from io import BytesIO
import shutil
import subprocess
import sys
from zipfile import ZipFile

from PIL import Image

from common_video import ARCHIVE, OUT, ROOT, digest, seqs, verify_source

DEST = ROOT / "results/detector-tracking"
DATA = DEST / "detector-data"
ARCHITECTURE = "yolo26n.yaml"


def clip_boxes(archive, clip):
    boxes = {}
    raw = archive.read(f'{clip["member"]}/gt/gt.txt').decode()
    for line in raw.splitlines():
        frame, identity, x, y, w, h, valid, *_ = map(float, line.split(","))
        left, top = x-421, y-1
        right, bottom = min(left+w,1080), min(top+h,1080)
        left, top = max(0,left), max(0,top)
        if valid and right>left and bottom>top:
            frame_boxes = boxes.setdefault(int(frame), {})
            assert int(identity) not in frame_boxes
            frame_boxes[int(identity)] = (left, top, right, bottom)
    return boxes


def prepare():
    verify_source()
    records = []
    for split, step in (("training",4), ("validation",4)):
        for kind in ("images","labels"):
            (DATA/kind/split).mkdir(exist_ok=True, parents=True)
        with ZipFile(ARCHIVE) as archive:
            for clip in seqs(split):
                boxes = clip_boxes(archive,clip)
                for frame in range(1,clip["length"]+1,step):
                    name = f'{clip["seq"]}-{frame:06}'
                    raw = archive.read(f'{clip["member"]}/img1/{frame:06}.jpg')
                    with Image.open(BytesIO(raw)) as image:
                        cropped = image.convert("RGB").crop((420,0,1500,1080))
                        cropped.resize((256,256),Image.Resampling.BOX).save(DATA/"images"/split/f"{name}.png")
                    labels = []
                    for a,b,c,d in boxes.get(frame,{}).values():
                        labels.append(f"0 {(a+c)/2160:.8f} {(b+d)/2160:.8f} {(c-a)/1080:.8f} {(d-b)/1080:.8f}")
                    (DATA/"labels"/split/f"{name}.txt").write_text("\n".join(labels)+"\n" if labels else "")
                    records.append(dict(role=split,sequence=clip["seq"],frame=frame,boxes=len(labels),
                                        source_sha256=hashlib.sha256(raw).hexdigest()))
    (DATA/"split.json").write_text(json.dumps(records,indent=2)+"\n")
    (DATA/"brackishmot.yaml").write_text(
        f"path: {DATA}\ntrain: images/training\nval: images/validation\nnames:\n  0: annotated target\n")
    print("Prepared",len(records),"development images",flush=True)


def train(device):
    import torch
    import ultralytics
    from ultralytics import YOLO

    torch.set_num_threads(2)
    torch.manual_seed(42)
    initial = YOLO(ARCHITECTURE)
    config = dict(pretrained=False, data=str(DATA/"brackishmot.yaml"), imgsz=256, epochs=20, batch=32,
                  patience=0, workers=2, device=device, seed=42, deterministic=True,
                  project=str(DEST), name="detector-training", exist_ok=True, plots=False,
                  amp=False, mosaic=.25, close_mosaic=5, verbose=True, save=True)
    initial.train(**config)
    source = DEST/"detector-training/weights/best.pt"
    checkpoint = DEST/"detector-best.pt"
    shutil.copy2(source,checkpoint)
    manifest = dict(command=[sys.executable,*sys.argv], exit_status=0,
                    git_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
                    trainer_source_sha256=digest(__file__), environment=ultralytics.__version__,
                    config=config, architecture=ARCHITECTURE, initialization="random",
                    checkpoint=str(checkpoint.relative_to(ROOT)), checkpoint_sha256=digest(checkpoint),
                    split_sha256=digest(OUT/"splits.json"), development_samples_sha256=digest(DATA/"split.json"),
                    selection="Ultralytics best validation detector fitness. One class for all valid MOT targets. Official test clips are excluded.")
    (DEST/"detector_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")


if __name__=="__main__":
    if sys.argv[1]=="prepare":
        prepare()
    else:
        train(sys.argv[1])
