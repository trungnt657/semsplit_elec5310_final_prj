"""Read-only BrackishMOT source, retained score and SemSplit input checks."""
import argparse
from collections import defaultdict
import csv
import json
import hashlib
from pathlib import Path
import math
from zipfile import ZipFile

import numpy as np

from common_video import (ARCHIVE, ARCHIVE_SHA256, ROOT, MAPS, SITES, SPLIT_SHA256,
                          digest, seqs, verify_source)

RESULTS = ROOT / "results"


def require(ok, context):
    if not ok:
        raise ValueError(f"Verification failed for {context}")


def rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def check_source():
    verify_source()
    clips = {}
    jpeg_roles = {}
    with ZipFile(ARCHIVE) as archive:
        names = set(archive.namelist())
        for role, count in (("training", 66), ("validation", 12), ("test", 20)):
            group = seqs(role)
            require(len(group) == count, role)
            split = "test" if role == "test" else "train"
            for clip in group:
                name = clip["seq"]
                folder = f"BrackishMOT/{split}/{name}"
                require(name not in clips and clip["member"] == folder, name)
                require(f"{folder}/gt/gt.txt" in names and clip["native_fps"] == 15, name)
                for frame in range(1, clip["length"] + 1):
                    jpeg = archive.read(f"{folder}/img1/{frame:06}.jpg")
                    key = hashlib.sha256(jpeg).digest()
                    require(jpeg_roles.setdefault(key, role) == role, (name, frame, "split overlap"))
                clips[name] = clip
            print(role, count, "clips", sum(c["length"] for c in group), "frames",
                  [c["seq"] for c in group])
        require(sum(c["length"] for c in clips.values()) ==
                sum("/img1/" in n and n.endswith(".jpg") and n.startswith("BrackishMOT/") for n in names),
                "archive frame count")
    for site, path in MAPS.items():
        with np.load(path) as link:
            records = link["records"].tolist()
            require(set(SITES[site]) <= set(records) and len(records) == len(set(records)), site)
            require(link["powers"].tolist() == [0.5, 1, 2], site)
            print(site, "fit", sorted(set(records) - set(SITES[site])), "held out", SITES[site])
            for record in SITES[site]:
                outcomes = link["accepted"][records.index(record)]
                valid = np.isfinite(outcomes)
                require(valid.any() and (valid == valid[..., 1:2, :]).all(), record)
                print(record, int(valid[..., 1, :].sum()), "slots at each power")
    return clips


def check_retained(clips):
    from train_linear_pair import parent_path, verify_parent
    base = verify_parent(parent_path("base"))
    print("Base backbone", base["sha256"], "best epoch", base["best_epoch"])
    for directory in ("brackish-scratch", "brackish-spatial-gain"):
        run = RESULTS / directory
        meta = json.loads((run / "manifest.json").read_text())
        require(meta["dataset_sha256"] == ARCHIVE_SHA256 and
                meta["source_sha256"]["results/brackish-video/splits.json"] == SPLIT_SHA256 and
                meta["checkpoint_initialization"] == "random, seed 42", directory)
        for path in run.glob("*-best-validation.csv"):
            data = rows(path)
            require({r["sequence"] for r in data} == {c["seq"] for c in seqs("validation")}, path)
            require(all(1 <= int(r["frame"]) <= clips[r["sequence"]]["length"] for r in data), path)
            print(path.name, len(data), "validation rows")
    held = RESULTS / "brackish-spatial-gain/held-out"
    meta = json.loads((held / "manifest.json").read_text())
    test = [c["seq"] for c in seqs("test")]
    require(meta["test_sequences"] == test and meta["data_split_sha256"] == SPLIT_SHA256, held)
    for arm, checkpoint in meta["checkpoints"].items():
        require(digest(ROOT / checkpoint["path"]) == checkpoint["sha256"], arm)
    for path, expected in meta["channel_sha256"].items():
        require(digest(ROOT / path) == expected, path)
    grouped = defaultdict(list)
    for name in ("clean_prefix_captures", "waveform_captures", "waveform_packets"):
        data = rows(held / (name + ".csv"))
        for r in data:
            seq = r["sequence"]
            require(seq in test and int(r["frame"]) == clips[seq]["length"] // 2, (name, seq))
            require(r["arm"] in meta["checkpoints"], r["arm"])
            if "record" in r:
                require(r["record"] in SITES[r["site"]], r["record"])
            if name.endswith("captures"):
                condition = r.get("site", r["blocks_received"])
                grouped[r["arm"], name.removesuffix("_captures"), condition].append(r)
        print(name, len(data), "rows")
    summary = rows(held / "summary.csv")
    require(len(summary) == len(grouped) == 24, "summary groups")
    for r in summary:
        group = grouped.pop((r["arm"], r["benchmark"], r["condition"]))
        require(len(group) == int(r["captures"]) == 20 and {x["sequence"] for x in group} == set(test), r)
        mse = sum(float(x["rgb_squared_error_sum"]) for x in group) / sum(int(x["rgb_samples"]) for x in group)
        require(math.isclose(-10 * math.log10(mse), float(r["pooled_psnr_db"]), abs_tol=1e-9), r)
        require(math.isclose(np.mean([float(x["rgb_ssim"]) for x in group]), float(r["mean_rgb_ssim"])), r)
    print("Verified all", len(summary), "retained summary rows")


def check_headline(table):
    from train_linear_pair import verify_parent
    import torch

    selected = [r for r in rows(table) if r["protocol"] == "headline"]
    for r in selected:
        r["arm"] = r.get("arm_id") or r["arm"]
    arms = {f"{tier}-{family}" for tier in ("base", "large") for family in ("semantic", "unranked")}
    require(len(selected) == 4 and {r["arm"] for r in selected} == arms, table)
    for row in selected:
        arm = row["arm"]
        parent = table.parent / "backbones" / f"{arm.split('-')[0]}-best.pt"
        require((ROOT / row["parent"]).resolve() == parent.resolve(), parent)
        manifest = verify_parent(parent)
        require(manifest["sha256"] == row["parent_sha256"] and
                int(row["seed"]) == manifest["seed"] == 42, arm)
        path = ROOT / row["path"]
        require(path.name == f"{arm}-best.pt", path)
        require(digest(path) == row["sha256"], path)
        state = torch.load(path, map_location="cpu", weights_only=True)
        require(state.get("parent_sha256") == row["parent_sha256"] and "sender" in state, arm)
        require(state.get("archive_sha256") == ARCHIVE_SHA256 and state.get("split_sha256") == SPLIT_SHA256, arm)
        require(state.get("seed") == 42 and state.get("epoch") == int(row["best_epoch"]), arm)
        require(any(k.startswith("splitter.") for k in state["sender"]) == arm.endswith("-semantic"), arm)
        print(arm, row["sha256"])
    return selected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retained", action="store_true", help="Check the two local development runs")
    parser.add_argument("--headline", type=Path, help="Verify four headline rows before S1")
    args = parser.parse_args()
    clips = check_source()
    if args.retained:
        check_retained(clips)
    if args.headline:
        if not args.headline.is_file():
            parser.exit(2, f"BLOCKED before S1, missing {args.headline}\n")
        check_headline(args.headline)
