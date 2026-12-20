# Feedback-Free Progressive Image Streaming
Thanh-Trung Nguyen, MSECS, VInUniversity
Submitted project for ELEC5130 - Optimization for Communication Systems

## Deliverables

| Deliverable | File |
|---|---|
| **Experiment settings** | [`configs/default.json`](configs/default.json) |
| **Distortion lookup table** | [`semsplit_masks.npz`](semsplit_masks.npz) (precomputed 256-mask MSE tables for 8 train / 20 test BrackishMOT V2 clips; `.pt` weights are excluded due to size) |
| **SemSplit codec code (train/test/model)** | [`codec/swinjscc/`](codec/swinjscc/) (`semsplit.py`, `blocks.py`, `model.py`, `packet_order.py`, `net/`, `loss/`, `UPSTREAM.json`) and [`codec/brackish_v2/`](codec/brackish_v2/) (`codec_v2.py`, `train_v2.py`, `score_p4_v2.py`, `cache_v2.py`, `train_linear_pair.py`, `unranked_order.py`, etc.) |
| **Main benchmark runner** | [`run_all.py`](run_all.py) (E0–E5 CSVs, `summary.json`, and `fig1`–`fig5`) |
| **Core source code** | [`semsplit_sim/`](semsplit_sim/) (`codec.py`, `model.py`, `optimizer.py`, `channels.py`, `engine_table.c`, `simulator.py`) |
| **Additional scripts** | [`scripts/run_blue4.py`](scripts/run_blue4.py), [`scripts/run_fairness_and_baselines.py`](scripts/run_fairness_and_baselines.py), [`scripts/run_gpu_checks.py`](scripts/run_gpu_checks.py), [`scripts/make_semsplit_viz.py`](scripts/make_semsplit_viz.py) |

## Quick Start (Reproduce All Results)

From the repository root:

```bash
# 1. Run unit tests (also compiles semsplit_sim/engine_table.so via gcc)
python3 -m unittest discover -s opt_class_prj/tests -v

# 2. Reproduce all experiments (E0–E5), CSV tables, and 300-dpi figures (~20 s, CPU-only)
python3 opt_class_prj/run_all.py

# 3. Optional: reproduce Blue-4 measured-channel evaluation, header-overhead fairness,
#    traditional baselines, RTX 4070 GPU checks, and SemSplit overview figure
#    (requires parent-repo BrackishMOT V2 weights/data and the uwa-jscc conda env)
/home/icclab/miniconda3/envs/uwa-jscc/bin/python opt_class_prj/scripts/run_blue4.py
/home/icclab/miniconda3/envs/uwa-jscc/bin/python opt_class_prj/scripts/run_fairness_and_baselines.py
/home/icclab/miniconda3/envs/uwa-jscc/bin/python opt_class_prj/scripts/run_gpu_checks.py
/home/icclab/miniconda3/envs/uwa-jscc/bin/python opt_class_prj/scripts/make_semsplit_viz.py

# 4. Smoke-test the bundled SemSplit V2 codec architecture (CPU, no checkpoints needed)
CUDA_VISIBLE_DEVICES='' PYTHONPATH=opt_class_prj/codec:opt_class_prj/codec/brackish_v2 \
  /home/icclab/miniconda3/envs/uwa-jscc/bin/python -c \
  "import torch, codec_v2; m=codec_v2.CodecV2('base', True).eval(); x=torch.rand(1,3,128,128); p=m.encode_wire(x); y=m.decode_wire(p, torch.tensor([[1,0,1,0,0,0,0,0.]])); print(p.shape, y.shape)"
```

> **Note on training/scoring the codec from scratch:** The files in [`codec/brackish_v2/`](codec/brackish_v2/) (`cache_v2.py`, `train_v2.py`, `score_p4_v2.py`) are copied verbatim from `experiments/brackish-video/` to preserve source checksums. Full training and exhaustive 256-mask scoring require the BrackishMOT archive (`brackishmot.zip`), `results/link-map/`, V1 parent checkpoints (`results/brackish-baseline-v1/`), and updating `ROOT` in `codec/brackish_v2/common_video.py` (which defaults to `parents[2]`) if run outside the original parent repo layout.

### Requirements

- **Core (steps 1–2):** Python 3.8+, `numpy`, `scipy`, `matplotlib`, `pillow`, and `gcc`.
- **Codec & optional experiments (steps 3–4):** Python 3.11+ with `torch` (CUDA for training / GPU checks), `h5py`, `timm` (optional backbone init), and `ffmpeg` (`libx264`/`libwebp_anim`).
