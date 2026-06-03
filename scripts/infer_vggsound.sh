#!/usr/bin/env bash
set -euo pipefail

torchrun --nnodes=1 --nproc_per_node=1 infer_mgaudio.py \
  --ckpt-path outputs/train/mgaudio_b2/checkpoints/latest.pt \
  --video-feats-dir data/preprocessed/vggsound/frieren_cavp_feature/test \
  --output-dir outputs/infer/mgaudio_b2 \
  --model SiT-B/2 \
  --sampler sde_euler_maruyama \
  --sampling-steps 50 \
  --cfg-scale 1.45 \
  --audioldm2-ckpt pretrained/audioldm2/audioldm2-full.pth
