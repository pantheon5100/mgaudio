#!/usr/bin/env bash
set -euo pipefail

torchrun --nnodes=1 --nproc_per_node=8 train_mgaudio.py \
  --data-dir data/preprocessed/vggsound \
  --results-dir outputs/train \
  --exp-name mgaudio_b2 \
  --model SiT-B/2 \
  --global-batch-size 256 \
  --encoder-type cavp \
  --audioldm2-ckpt pretrained/audioldm2/audioldm2-full.pth \
  --cavp-ckpt pretrained/cavp/cavp_epoch66.ckpt
