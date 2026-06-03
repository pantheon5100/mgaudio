
---


<h1 align="center">Model-Guided Dual-Role Alignment for High-Fidelity Open-Domain Video-to-Audio Generation</h1>

<p align="center">
  <strong>Kang Zhang<sup>1,*</sup>, Trung X. Pham<sup>1,*</sup>, Suyeon Lee<sup>1</sup>, Axi Niu<sup>2</sup>, Arda Senocak<sup>3</sup>, Joon Son Chung<sup>1</sup></strong><br />
  <sup>1</sup> KAIST, <sup>2</sup> NWPU, <sup>3</sup> UNIST<br />
  <sup>*</sup> Equal contribution
</p>

---

![MGAudio method overview](assets/method.png)

## 📈 Abstract
We present MGAudio, a novel flow-based framework for open-domain video-to-audio generation, which introduces model-guided dual-role alignment as a central design principle. Unlike prior approaches that rely on classifier-based or classifier-free guidance, MGAudio enables the generative model to guide itself through a dedicated training objective designed for video-conditioned audio generation. The framework integrates three main components: (1) a scalable flow-based Transformer model, (2) a dual-role alignment mechanism where the audio-visual encoder serves both as a conditioning module and as a feature aligner to improve generation quality, and (3) a model-guided objective that enhances cross-modal coherence and audio realism.MGAudio achieves state-of-the-art performance on VGGSound, reducing FAD to 0.40, substantially surpassing the best classifier-free guidance baselines, and consistently outperforms existing methods across FD, IS, and alignment metrics. It also generalizes well to the challenging UnAV-100 benchmark. These results highlight model-guided dual-role alignment as a powerful and scalable paradigm for conditional video-to-audio generation.

Paper link: [arXiv](https://arxiv.org/abs/2510.24103)


## 🔨 Preparation

### 1. Environment Setup

Create and activate the Conda environment:

```bash
conda create -n mgaudio python=3.10 -y
conda activate mgaudio
pip install -r requirements.txt
````

### 2. Pretrained Checkpoints

Download the required pretrained checkpoints and place them under `pretrained/`:

```text
pretrained/
  audioldm2/
    audioldm2-full.pth
  cavp/
    cavp_epoch66.ckpt
```

`audioldm2-full.pth` is the full AudioLDM2 checkpoint. The CAVP checkpoint should follow the Diff-Foley CAVP release format.

On first use, the code automatically converts both checkpoints into local `safetensors` files stored next to the original checkpoint files.

### 3. Dataset Layout

Training expects precomputed mel spectrograms and video features in the following structure:

```text
data/preprocessed/vggsound/
  filelists/
    train.txt
    test.txt
  mel_spec/
    audioldm-nfft_1024_nmel_64_len_1024_hop_160/
      train/*.npy
      test/*.npy
    difffoley_code-nfft_1024_nmel_128_len_160000_hop_250/
      train/*.npy
      test/*.npy
  frieren_cavp_feature/
    train/*.npz
    test/*.npz
```

Each line in `filelists/train.txt` and `filelists/test.txt` should contain the shared item stem without a file extension.

CAVP video features should be stored as `.npz` files. The feature array may be saved under either of the following keys:

* `feat`
* `arr_0`


## 🚀 Training

Run distributed training with `torchrun`:

```bash
torchrun --nnodes=1 --nproc_per_node=8 train_mgaudio.py \
  --data-dir data/preprocessed/vggsound \
  --results-dir outputs/train \
  --exp-name mgaudio_b2 \
  --model SiT-B/2 \
  --global-batch-size 256 \
  --encoder-type cavp \
  --audioldm2-ckpt pretrained/audioldm2/audioldm2-full.pth \
  --cavp-ckpt pretrained/cavp/cavp_epoch66.ckpt
```

Paper-aligned default settings:

```text
--model SiT-B/2
--align-loss-weight 0.5
--mg-scale 1.45 1.45
--mg-start-step 100000
--condition-drop-prob 0.1
```



## 🎧 Inference

Generate audio from precomputed video features:

```bash
torchrun --nnodes=1 --nproc_per_node=1 infer_mgaudio.py \
  --ckpt-path outputs/train/mgaudio_b2/checkpoints/latest.pt \
  --video-feats-dir data/preprocessed/vggsound/frieren_cavp_feature/test \
  --output-dir outputs/infer/mgaudio_b2 \
  --model SiT-B/2 \
  --sampler sde_euler_maruyama \
  --sampling-steps 50 \
  --cfg-scale 1.45 \
  --audioldm2-ckpt pretrained/audioldm2/audioldm2-full.pth
```


## 📊 Evaluation

To compute AudioLDM-style FAD, FD, IS, and KL metrics:

```bash
python eval_audioldm_metrics.py \
  --pred-audio-dir outputs/infer/mgaudio_b2/audio \
  --gt-audio-dir data/preprocessed/vggsound/audio/test \
  --output-json outputs/eval/mgaudio_b2_audioldm.json \
  --backbone cnn14
```

Alignment accuracy and MMAudio-style appendix metrics require their corresponding external metric packages and checkpoints. These evaluations are intentionally kept separate from the core generation release.


## 🙏 Acknowledgements

This release builds on public implementations and benchmark tooling from the following projects:

* [MG](https://github.com/tzco/Diffusion-wo-CFG)
* [REPA](https://github.com/sihyun-yu/REPA)
* [AudioLDM2](https://github.com/haoheliu/audioldm2)
* [Diff-Foley](https://github.com/luosiallen/Diff-Foley)

We thank the authors of these projects for making their code and resources publicly available.


## Citation

```bibtex
@inproceedings{
zhang2026modelguided,
title={Model-Guided Dual-Role Alignment for High-Fidelity Open-Domain Video-to-Audio Generation},
author={Kang Zhang and Trung X. Pham and Suyeon Lee and Axi Niu and Arda Senocak and Joon Son Chung},
booktitle={The Thirty-ninth Annual Conference on Neural Information Processing Systems},
year={2025},
url={https://openreview.net/forum?id=02qdHz1LU0}
}
```

