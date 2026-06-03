# Paper Notes

MGAudio is a video-to-audio generator built on a flow-matching Scalable Interpolant Transformer. It generates AudioLDM2 VAE latents from silent-video conditioning, then decodes latents to mel spectrograms and waveforms.

Core components:

- Flow-Based Denoising Transformer: SiT-style Transformer trained with a linear flow-matching objective on AudioLDM2 latents shaped `(8, 204, 16)`.
- Dual-Role Audio-Visual Encoder: CAVP video features condition the denoiser, while CAVP audio features supervise intermediate denoiser features through cosine alignment.
- Audio Model-Guidance: the EMA model creates a conditional-vs-unconditional guidance target during training. This is controlled by `--mg-scale`, `--mg-high`, and `--mg-start-step`.

Important implementation settings reflected in the public defaults:

- Main model: `SiT-B/2`.
- Video feature shape: 32 frames by 512 channels.
- AudioLDM2 mel input: 64 mel bins, 816 time steps after the 130560-sample training crop.
- Alignment layer: block 8 by default.
- Alignment weight: `0.5`.
- CAVP is the default alignment encoder.
- Paper-facing inference defaults use Euler-Maruyama sampling, 50 denoising steps, and CFG scale `1.45`.
- Some internal result sheets label headline verification runs as ODE Euler with 250 steps. Keep sampler, steps, NFE, and CFG explicit in any release command.

Reported paper highlights:

- Main VGGSound run: FAD around `0.40` for the 1.1M-step SiT-B/2 run.
- Data-efficiency ablation: 10% VGGSound training data remains strong, with FAD around `0.73` in the 300k-step setting.
- Encoder ablation: CAVP gives the best default FAD among DINOv2, CLAP, and CAVP alignment encoders.
