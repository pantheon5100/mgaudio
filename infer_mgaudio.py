import argparse
import datetime
import logging
import os
import random
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.distributed as dist

from audioldm2_vae import instantiate_first_stage_audioldm
from mgaudio_model import SiT_models
from sampler import euler_maruyama_sampler_audio, euler_sampler


torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def setup_distributed(seed):
    distributed = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    if distributed:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend, timeout=datetime.timedelta(seconds=86400))
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        world_size = int(os.environ["WORLD_SIZE"])
    else:
        rank = 0
        local_rank = 0
        world_size = 1

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device("cpu")

    seed = seed + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    return distributed, device, rank, world_size


def cleanup_distributed(distributed):
    if distributed:
        dist.destroy_process_group()


def autocast_context(device, mixed_precision):
    if device.type != "cuda" or mixed_precision == "no":
        return nullcontext()
    dtype = torch.float16 if mixed_precision == "fp16" else torch.bfloat16
    return torch.autocast(device_type="cuda", dtype=dtype)


def load_video_feature(path, num_frames):
    with np.load(path) as data:
        if "feat" in data:
            feature = data["feat"]
        elif "arr_0" in data:
            feature = data["arr_0"]
        else:
            feature = data[data.files[0]]
    feature = feature.astype(np.float32)
    if feature.shape[0] < num_frames:
        repeats = int(np.ceil(num_frames / feature.shape[0]))
        feature = np.tile(feature, (repeats, 1))
    return feature[:num_frames]


def load_model(args, device):
    latent_size = (8, 204, 16)
    model = SiT_models[args.model](
        input_size=latent_size[1:],
        in_channels=latent_size[0],
        learn_sigma=False,
    ).to(device)

    checkpoint = torch.load(args.ckpt_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint.get("ema", checkpoint.get("model", checkpoint))
    cleaned_state = {}
    for key, value in state_dict.items():
        key = key.removeprefix("module.")
        if key.startswith("sit_projector"):
            continue
        cleaned_state[key] = value
    missing, unexpected = model.load_state_dict(cleaned_state, strict=False)
    train_step = checkpoint.get("step", 0) if isinstance(checkpoint, dict) else 0
    if unexpected:
        logging.warning("Unexpected checkpoint keys: %s", unexpected)
    if missing:
        ignored = [key for key in missing if key.startswith("sit_projector")]
        real_missing = [key for key in missing if not key.startswith("sit_projector")]
        if real_missing:
            raise RuntimeError(f"Missing checkpoint keys: {real_missing}")
        logging.info("Ignored training-only projector keys: %s", ignored)
    model.eval()
    return model, train_step


def main(args):
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    distributed, device, rank, world_size = setup_distributed(args.seed)
    output_dir = Path(args.output_dir)
    audio_dir = output_dir / "audio"
    mel_dir = output_dir / "mel"
    if rank == 0:
        audio_dir.mkdir(parents=True, exist_ok=True)
        if args.save_mel:
            mel_dir.mkdir(parents=True, exist_ok=True)

    model, train_step = load_model(args, device)
    _, _, latent2audio, _ = instantiate_first_stage_audioldm(device, ckpt_path=args.audioldm2_ckpt)

    feature_paths = sorted(Path(args.video_feats_dir).glob("*.npz"))
    if args.max_samples > 0:
        feature_paths = feature_paths[:args.max_samples]
    feature_paths = feature_paths[rank::world_size]
    logging.info("Rank %s processing %s feature files", rank, len(feature_paths))

    latent_size = (8, 204, 16)
    sampler = euler_sampler if args.sampler == "ode_euler" else euler_maruyama_sampler_audio

    for start in range(0, len(feature_paths), args.batch_size):
        batch_paths = feature_paths[start:start + args.batch_size]
        video_features = [
            torch.from_numpy(load_video_feature(path, args.num_frames)).contiguous()
            for path in batch_paths
        ]
        video_features = torch.stack(video_features, dim=0).to(device)

        for sample_idx in range(args.num_samples):
            with torch.no_grad(), autocast_context(device, args.mixed_precision):
                noise = torch.randn((len(batch_paths), *latent_size), device=device)
                latents = sampler(
                    model,
                    noise,
                    video_features,
                    num_steps=args.sampling_steps,
                    cfg_scale=args.cfg_scale,
                )
                audio, mel_spectrogram = latent2audio(latents.float(), return_mel=True)

            suffix = "" if sample_idx == 0 else f"_sample{sample_idx:02d}"
            for idx, path in enumerate(batch_paths):
                stem = path.stem
                sf.write(audio_dir / f"{stem}{suffix}.wav", audio[idx].numpy(), 16000)
                if args.save_mel:
                    np.save(mel_dir / f"{stem}{suffix}.npy", mel_spectrogram[idx].float().cpu().numpy())

    if rank == 0:
        logging.info("Inference done. Checkpoint step: %s. Output: %s", train_step, output_dir)
    cleanup_distributed(distributed)


def parse_args():
    parser = argparse.ArgumentParser(description="Generate audio from precomputed CAVP video features.")
    parser.add_argument("--ckpt-path", required=True, type=str)
    parser.add_argument("--video-feats-dir", required=True, type=str)
    parser.add_argument("--output-dir", type=str, default="outputs/infer")
    parser.add_argument("--audioldm2-ckpt", type=str, default="pretrained/audioldm2/audioldm2-full.pth")
    parser.add_argument("--model", type=str, choices=list(SiT_models.keys()), default="SiT-B/2")
    parser.add_argument("--sampler", type=str, choices=["ode_euler", "sde_euler_maruyama"], default="sde_euler_maruyama")
    parser.add_argument("--sampling-steps", type=int, default=50)
    parser.add_argument("--cfg-scale", type=float, default=1.45)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-samples", type=int, default=1)
    parser.add_argument("--num-frames", type=int, default=32)
    parser.add_argument("--max-samples", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--mixed-precision", type=str, choices=["no", "fp16", "bf16"], default="bf16")
    parser.add_argument("--save-mel", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
