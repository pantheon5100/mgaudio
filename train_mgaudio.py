import argparse
import copy
import datetime
import json
import logging
import os
import random
import time
from contextlib import nullcontext

import numpy as np
import soundfile as sf
import torch
import torch.distributed as dist

from audio_ssl_encoder import get_spec_encoder
from audioldm2_vae import instantiate_first_stage_audioldm
from mgaudio_dataset import get_dataset
from mgaudio_model import SiT_models
from sampler import euler_maruyama_sampler_audio


torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def create_logger(logging_dir):
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(os.path.join(logging_dir, "log.txt")),
        ],
    )
    return logging.getLogger("mgaudio")


def setup_distributed(global_seed):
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

    seed = global_seed + rank
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    return distributed, device, rank, local_rank, world_size, seed


def cleanup_distributed(distributed):
    if distributed:
        dist.destroy_process_group()


def is_main_process(rank):
    return rank == 0


def requires_grad(model, flag=True):
    for param in model.parameters():
        param.requires_grad = flag


def unwrap_model(model):
    return model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model


@torch.no_grad()
def update_ema(ema_model, model, decay=0.9999):
    ema_params = dict(ema_model.named_parameters())
    model_params = dict(model.named_parameters())
    for name, param in model_params.items():
        ema_params[name].mul_(decay).add_(param.data, alpha=1 - decay)


def stochastic_round(value):
    lower = int(np.floor(value))
    return lower + int(random.random() < value - lower)


def autocast_context(device, mixed_precision):
    if device.type != "cuda" or mixed_precision == "no":
        return nullcontext()
    dtype = torch.float16 if mixed_precision == "fp16" else torch.bfloat16
    return torch.autocast(device_type="cuda", dtype=dtype)


class FlowMatchingLoss:
    def interpolant(self, t):
        alpha_t = 1 - t
        sigma_t = t
        d_alpha_t = -1
        d_sigma_t = 1
        return alpha_t, sigma_t, d_alpha_t, d_sigma_t

    def __call__(self, model, clean_latents, video_features, align_layer):
        time_input = torch.rand(
            (clean_latents.shape[0], 1, 1, 1),
            device=clean_latents.device,
            dtype=clean_latents.dtype,
        )
        noises = torch.randn_like(clean_latents)
        alpha_t, sigma_t, d_alpha_t, d_sigma_t = self.interpolant(time_input)

        model_input = alpha_t * clean_latents + sigma_t * noises
        model_target = d_alpha_t * clean_latents + d_sigma_t * noises
        model_output, projected_features = model(
            model_input,
            time_input.flatten(),
            mix_video_feat=video_features,
            proj_layer=align_layer,
        )

        return {
            "loss": (model_output - model_target) ** 2,
            "t": time_input,
            "x_t": model_input,
            "target": model_target,
            "model_output": model_output,
            "projected_features": projected_features,
        }


def load_checkpoint(args, model, ema, optimizer, logger, rank):
    if not args.ckpt_path:
        return 0, 0

    if is_main_process(rank):
        logger.info(f"Loading checkpoint from {args.ckpt_path}")
    checkpoint = torch.load(args.ckpt_path, map_location="cpu", weights_only=False)
    trainable_model = unwrap_model(model)
    if hasattr(trainable_model, "_orig_mod"):
        trainable_model = trainable_model._orig_mod
    trainable_model.load_state_dict(checkpoint["model"], strict=True)
    ema.load_state_dict(checkpoint["ema"], strict=True)
    optimizer.load_state_dict(checkpoint["opt"])
    return checkpoint.get("epoch", 0), checkpoint.get("step", 0)


def save_checkpoint(args, model, ema, optimizer, epoch, step, checkpoint_dir, logger):
    trainable_model = unwrap_model(model)
    if hasattr(trainable_model, "_orig_mod"):
        trainable_model = trainable_model._orig_mod
    checkpoint = {
        "model": trainable_model.state_dict(),
        "ema": ema.state_dict(),
        "opt": optimizer.state_dict(),
        "args": vars(args),
        "epoch": epoch,
        "step": step,
    }
    checkpoint_path = os.path.join(checkpoint_dir, f"{step:07d}.pt")
    torch.save(checkpoint, checkpoint_path)
    torch.save(checkpoint, os.path.join(checkpoint_dir, "latest.pt"))
    logger.info(f"Saved checkpoint to {checkpoint_path}")


def maybe_log_wandb(args, save_dir, rank):
    if args.report_to != "wandb" or not is_main_process(rank):
        return None
    import wandb

    wandb.init(
        project=args.project_name,
        name=args.exp_name,
        config=vars(copy.deepcopy(args)),
        dir=save_dir,
    )
    return wandb


def main(args):
    distributed, device, rank, local_rank, world_size, seed = setup_distributed(args.global_seed)

    os.makedirs(args.results_dir, exist_ok=True)
    save_dir = os.path.join(args.results_dir, args.exp_name)
    checkpoint_dir = os.path.join(save_dir, "checkpoints")
    visualize_dir = os.path.join(save_dir, "visualize")
    if is_main_process(rank):
        os.makedirs(checkpoint_dir, exist_ok=True)
        os.makedirs(visualize_dir, exist_ok=True)
        with open(os.path.join(save_dir, "args.json"), "w") as f:
            json.dump(vars(args), f, indent=2)
        logger = create_logger(save_dir)
        logger.info(f"Experiment directory: {save_dir}")
        logger.info(f"Seed: {seed}, world size: {world_size}")
    else:
        logger = logging.getLogger("mgaudio")

    def log_main(message):
        if is_main_process(rank):
            logger.info(message)

    loader, _, _ = get_dataset(
        data_dir=args.data_dir,
        encoder_type=args.encoder_type,
        global_seed=args.global_seed,
        global_batch_size=args.global_batch_size,
        num_workers=args.num_workers,
        world_size=world_size,
        rank=rank,
        dist_smapler=distributed,
        filelist_path=args.train_list,
        spec_dir_name=args.spec_dir_name,
        video_feature_dir_name=args.video_feature_dir_name,
        cavp_spec_dir_name=args.cavp_spec_dir_name,
        clap_spec_dir_name=args.clap_spec_dir_name,
        partition_percent=args.partition_percent,
        multisource_prob=args.multisource_prob,
    )
    log_main("Dataset loaded")

    encode_audio, _, latent2audio, _ = instantiate_first_stage_audioldm(
        device,
        ckpt_path=args.audioldm2_ckpt,
    )
    get_align_feature, align_feature_dim, align_temp_dim = get_spec_encoder(
        args.encoder_type,
        device,
        ckpt_path=args.cavp_ckpt,
    )

    latent_size = (8, 204, 16)
    model = SiT_models[args.model](
        input_size=latent_size[1:],
        in_channels=latent_size[0],
        learn_sigma=False,
        align_feature_dim=align_feature_dim,
        align_temp_dim=align_temp_dim,
    ).to(device)
    ema = copy.deepcopy(model).to(device)
    requires_grad(ema, False)

    if args.compile_model:
        log_main("Compiling model")
        model = torch.compile(model, mode="reduce-overhead", fullgraph=True, dynamic=True)

    if distributed:
        ddp_kwargs = {"device_ids": [local_rank]} if device.type == "cuda" else {}
        model = torch.nn.parallel.DistributedDataParallel(model, **ddp_kwargs)

    log_main(f"SiT parameters: {sum(p.numel() for p in model.parameters()):,}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    loss_fn = FlowMatchingLoss()

    update_ema(ema, unwrap_model(model)._orig_mod if args.compile_model else unwrap_model(model), decay=0)
    start_epoch, train_steps = load_checkpoint(args, model, ema, optimizer, logger, rank)

    model.train()
    ema.eval()
    wandb_run = maybe_log_wandb(args, save_dir, rank)

    running_loss = 0.0
    log_steps = 0
    start_time = time.time()
    stop_training = False
    log_main(f"Training for {args.epochs} epochs")

    for epoch in range(start_epoch, args.epochs):
        log_main(f"Beginning epoch {epoch}")
        for data in loader:
            with autocast_context(device, args.mixed_precision):
                mix_spec = data["mix_spec"].to(device)
                mix_video_feat = data["mix_video_feat"].to(device)

                with torch.no_grad():
                    mix_enc_spec = data["mix_enc_spec"].to(device).permute(0, 2, 1)
                    target_align_feat = get_align_feature(mix_enc_spec)
                    clean_latents = encode_audio(mix_spec)

                use_mg_loss = args.mg_start_step >= 0 and train_steps >= args.mg_start_step
                batch_size = len(mix_spec)
                num_drop = stochastic_round(args.condition_drop_prob * batch_size)
                num_mg = batch_size - num_drop if use_mg_loss else 0

                scale = torch.ones(batch_size, device=device)
                if num_mg > 0:
                    scale[:num_mg] = torch.empty(num_mg, device=device).uniform_(
                        args.mg_scale[0],
                        args.mg_scale[1],
                    )

                dropped_video_feat = mix_video_feat.clone()
                if num_drop > 0:
                    dropped_video_feat[num_mg:num_mg + num_drop] = 0
                    scale[num_mg:num_mg + num_drop] = 0

                loss_dict = loss_fn(
                    model,
                    clean_latents,
                    video_features=dropped_video_feat,
                    align_layer=args.align_layer,
                )

                if use_mg_loss and num_mg > 0:
                    t = loss_dict["t"].reshape(-1)
                    x_t = loss_dict["x_t"]
                    target = loss_dict["target"]
                    model_output = loss_dict["model_output"]
                    with torch.no_grad():
                        pred_w_cond = ema(x_t[:num_mg], t[:num_mg], mix_video_feat[:num_mg])
                        pred_wo_cond = ema(x_t[:num_mg], t[:num_mg], torch.zeros_like(mix_video_feat[:num_mg]))
                        w = torch.where(t[:num_mg] < args.mg_high, scale[:num_mg] - 1, 0)
                        target[:num_mg] = target[:num_mg] + w.view(-1, 1, 1, 1) * (pred_w_cond - pred_wo_cond)
                    loss_dict["loss"] = (target - model_output) ** 2

                denoising_loss = loss_dict["loss"].mean()
                align_loss = -torch.nn.functional.cosine_similarity(
                    loss_dict["projected_features"],
                    target_align_feat,
                    dim=-1,
                ).mean()
                loss = denoising_loss + args.align_loss_weight * align_loss

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            update_ema(
                ema,
                unwrap_model(model)._orig_mod if args.compile_model else unwrap_model(model),
                decay=args.ema_decay,
            )

            if train_steps % args.log_every == 0:
                loss_tensor = torch.tensor([loss.item(), denoising_loss.item(), align_loss.item()], device=device)
                if distributed:
                    dist.all_reduce(loss_tensor, op=dist.ReduceOp.SUM)
                    loss_tensor /= world_size
                if wandb_run is not None:
                    wandb_run.log(
                        {
                            "loss": loss_tensor[0].item(),
                            "denoising_loss": loss_tensor[1].item(),
                            "align_loss": loss_tensor[2].item(),
                            "epoch": epoch,
                            "step": train_steps,
                        },
                        step=train_steps,
                    )

            running_loss += loss.item()
            log_steps += 1
            train_steps += 1

            if train_steps % args.log_every == 0:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                elapsed = time.time() - start_time
                avg_loss = torch.tensor(running_loss / log_steps, device=device)
                if distributed:
                    dist.all_reduce(avg_loss, op=dist.ReduceOp.SUM)
                    avg_loss /= world_size
                log_main(f"(step={train_steps}) loss={avg_loss.item():.4f}, steps/sec={log_steps / elapsed:.2f}")
                running_loss = 0.0
                log_steps = 0
                start_time = time.time()

            if is_main_process(rank) and args.ckpt_every > 0 and train_steps % args.ckpt_every == 0:
                save_checkpoint(args, model, ema, optimizer, epoch, train_steps, checkpoint_dir, logger)

            if args.sample_every > 0 and train_steps % args.sample_every == 0:
                sample_dir = os.path.join(visualize_dir, f"sample_{train_steps:07d}")
                os.makedirs(sample_dir, exist_ok=True)
                with torch.no_grad(), autocast_context(device, args.mixed_precision):
                    eval_noise = torch.randn_like(clean_latents, device=device)
                    samples = euler_maruyama_sampler_audio(
                        model,
                        eval_noise,
                        mix_video_feat,
                        num_steps=args.sampling_steps,
                        cfg_scale=args.sample_cfg_scale,
                    )
                    audio = latent2audio(samples.float())
                for idx, waveform in enumerate(audio):
                    sf.write(
                        os.path.join(sample_dir, f"cfg{args.sample_cfg_scale}_rank{rank}_{idx}.wav"),
                        waveform.cpu().numpy(),
                        16000,
                    )

            if args.max_train_steps > 0 and train_steps >= args.max_train_steps:
                stop_training = True
                break

        if is_main_process(rank):
            save_checkpoint(args, model, ema, optimizer, epoch, train_steps, checkpoint_dir, logger)
        if stop_training:
            break

    cleanup_distributed(distributed)


def parse_args():
    parser = argparse.ArgumentParser(description="Train MGAudio with model-guided dual-role alignment.")
    parser.add_argument("--data-dir", type=str, default="data/preprocessed/vggsound")
    parser.add_argument("--train-list", type=str, default=None)
    parser.add_argument("--results-dir", type=str, default="outputs/train")
    parser.add_argument("--exp-name", type=str, default="mgaudio")
    parser.add_argument("--report-to", type=str, choices=["none", "wandb"], default="none")
    parser.add_argument("--project-name", type=str, default="mgaudio")

    parser.add_argument("--audioldm2-ckpt", type=str, default="pretrained/audioldm2/audioldm2-full.pth")
    parser.add_argument("--cavp-ckpt", type=str, default="pretrained/cavp/cavp_epoch66.ckpt")
    parser.add_argument("--encoder-type", type=str, choices=["cavp", "dinov2", "clap"], default="cavp")
    parser.add_argument("--spec-dir-name", type=str, default="audioldm-nfft_1024_nmel_64_len_1024_hop_160")
    parser.add_argument("--video-feature-dir-name", type=str, default="frieren_cavp_feature")
    parser.add_argument("--cavp-spec-dir-name", type=str, default="difffoley_code-nfft_1024_nmel_128_len_160000_hop_250")
    parser.add_argument("--clap-spec-dir-name", type=str, default="clap_preprocess")
    parser.add_argument("--partition-percent", type=float, default=1.0)
    parser.add_argument("--multisource-prob", type=float, default=0.5)

    parser.add_argument("--model", type=str, choices=list(SiT_models.keys()), default="SiT-B/2")
    parser.add_argument("--global-batch-size", type=int, default=256)
    parser.add_argument("--global-seed", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=1400)
    parser.add_argument("--max-train-steps", type=int, default=-1)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--mixed-precision", type=str, choices=["no", "fp16", "bf16"], default="bf16")
    parser.add_argument("--compile-model", action="store_true")
    parser.add_argument("--ckpt-path", type=str, default=None)

    parser.add_argument("--align-layer", type=int, default=8)
    parser.add_argument("--align-loss-weight", type=float, default=0.5)
    parser.add_argument("--mg-start-step", type=int, default=100000)
    parser.add_argument("--condition-drop-prob", type=float, default=0.1)
    parser.add_argument("--mg-scale", type=float, nargs=2, default=[1.45, 1.45])
    parser.add_argument("--mg-high", type=float, default=0.75)
    parser.add_argument("--ema-decay", type=float, default=0.9999)

    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--ckpt-every", type=int, default=100000)
    parser.add_argument("--sample-every", type=int, default=10000)
    parser.add_argument("--sampling-steps", type=int, default=25)
    parser.add_argument("--sample-cfg-scale", type=float, default=1.0)
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
