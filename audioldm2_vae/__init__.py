import os
import torch
from audioldm2_vae.autoencoder import AutoencoderKL
from audioldm2_vae.utilities.model import get_vocoder as get_vocoder_
from safetensors.torch import save_file, load_file


audioldm2_vae_config =  {
        "params": {
            "sampling_rate": 16000,
            "batchsize": 4,
            "monitor": "val/rec_loss",
            "image_key": "fbank",
            "subband": 1,
            "embed_dim": 8,
            "time_shuffle": 1,
            "lossconfig": {
                "target": "audioldm2.latent_diffusion.modules.losses.LPIPSWithDiscriminator",
                "params": {
                    "disc_start": 50001,
                    "kl_weight": 1000,
                    "disc_weight": 0.5,
                    "disc_in_channels": 1,
                },
            },
            "ddconfig": {
                "double_z": True,
                "mel_bins": 64,
                "z_channels": 8,
                "resolution": 256,
                "downsample_time": False,
                "in_channels": 1,
                "out_ch": 1,
                "ch": 128,
                "ch_mult": [1, 2, 4],
                "num_res_blocks": 2,
                "attn_resolutions": [],
                "dropout": 0,
            },
        },
    }


def get_vae(ckpt_path=None):
    vae_model = AutoencoderKL(**audioldm2_vae_config["params"])
    
    if ckpt_path is not None:
        ckpt = torch.load(ckpt_path, map_location="cpu")
        vae_model.load_state_dict(ckpt["state_dict"], strict=False)

    return vae_model

def get_vocoder(ckpt_path=None):
    vocoder = get_vocoder_(None, "cpu", audioldm2_vae_config["params"]["ddconfig"]["mel_bins"])
    if ckpt_path is not None:
        ckpt = torch.load(ckpt_path, map_location="cpu")
        vocoder.load_state_dict(ckpt["state_dict"], strict=False)
    return vocoder



def instantiate_first_stage_audioldm(device, ckpt_path=None):
    # original ckpt path
    # download from https://huggingface.co/haoheliu/audioldm2-full
    # the following code convert the official checkpoint to safetensors format
    # and also remove unnecessary part only keep vae and vocoder
    ckpt_path = "pretrained/audioldm2/audioldm2-full.pth" if ckpt_path is None else ckpt_path

    safe_vae_ckpt_path = os.path.join(os.path.dirname(ckpt_path), "audioldm2-full-vae.safetensors")
    safe_vocoder_ckpt_path = os.path.join(os.path.dirname(ckpt_path), "audioldm2-full-vocoder.safetensors")

    if not os.path.exists(safe_vae_ckpt_path) or not os.path.exists(safe_vocoder_ckpt_path):
        
        ckpt = torch.load(ckpt_path, map_location="cpu")['state_dict']
        vae_state_dict = {}
        vocoder_state_dict = {}
        for k, v in ckpt.items():
            if k.startswith("first_stage_model."):
                k = k[len("first_stage_model."):]
                if k.startswith("vocoder."):
                    k = k[len("vocoder."):]
                    vocoder_state_dict[k] = v
                else:
                    vae_state_dict[k] = v

        save_file(vae_state_dict, safe_vae_ckpt_path)
        save_file(vocoder_state_dict, safe_vocoder_ckpt_path)
    else:
        vae_state_dict = load_file(safe_vae_ckpt_path, device="cpu")
        vocoder_state_dict = load_file(safe_vocoder_ckpt_path, device="cpu")
    
    vae_model = get_vae()
    vae_model.load_state_dict(vae_state_dict, strict=True)
    vae_model = vae_model.to(device)
    vae_model.eval()
    vocoder = get_vocoder()
    vocoder.load_state_dict(vocoder_state_dict, strict=True)
    vocoder = vocoder.to(device)
    vocoder.eval()

    # scale factor of original audioldm2
    scale_factor = 0.4110932946205139

    @torch.no_grad()
    def encode_audio(x):
        encoder_posterior = vae_model.encode(x)
        z = encoder_posterior.sample()
        return z * scale_factor

    @torch.no_grad()
    def decode_audio(z):
        z = 1 / scale_factor * z
        x = vae_model.decode(z)
        return x
    
    @torch.no_grad()
    def latent2audio(z, return_mel=False):
        z = 1 / scale_factor * z
        mel_spectrogram = vae_model.decode(z)
        if mel_spectrogram.dim() == 4:
            mel_spectrogram = mel_spectrogram.squeeze(1)

        waveform = vocoder(mel_spectrogram.permute(0,2,1))
        # we always cast to float32 as this does not cause significant overhead and is compatible with bfloat16
        waveform = waveform.cpu().float().squeeze(1)

        if return_mel:
            return waveform, mel_spectrogram
        else:
            return waveform

    return encode_audio, decode_audio, latent2audio, vae_model






def instantiate_first_stage_audioldm_for_training(device, ckpt_path=None):
    # original ckpt path
    # download from https://huggingface.co/haoheliu/audioldm2-full
    # the following code convert the official checkpoint to safetensors format
    # and also remove unnecessary part only keep vae and vocoder
    ckpt_path = "pretrained/audioldm2/audioldm2-full.pth" if ckpt_path is None else ckpt_path

    safe_vae_ckpt_path = os.path.join(os.path.dirname(ckpt_path), "audioldm2-full-vae.safetensors")
    safe_vocoder_ckpt_path = os.path.join(os.path.dirname(ckpt_path), "audioldm2-full-vocoder.safetensors")

    if not os.path.exists(safe_vae_ckpt_path) or not os.path.exists(safe_vocoder_ckpt_path):
        
        ckpt = torch.load(ckpt_path, map_location="cpu")['state_dict']
        vae_state_dict = {}
        vocoder_state_dict = {}
        for k, v in ckpt.items():
            if k.startswith("first_stage_model."):
                k = k[len("first_stage_model."):]
                if k.startswith("vocoder."):
                    k = k[len("vocoder."):]
                    vocoder_state_dict[k] = v
                else:
                    vae_state_dict[k] = v

        save_file(vae_state_dict, safe_vae_ckpt_path)
        save_file(vocoder_state_dict, safe_vocoder_ckpt_path)
    else:
        vae_state_dict = load_file(safe_vae_ckpt_path, device="cpu")
        vocoder_state_dict = load_file(safe_vocoder_ckpt_path, device="cpu")
    
    vae_model = get_vae()
    vae_model.load_state_dict(vae_state_dict, strict=True)
    vae_model = vae_model.to(device)
    vae_model.eval()
    vocoder = get_vocoder()
    vocoder.load_state_dict(vocoder_state_dict, strict=True)
    vocoder = vocoder.to(device)
    vocoder.eval()

    # scale factor of original audioldm2
    scale_factor = 0.4110932946205139

    # @torch.no_grad()
    # def encode_audio(x):
    #     encoder_posterior = vae_model.encode(x)
    #     z = encoder_posterior.sample()
    #     return z * scale_factor

    # @torch.no_grad()
    # def decode_audio(z):
    #     z = 1 / scale_factor * z
    #     x = vae_model.decode(z)
    #     return x
    
    # @torch.no_grad()
    # def latent2audio(z, return_mel=False):
    #     z = 1 / scale_factor * z
    #     mel_spectrogram = vae_model.decode(z)
    #     if mel_spectrogram.dim() == 4:
    #         mel_spectrogram = mel_spectrogram.squeeze(1)

    #     waveform = vocoder(mel_spectrogram.permute(0,2,1))
    #     # we always cast to float32 as this does not cause significant overhead and is compatible with bfloat16
    #     waveform = waveform.cpu().float().squeeze(1)

    #     if return_mel:
    #         return waveform, mel_spectrogram
    #     else:
    #         return waveform

    return vae_model, vocoder, scale_factor


def get_scale_factor_function(device, scale_bn=False, in_channels=None):
    if scale_bn:
        assert in_channels is not None, "in_channels must be provided when scale_bn is True"
        class ScaleFactor(torch.nn.Module):
            def __init__(self, in_channels):
                super().__init__()
                self.in_channels = in_channels
                self.bn = torch.nn.BatchNorm2d(in_channels, eps=1e-4, momentum=0.1, affine=False, track_running_stats=True)
            def forward(self, x):
                return self.bn(x)
            def de_normalize(self, x):
                latents_scale=self.bn.running_var.sqrt().view(1, self.in_channels, 1, 1)
                latents_bias=self.bn.running_mean.view(1, self.in_channels, 1, 1)
                return x * latents_scale + latents_bias
        scale_factor = ScaleFactor(in_channels).to(device)
    else:
        class ScaleFactor(torch.nn.Module):
            def __init__(self, scale_factor):
                super().__init__()
                self.scale_factor = scale_factor
            def forward(self, x):
                return x * self.scale_factor
            def de_normalize(self, x):
                return x / self.scale_factor
        scale_factor = 0.4110932946205139
        scale_factor = ScaleFactor(scale_factor).to(device)
    return scale_factor

def instantiate_first_stage_audioldm_for_vae_testing(device, ckpt_path, scale_factor=None):

    vae_model = get_vae()
    vae_state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    train_step = vae_state_dict['step']
    vae_model.load_state_dict(vae_state_dict['vae_model'], strict=True)
    vae_model = vae_model.to(device)
    for param in vae_model.parameters():
        param.requires_grad = False
    vae_model.eval()
    del vae_state_dict
    print(f"Loading VAE model from {ckpt_path}\n Trained step {train_step}")

    vocoder = get_vocoder()
    safe_vocoder_ckpt_path = "pretrained/audioldm2/audioldm2-full-vocoder.safetensors"
    vocoder_state_dict = load_file(safe_vocoder_ckpt_path, device="cpu")
    vocoder.load_state_dict(vocoder_state_dict, strict=True)
    vocoder = vocoder.to(device)
    for param in vocoder.parameters():
        param.requires_grad = False
    vocoder.eval()
    del vocoder_state_dict

    @torch.no_grad()
    def encode_audio(x):
        encoder_posterior = vae_model.encode(x)
        z = encoder_posterior.sample()
        if scale_factor is not None:
            z = scale_factor(z)

        return z

    @torch.no_grad()
    def decode_audio(z):
        if scale_factor is not None:
            z = scale_factor.de_normalize(z)
        x = vae_model.decode(z)
        return x
    
    @torch.no_grad()
    def latent2audio(z, return_mel=False):
        if scale_factor is not None:
            z = scale_factor.de_normalize(z)
        mel_spectrogram = vae_model.decode(z)
        if mel_spectrogram.dim() == 4:
            mel_spectrogram = mel_spectrogram.squeeze(1)

        waveform = vocoder(mel_spectrogram.permute(0,2,1))
        # we always cast to float32 as this does not cause significant overhead and is compatible with bfloat16
        waveform = waveform.cpu().float().squeeze(1)

        if return_mel:
            return waveform, mel_spectrogram
        else:
            return waveform

    return encode_audio, decode_audio, latent2audio
