import torch

from mgaudio_model import SiT_models
from sampler import euler_sampler


def test_tiny_model_forward_and_sampler():
    model = SiT_models["SiT-Tiny/2"](
        input_size=(204, 16),
        in_channels=8,
        learn_sigma=False,
        align_feature_dim=512,
        align_temp_dim=32,
    )
    model.eval()
    latents = torch.randn(1, 8, 204, 16)
    timesteps = torch.rand(1)
    video_features = torch.randn(1, 32, 512)

    with torch.no_grad():
        output, projected = model(latents, timesteps, mix_video_feat=video_features, proj_layer=1)
        sampled = euler_sampler(model, latents, video_features, num_steps=2, cfg_scale=1.0)

    assert output.shape == latents.shape
    assert projected.shape == (1, 32, 512)
    assert sampled.shape == latents.shape


if __name__ == "__main__":
    test_tiny_model_forward_and_sampler()
