import torch


def get_spec_encoder(encoder_type, device, ckpt_path=None):
    if encoder_type == "cavp":
        from audio_ssl_encoder.cavp.cavp_model import CAVP_Inference
        ckpt_path = "pretrained/cavp/cavp_epoch66.ckpt" if ckpt_path is None else ckpt_path
        cavp_model = CAVP_Inference(ckpt_path=ckpt_path).to(device)
        for param in cavp_model.parameters():
            param.requires_grad = False

        cavp_model.eval()
        feature_dim = 512
        temp_dim = 32

        @torch.no_grad()
        def get_align_feature(spec):
            """
            spec: B x Mel_num x T
            return: B x C
            """
            spec_features = cavp_model.encode_spec(spec, normalize=False, pool=False)
            return spec_features.squeeze(1)
        
        # number of parameters
        num_params = sum(p.numel() for p in cavp_model.spec_encoder.parameters())
        print(f"CAVP model spec_encoder has {num_params} trainable parameters.")

    elif encoder_type == "clap":

        import laion_clap
        model = laion_clap.CLAP_Module(enable_fusion=False)
        # number of parameters
        num_params = sum(p.numel() for p in model.model.audio_branch.parameters())
        print(f"CLAP model has {num_params} trainable parameters.")
        model.load_ckpt() # download the default pretrained checkpoint.

        model = model.to(device)
        model.eval()

        @torch.no_grad()
        def get_align_feature(spec):
            """
            spec: B x Mel_num x T
            return: B x C
            """
            spec = spec.unsqueeze(3) # B x Mel_num x T x 1
            spec = model.model.audio_branch.bn0(spec)
            spec = spec.transpose(1, 3) # B x 1 x T x Mel_num
            spec = model.model.audio_branch.reshape_wav2img(spec)
            fine_grained_embedding = model.model.audio_branch.forward_features(spec)["fine_grained_embedding"]
            
            return fine_grained_embedding.squeeze(1)
        feature_dim = 768
        temp_dim = 1024

    elif encoder_type == "dinov2":
        import timm
        from timm.data import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
        from torchvision.transforms import Normalize

        encoder = torch.hub.load('facebookresearch/dinov2', f'dinov2_vitb14')
        del encoder.head
        resolution = 512
        patch_resolution = 16 * (resolution // 256)
        encoder.pos_embed.data = timm.layers.pos_embed.resample_abs_pos_embed(
            encoder.pos_embed.data, [patch_resolution, patch_resolution],
        )
        encoder.head = torch.nn.Identity()
        encoder = encoder.to(device)
        encoder.eval()

        feature_dim = 768
        temp_dim = 1024
    
        @torch.no_grad()
        def get_align_feature(spec):
            """
            spec: B x Mel_num x T
            return: B x C
            """
            spec = spec.unsqueeze(1).repeat(1,3,1,1)
            spec = Normalize(IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD)(spec)
            spec = torch.nn.functional.interpolate(spec, 224 * (resolution // 256), mode='bicubic')
            # resize the input to the expected size
            # spec = torch.nn.functional.interpolate(spec, size=(resolution, resolution), mode='bilinear', align_corners=False)
            # normalize the input

            spec_features = encoder.forward_features(spec)
            return spec_features['x_norm_patchtokens']
        # number of parameters
        num_params = sum(p.numel() for p in encoder.parameters())
        print(f"DINOv2 model has {num_params} trainable parameters.")

    return get_align_feature, feature_dim, temp_dim

def num_parameters():
    # check number of parameters for each encoder
    encoders = ["clap"]
    for encoder in encoders:
        get_align_feature, feature_dim, temp_dim = get_spec_encoder(encoder, torch.device("cpu"))
        print(f"{encoder} feature dim: {feature_dim}, temp dim: {temp_dim}")
        

