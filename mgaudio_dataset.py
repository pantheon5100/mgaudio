import os
from pathlib import Path

import numpy as np
import torch
import random
import math

from torch.utils.data import DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler

class MGAudioDataset(Dataset):
    def __init__(
            self, 
            split, 
            data_dir, 
            encoder_type="", 
            filelist_path=None,
            spec_dir_name="audioldm-nfft_1024_nmel_64_len_1024_hop_160",
            video_feature_dir_name="frieren_cavp_feature",
            cavp_spec_dir_name="difffoley_code-nfft_1024_nmel_128_len_160000_hop_250",
            clap_spec_dir_name="clap_preprocess",
            partition_percent=1,
            multisource_prob=0.5,
            ):
        super().__init__()

        self.multisource_prob = multisource_prob
        assert multisource_prob >= 0 and multisource_prob <= 1, "multisource_prob should be between 0 and 1"
        
        if split == "train":
            self.split = "train"
        elif split in ["valid", "test"]:
            self.split = "test"
        else:
            raise ValueError(f"Unsupported split: {split}")

        self.min_duration = 2
        self.sr = 16000
        self.duration = 10
        self.truncate = 130560
        self.fps = 4
        self.fix_frames = False
        self.hop_len = 160
        self.enc_spec_hop_len = 250

        self.enc_spec_len = self.sr * self.duration / self.enc_spec_hop_len
        self.spec_len = self.sr * self.duration / self.hop_len
        self.vid_feat_len = self.fps * self.duration

        data_dir = Path(data_dir)
        dataset_spec_dir = data_dir / "mel_spec" / spec_dir_name / self.split
        dataset_feat_dir = data_dir / video_feature_dir_name / self.split
        data_list_name_path = Path(filelist_path) if filelist_path else data_dir / "filelists" / f"{self.split}.txt"
        with open(data_list_name_path, "r") as f:
            data_list = [self._normalize_item_name(line.strip()) for line in f if line.strip()]

            assert partition_percent <= 1, "Partition percent should be less than or equal to 1"
            if partition_percent < 1 and partition_percent > 0:
                data_list = data_list[:int(len(data_list) * partition_percent)]
                print(f"Partition Percent: {partition_percent}  Sample Num: {len(data_list)}")
            else:
                print(f"Sample Num: {len(data_list)}")

            self.data_list = data_list
            self.spec_list = [str(dataset_spec_dir / f"{name}.npy") for name in data_list]
            self.feat_list = [str(dataset_feat_dir / f"{name}.npz") for name in data_list]

        self.encoder_type = encoder_type
        if encoder_type == "cavp" or encoder_type == "dinov2":
            encoder_spec_root = data_dir / "mel_spec" / cavp_spec_dir_name / self.split
            self.enc_spec_hop_len = 250
            self.enc_spec_len = self.sr * self.duration / self.enc_spec_hop_len
            self.enc_spec_list = [str(encoder_spec_root / f"{name}.npy") for name in data_list]

        elif encoder_type == "clap":
            encoder_spec_root = data_dir / "mel_spec" / clap_spec_dir_name / self.split
            self.enc_spec_hop_len = 480
            sr = 48000
            self.enc_spec_len = sr * self.duration / self.enc_spec_hop_len
            self.enc_spec_list = [str(encoder_spec_root / f"{name}.npy") for name in data_list]

        else:
            self.enc_spec_list = []

        print('Split: {}  Sample Num: {}'.format(split, len(self.data_list)))
        print(f"Length of spec: {len(self.spec_list)}")
        print(f"Length of enc_spec: {len(self.enc_spec_list)}")
        print(f"Length of vid_feat: {len(self.feat_list)}")
        
    def __len__(self):
        return len(self.data_list)

    @staticmethod
    def _normalize_item_name(item):
        suffixes = [".wav", ".mp4", ".npy", ".npz"]
        for suffix in suffixes:
            if item.endswith(suffix):
                return item[:-len(suffix)]
        return item

    @staticmethod
    def _load_feature_npz(video_feat_path):
        with np.load(video_feat_path) as data:
            if "feat" in data:
                return data["feat"].astype(np.float32)
            if "arr_0" in data:
                return data["arr_0"].astype(np.float32)
            first_key = data.files[0]
            return data[first_key].astype(np.float32)
    
    def load_spec_and_feat(self, spec_path, video_feat_path):
        """Load audio spec and video feat"""
        spec_raw = np.load(spec_path).astype(np.float32).T                    # channel: 1
        video_feat = self._load_feature_npz(video_feat_path)
        
        # Padding the samples:
        spec_len = self.sr * self.duration / self.hop_len
        if spec_raw.shape[1] < spec_len:
            spec_raw = np.tile(spec_raw, math.ceil(spec_len / spec_raw.shape[1]))
        spec_raw = spec_raw[:, :int(spec_len)]
        
        feat_len = self.fps * self.duration
        if video_feat.shape[0] < feat_len:
            video_feat = np.tile(video_feat, (math.ceil(feat_len / video_feat.shape[0]), 1))
        video_feat = video_feat[:int(feat_len)]
        return spec_raw, video_feat

    def load_spec_enc_spec_and_feat(self, spec_path, enc_spec_path, video_feat_path):
        """Load audio spec and video feat"""
        spec_raw = np.load(spec_path).astype(np.float32).T                    # channel: 1

        # Padding the samples:
        if spec_raw.shape[1] < self.spec_len:
            spec_raw = np.tile(spec_raw, math.ceil(self.spec_len / spec_raw.shape[1]))
        spec_raw = spec_raw[:, :int(self.spec_len)]

        if self.encoder_type == "":
            enc_spec_raw = None
        # elif self.encoder_type == "cavp" or self.encoder_type == "dinov2":
        else:
            enc_spec_raw = np.load(enc_spec_path).astype(np.float32)                    # channel: 1
            if self.encoder_type == "clap":
                enc_spec_raw = enc_spec_raw.T
            # Padding the encoder spec:
            if enc_spec_raw.shape[1] < self.enc_spec_len:
                enc_spec_raw = np.tile(enc_spec_raw, math.ceil(self.enc_spec_len / enc_spec_raw.shape[1]))
            enc_spec_raw = enc_spec_raw[:, :int(self.enc_spec_len)]
        
        video_feat = self._load_feature_npz(video_feat_path)
        if video_feat.shape[0] < self.vid_feat_len:
            video_feat = np.tile(video_feat, (math.ceil(self.vid_feat_len / video_feat.shape[0]), 1))
        video_feat = video_feat[:int(self.vid_feat_len)]

        return spec_raw, enc_spec_raw, video_feat

    def single_source(self, spec1=None, enc_spec1=None, video_feat1=None):
        """
        Return single source spec and video feat
        Randomly truncate the audio spec and video feat
        """
        # spec1:
        if not self.fix_frames:
            start_idx = random.randint(0, self.sr * self.duration - self.truncate - 1)
        else:
            start_idx = 0

        # Spec Start & Truncate:
        spec_start = int(start_idx / self.hop_len)
        spec_truncate = int(self.truncate / self.hop_len)
        spec1 = spec1[:, spec_start : spec_start + spec_truncate]

        if self.encoder_type == "":
            enc_spec1 = None
        elif self.encoder_type == "clap":
            enc_spec1 = enc_spec1[:, spec_start : spec_start + spec_truncate]

        # elif self.encoder_type == "cavp" or self.encoder_type == "dinov2":
        else:
            # Enc_Spec Truncate:
            enc_spec_start = int(start_idx / self.enc_spec_hop_len)
            enc_spec_truncate = int(self.truncate / self.enc_spec_hop_len)
            enc_spec1 = enc_spec1[:, enc_spec_start : enc_spec_start + enc_spec_truncate]
            assert enc_spec1.shape[1] == int(self.truncate / self.enc_spec_hop_len)

        # video_feat truncate:
        start_frame = int(self.fps * start_idx / self.sr)
        truncate_frame = int(self.fps * self.truncate / self.sr)
        video_feat1 = video_feat1[start_frame: start_frame + truncate_frame]

        return spec1, enc_spec1, video_feat1

    def two_sources(self, spec1=None, spec2=None, enc_spec1=None, enc_spec2=None, video_feat1=None, video_feat2=None):
        """
        Return two sources spec and video feat
        """
        total_spec_len = int(self.truncate / self.hop_len)
        # Random Trucate len:
        spec1_truncate_len = random.randint(self.min_duration * self.sr // self.hop_len, total_spec_len - self.min_duration * self.sr // self.hop_len - 1)
        spec2_truncate_len = total_spec_len - spec1_truncate_len
        # Sample spec clip:
        spec_start1 = random.randint(0, total_spec_len - spec1_truncate_len - 1)
        spec_start2 = random.randint(0, total_spec_len - spec2_truncate_len - 1)
        spec_end1, spec_end2 = spec_start1 + spec1_truncate_len, spec_start2 + spec2_truncate_len
        # Truncate spec:
        spec1, spec2 = spec1[:, spec_start1 : spec_end1], spec2[:, spec_start2 : spec_end2]
        concat_audio_spec = np.concatenate([spec1, spec2], axis=1)
        
        if self.encoder_type == "":
            concat_enc_spec = None
        elif self.encoder_type == "clap":
            enc_spec1, enc_spec2 = enc_spec1[:, spec_start1 : spec_end1], enc_spec2[:, spec_start2 : spec_end2]
            concat_enc_spec = np.concatenate([enc_spec1, enc_spec2], axis=1)
        # elif self.encoder_type == "cavp" or self.encoder_type == "dinov2":
        else:
            # Truncate enc_spec:
            total_enc_spec_len = int(self.truncate / self.enc_spec_hop_len)
            enc_spec1_truncate_len = int(spec1_truncate_len * self.hop_len / self.enc_spec_hop_len)
            enc_spec2_truncate_len = total_enc_spec_len - enc_spec1_truncate_len
            enc_spec_start1 = int(spec_start1 * self.hop_len / self.enc_spec_hop_len)
            enc_spec_start2 = int(spec_start2 * self.hop_len / self.enc_spec_hop_len)
            enc_spec_end1, enc_spec_end2 = enc_spec_start1 + enc_spec1_truncate_len, enc_spec_start2 + enc_spec2_truncate_len
            enc_spec1, enc_spec2 = enc_spec1[:, enc_spec_start1 : enc_spec_end1], enc_spec2[:, enc_spec_start2 : enc_spec_end2]
            concat_enc_spec = np.concatenate([enc_spec1, enc_spec2], axis=1)
            assert concat_enc_spec.shape[1] == total_enc_spec_len

        # Concat Video Feat:
        start1_frame, truncate1_frame = int(self.fps * spec_start1 * self.hop_len / self.sr), int(self.fps * spec1_truncate_len * self.hop_len / self.sr)
        start2_frame, truncate2_frame = int(self.fps * spec_start2 * self.hop_len / self.sr), int(self.fps * self.truncate / self.sr) - truncate1_frame
        video_feat1, video_feat2 = video_feat1[start1_frame : start1_frame + truncate1_frame], video_feat2[start2_frame : start2_frame + truncate2_frame]
        concat_video_feat = np.concatenate([video_feat1, video_feat2])

        return concat_audio_spec, concat_enc_spec, concat_video_feat

    def __getitem__(self, idx):
        audio_name = self.data_list[idx]
        spec_npy_path1 = self.spec_list[idx]
        enc_spec_npy_path1 = self.enc_spec_list[idx] if self.enc_spec_list else None
        video_feat_path1 = self.feat_list[idx]
        # Load the Spec and Feat:
        spec1, enc_spec1, video_feat1 = self.load_spec_enc_spec_and_feat(spec_npy_path1, enc_spec_npy_path1, video_feat_path1)

        # multi-source augmentation with 50% probability
        if random.uniform(0, 1) <= self.multisource_prob or len(self.data_list) == 1:
            mix_spec, mix_enc_spec, mix_video_feat = self.single_source(spec1=spec1, enc_spec1=enc_spec1, video_feat1=video_feat1)
        else:
            random_idx = idx
            while random_idx == idx:
                random_idx = random.randint(0, len(self.data_list)-1)
            audio_name = f"{audio_name},{self.data_list[random_idx]}"
            spec_npy_path2 = self.spec_list[random_idx]
            enc_spec_npy_path2 = self.enc_spec_list[random_idx] if self.enc_spec_list else None
            video_feat_path2 = self.feat_list[random_idx]

            spec2, enc_spec2, video_feat2 = self.load_spec_enc_spec_and_feat(spec_npy_path2, enc_spec_npy_path2, video_feat_path2)
            mix_spec, mix_enc_spec, mix_video_feat = self.two_sources(spec1=spec1, spec2=spec2, enc_spec1=enc_spec1, enc_spec2=enc_spec2, video_feat1=video_feat1, video_feat2=video_feat2)
        
        # T x C
        mix_spec = torch.from_numpy(mix_spec).contiguous().T.unsqueeze(0) # 1 x 816 x 64
        mix_video_feat = torch.from_numpy(mix_video_feat).contiguous() # 32 x 512

        data_dict = {}
        data_dict['mix_spec'] = mix_spec
        data_dict['mix_video_feat'] = mix_video_feat
        data_dict['audio_name'] = audio_name

        if self.encoder_type == "":
            mix_enc_spec = None
        # elif self.encoder_type == "cavp" or self.encoder_type == "dinov2":
        else:
            mix_enc_spec = torch.from_numpy(mix_enc_spec).contiguous().T # 1522 x 128
            data_dict['mix_enc_spec'] = mix_enc_spec

        return data_dict

def get_dataset(
        data_dir, 
        encoder_type,
        global_seed,
        global_batch_size,
        num_workers,
        world_size, 
        rank,
        dist_smapler=False,
        filelist_path=None,
        spec_dir_name="audioldm-nfft_1024_nmel_64_len_1024_hop_160",
        video_feature_dir_name="frieren_cavp_feature",
        cavp_spec_dir_name="difffoley_code-nfft_1024_nmel_128_len_160000_hop_250",
        clap_spec_dir_name="clap_preprocess",
        partition_percent=1,
        multisource_prob=0.5,
    ):
    dataset_train = MGAudioDataset(
        split='train',
        data_dir=data_dir,
        encoder_type=encoder_type,
        filelist_path=filelist_path,
        spec_dir_name=spec_dir_name,
        video_feature_dir_name=video_feature_dir_name,
        cavp_spec_dir_name=cavp_spec_dir_name,
        clap_spec_dir_name=clap_spec_dir_name,
        partition_percent=partition_percent,
        multisource_prob=multisource_prob,
        )
    
    if dist_smapler:
        sampler = DistributedSampler(
            dataset_train,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
            seed=global_seed
        )

    loader_train = torch.utils.data.DataLoader(
        dataset_train,
        batch_size=global_batch_size // world_size,
        shuffle=None if dist_smapler else True,
        sampler=sampler if dist_smapler else None,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )

    return loader_train, dataset_train, len(loader_train)


audio_video_spec_fullset_Dataset = MGAudioDataset
