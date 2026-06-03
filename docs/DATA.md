# Data Preparation Contract

The public training code assumes preprocessing has already produced three aligned artifacts per item:

1. AudioLDM2 mel spectrograms for VAE encoding.
2. CAVP-compatible mel spectrograms for audio alignment supervision.
3. CAVP video features for conditioning.

Expected layout:

```text
data/preprocessed/vggsound/
  filelists/train.txt
  filelists/test.txt
  mel_spec/audioldm-nfft_1024_nmel_64_len_1024_hop_160/train/<item>.npy
  mel_spec/difffoley_code-nfft_1024_nmel_128_len_160000_hop_250/train/<item>.npy
  frieren_cavp_feature/train/<item>.npz
```

The item stem must match across all files. For example, a line `abc_000030` in `filelists/train.txt` maps to:

```text
mel_spec/audioldm-nfft_1024_nmel_64_len_1024_hop_160/train/abc_000030.npy
mel_spec/difffoley_code-nfft_1024_nmel_128_len_160000_hop_250/train/abc_000030.npy
frieren_cavp_feature/train/abc_000030.npz
```

The CAVP video feature file can store its array as `feat` or `arr_0`.
