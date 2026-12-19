import os
import json
import math
import random
import logging
import torch
import torchaudio
import torchaudio.functional as AF

from pathlib import Path

AUDIO_CONFIG_PATH = Path(__file__).with_name("defaults") / "audio-config.json"

with open(AUDIO_CONFIG_PATH, "r") as _f:
    _AUDIO_CONFIG = json.load(_f)

TRANSCRIPTION_SAMPLE_RATE: int = _AUDIO_CONFIG["transcription_sample_rate"]
CODEC_SAMPLE_RATE: int = _AUDIO_CONFIG["codec_sample_rate"]
CODEC_HOP_SAMPLES: int = _AUDIO_CONFIG["codec_hop_samples"]

# The default CUDA cuFFT plan cache holds 4096 plans. Reverb sees many batch
# sizes and impulse lengths, so those cached plans can retain tens of GiB of
# device memory and eventually make cuFFT fail with CUFFT_INTERNAL_ERROR.
CUDA_FFT_PLAN_CACHE_MAX_SIZE = 8


class AudioTransform(torch.nn.Module):
    def __init__(
        self,
        sample_rate: int,
    ):
        super().__init__()

        aug = _AUDIO_CONFIG["aug"]
        self.sample_rate = sample_rate
        self.reverb_ratio = aug["reverb_ratio"]
        self.noise_ratio = aug["noise_ratio"]
        self.eq_ratio = aug["eq_ratio"]
        self.distort_ratio = aug["distort_ratio"]
        self.clip_ratio = aug["clip_ratio"]
        self.pitch_shift_ratio = aug["pitch_shift_ratio"]
        self.min_snr = aug["min_snr"]
        self.max_snr = aug["max_snr"]
        self.min_dist_gain = aug["min_dist_gain"]
        self.max_dist_gain = aug["max_dist_gain"]
        self.min_clip_gain_db = aug["min_clip_gain_db"]
        self.max_clip_gain_db = aug["max_clip_gain_db"]
        self.hp_cutoff_range = aug["hp_cutoff_range"]
        self.lp_cutoff_range = aug["lp_cutoff_range"]
        self.eq_num_bands_range = aug["eq_num_bands_range"]
        self.eq_center_freq_range = aug["eq_center_freq_range"]
        self.eq_gain_db_range = aug["eq_gain_db_range"]
        self.eq_q_range = aug["eq_q_range"]
        self.pitch_shift_cents_range = aug["pitch_shift_cents_range"]

        assets_dir = Path(
            os.environ.get("PIANOPOET_AUGMENTATION_DIR", "assets")
        )
        impulse_dir = assets_dir / "impulse"
        noise_dir = assets_dir / "noise"

        impulse_paths = self._get_paths(impulse_dir)
        noise_paths = self._get_paths(noise_dir)

        self.num_impulse = 0
        for idx, impulse in enumerate(self._load_impulses(impulse_paths)):
            self.register_buffer(f"impulse_{idx}", impulse, persistent=False)
            self.num_impulse += 1

        self.num_noise = 0
        for idx, noise in enumerate(self._load_noises(noise_paths)):
            self.register_buffer(f"noise_{idx}", noise, persistent=False)
            self.num_noise += 1

        if self.num_noise == 0:
            logging.warning(f"No noise audio loaded from {noise_dir}")
        if self.num_impulse == 0:
            logging.warning(f"No impulse audio loaded from {impulse_dir}")

    def _get_paths(self, dir_path: Path) -> list[str]:
        return [str(path) for path in dir_path.glob("*") if path.is_file()]

    def _load_impulses(self, impulse_paths: list[str]):
        min_samples = self.sample_rate // 10  # 0.1 seconds
        impulses = []
        for path in impulse_paths:
            wav, sr = torchaudio.load_with_torchcodec(path)
            wav = AF.resample(wav, orig_freq=sr, new_freq=self.sample_rate)
            wav = wav.mean(0, keepdim=True)[:, : 5 * self.sample_rate]

            if wav.shape[-1] < min_samples:
                logging.warning(
                    f"Skipping short impulse ({wav.shape[-1]} samples): {path}"
                )
                continue

            # Unit-energy normalization keeps reverb level stable across IRs.
            wav = wav - wav.mean(dim=-1, keepdim=True)
            norm = torch.linalg.vector_norm(wav, ord=2)
            if not torch.isfinite(norm) or norm < 1e-8:
                logging.warning(f"Skipping silent/invalid impulse: {path}")
                continue

            wav = wav / norm
            impulses.append(wav)

        return impulses

    def _load_noises(self, noise_paths: list[str]):
        noises = []
        for path in noise_paths:
            wav, sr = torchaudio.load_with_torchcodec(path)
            wav = AF.resample(wav, orig_freq=sr, new_freq=self.sample_rate)
            wav = wav.mean(0, keepdim=True)
            noises.append(wav)

        return noises

    def _prepare_noise(
        self, noise: torch.Tensor, target_len: int
    ) -> torch.Tensor:
        noise_len = noise.shape[-1]
        if noise_len >= target_len:
            start = random.randint(0, noise_len - target_len)

            return noise[..., start : start + target_len]
        else:
            # Randomly place short noise inside a zero-padded buffer.
            result = torch.zeros(
                noise.shape[:-1] + (target_len,),
                device=noise.device,
                dtype=noise.dtype,
            )
            start = random.randint(0, target_len - noise_len)
            result[..., start : start + noise_len] = noise

            return result

    def apply_reverb(self, wav: torch.Tensor) -> torch.Tensor:
        if self.num_impulse == 0:
            logging.warning(
                "No files in assets/impulse - skipping apply_reverb"
            )

            return wav

        batch_size, num_samples = wav.shape

        if wav.device.type == "cuda":
            device_idx = wav.device.index
            assert device_idx is not None
            plan_cache = torch.backends.cuda.cufft_plan_cache[device_idx]
            if plan_cache.max_size > CUDA_FFT_PLAN_CACHE_MAX_SIZE:
                plan_cache.max_size = CUDA_FFT_PLAN_CACHE_MAX_SIZE

        reverb_strength = torch.tensor(
            [random.uniform(0, 1) for _ in range(batch_size)],
            device=wav.device,
            dtype=wav.dtype,
        ).unsqueeze(-1)

        reverb_type = random.randint(0, self.num_impulse - 1)
        impulse = getattr(self, f"impulse_{reverb_type}").expand(batch_size, -1)

        reverb = AF.fftconvolve(wav, impulse, mode="full")[:, :num_samples]
        res = (reverb_strength * reverb) + ((1 - reverb_strength) * wav)

        return res

    def apply_noise(self, wav: torch.Tensor) -> torch.Tensor:
        if self.num_noise == 0:
            logging.warning("No files in assets/noise - skipping apply_noise")

            return wav

        batch_size, num_samples = wav.shape

        snr_dbs = torch.tensor(
            [
                random.randint(self.min_snr, self.max_snr)
                for _ in range(batch_size)
            ],
            device=wav.device,
            dtype=wav.dtype,
        )

        noise_type = random.randint(0, self.num_noise - 1)
        noise = getattr(self, f"noise_{noise_type}")
        noise = self._prepare_noise(noise, num_samples)
        noise = noise.expand(batch_size, -1)

        return AF.add_noise(waveform=wav, noise=noise, snr=snr_dbs)

    def apply_eq(self, wav: torch.Tensor) -> torch.Tensor:
        hp_cutoff = random.uniform(*self.hp_cutoff_range)
        lp_cutoff = random.uniform(*self.lp_cutoff_range)
        max_lp_cutoff = (self.sample_rate / 2.0) - 1.0

        wav = AF.highpass_biquad(wav, self.sample_rate, cutoff_freq=hp_cutoff)

        min_center, max_center = self.eq_center_freq_range
        num_bands = random.randint(*self.eq_num_bands_range)
        for _ in range(num_bands):
            center_freq = math.exp(
                random.uniform(math.log(min_center), math.log(max_center))
            )
            gain_db = random.uniform(*self.eq_gain_db_range)
            q = random.uniform(*self.eq_q_range)
            wav = AF.equalizer_biquad(
                wav,
                self.sample_rate,
                center_freq=center_freq,
                gain=gain_db,
                Q=q,
            )

        lp_cutoff = min(lp_cutoff, max_lp_cutoff)
        return AF.lowpass_biquad(wav, self.sample_rate, cutoff_freq=lp_cutoff)

    def apply_distortion(self, wav: torch.Tensor) -> torch.Tensor:
        orig_device = wav.device
        wav = wav.to("cpu")

        gain = random.randint(self.min_dist_gain, self.max_dist_gain)
        colour = random.randint(5, 95)

        return AF.overdrive(wav, gain=gain, colour=colour).to(orig_device)

    def apply_pitch_shift(self, wav: torch.Tensor) -> torch.Tensor:
        cents = random.uniform(*self.pitch_shift_cents_range)
        return AF.pitch_shift(
            wav,
            sample_rate=self.sample_rate,
            n_steps=cents / 100,
        )

    def apply_clipping(self, wav: torch.Tensor) -> torch.Tensor:
        gain_db = random.uniform(self.min_clip_gain_db, self.max_clip_gain_db)
        gain = 10 ** (gain_db / 20)

        return torch.clamp(wav * gain, -1, 1)

    def forward_cpu(self, wav: torch.Tensor) -> torch.Tensor:
        if random.random() < self.pitch_shift_ratio:
            wav = self.apply_pitch_shift(wav)

        if random.random() < self.distort_ratio:
            wav = self.apply_distortion(wav)

        return wav

    def forward_cuda(self, wav: torch.Tensor) -> torch.Tensor:
        if random.random() < self.reverb_ratio:
            wav = self.apply_reverb(wav)

        if random.random() < self.noise_ratio:
            wav = self.apply_noise(wav)

        if random.random() < self.eq_ratio:
            wav = self.apply_eq(wav)

        if random.random() < self.clip_ratio:
            wav = self.apply_clipping(wav)

        return wav

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        wav = self.forward_cpu(wav)
        return self.forward_cuda(wav)
