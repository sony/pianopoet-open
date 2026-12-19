from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from safetensors.torch import load_file
from torch import nn
from torch.nn.utils import weight_norm
from torchcodec.decoders import AudioDecoder

from pianopoet.audio import CODEC_HOP_SAMPLES, CODEC_SAMPLE_RATE

# Keep these codec format values in sync with pianopoet/model.py.
CODEC_NUM_CODEBOOKS = 4
CODEC_CODEBOOK_SIZE = 65_536
CODEC_CHANNELS = 2
CODEC_RAW_LENGTH_OFFSET = 4

# The encoder receptive field spans [-6935, 7890] samples around a token anchor.
ENCODE_HALO_FRAMES = 10
DECODE_HALO_FRAMES = 16


def _wn_conv1d(*args, **kwargs) -> nn.Module:
    return weight_norm(nn.Conv1d(*args, **kwargs))


def _wn_conv_transpose1d(*args, **kwargs) -> nn.Module:
    return weight_norm(nn.ConvTranspose1d(*args, **kwargs))


@torch.jit.script
def _snake(x: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    shape = x.shape
    x = x.reshape(shape[0], shape[1], -1)
    x = x + (alpha + 1e-9).reciprocal() * torch.sin(alpha * x).pow(2)
    return x.reshape(shape)


class Snake1d(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _snake(x, self.alpha)


class DACResidualUnit(nn.Module):
    def __init__(self, dim: int, dilation: int):
        super().__init__()
        self.block = nn.Sequential(
            Snake1d(dim),
            _wn_conv1d(
                dim,
                dim,
                kernel_size=7,
                dilation=dilation,
                padding=3 * dilation,
            ),
            Snake1d(dim),
            _wn_conv1d(dim, dim, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class DACEncoderBlock(nn.Module):
    def __init__(self, dim: int, stride: int):
        super().__init__()
        input_dim = dim // 2
        self.block = nn.Sequential(
            DACResidualUnit(input_dim, dilation=1),
            DACResidualUnit(input_dim, dilation=3),
            DACResidualUnit(input_dim, dilation=9),
            Snake1d(input_dim),
            _wn_conv1d(
                input_dim,
                dim,
                kernel_size=2 * stride,
                stride=stride,
                padding=math.ceil(stride / 2),
            ),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResidualConvEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        rates = (3, 5, 8, 8)
        layers: list[nn.Module] = [_wn_conv1d(2, 64, kernel_size=7, padding=3)]
        channels = 64
        for stride in rates:
            channels *= 2
            layers.append(DACEncoderBlock(channels, stride))
        layers.extend(
            [Snake1d(channels), _wn_conv1d(channels, 1024, 3, padding=1)]
        )
        self.block = nn.Sequential(*layers)

    def forward(self, audio: torch.Tensor) -> torch.Tensor:
        return self.block(audio)


class FiniteScalarQuantizer(nn.Module):
    def __init__(self):
        super().__init__()
        self.in_proj = _wn_conv1d(256, 16, kernel_size=1)
        self.out_proj = _wn_conv1d(16, 256, kernel_size=1)
        levels = torch.full((16,), 2, dtype=torch.long)
        basis = torch.cumprod(
            torch.tensor([1] + [2] * 15, dtype=torch.long), dim=0
        )
        self.register_buffer("_levels", levels, persistent=False)
        self.register_buffer("_basis", basis, persistent=False)

    def _quantize(self, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = z.transpose(1, 2).contiguous()
        mapped = torch.tanh(z).clamp(min=-1.0, max=1.0)
        level_indices = (((mapped + 1.0) / 2.0) + 0.5).floor().long()
        level_indices.clamp_(min=0, max=1)
        values = level_indices.to(z.dtype) * 2.0 - 1.0
        codes = (level_indices * self._basis.view(1, 1, -1)).sum(dim=-1)
        return values.transpose(1, 2).contiguous(), codes

    def encode(self, z: torch.Tensor) -> torch.Tensor:
        _, codes = self._quantize(self.in_proj(z))
        return codes.unsqueeze(1)

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        if codes.ndim != 3 or codes.shape[1] != 1:
            raise ValueError(
                f"FSQ codes must have shape [B, 1, T], got {tuple(codes.shape)}"
            )
        packed = codes[:, 0].long().unsqueeze(-1)
        levels = (
            torch.div(
                packed,
                self._basis.view(1, 1, -1),
                rounding_mode="floor",
            )
            % 2
        )
        values = levels.to(self.out_proj.weight_v.dtype) * 2.0 - 1.0
        return self.out_proj(values.transpose(1, 2).contiguous())


class GroupedFSQ(nn.Module):
    def __init__(self):
        super().__init__()
        self.group_quantizers = nn.ModuleList(
            [FiniteScalarQuantizer() for _ in range(CODEC_NUM_CODEBOOKS)]
        )

    def encode(self, z: torch.Tensor) -> torch.Tensor:
        if z.ndim != 3 or z.shape[1] != 1024:
            raise ValueError(
                f"Expected latent shape [B, 1024, T], got {z.shape}"
            )
        return torch.cat(
            [
                quantizer.encode(group)
                for group, quantizer in zip(
                    torch.split(z, 256, dim=1),
                    self.group_quantizers,
                    strict=True,
                )
            ],
            dim=1,
        )

    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        _assert_bqt(codes)
        return torch.cat(
            [
                quantizer.decode(codes[:, idx : idx + 1])
                for idx, quantizer in enumerate(self.group_quantizers)
            ],
            dim=1,
        )


class DACDecoderBlock(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, stride: int):
        super().__init__()
        self.block = nn.Sequential(
            Snake1d(input_dim),
            _wn_conv_transpose1d(
                input_dim,
                output_dim,
                kernel_size=2 * stride,
                stride=stride,
                padding=math.ceil(stride / 2),
            ),
            DACResidualUnit(output_dim, dilation=1),
            DACResidualUnit(output_dim, dilation=3),
            DACResidualUnit(output_dim, dilation=9),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ResidualConvDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        rates = (8, 8, 5, 3)
        channels = 1536
        layers: list[nn.Module] = [
            _wn_conv1d(1024, channels, kernel_size=7, padding=3)
        ]
        output_dim = channels
        for idx, stride in enumerate(rates):
            input_dim = channels // (2**idx)
            output_dim = channels // (2 ** (idx + 1))
            layers.append(DACDecoderBlock(input_dim, output_dim, stride))
        layers.extend(
            [
                Snake1d(output_dim),
                _wn_conv1d(output_dim, 2, kernel_size=7, padding=3, bias=False),
            ]
        )
        self.block = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.block(z)


class FY26Codec(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = ResidualConvEncoder()
        self.quantizer = GroupedFSQ()
        self.decoder = ResidualConvDecoder()

    @torch.inference_mode()
    @torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    def encode_audio(self, audio: torch.Tensor) -> torch.Tensor:
        return self._encode_audio(audio)

    def _encode_audio(self, audio: torch.Tensor) -> torch.Tensor:
        _assert_bcs(audio)
        codes = self.quantizer.encode(self.encoder(audio))
        _assert_bqt(codes)
        return codes

    @torch.inference_mode()
    @torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    def decode_codes(self, codes: torch.Tensor) -> torch.Tensor:
        return self._decode_codes(codes)

    def _decode_codes(self, codes: torch.Tensor) -> torch.Tensor:
        _assert_bqt(codes)
        return self.decoder(self.quantizer.decode(codes))


def load_codec(
    checkpoint_path: str | Path,
    device: str | torch.device = "cpu",
) -> FY26Codec:
    state_dict = load_file(str(checkpoint_path), device="cpu")
    codec = FY26Codec()
    codec.load_state_dict(state_dict, strict=True)
    codec.to(device).eval()
    return codec


def _ensure_stereo(wav: torch.Tensor) -> torch.Tensor:
    if wav.ndim == 1:
        wav = wav.unsqueeze(0)
    if wav.ndim != 2:
        raise ValueError(
            f"Expected waveform shape [C, samples], got {wav.shape}"
        )
    if wav.shape[0] == 1:
        return wav.repeat(2, 1)
    if wav.shape[0] != 2:
        raise ValueError(
            f"FY26 codec requires mono or stereo, got {wav.shape[0]} channels"
        )
    return wav


def _encoded_num_frames(num_samples: int) -> int:
    length = int(num_samples)
    if length < 1:
        return 0
    # Apply the exact Conv1d output-length formula at each strided encoder stage.
    for stride in (3, 5, 8, 8):
        padding = math.ceil(stride / 2)
        length = (length + 2 * padding - 2 * stride) // stride + 1
    return max(0, length)


def _decoded_num_samples(num_frames: int) -> int:
    if num_frames < 1:
        return 0
    # Transposed-convolution geometry leaves a fixed offset from num_frames * hop.
    return CODEC_HOP_SAMPLES * num_frames - CODEC_RAW_LENGTH_OFFSET


@torch.inference_mode()
@torch.autocast(device_type="cuda", dtype=torch.bfloat16)
def encode_wav(
    audio_encoder: FY26Codec,
    wav: torch.Tensor,
    effective_sr: int = CODEC_SAMPLE_RATE,
    codec_hop_samples: int = CODEC_HOP_SAMPLES,
    chunk_seconds: int = 60,
    halo_steps: int = ENCODE_HALO_FRAMES,
) -> torch.Tensor:
    return _encode_wav_impl(
        audio_encoder=audio_encoder,
        wav=wav,
        effective_sr=effective_sr,
        codec_hop_samples=codec_hop_samples,
        chunk_seconds=chunk_seconds,
        halo_steps=halo_steps,
    )


def _encode_wav_impl(
    audio_encoder: FY26Codec,
    wav: torch.Tensor,
    effective_sr: int,
    codec_hop_samples: int,
    chunk_seconds: int,
    halo_steps: int,
) -> torch.Tensor:
    # Callers must supply audio already resampled to the codec's fixed sample rate.
    del effective_sr
    if codec_hop_samples != CODEC_HOP_SAMPLES:
        raise ValueError(f"FY26 codec hop must be {CODEC_HOP_SAMPLES}")
    if chunk_seconds < 1 or halo_steps < 0:
        raise ValueError(
            "chunk_seconds must be positive and halo_steps nonnegative"
        )

    wav = _ensure_stereo(wav)
    total_samples = wav.shape[-1]
    total_code_steps = _encoded_num_frames(total_samples)
    if total_code_steps == 0:
        return torch.empty((CODEC_NUM_CODEBOOKS, 0), dtype=torch.long)

    device = next(audio_encoder.parameters()).device
    # Each iteration owns this many output steps; halo steps are context only.
    core_steps_per_chunk = max(
        1, chunk_seconds * CODEC_SAMPLE_RATE // CODEC_HOP_SAMPLES
    )
    chunks: list[torch.Tensor] = []

    for core_start_step in range(0, total_code_steps, core_steps_per_chunk):
        core_end_step = min(
            total_code_steps, core_start_step + core_steps_per_chunk
        )
        context_start_step = max(0, core_start_step - halo_steps)
        context_end_step = min(total_code_steps, core_end_step + halo_steps)
        context_start_sample = context_start_step * CODEC_HOP_SAMPLES
        # Preserve a partial final hop instead of truncating it at a step boundary.
        chunk_end_sample = (
            total_samples
            if context_end_step == total_code_steps
            else context_end_step * CODEC_HOP_SAMPLES
        )
        chunk_wav = wav[:, context_start_sample:chunk_end_sample]

        chunk_codes = audio_encoder._encode_audio(
            chunk_wav.unsqueeze(0).to(device)
        )[0]

        # Translate the globally owned core into the context window's local indices.
        local_core_start = core_start_step - context_start_step
        local_core_end = local_core_start + core_end_step - core_start_step
        if local_core_end > chunk_codes.shape[-1]:
            raise RuntimeError(
                "Encoded chunk is shorter than its requested core: "
                f"chunk={chunk_codes.shape[-1]}, "
                f"core=[{local_core_start}:{local_core_end}]"
            )
        chunks.append(chunk_codes[:, local_core_start:local_core_end].cpu())

    codes = torch.cat(chunks, dim=-1).long()
    if codes.shape != (CODEC_NUM_CODEBOOKS, total_code_steps):
        raise RuntimeError(
            f"Unexpected encoded shape {codes.shape}; expected "
            f"({CODEC_NUM_CODEBOOKS}, {total_code_steps})"
        )
    return codes


@torch.inference_mode()
@torch.autocast(device_type="cuda", dtype=torch.bfloat16)
def decode_wav(
    audio_encoder: FY26Codec,
    codes: torch.Tensor,
    codec_hop_samples: int = CODEC_HOP_SAMPLES,
    core_steps_per_chunk: int = 250,
    halo_steps: int = DECODE_HALO_FRAMES,
    target_num_samples: int | None = None,
) -> torch.Tensor:
    return _decode_wav_impl(
        audio_encoder=audio_encoder,
        codes=codes,
        codec_hop_samples=codec_hop_samples,
        core_steps_per_chunk=core_steps_per_chunk,
        halo_steps=halo_steps,
        target_num_samples=target_num_samples,
    )


def _decode_wav_impl(
    audio_encoder: FY26Codec,
    codes: torch.Tensor,
    codec_hop_samples: int,
    core_steps_per_chunk: int,
    halo_steps: int,
    target_num_samples: int | None,
) -> torch.Tensor:
    if codec_hop_samples != CODEC_HOP_SAMPLES:
        raise ValueError(f"FY26 codec hop must be {CODEC_HOP_SAMPLES}")
    if codes.ndim != 2 or codes.shape[0] != CODEC_NUM_CODEBOOKS:
        raise ValueError(
            f"Expected codes shape [4, T], got {tuple(codes.shape)}"
        )
    if core_steps_per_chunk < 1 or halo_steps < 0:
        raise ValueError(
            "core_steps_per_chunk must be positive and halo_steps nonnegative"
        )

    total_code_steps = codes.shape[-1]
    if total_code_steps == 0:
        return torch.empty((CODEC_CHANNELS, 0), dtype=torch.float32)

    device = next(audio_encoder.parameters()).device
    natural_length = _decoded_num_samples(total_code_steps)
    chunks: list[torch.Tensor] = []

    for core_start_step in range(0, total_code_steps, core_steps_per_chunk):
        core_end_step = min(
            total_code_steps, core_start_step + core_steps_per_chunk
        )
        context_start_step = max(0, core_start_step - halo_steps)
        context_end_step = min(total_code_steps, core_end_step + halo_steps)
        chunk_input = codes[:, context_start_step:context_end_step]

        decoded = audio_encoder._decode_codes(
            chunk_input.unsqueeze(0).long().to(device)
        )[0]

        # Map the global core to local samples, clipping the tail to natural length.
        crop_start = (core_start_step - context_start_step) * CODEC_HOP_SAMPLES
        global_core_end_sample = min(
            core_end_step * CODEC_HOP_SAMPLES, natural_length
        )
        crop_end = (
            global_core_end_sample - context_start_step * CODEC_HOP_SAMPLES
        )
        if crop_end > decoded.shape[-1] or crop_start >= crop_end:
            raise RuntimeError(
                "Invalid decoded core crop: "
                f"decoded={decoded.shape[-1]}, crop=[{crop_start}:{crop_end}]"
            )
        chunks.append(decoded[:, crop_start:crop_end].float().cpu())

    wav = torch.cat(chunks, dim=-1)
    if wav.shape != (CODEC_CHANNELS, natural_length):
        raise RuntimeError(
            f"Unexpected decoded shape {wav.shape}; expected "
            f"({CODEC_CHANNELS}, {natural_length})"
        )

    if target_num_samples is not None:
        if target_num_samples < 1:
            raise ValueError("target_num_samples must be positive")
        # Crop first, then right-pad with zeros to reach the exact requested length.
        wav = wav[..., :target_num_samples]
        wav = F.pad(wav, (0, max(0, target_num_samples - wav.shape[-1])))
    return wav


def encode_file(
    audio_encoder: FY26Codec,
    file_path: str,
    effective_sr: int,
    codec_hop_samples: int = CODEC_HOP_SAMPLES,
    pad_right_frames: int = 0,
    chunk_seconds: int = 60,
    halo_steps: int = ENCODE_HALO_FRAMES,
) -> torch.Tensor:
    decoder = AudioDecoder(file_path, sample_rate=effective_sr)
    wav = _ensure_stereo(decoder.get_all_samples().data)
    if pad_right_frames > 0:
        wav = F.pad(wav, (0, pad_right_frames))
    return encode_wav(
        audio_encoder,
        wav,
        effective_sr=effective_sr,
        codec_hop_samples=codec_hop_samples,
        chunk_seconds=chunk_seconds,
        halo_steps=halo_steps,
    )


def _assert_bcs(audio: torch.Tensor) -> None:
    if audio.ndim != 3 or audio.shape[1] != CODEC_CHANNELS:
        raise ValueError(
            f"Expected audio shape [B, 2, samples], got {audio.shape}"
        )


def _assert_bqt(codes: torch.Tensor) -> None:
    if codes.ndim != 3 or codes.shape[1] != CODEC_NUM_CODEBOOKS:
        raise ValueError(f"Expected codes shape [B, 4, T], got {codes.shape}")
    if codes.is_floating_point():
        raise TypeError("Codec codes must use an integer dtype")
    if codes.numel() and (
        codes.min() < 0 or codes.max() >= CODEC_CODEBOOK_SIZE
    ):
        raise ValueError("Codec codes must be in [0, 65535]")


def codec_runtime_metadata() -> dict[str, Any]:
    return {
        "sample_rate": CODEC_SAMPLE_RATE,
        "hop_samples": CODEC_HOP_SAMPLES,
        "channels": CODEC_CHANNELS,
        "num_codebooks": CODEC_NUM_CODEBOOKS,
        "codebook_size": CODEC_CODEBOOK_SIZE,
    }
