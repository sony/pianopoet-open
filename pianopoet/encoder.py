import json
import math

import torch
import torchaudio

from torch import Tensor, nn
from torch.nn import functional as F
from typing import Iterable
from pianopoet.audio import AUDIO_CONFIG_PATH, TRANSCRIPTION_SAMPLE_RATE


def _load_audio_config() -> dict:
    with open(AUDIO_CONFIG_PATH, "r") as f:
        return json.load(f)


def _get_encoder_config(backend: str) -> tuple[int, dict]:
    audio_config = _load_audio_config()
    encoder_configs = audio_config["encoders"]
    if backend not in encoder_configs:
        raise ValueError(f"Unknown encoder backend config: {backend}")

    backend_config = encoder_configs[backend]

    return backend_config.get(
        "sample_rate", TRANSCRIPTION_SAMPLE_RATE
    ), backend_config


def _normalize_mel(mel_spec: torch.Tensor) -> torch.Tensor:
    log_spec = torch.clamp(mel_spec, min=1e-10).log10()
    max_over_mels = log_spec.max(dim=1, keepdim=True)[0]
    max_log_spec = max_over_mels.max(dim=2, keepdim=True)[0]
    log_spec = torch.maximum(log_spec, max_log_spec - 8.0)

    return (log_spec + 4.0) / 4.0


class _SingleMelFrontend:
    def _init_single_mel_frontend(self) -> int:
        sample_rate, backend_config = _get_encoder_config("mel")
        if sample_rate != TRANSCRIPTION_SAMPLE_RATE:
            raise ValueError(
                "single mel frontend must use transcription sample rate "
                f"{TRANSCRIPTION_SAMPLE_RATE}, got {sample_rate}"
            )
        self.mel_spec = torchaudio.transforms.MelSpectrogram(
            sample_rate=sample_rate,
            n_fft=backend_config["n_fft"],
            hop_length=backend_config["hop_length"],
            n_mels=backend_config["n_mels"],
            f_min=backend_config["f_min"],
            f_max=backend_config["f_max"],
            center=True,
        )
        return backend_config["n_mels"]

    def single_mel(self, wav: torch.Tensor) -> torch.Tensor:
        mel = self.mel_spec(wav)
        mel = mel[..., :-1]

        return _normalize_mel(mel)


class _StackedMelFrontend:
    def _init_stacked_mel_frontend(self) -> tuple[int, dict]:
        sample_rate, backend_config = _get_encoder_config("stacked_mel")
        if sample_rate != TRANSCRIPTION_SAMPLE_RATE:
            raise ValueError(
                "stacked mel frontend must use transcription sample rate "
                f"{TRANSCRIPTION_SAMPLE_RATE}, got {sample_rate}"
            )

        n_mels = backend_config["large_n_mels"] + backend_config["small_n_mels"]
        self.large_spec = torchaudio.transforms.Spectrogram(
            n_fft=backend_config["large_n_fft"],
            hop_length=backend_config["hop_length"],
        )
        self.small_spec = torchaudio.transforms.Spectrogram(
            n_fft=backend_config["small_n_fft"],
            hop_length=backend_config["hop_length"],
        )
        self.large_mel = torchaudio.transforms.MelScale(
            n_mels=backend_config["large_n_mels"],
            sample_rate=sample_rate,
            n_stft=(backend_config["large_n_fft"] // 2) + 1,
            f_min=backend_config["large_f_min"],
            f_max=backend_config["large_f_max"],
        )
        self.small_mel = torchaudio.transforms.MelScale(
            n_mels=backend_config["small_n_mels"],
            sample_rate=sample_rate,
            n_stft=(backend_config["small_n_fft"] // 2) + 1,
            f_min=backend_config["small_f_min"],
            f_max=backend_config["small_f_max"],
        )

        return n_mels, backend_config

    def stacked_mel(self, wav: torch.Tensor) -> torch.Tensor:
        spec_large = self.large_spec(wav)[..., :-1]
        spec_small = self.small_spec(wav)[..., :-1]

        mel_large = self.large_mel(spec_large)
        mel_small = self.small_mel(spec_small)
        mel = torch.cat([mel_large, mel_small], dim=1)

        return _normalize_mel(mel)


class _ConvAdapter:
    def _init_conv_adapter(self, n_mels: int, d_model: int):
        self.conv1 = nn.Conv1d(n_mels, d_model, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(
            d_model,
            d_model,
            kernel_size=3,
            stride=2,
            padding=1,
        )

    def conv_adapter(self, mel: torch.Tensor) -> torch.Tensor:
        x = F.gelu(self.conv1(mel))
        x = F.gelu(self.conv2(x))
        x = x.permute(0, 2, 1)

        return x


class _TransformerAdapter:
    def _init_transformer_adapter(
        self,
        n_mels: int,
        model_config,
    ):
        encoder_config = model_config.transcription_encoder.config
        if encoder_config is None:
            raise ValueError(
                "transformer encoder requires transcription_encoder.config"
            )

        encoder_dim = encoder_config.state
        self.encoder = TransformerAudioEncoder(
            n_mels=n_mels,
            n_ctx=encoder_config.ctx,
            n_state=encoder_dim,
            n_head=encoder_config.heads,
            n_layer=encoder_config.layers,
        )
        self.output_proj = (
            nn.Identity()
            if encoder_dim == model_config.d_model
            else nn.Linear(encoder_dim, model_config.d_model)
        )

    def transformer_adapter(self, mel: torch.Tensor) -> torch.Tensor:
        return self.output_proj(self.encoder(mel))


class _ConformerAdapter:
    def _init_conformer_adapter(
        self,
        n_mels: int,
        model_config,
    ):
        encoder_config = model_config.transcription_encoder.config
        if encoder_config is None:
            raise ValueError(
                "conformer encoder requires transcription_encoder.config"
            )

        encoder_dim = encoder_config.state
        self.encoder = ConformerAudioEncoder(
            n_mels=n_mels,
            n_ctx=encoder_config.ctx,
            n_state=encoder_dim,
            n_head=encoder_config.heads,
            n_layer=encoder_config.layers,
            ff_mult=encoder_config.ff_mult,
            conv_kernel=encoder_config.conv_kernel,
            dropout=encoder_config.dropout,
            conv_norm=encoder_config.conv_norm,
        )
        self.output_proj = (
            nn.Identity()
            if encoder_dim == model_config.d_model
            else nn.Linear(encoder_dim, model_config.d_model)
        )

    def conformer_adapter(self, mel: torch.Tensor) -> torch.Tensor:
        return self.output_proj(self.encoder(mel))


class MelAudioEncoder(nn.Module, _SingleMelFrontend, _ConvAdapter):
    def __init__(self, model_config):
        super().__init__()
        n_mels = self._init_single_mel_frontend()
        self._init_conv_adapter(n_mels, model_config.d_model)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        return self.conv_adapter(self.single_mel(wav))


def sinusoids(
    length: int, channels: int, max_timescale: float = 10000
) -> torch.Tensor:
    if channels % 2 != 0:
        raise ValueError(
            "Number of channels has to be divisible by 2 for sinusoidal "
            f"positional embeddings, got {channels}."
        )

    log_timescale_increment = math.log(max_timescale) / (channels // 2 - 1)
    inv_timescales = torch.exp(
        -log_timescale_increment * torch.arange(channels // 2)
    )
    scaled_time = torch.arange(length).view(-1, 1) * inv_timescales.view(1, -1)

    return torch.cat([scaled_time.sin(), scaled_time.cos()], dim=1)


class MultiHeadAttention(nn.Module):
    def __init__(self, n_state: int, n_head: int, dropout: float = 0.0):
        super().__init__()
        assert n_state % n_head == 0, "n_head does not evenly divide n_state"

        self.n_head = n_head
        self.d_head = n_state // n_head
        self.dropout = dropout
        self.query = nn.Linear(n_state, n_state, bias=False)
        self.key = nn.Linear(n_state, n_state, bias=False)
        self.value = nn.Linear(n_state, n_state, bias=False)
        self.out = nn.Linear(n_state, n_state, bias=False)
        self.out_drop = nn.Dropout(dropout)

    def forward(self, x: Tensor):
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        batch_size, seq_len, _ = q.shape
        q = q.view(batch_size, seq_len, self.n_head, self.d_head)
        k = k.view(batch_size, seq_len, self.n_head, self.d_head)
        v = v.view(batch_size, seq_len, self.n_head, self.d_head)
        q, k, v = map(lambda t: t.transpose(1, 2), (q, k, v))

        wv = F.scaled_dot_product_attention(
            query=q,
            key=k,
            value=v,
            is_causal=False,
            dropout_p=self.dropout if self.training else 0.0,
        )
        wv = wv.transpose(1, 2).contiguous()
        wv = wv.view(batch_size, seq_len, self.n_head * self.d_head)

        return self.out_drop(self.out(wv))


class ResidualAttentionBlock(nn.Module):
    def __init__(self, n_state: int, n_head: int):
        super().__init__()
        self.attn = MultiHeadAttention(n_state, n_head)
        self.attn_ln = nn.LayerNorm(n_state)

        n_mlp = n_state * 4
        self.mlp = nn.Sequential(
            nn.Linear(n_state, n_mlp, bias=False),
            nn.GELU(),
            nn.Linear(n_mlp, n_state, bias=False),
        )
        self.mlp_ln = nn.LayerNorm(n_state)

    def forward(self, x: Tensor):
        x = x + self.attn(self.attn_ln(x))
        x = x + self.mlp(self.mlp_ln(x))

        return x


class ResidualConformerBlock(nn.Module):
    def __init__(
        self,
        n_state: int,
        n_head: int,
        ff_mult: int,
        conv_kernel: int,
        dropout: float = 0.0,
        conv_norm: str = "batch",
    ):
        super().__init__()
        n_mlp = n_state * ff_mult
        self.ff1 = nn.Sequential(
            nn.Linear(n_state, n_mlp, bias=False),
            nn.SiLU(),
            nn.Linear(n_mlp, n_state, bias=False),
            nn.Dropout(dropout),
        )
        self.ff1_ln = nn.LayerNorm(n_state)

        self.attn = MultiHeadAttention(n_state, n_head, dropout=dropout)
        self.attn_ln = nn.LayerNorm(n_state)

        self.conv_ln = nn.LayerNorm(n_state)
        self.conv1 = nn.Conv1d(n_state, n_state * 2, kernel_size=1)
        self.depthwise_conv = nn.Conv1d(
            n_state,
            n_state,
            kernel_size=conv_kernel,
            padding=conv_kernel // 2,
            groups=n_state,
        )
        self.conv_norm = (
            nn.GroupNorm(1, n_state)
            if conv_norm == "group"
            else nn.BatchNorm1d(n_state)
        )
        self.conv2 = nn.Conv1d(n_state, n_state, kernel_size=1)
        self.conv_drop = nn.Dropout(dropout)

        self.ff2 = nn.Sequential(
            nn.Linear(n_state, n_mlp, bias=False),
            nn.SiLU(),
            nn.Linear(n_mlp, n_state, bias=False),
            nn.Dropout(dropout),
        )
        self.ff2_ln = nn.LayerNorm(n_state)
        self.ln_post = nn.LayerNorm(n_state)

    def forward(self, x: Tensor):
        x = x + 0.5 * self.ff1(self.ff1_ln(x))
        x = x + self.attn(self.attn_ln(x))

        residual = x
        x = self.conv_ln(x).transpose(1, 2)
        x = F.glu(self.conv1(x), dim=1)
        x = self.depthwise_conv(x)
        x = self.conv_norm(x)
        x = F.silu(x)
        x = self.conv2(x).transpose(1, 2)
        x = residual + self.conv_drop(x)

        x = x + 0.5 * self.ff2(self.ff2_ln(x))
        return self.ln_post(x)


class TransformerAudioEncoder(nn.Module):
    def __init__(
        self,
        n_mels: int,
        n_ctx: int,
        n_state: int,
        n_head: int,
        n_layer: int,
    ):
        super().__init__()
        self.conv1 = nn.Conv1d(n_mels, n_state, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(
            n_state,
            n_state,
            kernel_size=3,
            stride=2,
            padding=1,
        )
        self.register_buffer("positional_embedding", sinusoids(n_ctx, n_state))
        self.blocks: Iterable[ResidualAttentionBlock] = nn.ModuleList(
            [ResidualAttentionBlock(n_state, n_head) for _ in range(n_layer)]
        )
        self.ln_post = nn.LayerNorm(n_state)
        self.register_load_state_dict_pre_hook(
            self._load_external_checkpoint_pre_hook
        )

    @staticmethod
    def _strip_wrapper_prefix(key: str) -> str:
        for prefix in ("_orig_mod.", "module."):
            if key.startswith(prefix):
                return key[len(prefix) :]

        return key

    def _load_external_checkpoint_pre_hook(
        self,
        _module,
        state_dict,
        prefix,
        *_args,
    ):
        rewritten = {}

        for key, value in list(state_dict.items()):
            clean_key = self._strip_wrapper_prefix(key)

            if clean_key.startswith("decoder."):
                continue
            if clean_key == "encoder.positional_embedding":
                continue
            if clean_key.startswith("encoder."):
                rewritten[prefix + clean_key[len("encoder.") :]] = value

        if rewritten:
            state_dict.clear()
            state_dict.update(rewritten)

        pos_key = prefix + "positional_embedding"
        if pos_key not in state_dict:
            state_dict[pos_key] = self.positional_embedding

    def forward(self, x: Tensor):
        x = F.gelu(self.conv1(x))
        x = F.gelu(self.conv2(x))
        x = x.permute(0, 2, 1)

        assert x.shape[1:] == self.positional_embedding.shape, (
            f"incorrect audio shape: {x.shape[1:]} != {self.positional_embedding.shape}"
        )
        x = (x + self.positional_embedding).to(x.dtype)

        for block in self.blocks:
            x = block(x)

        return self.ln_post(x)


class ConformerAudioEncoder(nn.Module):
    def __init__(
        self,
        n_mels: int,
        n_ctx: int,
        n_state: int,
        n_head: int,
        n_layer: int,
        ff_mult: int,
        conv_kernel: int,
        dropout: float = 0.0,
        conv_norm: str = "batch",
    ):
        super().__init__()
        self.conv1 = nn.Conv1d(n_mels, n_state, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(
            n_state,
            n_state,
            kernel_size=3,
            stride=2,
            padding=1,
        )
        self.register_buffer("positional_embedding", sinusoids(n_ctx, n_state))
        self.blocks: Iterable[ResidualConformerBlock] = nn.ModuleList(
            [
                ResidualConformerBlock(
                    n_state,
                    n_head,
                    ff_mult,
                    conv_kernel,
                    dropout=dropout,
                    conv_norm=conv_norm,
                )
                for _ in range(n_layer)
            ]
        )
        self.ln_post = nn.LayerNorm(n_state)

    def forward(self, x: Tensor):
        x = F.gelu(self.conv1(x))
        x = F.gelu(self.conv2(x))
        x = x.permute(0, 2, 1)

        assert x.shape[1:] == self.positional_embedding.shape, (
            f"incorrect audio shape: {x.shape[1:]} != {self.positional_embedding.shape}"
        )
        x = (x + self.positional_embedding).to(x.dtype)

        for block in self.blocks:
            x = block(x)

        return self.ln_post(x)


class StackedMelAudioEncoder(nn.Module, _StackedMelFrontend, _ConvAdapter):
    def __init__(self, model_config):
        super().__init__()
        n_mels, _backend_config = self._init_stacked_mel_frontend()
        self._init_conv_adapter(n_mels, model_config.d_model)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        return self.conv_adapter(self.stacked_mel(wav))


class StackedMelTransformerAudioEncoder(
    nn.Module,
    _StackedMelFrontend,
    _TransformerAdapter,
):
    def __init__(self, model_config):
        super().__init__()
        n_mels, _backend_config = self._init_stacked_mel_frontend()
        self._init_transformer_adapter(n_mels, model_config)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        return self.transformer_adapter(self.stacked_mel(wav))


class MelTransformerAudioEncoder(
    nn.Module,
    _SingleMelFrontend,
    _TransformerAdapter,
):
    def __init__(self, model_config):
        super().__init__()
        n_mels = self._init_single_mel_frontend()
        self._init_transformer_adapter(n_mels, model_config)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        return self.transformer_adapter(self.single_mel(wav))


class StackedMelConformerAudioEncoder(
    nn.Module,
    _StackedMelFrontend,
    _ConformerAdapter,
):
    def __init__(self, model_config):
        super().__init__()
        n_mels, _backend_config = self._init_stacked_mel_frontend()
        self._init_conformer_adapter(n_mels, model_config)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        return self.conformer_adapter(self.stacked_mel(wav))


class MelConformerAudioEncoder(
    nn.Module,
    _SingleMelFrontend,
    _ConformerAdapter,
):
    def __init__(self, model_config):
        super().__init__()
        n_mels = self._init_single_mel_frontend()
        self._init_conformer_adapter(n_mels, model_config)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        return self.conformer_adapter(self.single_mel(wav))


def build_transcription_encoder(model_config) -> nn.Module | None:
    encoder_config = model_config.transcription_encoder
    feature_backend = encoder_config.feature_backend
    arch = encoder_config.arch

    if arch == "none":
        return None
    if arch == "conv_stem":
        if feature_backend == "single_mel":
            return MelAudioEncoder(model_config=model_config)
        if feature_backend == "stacked_mel":
            return StackedMelAudioEncoder(model_config=model_config)
    elif arch == "transformer":
        if feature_backend == "single_mel":
            return MelTransformerAudioEncoder(model_config=model_config)
        if feature_backend == "stacked_mel":
            return StackedMelTransformerAudioEncoder(model_config=model_config)
    elif arch == "conformer":
        if feature_backend == "single_mel":
            return MelConformerAudioEncoder(model_config=model_config)
        if feature_backend == "stacked_mel":
            return StackedMelConformerAudioEncoder(model_config=model_config)

    raise ValueError(
        "Unsupported audio encoder combination: "
        f"feature_backend={feature_backend}, arch={arch}"
    )
