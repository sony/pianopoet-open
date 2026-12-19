from dataclasses import dataclass, fields

import json
import math
import torch
import torch.utils.checkpoint

from torch import nn as nn
from torch.nn import functional as F

from pianopoet.encoder import build_transcription_encoder


# Keep the corresponding codec format values in sync with pianopoet/codec.py.
CODEC_NUM_CODEBOOKS = 4
CODEC_CODEBOOK_SIZE = 65_536
CODEC_BYTES_PER_CODE = 2
CODEC_BYTE_SLOTS = CODEC_NUM_CODEBOOKS * CODEC_BYTES_PER_CODE

# Frame IDs use the codec codebook namespace: regular=0..65535, BOS=65536,
# EOS=65537. Each special ID occupies all four codebooks in its frame.
AUDIO_BOS_TOKEN_ID = CODEC_CODEBOOK_SIZE
AUDIO_EOS_TOKEN_ID = CODEC_CODEBOOK_SIZE + 1

# Byte IDs use a separate namespace: regular=0..255, BOS=256, EOS=257.
AUDIO_BOS_BYTE_ID = 256
AUDIO_EOS_BYTE_ID = 257
# The within-frame causal byte sequence reuses BOS as its start sentinel.
DEPTH_START_BYTE_ID = AUDIO_BOS_BYTE_ID
MASKED_CODEC_TOKEN_ID = -1


def codec_frames_to_bytes(
    codec_ids: torch.Tensor,
    codec_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    # Convert [B, Q, T] codec frames to [B, T, Q * 2] bytes.

    if codec_ids.ndim != 3:
        raise ValueError(
            f"codec_ids must have shape [B, 4, T], got {tuple(codec_ids.shape)}"
        )
    if codec_ids.shape[1] != CODEC_NUM_CODEBOOKS:
        raise ValueError(
            f"codec_ids must have {CODEC_NUM_CODEBOOKS} codebooks, got "
            f"{codec_ids.shape[1]}"
        )
    if codec_ids.dtype not in {torch.int32, torch.int64}:
        raise TypeError("codec_ids must use int32 or int64 dtype")

    if codec_mask is None:
        safe_ids = codec_ids
    else:
        expected_mask_shape = (codec_ids.shape[0], codec_ids.shape[2])
        if codec_mask.shape != expected_mask_shape:
            raise ValueError(
                f"codec_mask must have shape {expected_mask_shape}, got "
                f"{tuple(codec_mask.shape)}"
            )
        if codec_mask.dtype != torch.bool:
            raise TypeError("codec_mask must use bool dtype")
        expanded_mask = codec_mask.unsqueeze(1).expand_as(codec_ids)
        masked_ids = codec_ids.masked_select(~expanded_mask)
        torch._assert_async(
            torch.all(masked_ids == MASKED_CODEC_TOKEN_ID),
            "codec_ids must contain MASKED_CODEC_TOKEN_ID outside codec_mask",
        )
        # Masked positions are never consumed; zero only makes embedding lookup
        # safe and is discarded by the modality mask.
        safe_ids = codec_ids.masked_fill(~expanded_mask, 0)

    regular_frames = ((safe_ids >= 0) & (safe_ids < CODEC_CODEBOOK_SIZE)).all(
        dim=1
    )
    bos_frames = (safe_ids == AUDIO_BOS_TOKEN_ID).all(dim=1)
    eos_frames = (safe_ids == AUDIO_EOS_TOKEN_ID).all(dim=1)
    valid_frames = regular_frames | bos_frames | eos_frames
    torch._assert_async(
        torch.all(valid_frames),
        "Each codec frame must contain four regular IDs, four BOS IDs, or "
        "four EOS IDs",
    )

    # Replace frame-level sentinels before splitting regular 16-bit codec IDs.
    regular_ids = safe_ids.masked_fill(
        (bos_frames | eos_frames).unsqueeze(1), 0
    )
    lo_bytes = regular_ids & 0xFF
    hi_bytes = regular_ids >> 8
    codec_bytes = torch.stack((lo_bytes, hi_bytes), dim=-1)
    # Slot order is q0-lo, q0-hi, q1-lo, q1-hi, ...
    codec_bytes = codec_bytes.permute(0, 2, 1, 3).reshape(
        codec_ids.shape[0], codec_ids.shape[2], CODEC_BYTE_SLOTS
    )
    codec_bytes = torch.where(
        bos_frames.unsqueeze(-1), AUDIO_BOS_BYTE_ID, codec_bytes
    )
    return torch.where(eos_frames.unsqueeze(-1), AUDIO_EOS_BYTE_ID, codec_bytes)


@dataclass
class TransformerEncoderConfig:
    state: int
    heads: int
    layers: int
    ctx: int

    def __post_init__(self):
        if self.state <= 0:
            raise ValueError(
                "transcription_encoder.config.state must be positive"
            )
        if self.heads <= 0:
            raise ValueError(
                "transcription_encoder.config.heads must be positive"
            )
        if self.layers <= 0:
            raise ValueError(
                "transcription_encoder.config.layers must be positive"
            )
        if self.ctx <= 0:
            raise ValueError(
                "transcription_encoder.config.ctx must be positive"
            )
        if self.state % self.heads != 0:
            raise ValueError(
                "transcription_encoder.config.state must be divisible by "
                "transcription_encoder.config.heads"
            )

    @classmethod
    def from_dict(cls, data: dict):
        allowed_keys = {f.name for f in fields(cls)}
        unknown_keys = set(data) - allowed_keys
        if unknown_keys:
            raise ValueError(
                "Unknown transformer transcription_encoder.config keys: "
                f"{sorted(unknown_keys)}"
            )

        return cls(**data)


@dataclass
class ConformerEncoderConfig:
    state: int
    heads: int
    layers: int
    ctx: int
    ff_mult: int
    conv_kernel: int
    dropout: float = 0.0
    conv_norm: str = "batch"

    def __post_init__(self):
        if self.conv_norm not in {"batch", "group"}:
            raise ValueError(
                "transcription_encoder.config.conv_norm must be "
                "'batch' or 'group'"
            )
        if self.state <= 0:
            raise ValueError(
                "transcription_encoder.config.state must be positive"
            )
        if self.heads <= 0:
            raise ValueError(
                "transcription_encoder.config.heads must be positive"
            )
        if self.layers <= 0:
            raise ValueError(
                "transcription_encoder.config.layers must be positive"
            )
        if self.ctx <= 0:
            raise ValueError(
                "transcription_encoder.config.ctx must be positive"
            )
        if self.ff_mult <= 0:
            raise ValueError(
                "transcription_encoder.config.ff_mult must be positive"
            )
        if self.conv_kernel <= 0 or self.conv_kernel % 2 == 0:
            raise ValueError(
                "transcription_encoder.config.conv_kernel must be a positive "
                "odd integer"
            )
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(
                "transcription_encoder.config.dropout must be in [0.0, 1.0)"
            )
        if self.state % self.heads != 0:
            raise ValueError(
                "transcription_encoder.config.state must be divisible by "
                "transcription_encoder.config.heads"
            )

    @classmethod
    def from_dict(cls, data: dict):
        allowed_keys = {f.name for f in fields(cls)}
        unknown_keys = set(data) - allowed_keys
        if unknown_keys:
            raise ValueError(
                "Unknown conformer transcription_encoder.config keys: "
                f"{sorted(unknown_keys)}"
            )

        return cls(**data)


@dataclass
class TranscriptionEncoderConfig:
    arch: str
    feature_backend: str
    config: TransformerEncoderConfig | ConformerEncoderConfig | None = None

    def __post_init__(self):
        if self.arch not in {
            "conv_stem",
            "transformer",
            "conformer",
            "none",
        }:
            raise ValueError(
                f"Unsupported transcription_encoder.arch: {self.arch}"
            )
        if self.feature_backend not in {
            "single_mel",
            "stacked_mel",
            "codec_tokens",
            "none",
        }:
            raise ValueError(
                "Unsupported transcription_encoder.feature_backend: "
                f"{self.feature_backend}"
            )

        uses_mel_features = self.feature_backend in {
            "single_mel",
            "stacked_mel",
        }
        if uses_mel_features != (self.arch != "none"):
            raise ValueError(
                "single_mel/stacked_mel require an encoder arch, while "
                "codec_tokens/none require arch='none'"
            )

        if self.arch == "transformer":
            if self.config is None:
                raise ValueError("transformer encoder requires config")
            if not isinstance(self.config, TransformerEncoderConfig):
                raise TypeError(
                    "transformer encoder requires TransformerEncoderConfig"
                )
        elif self.arch == "conformer":
            if self.config is None:
                raise ValueError("conformer encoder requires config")
            if not isinstance(self.config, ConformerEncoderConfig):
                raise TypeError(
                    "conformer encoder requires ConformerEncoderConfig"
                )
        elif self.config is not None:
            raise ValueError(
                "transcription_encoder.config is only supported when "
                "transcription_encoder.arch is transformer or conformer"
            )

    @classmethod
    def from_dict(cls, data: dict):
        if not isinstance(data, dict):
            raise TypeError("transcription_encoder must be a JSON object")

        allowed_keys = {"arch", "feature_backend", "config"}
        unknown_keys = set(data) - allowed_keys
        if unknown_keys:
            raise ValueError(
                f"Unknown transcription_encoder keys: {sorted(unknown_keys)}"
            )

        data = dict(data)
        arch = data.get("arch")
        config_data = data.get("config")
        if arch in {"transformer", "conformer"} and config_data is not None:
            if not isinstance(config_data, dict):
                raise TypeError(
                    "transcription_encoder.config must be a JSON object"
                )
            config_cls = (
                TransformerEncoderConfig
                if arch == "transformer"
                else ConformerEncoderConfig
            )
            data["config"] = config_cls.from_dict(config_data)

        return cls(**data)


@dataclass
class CodecHeadConfig:
    arch: str
    state: int | None = None
    heads: int | None = None
    ff_mult: int | None = None

    def __post_init__(self):
        if self.arch not in {"parallel", "causal_transformer"}:
            raise ValueError(f"Unsupported codec_head.arch: {self.arch}")
        structural_values = (self.state, self.heads, self.ff_mult)
        if self.arch == "parallel":
            if any(value is not None for value in structural_values):
                raise ValueError(
                    "parallel codec_head does not accept state/heads/ff_mult"
                )
            return
        if any(value is None for value in structural_values):
            raise ValueError(
                "causal_transformer codec_head requires state, heads, and "
                "ff_mult"
            )
        assert self.state is not None
        assert self.heads is not None
        assert self.ff_mult is not None
        if self.state <= 0:
            raise ValueError("codec_head.state must be positive")
        if self.heads <= 0:
            raise ValueError("codec_head.heads must be positive")
        if self.ff_mult <= 0:
            raise ValueError("codec_head.ff_mult must be positive")
        if self.state % self.heads != 0:
            raise ValueError(
                "codec_head.state must be divisible by codec_head.heads"
            )

    @classmethod
    def from_dict(cls, data: dict):
        if not isinstance(data, dict):
            raise TypeError("codec_head must be a JSON object")
        allowed_keys = {f.name for f in fields(cls)}
        unknown_keys = set(data) - allowed_keys
        if unknown_keys:
            raise ValueError(f"Unknown codec_head keys: {sorted(unknown_keys)}")
        return cls(**data)


@dataclass
class ModelConfig:
    d_model: int
    n_heads: int
    n_layers: int
    ff_mult: int
    drop_p: float
    max_seq_len: int
    midi_vocab_size: int
    n_kv_heads: int
    codec_byte_vocab_size: int
    transcription_encoder: TranscriptionEncoderConfig
    codec_head: CodecHeadConfig
    grad_checkpoint: bool
    resid_dropout: float = 0.0

    def __post_init__(self):
        if isinstance(self.transcription_encoder, dict):
            self.transcription_encoder = TranscriptionEncoderConfig.from_dict(
                self.transcription_encoder
            )
        if isinstance(self.codec_head, dict):
            self.codec_head = CodecHeadConfig.from_dict(self.codec_head)
        if not isinstance(
            self.transcription_encoder, TranscriptionEncoderConfig
        ):
            raise TypeError(
                "transcription_encoder must be TranscriptionEncoderConfig"
            )
        if not isinstance(self.codec_head, CodecHeadConfig):
            raise TypeError("codec_head must be CodecHeadConfig")
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError("n_heads must be divisible by n_kv_heads")

    @classmethod
    def from_json(cls, config_path: str):
        class_fields = {f.name for f in fields(cls)}

        with open(config_path, "r") as f:
            json_data = json.load(f)

        if not isinstance(json_data, dict):
            raise TypeError("Model config must be a JSON object")

        unknown_keys = set(json_data) - class_fields
        if unknown_keys:
            raise ValueError(
                f"Unknown model config keys: {sorted(unknown_keys)}"
            )

        return cls(**json_data)


def remove_compile_prefix(state_dict):
    def strip_prefixes(key: str) -> str:
        while True:
            for prefix in ("_orig_mod.", "module."):
                if key.startswith(prefix):
                    key = key[len(prefix) :]
                    break
            else:
                return key

    return {strip_prefixes(k): v for k, v in state_dict.items()}


def load_state_dict_with_fallback(
    module: nn.Module,
    state_dict,
    logger=None,
    checkpoint_path: str | None = None,
    checkpoint_include_prefix: str | None = None,
    checkpoint_strip_prefix: str | None = None,
    checkpoint_key_prefix: str | None = None,
    allowed_shape_mismatches: tuple[str, ...] = (),
):
    checkpoint_desc = checkpoint_path or "checkpoint"
    if checkpoint_include_prefix is not None:
        num_original_tensors = len(state_dict)
        state_dict = {
            key: value
            for key, value in state_dict.items()
            if key.startswith(checkpoint_include_prefix)
        }
        if logger is not None:
            logger.info(
                "Kept %s/%s checkpoint tensors matching prefix %r from %s",
                len(state_dict),
                num_original_tensors,
                checkpoint_include_prefix,
                checkpoint_desc,
            )
        if not state_dict:
            raise ValueError(
                f"No checkpoint tensors matched prefix "
                f"{checkpoint_include_prefix!r} in {checkpoint_desc}"
            )

    if checkpoint_strip_prefix is not None:
        keys_without_prefix = [
            key
            for key in state_dict
            if not key.startswith(checkpoint_strip_prefix)
        ]
        if keys_without_prefix:
            raise ValueError(
                f"Cannot strip checkpoint prefix "
                f"{checkpoint_strip_prefix!r}; keys do not match: "
                f"{keys_without_prefix[:5]}"
            )
        state_dict = {
            key[len(checkpoint_strip_prefix) :]: value
            for key, value in state_dict.items()
        }
        if logger is not None:
            logger.info(
                "Stripped checkpoint key prefix %r from %s tensors from %s",
                checkpoint_strip_prefix,
                len(state_dict),
                checkpoint_desc,
            )

    if checkpoint_key_prefix is not None:
        state_dict = {
            f"{checkpoint_key_prefix}{key}": value
            for key, value in state_dict.items()
        }
        if logger is not None:
            logger.info(
                "Prepended checkpoint key prefix %r to %s tensors from %s",
                checkpoint_key_prefix,
                len(state_dict),
                checkpoint_desc,
            )

    try:
        result = module.load_state_dict(state_dict, strict=True)
        if logger is not None:
            logger.info(f"Loaded {checkpoint_desc} with strict=True")
        return result
    except Exception as strict_error:
        if logger is not None:
            logger.warning(
                f"Failed to load {checkpoint_desc} with strict=True:\n"
                f"{strict_error}\nTrying with strict=False..."
            )

    try:
        result = module.load_state_dict(state_dict, strict=False)
        if logger is not None:
            logger.info(f"Loaded {checkpoint_desc} with strict=False")
            if result.missing_keys:
                logger.warning(
                    "Missing keys after checkpoint load: "
                    f"{list(result.missing_keys)}"
                )
            if result.unexpected_keys:
                logger.warning(
                    "Unexpected keys after checkpoint load: "
                    f"{list(result.unexpected_keys)}"
                )
        return result

    except Exception as relaxed_error:
        if logger is not None:
            logger.warning(
                f"Failed to load {checkpoint_desc} with strict=False:\n"
                f"{relaxed_error}\nTrying allowed shape-mismatch fallback..."
            )

    module_state = module.state_dict()
    mismatched_shapes = {}
    for key, value in state_dict.items():
        module_key = key
        if module_key not in module_state and key.startswith("encoder."):
            module_key = key[len("encoder.") :]
        if module_key not in module_state:
            continue
        if tuple(value.shape) != tuple(module_state[module_key].shape):
            mismatched_shapes[key] = (
                module_key,
                tuple(value.shape),
                tuple(module_state[module_key].shape),
            )

    if not mismatched_shapes:
        raise RuntimeError(
            f"Failed to load {checkpoint_desc}, but no shape mismatches "
            "were found for fallback."
        )

    non_allowed = [
        key
        for key, (module_key, *_shapes) in mismatched_shapes.items()
        if key not in allowed_shape_mismatches
        and module_key not in allowed_shape_mismatches
    ]
    if non_allowed:
        details = {key: mismatched_shapes[key] for key in non_allowed}
        raise RuntimeError(
            f"Refusing to skip non-allowlisted shape mismatches in "
            f"{checkpoint_desc}: {details}"
        )

    filtered_state_dict = {
        key: value
        for key, value in state_dict.items()
        if key not in mismatched_shapes
    }
    skipped_details = {
        key: {
            "checkpoint_shape": ckpt_shape,
            "model_shape": model_shape,
        }
        for key, (
            _module_key,
            ckpt_shape,
            model_shape,
        ) in mismatched_shapes.items()
    }
    if logger is not None:
        logger.warning(
            f"Skipping allowlisted shape mismatches for {checkpoint_desc}: "
            f"{skipped_details}"
        )

    result = module.load_state_dict(filtered_state_dict, strict=False)
    if logger is not None:
        logger.info(
            f"Loaded {checkpoint_desc} with strict=False after skipping "
            "allowlisted shape mismatches"
        )
        if result.missing_keys:
            logger.warning(
                "Missing keys after checkpoint load: "
                f"{list(result.missing_keys)}"
            )
        if result.unexpected_keys:
            logger.warning(
                "Unexpected keys after checkpoint load: "
                f"{list(result.unexpected_keys)}"
            )

    return result


class FusedEncoderBlock(nn.Module):
    def __init__(self, model_config: ModelConfig, resid_dropout: float = 0.0):
        super().__init__()
        self.drop_p = model_config.drop_p
        self.n_heads = model_config.n_heads
        self.n_kv_heads = model_config.n_kv_heads
        self.d_head = model_config.d_model // model_config.n_heads
        self.q_size = self.n_heads * self.d_head
        self.kv_size = self.n_kv_heads * self.d_head
        self.max_seq_len = model_config.max_seq_len
        self.resid_dropout = resid_dropout

        self.mixed_qkv = nn.Linear(
            in_features=model_config.d_model,
            out_features=self.q_size + 2 * self.kv_size,
            bias=False,
        )
        self.att_proj_linear = nn.Linear(
            in_features=model_config.d_model,
            out_features=model_config.d_model,
            bias=False,
        )

        self.ff_gate_proj = nn.Linear(
            in_features=model_config.d_model,
            out_features=model_config.d_model * model_config.ff_mult,
            bias=False,
        )
        self.ff_up_proj = nn.Linear(
            in_features=model_config.d_model,
            out_features=model_config.d_model * model_config.ff_mult,
            bias=False,
        )
        self.ff_down_proj = nn.Linear(
            in_features=model_config.d_model * model_config.ff_mult,
            out_features=model_config.d_model,
            bias=False,
        )

        self.norm1 = nn.LayerNorm(model_config.d_model)
        self.norm2 = nn.LayerNorm(model_config.d_model)

    def forward(self, x: torch.Tensor, freqs_cis: torch.Tensor):
        att_out = self._att_block(self.norm1(x), freqs_cis)
        x = x + F.dropout(att_out, p=self.resid_dropout, training=self.training)

        ff_out = self._ff_block(self.norm2(x))
        x = x + F.dropout(ff_out, p=self.resid_dropout, training=self.training)

        return x

    def _att_block(self, x: torch.Tensor, freqs_cis: torch.Tensor):
        batch_size, seq_len, _ = x.shape
        mixed_qkv = self.mixed_qkv(x)
        xq, xk, xv = mixed_qkv.split(
            [self.q_size, self.kv_size, self.kv_size], dim=-1
        )

        # RoPE writes in place, so q and k need contiguous storage.
        xq = xq.reshape(
            batch_size, seq_len, self.n_heads, self.d_head
        ).contiguous()
        xk = xk.reshape(
            batch_size, seq_len, self.n_kv_heads, self.d_head
        ).contiguous()
        xv = xv.view(batch_size, seq_len, self.n_kv_heads, self.d_head)

        xq = apply_rotary_emb(xq, freqs_cis)
        xk = apply_rotary_emb(xk, freqs_cis)
        xq, xk, xv = map(lambda t: t.transpose(1, 2), (xq, xk, xv))

        att = F.scaled_dot_product_attention(
            query=xq,
            key=xk,
            value=xv,
            is_causal=True,
            enable_gqa=self.n_kv_heads != self.n_heads,
        )

        out = att.transpose(1, 2).contiguous()
        out = out.view(batch_size, seq_len, self.n_heads * self.d_head)

        return self.att_proj_linear(out)

    def _ff_block(self, x: torch.Tensor):
        return self.ff_down_proj(
            F.silu(self.ff_gate_proj(x)) * self.ff_up_proj(x)
        )


class Transformer(nn.Module):
    def __init__(self, model_config: ModelConfig):
        super().__init__()
        self.model_config = model_config
        self.register_buffer(
            "freqs_cis",
            precompute_freqs_cis(
                seq_len=self.model_config.max_seq_len,
                n_elem=self.model_config.d_model // self.model_config.n_heads,
                base=500000,
            ),
            persistent=False,
        )

        self.midi_embeddings = nn.Embedding(
            num_embeddings=model_config.midi_vocab_size,
            embedding_dim=model_config.d_model,
        )

        self.codec_frame_embeddings = CodecFrameEmbedding(
            d_model=model_config.d_model,
            codec_byte_vocab_size=model_config.codec_byte_vocab_size,
        )

        self.out_layer_norm = nn.LayerNorm(model_config.d_model)
        self.encode_layers = nn.ModuleList()

        for layer_index in range(model_config.n_layers):
            if model_config.resid_dropout > 0:
                layer_dropout = model_config.resid_dropout * (
                    layer_index / (model_config.n_layers - 1)
                )
            else:
                layer_dropout = 0.0

            self.encode_layers.append(
                FusedEncoderBlock(model_config, resid_dropout=layer_dropout)
            )

    def embed_codec_frames(
        self,
        codec_ids: torch.Tensor,
        codec_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.codec_frame_embeddings(codec_ids, codec_mask)

    # Synthesis-only: interleave MIDI and codec embeddings by position.
    def embed_synthesis_tokens(
        self,
        midi_ids: torch.Tensor,
        codec_ids: torch.Tensor,
        codec_mask: torch.Tensor,
    ) -> torch.Tensor:
        if midi_ids.ndim != 2:
            raise ValueError("midi_ids must have shape [B, T]")
        if codec_ids.shape != (
            midi_ids.shape[0],
            CODEC_NUM_CODEBOOKS,
            midi_ids.shape[1],
        ):
            raise ValueError(
                "codec_ids must have shape [B, 4, T] aligned with midi_ids"
            )
        if codec_mask.shape != midi_ids.shape or codec_mask.dtype != torch.bool:
            raise ValueError("codec_mask must be bool with shape [B, T]")
        midi_embeddings = self.embed_midi_tokens(midi_ids)
        codec_embeddings = self.embed_codec_frames(codec_ids, codec_mask)
        # MIDI and codec IDs use separate namespaces; the mask selects which
        # [B, T, D] embedding represents each sequence position.
        return torch.where(
            codec_mask.unsqueeze(-1),
            codec_embeddings,
            midi_embeddings,
        )

    def embed_midi_tokens(self, midi_ids: torch.Tensor) -> torch.Tensor:
        return self.midi_embeddings(midi_ids)

    def forward(self, src: torch.Tensor):
        hidden_states = src
        freqs_cis = self.freqs_cis[: hidden_states.shape[1]]  # ty: ignore

        if self.model_config.grad_checkpoint and self.training:
            for layer in self.encode_layers:

                def create_custom_forward(module):
                    def custom_forward(*args):
                        return module(*args)

                    return custom_forward

                hidden_states = torch.utils.checkpoint.checkpoint(
                    create_custom_forward(layer),
                    hidden_states,
                    freqs_cis,
                    preserve_rng_state=True,
                    use_reentrant=False,
                )
        else:
            for layer in self.encode_layers:
                hidden_states = layer(hidden_states, freqs_cis=freqs_cis)

        return self.out_layer_norm(hidden_states)


# Embed each byte slot separately, then pool them into one codec-frame embedding.
class CodecFrameEmbedding(nn.Module):
    def __init__(self, d_model: int, codec_byte_vocab_size: int):
        super().__init__()
        if codec_byte_vocab_size != AUDIO_EOS_BYTE_ID + 1:
            raise ValueError(
                "codec_byte_vocab_size must contain 256 byte values plus "
                "BOS and EOS"
            )
        self.byte_embeddings = nn.ModuleList(
            nn.Embedding(codec_byte_vocab_size, d_model)
            for _ in range(CODEC_BYTE_SLOTS)
        )
        self.output_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        codec_ids: torch.Tensor,
        codec_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # [B, 4, T] codec IDs -> [B, T, 8] byte IDs.
        codec_bytes = codec_frames_to_bytes(codec_ids, codec_mask)
        embeddings = [
            embedding(codec_bytes[..., slot])
            for slot, embedding in enumerate(self.byte_embeddings)
        ]
        # Eight [B, T, D] embeddings -> one [B, T, D] frame embedding.
        combined = torch.stack(embeddings, dim=0).sum(dim=0)
        combined = combined / math.sqrt(CODEC_BYTE_SLOTS)
        return self.output_norm(combined)


# Predict all eight frame bytes independently from each temporal hidden state.
class ParallelCodecHead(nn.Module):
    def __init__(self, d_model: int, codec_byte_vocab_size: int):
        super().__init__()
        self.output_projections = nn.ModuleList(
            nn.Linear(d_model, codec_byte_vocab_size, bias=False)
            for _ in range(CODEC_BYTE_SLOTS)
        )

    def forward(
        self,
        hidden: torch.Tensor,
        byte_targets: torch.Tensor | None = None,
    ) -> torch.Tensor:
        del byte_targets
        return torch.stack(
            [projection(hidden) for projection in self.output_projections],
            dim=-2,
        )


# Use temporal frame context to causally decode within-frame codec tokens,
# following the temporal/depth split in Live Music Models.
class CausalTransformerCodecHead(nn.Module):
    def __init__(
        self,
        d_model: int,
        codec_byte_vocab_size: int,
        depth_state: int,
        depth_heads: int,
        ff_mult: int,
    ):
        super().__init__()
        self.codec_byte_vocab_size = codec_byte_vocab_size
        self.temporal_projection = nn.Linear(d_model, depth_state, bias=False)
        self.byte_embedding = nn.Embedding(codec_byte_vocab_size, depth_state)
        self.depth_position_embedding = nn.Embedding(
            CODEC_BYTE_SLOTS, depth_state
        )
        self.depth_layer = nn.TransformerEncoderLayer(
            d_model=depth_state,
            nhead=depth_heads,
            dim_feedforward=depth_state * ff_mult,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
            bias=False,
        )
        # A pre-norm encoder layer does not normalize its final residual output.
        self.output_norm = nn.LayerNorm(depth_state)
        self.output_projections = nn.ModuleList(
            nn.Linear(depth_state, codec_byte_vocab_size, bias=False)
            for _ in range(CODEC_BYTE_SLOTS)
        )
        self.register_buffer(
            "causal_mask",
            torch.triu(
                torch.ones(
                    CODEC_BYTE_SLOTS,
                    CODEC_BYTE_SLOTS,
                    dtype=torch.bool,
                ),
                diagonal=1,
            ),
            persistent=False,
        )

    @staticmethod
    def build_depth_inputs(
        byte_targets: torch.Tensor,
        hidden: torch.Tensor,
    ) -> torch.Tensor:
        # [B, T, D] hidden shape -> [B, T, 8] depth-input IDs.
        shape = (*hidden.shape[:-1], CODEC_BYTE_SLOTS)
        if byte_targets.shape != shape:
            raise ValueError(
                f"byte_targets must have shape {shape}, got "
                f"{tuple(byte_targets.shape)}"
            )
        # Teacher forcing uses [START, b0, ..., b6] to predict [b0, ..., b7].
        # Ignored frames use START as a harmless valid embedding input.
        previous_bytes = byte_targets[..., :-1]
        previous_bytes = previous_bytes.masked_fill(
            previous_bytes < 0,
            DEPTH_START_BYTE_ID,
        )
        return F.pad(previous_bytes, (1, 0), value=DEPTH_START_BYTE_ID)

    # Project [B, T, D] temporal states to [B, T, S] and broadcast over depth.
    def _forward_depth_inputs(
        self,
        hidden: torch.Tensor,
        depth_inputs: torch.Tensor,
    ) -> torch.Tensor:
        if hidden.ndim != 3:
            raise ValueError("hidden must have shape [B, T, D]")
        batch_size, seq_len, _ = hidden.shape
        if depth_inputs.shape[:2] != (batch_size, seq_len):
            raise ValueError(
                "depth_inputs must have leading dimensions [B, T] matching "
                "hidden"
            )

        depth = depth_inputs.shape[-1]
        if not 1 <= depth <= CODEC_BYTE_SLOTS:
            raise ValueError(
                "depth input length must be in "
                f"[1, {CODEC_BYTE_SLOTS}], got {depth}"
            )

        # [B, T, D] -> [B*T, 1, S], shared by every slot in its frame.
        depth_hidden = self.temporal_projection(hidden).reshape(
            batch_size * seq_len, 1, -1
        )
        # [B, T, depth] IDs -> [B*T, depth, S] conditioned slot inputs.
        flat_inputs = depth_inputs.reshape(batch_size * seq_len, depth)
        depth_hidden = depth_hidden + self.byte_embedding(flat_inputs)
        positions = torch.arange(depth, device=hidden.device)
        depth_hidden = depth_hidden + self.depth_position_embedding(positions)
        causal_mask = self.causal_mask[:depth, :depth]  # ty: ignore
        depth_hidden = self.depth_layer(
            depth_hidden,
            src_mask=causal_mask,
        )
        depth_hidden = self.output_norm(depth_hidden)

        # Slots retain separate output heads for codebook/byte specialization.
        logits = torch.stack(
            [
                self.output_projections[slot](depth_hidden[:, slot])
                for slot in range(depth)
            ],
            dim=1,
        )
        return logits.reshape(
            batch_size,
            seq_len,
            depth,
            self.codec_byte_vocab_size,
        )

    def forward(
        self,
        hidden: torch.Tensor,
        byte_targets: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # [B, T, D] and [B, T, 8] -> logits [B, T, 8, byte_vocab].
        if byte_targets is None:
            raise ValueError(
                "byte_targets are required for teacher-forced depth training; "
                "use next_byte_logits for autoregressive inference"
            )
        depth_inputs = self.build_depth_inputs(byte_targets, hidden)
        return self._forward_depth_inputs(hidden, depth_inputs)

    def next_byte_logits(
        self,
        hidden: torch.Tensor,
        prefix_bytes: torch.Tensor,
    ) -> torch.Tensor:
        if prefix_bytes.shape[:-1] != hidden.shape[:-1]:
            raise ValueError(
                "prefix_bytes leading dimensions must match hidden"
            )
        if prefix_bytes.shape[-1] >= CODEC_BYTE_SLOTS:
            raise ValueError("A codec frame already contains all byte slots")
        depth_inputs = torch.cat(
            [
                torch.full(
                    (*prefix_bytes.shape[:-1], 1),
                    AUDIO_BOS_BYTE_ID,
                    dtype=torch.long,
                    device=prefix_bytes.device,
                ),
                prefix_bytes,
            ],
            dim=-1,
        )
        return self._forward_depth_inputs(hidden, depth_inputs)[..., -1, :]


class TransformerAudio(nn.Module):
    def __init__(self, model_config: ModelConfig):
        super().__init__()

        self.model_config = model_config
        self.max_seq_len = model_config.max_seq_len
        self.codec_byte_vocab_size = model_config.codec_byte_vocab_size
        self.model = Transformer(model_config)
        self.transcription_encoder = build_transcription_encoder(model_config)
        self.midi_head = nn.Linear(
            model_config.d_model, model_config.midi_vocab_size, bias=False
        )
        if model_config.codec_head.arch == "parallel":
            self.codec_head = ParallelCodecHead(
                d_model=model_config.d_model,
                codec_byte_vocab_size=model_config.codec_byte_vocab_size,
            )
        elif model_config.codec_head.arch == "causal_transformer":
            assert model_config.codec_head.state is not None
            assert model_config.codec_head.heads is not None
            assert model_config.codec_head.ff_mult is not None
            self.codec_head = CausalTransformerCodecHead(
                d_model=model_config.d_model,
                codec_byte_vocab_size=model_config.codec_byte_vocab_size,
                depth_state=model_config.codec_head.state,
                depth_heads=model_config.codec_head.heads,
                ff_mult=model_config.codec_head.ff_mult,
            )
        else:
            raise ValueError(
                f"Unsupported codec_head.arch: {model_config.codec_head.arch}"
            )

    def embed_transcription_input(
        self,
        audio_input: torch.Tensor,
    ) -> torch.Tensor:
        if (
            self.model_config.transcription_encoder.feature_backend
            == "codec_tokens"
        ):
            return self.model.embed_codec_frames(audio_input)
        if self.transcription_encoder is None:
            raise RuntimeError(
                "This model config does not include a transcription encoder"
            )
        return self.transcription_encoder(audio_input)

    def _validate_training_src(self, src: torch.Tensor) -> None:
        expected_seq_len = self.max_seq_len - 1
        if src.ndim != 3 or src.shape[1] != expected_seq_len:
            raise ValueError(
                "src must contain already-shifted [B, max_seq_len - 1, D] "
                f"embeddings; got {tuple(src.shape)}"
            )

    def forward(
        self,
        src: torch.Tensor | None = None,
        codec_byte_targets: torch.Tensor | None = None,
        audio_inputs: torch.Tensor | None = None,
        midi_ids: torch.Tensor | None = None,
        expected_audio_seq_len: int | None = None,
        expected_midi_seq_len: int | None = None,
    ):
        assert (audio_inputs is None) == (midi_ids is None)
        assert (src is None) != (audio_inputs is None)
        assert (expected_audio_seq_len, expected_midi_seq_len).count(None) != 1
        assert audio_inputs is not None or expected_audio_seq_len is None

        # Either pass in audio_input + midi_ids (transcription) or src (synthesis)
        is_transcription = audio_inputs is not None
        if audio_inputs is not None and midi_ids is not None:
            audio_embeds = self.embed_transcription_input(audio_inputs)
            midi_embeds = self.model.embed_midi_tokens(midi_ids)
            assert audio_embeds.shape[0] == midi_embeds.shape[0]
            assert expected_audio_seq_len in (None, audio_embeds.size(1))
            assert expected_midi_seq_len in (None, midi_embeds.size(1))
            src = torch.cat([audio_embeds, midi_embeds], dim=1)
            assert src.shape[1] == self.max_seq_len
            # Drop the final input because shifted next-token labels end here.
            src = src[:, :-1]
        else:
            assert src is not None

        self._validate_training_src(src)
        hidden = self.model(src=src)
        midi_logits = self.midi_head(hidden)
        # Transcription has no codec targets; its codec logits are unused.
        codec_logits = (
            None
            if is_transcription
            else self.codec_head(hidden, codec_byte_targets)
        )

        return hidden, midi_logits, codec_logits


def precompute_freqs_cis(
    seq_len: int,
    n_elem: int,
    base: int = 500000,
):
    freqs = 1.0 / (
        base ** (torch.arange(0, n_elem, 2)[: (n_elem // 2)].float() / n_elem)
    )
    t = torch.arange(seq_len, device=freqs.device)
    freqs = torch.outer(t, freqs)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
    cache = torch.stack([freqs_cis.real, freqs_cis.imag], dim=-1)

    return cache


@torch.jit.script
def apply_rotary_emb(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    # Apply RoPE in place to avoid extra allocations in the attention path.
    x_float = x.float()
    freqs_cis = freqs_cis.detach()
    d = x_float.shape[-1] // 2
    cos = freqs_cis[..., 0][None, :, None]
    sin = freqs_cis[..., 1][None, :, None]
    x1, x2 = x_float[..., :d], x_float[..., d : d * 2]
    tmp = x1.clone()
    x1.mul_(cos).addcmul_(x2, sin, value=-1)
    x2.mul_(cos).addcmul_(tmp, sin, value=1)
    return x.copy_(x_float)
