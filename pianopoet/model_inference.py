import torch
import torch.nn as nn

from torch.nn import functional as F

from pianopoet.model import (
    CODEC_NUM_CODEBOOKS,
    CausalTransformerCodecHead,
    CodecFrameEmbedding,
    ModelConfig,
    ParallelCodecHead,
    apply_rotary_emb,
    precompute_freqs_cis,
)
from pianopoet.encoder import build_transcription_encoder

# KV-cache / cudagraph-friendly inference implementation of the training-time
# TransformerAudio model. This keeps the checkpoint-facing module structure
# aligned with model.py, but swaps in an embedding-first cached decoder so
# transcription can prefill from raw audio embeddings while synthesis can
# prefill from mixed MIDI/audio-code token embeddings and then decode one
# position at a time.


class KVCache(nn.Module):
    def __init__(
        self,
        max_batch_size: int,
        max_seq_length: int,
        n_heads: int,
        head_dim: int,
        dtype=torch.bfloat16,
    ):
        super().__init__()
        cache_shape = (max_batch_size, n_heads, max_seq_length, head_dim)
        self.register_buffer("k_cache", torch.zeros(cache_shape, dtype=dtype))
        self.register_buffer("v_cache", torch.zeros(cache_shape, dtype=dtype))

    def update(
        self, input_pos: torch.Tensor, k_val: torch.Tensor, v_val: torch.Tensor
    ):
        self.k_cache[:, :, input_pos] = k_val
        self.v_cache[:, :, input_pos] = v_val

        return self.k_cache, self.v_cache


class FusedEncoderBlock(nn.Module):
    def __init__(self, model_config: ModelConfig):
        super().__init__()
        self.n_heads = model_config.n_heads
        self.n_kv_heads = model_config.n_kv_heads
        self.d_head = model_config.d_model // model_config.n_heads
        self.q_size = self.n_heads * self.d_head
        self.kv_size = self.n_kv_heads * self.d_head

        self.mixed_qkv = nn.Linear(
            model_config.d_model, self.q_size + 2 * self.kv_size, bias=False
        )
        self.att_proj_linear = nn.Linear(
            model_config.d_model, model_config.d_model, bias=False
        )

        self.ff_gate_proj = nn.Linear(
            model_config.d_model,
            model_config.d_model * model_config.ff_mult,
            bias=False,
        )
        self.ff_up_proj = nn.Linear(
            model_config.d_model,
            model_config.d_model * model_config.ff_mult,
            bias=False,
        )
        self.ff_down_proj = nn.Linear(
            model_config.d_model * model_config.ff_mult,
            model_config.d_model,
            bias=False,
        )

        self.norm1 = nn.LayerNorm(model_config.d_model)
        self.norm2 = nn.LayerNorm(model_config.d_model)

        self.kv_cache: KVCache | None = None

    def forward(
        self,
        x: torch.Tensor,
        input_pos: torch.Tensor,
        freqs_cis: torch.Tensor,
        mask: torch.Tensor,
    ):
        x = x + self._att_block(self.norm1(x), input_pos, freqs_cis, mask)
        x = x + self._ff_block(self.norm2(x))

        return x

    def _att_block(
        self,
        x: torch.Tensor,
        input_pos: torch.Tensor,
        freqs_cis: torch.Tensor,
        mask: torch.Tensor,
    ):
        if self.kv_cache is None:
            raise RuntimeError(
                "KV cache is not initialized. Call setup_cache() first."
            )

        batch_size, seq_len, _ = x.shape
        xq, xk, xv = self.mixed_qkv(x).split(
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

        k, v = self.kv_cache.update(input_pos, xk, xv)
        att = F.scaled_dot_product_attention(
            query=xq,
            key=k,
            value=v,
            attn_mask=mask,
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
                seq_len=model_config.max_seq_len,
                n_elem=model_config.d_model // model_config.n_heads,
                base=500000,
            ),
            persistent=False,
        )
        self.register_buffer(
            "causal_mask",
            torch.tril(
                torch.ones(
                    model_config.max_seq_len,
                    model_config.max_seq_len,
                    dtype=torch.bool,
                )
            ),
            persistent=False,
        )

        self.midi_embeddings = nn.Embedding(
            model_config.midi_vocab_size, model_config.d_model
        )
        self.codec_frame_embeddings = CodecFrameEmbedding(
            d_model=model_config.d_model,
            codec_byte_vocab_size=model_config.codec_byte_vocab_size,
        )

        self.out_layer_norm = nn.LayerNorm(model_config.d_model)
        self.encode_layers = nn.ModuleList(
            FusedEncoderBlock(model_config)
            for _ in range(model_config.n_layers)
        )

    def embed_codec_frames(self, codec_ids: torch.Tensor) -> torch.Tensor:
        return self.codec_frame_embeddings(codec_ids)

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
        codec_embeddings = self.embed_codec_frames(codec_ids)
        return torch.where(
            codec_mask.unsqueeze(-1), codec_embeddings, midi_embeddings
        )

    def embed_midi_tokens(self, midi_ids: torch.Tensor) -> torch.Tensor:
        return self.midi_embeddings(midi_ids)

    def forward(self, src: torch.Tensor, input_pos: torch.Tensor):
        hidden_states = src
        freqs_cis = self.freqs_cis[input_pos]
        mask = self.causal_mask[input_pos]

        for layer in self.encode_layers:
            hidden_states = layer(hidden_states, input_pos, freqs_cis, mask)

        return self.out_layer_norm(hidden_states)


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
        else:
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

    def embed_codec_frames(self, codec_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_codec_frames(codec_ids)

    def embed_synthesis_tokens(
        self,
        midi_ids: torch.Tensor,
        codec_ids: torch.Tensor,
        codec_mask: torch.Tensor,
    ) -> torch.Tensor:
        return self.model.embed_synthesis_tokens(
            midi_ids, codec_ids, codec_mask
        )

    def embed_midi_tokens(self, midi_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_midi_tokens(midi_ids)

    def embed_transcription_input(
        self, audio_input: torch.Tensor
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

    def embed_audio(self, wav: torch.Tensor) -> torch.Tensor:
        return self.embed_transcription_input(wav)

    def forward(self, src: torch.Tensor, input_pos: torch.Tensor):
        hidden = self.model(src=src, input_pos=input_pos)
        midi_logits = self.midi_head(hidden)
        return hidden, midi_logits

    def setup_cache(
        self,
        batch_size: int,
        max_seq_len: int,
        dtype=torch.bfloat16,
        device="cuda",
    ):
        for layer in self.model.encode_layers:
            layer.kv_cache = KVCache(
                max_batch_size=batch_size,
                max_seq_length=max_seq_len,
                n_heads=self.model_config.n_kv_heads,
                head_dim=self.model_config.d_model // self.model_config.n_heads,
                dtype=dtype,
            ).to(device)

    def reset_cache(self):
        for layer in self.model.encode_layers:
            if layer.kv_cache is not None:
                layer.kv_cache.k_cache.zero_()
                layer.kv_cache.v_cache.zero_()
