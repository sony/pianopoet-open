import argparse
import json
import sys
import torch
import torch.nn.functional as F

from functools import partial
from pathlib import Path
from torchcodec.encoders import AudioEncoder
from torchcodec.decoders import AudioDecoder
from safetensors.torch import load_file

from ariautils.midi import MidiDict

from pianopoet.model import (
    AUDIO_BOS_TOKEN_ID,
    AUDIO_EOS_TOKEN_ID,
    CODEC_BYTE_SLOTS,
    CODEC_NUM_CODEBOOKS,
    CausalTransformerCodecHead,
    remove_compile_prefix,
)
from pianopoet.model_inference import TransformerAudio, ModelConfig
from pianopoet.audio import (
    CODEC_HOP_SAMPLES,
    CODEC_SAMPLE_RATE,
    TRANSCRIPTION_SAMPLE_RATE,
)
from pianopoet.codec import FY26Codec, decode_wav, encode_wav, load_codec
from pianopoet.data import (
    DEFAULT_PEDAL_BUFFER,
    DEFAULT_PEDAL_THRESHOLD,
    TOKENIZER_CONFIG_PATH,
    _get_midi_seq,
    _get_wav,
)
from pianopoet.tokenizer import TranscriptionTokenizer

CLIP_LEN_MS = 15000
ABS_TIME_STEP_MS = 5000
TRANSCRIBE_AUDIO_SEQ_LEN = 750
TRANSCRIBE_AUDIO_PROMPT_OVERHEAD = TRANSCRIBE_AUDIO_SEQ_LEN + 1
CODEC_FRAMES_PER_STEP = (
    ABS_TIME_STEP_MS * CODEC_SAMPLE_RATE // (1000 * CODEC_HOP_SAMPLES)
)
SYNTH_INITIAL_CODEC_FRAMES = 2 * CODEC_FRAMES_PER_STEP
SYNTH_CONTEXT_CODEC_FRAMES = CODEC_FRAMES_PER_STEP

# Audio-condition prefix length, matching synthesis training in train.py.
AUDIO_CONDITION_LEN_MS = 5000
AUDIO_CONDITION_CODEC_FRAMES = round(
    AUDIO_CONDITION_LEN_MS * CODEC_FRAMES_PER_STEP / ABS_TIME_STEP_MS
)

AUDIO_BOS_BYTE_ID = 256
AUDIO_EOS_BYTE_ID = 257
AUDIO_EXTENSIONS = {".flac", ".mp3", ".wav"}
MIDI_EXTENSIONS = {".mid", ".midi"}


def _multinomial_sample(probs: torch.Tensor) -> torch.Tensor:
    """Sample over the last dimension, preserving any leading dimensions."""
    flat_probs = probs.reshape(-1, probs.shape[-1])
    samples = torch.multinomial(flat_probs, num_samples=1)
    return samples.reshape(probs.shape[:-1])


def _top_p_sample(probs: torch.Tensor, top_p: float) -> torch.Tensor:
    sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
    cumsum = torch.cumsum(sorted_probs, dim=-1)
    mask = cumsum - sorted_probs > top_p
    sorted_probs[mask] = 0.0
    sorted_probs /= sorted_probs.sum(dim=-1, keepdim=True)
    sampled_sorted_idx = _multinomial_sample(sorted_probs)

    return torch.gather(
        sorted_indices, dim=-1, index=sampled_sorted_idx.unsqueeze(-1)
    ).squeeze(-1)


def _min_p_sample(probs: torch.Tensor, min_p: float) -> torch.Tensor:
    max_prob = probs.max(dim=-1, keepdim=True).values
    threshold = max_prob * min_p
    mask = probs < threshold
    probs = probs.clone()
    probs[mask] = 0.0
    probs /= probs.sum(dim=-1, keepdim=True)

    return _multinomial_sample(probs)


def _sample_from_probs(
    probs: torch.Tensor,
    top_p: float | None,
    min_p: float | None,
) -> torch.Tensor:
    if min_p is not None:
        return _min_p_sample(probs, min_p)
    elif top_p is not None:
        return _top_p_sample(probs, top_p)
    else:
        return _multinomial_sample(probs)


def _mask_audio_special_logits(
    logits: torch.Tensor, allow_eos: bool = True
) -> torch.Tensor:
    logits = logits.clone()
    logits[..., AUDIO_BOS_BYTE_ID] = -torch.inf
    if not allow_eos:
        logits[..., AUDIO_EOS_BYTE_ID] = -torch.inf
    return logits


# Grammar of the absolute MIDI stream (see ariautils absolute.py / the parser in
# _get_complete_midi_records): a record head is a note token, a pedal token, a
# time token or EOS; a note head is followed by (onset, dur); a pedal token is
# followed by (onset) only -- never dur. Constraining decoding to this grammar
# eliminates the `<T> <PED_*> <onset> dur` crash at chunk boundaries.
_STATE_ALLOWED = {
    "head": {"note", "ped", "time", "eos"},
    "note_onset": {"onset"},
    "note_dur": {"dur"},
    "ped_onset": {"onset"},
}
_GRAMMAR_MASK_CACHE: dict = {}


def _grammar_categories(tokenizer: "TranscriptionTokenizer") -> dict[int, str]:
    cats: dict[int, str] = {}
    for tok, tid in tokenizer.tok_to_id.items():
        if isinstance(tok, tuple):
            cats[tid] = (
                tok[0]
                if tok[0] in ("onset", "dur")
                else ("note" if tok[0] == "piano" else "other")
            )
        elif tok in (tokenizer.ped_on_tok, tokenizer.ped_off_tok):
            cats[tid] = "ped"
        elif tok == tokenizer.time_tok:
            cats[tid] = "time"
        elif tok == tokenizer.eos_tok:
            cats[tid] = "eos"
        else:
            cats[tid] = "other"
    return cats


def _get_grammar_masks(
    tokenizer: "TranscriptionTokenizer", device: str
) -> tuple[dict[str, torch.Tensor], dict[int, str]]:
    key = (id(tokenizer), str(device), len(tokenizer.vocab))
    cached = _GRAMMAR_MASK_CACHE.get(key)
    if cached is not None:
        return cached
    cats = _grammar_categories(tokenizer)
    vocab_size = len(tokenizer.vocab)
    masks: dict[str, torch.Tensor] = {}
    for state, allowed in _STATE_ALLOWED.items():
        m = torch.full((vocab_size,), float("-inf"), device=device)
        for tid, cat in cats.items():
            if cat in allowed:
                m[tid] = 0.0
        masks[state] = m
    result = (masks, cats)
    _GRAMMAR_MASK_CACHE[key] = result
    return result


def _advance_grammar_state(state: str, cat: str) -> str:
    if state == "head":
        if cat == "note":
            return "note_onset"
        if cat == "ped":
            return "ped_onset"
        return "head"
    if state == "note_onset":
        return "note_dur"
    # note_dur and ped_onset both complete a record.
    return "head"


def _get_prompt_num_frames(
    prompt_duration_ms: float,
    sample_rate: int = CODEC_SAMPLE_RATE,
) -> int:
    return int(prompt_duration_ms * sample_rate / 1e3)


def _load_midi_prompt_tokens(
    tokenizer: TranscriptionTokenizer,
    midi_prompt_path: str,
    prompt_start_ms: float,
    prompt_duration_ms: float,
) -> list[int]:
    mid = _get_midi_seq(
        file_path=midi_prompt_path,
        resolved_path=str(Path(midi_prompt_path).resolve()),
        start_ms=prompt_start_ms,
        clip_len_ms=int(prompt_duration_ms),
    )

    try:
        mid_seq = tokenizer.tokenize(
            mid, remove_preceding_silence=False, add_dim_tok=False
        )
        bos_pos = mid_seq.index(tokenizer.bos_tok)
        mid_seq = mid_seq[bos_pos:]
    except Exception:
        if len(mid.note_msgs) == 0:
            mid_seq = [tokenizer.bos_tok, tokenizer.eos_tok]
        else:
            raise

    mid_enc = tokenizer.encode(mid_seq)
    midi_bos_id = tokenizer.tok_to_id[tokenizer.bos_tok]
    midi_eos_id = tokenizer.tok_to_id[tokenizer.eos_tok]
    if mid_enc[0] != midi_bos_id:
        mid_enc = [midi_bos_id] + mid_enc
    if mid_enc[-1] != midi_eos_id:
        mid_enc = mid_enc + [midi_eos_id]

    return mid_enc


def _load_audio_prompt_wav(
    audio_prompt_path: str,
    audio_offset_ms: float,
    prompt_duration_ms: float,
    sample_rate: int = CODEC_SAMPLE_RATE,
    stereo: bool = False,
) -> torch.Tensor:
    wav = _get_wav(
        file_path=audio_prompt_path,
        start_ms=audio_offset_ms,
        clip_len_ms=int(prompt_duration_ms),
        sample_rate=sample_rate,
        audio_metadata={},
    )
    if stereo:
        if wav.shape[0] == 1:
            wav = wav.repeat(2, 1)
        elif wav.shape[0] != 2:
            raise ValueError(
                f"Codec conditioning requires mono or stereo audio, got "
                f"{wav.shape[0]} channels"
            )
    else:
        wav = wav.mean(0)

    prompt_frames = _get_prompt_num_frames(prompt_duration_ms, sample_rate)
    if wav.shape[-1] < prompt_frames:
        wav = torch.nn.functional.pad(
            wav,
            (0, prompt_frames - wav.shape[-1]),
            mode="constant",
            value=0.0,
        )

    return wav[..., :prompt_frames].unsqueeze(0)


def _prefill(
    model: TransformerAudio, src: torch.Tensor, input_pos: torch.Tensor
):
    return model.model(src=src, input_pos=input_pos)


def _decode_one(
    model: TransformerAudio, src: torch.Tensor, input_pos: torch.Tensor
):
    return model.model(src=src, input_pos=input_pos)


def _inference_dtype(device: str) -> torch.dtype:
    if torch.device(device).type != "cuda":
        return torch.float32
    with torch.cuda.device(device):
        return (
            torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        )


def setup_model_for_generation(
    model: TransformerAudio,
    max_seq_len: int,
    compile: bool = False,
    device: str = "cuda",
):
    model.setup_cache(
        batch_size=1,
        max_seq_len=max_seq_len,
        dtype=_inference_dtype(device),
        device=device,
    )

    if compile:
        global _decode_one
        # Keep prompt assembly and embeddings in eager mode; only compile the
        # fixed-shape single-step cached transformer decode.
        torch._inductor.config.triton.cudagraph_skip_dynamic_graphs = False
        _decode_one = torch.compile(
            _decode_one,
            mode="reduce-overhead",
            fullgraph=True,
            dynamic=False,
        )  # ty: ignore

    return model


@torch.inference_mode()
def _generate_audio_frames(
    model: TransformerAudio,
    tokenizer: TranscriptionTokenizer,
    midi_prompt_path: str | None = None,
    prompt_start_ms: float = 0.0,
    prompt_duration_ms: float = CLIP_LEN_MS,
    audio_prompt_frames: torch.Tensor | None = None,
    condition_frames: torch.Tensor | None = None,
    max_new_frames: int = 750,
    temp: float = 1.0,
    top_p: float | None = None,
    min_p: float | None = None,
    stop_on_eos: bool = True,
    device: str = "cuda",
) -> torch.Tensor:
    model.eval()
    model.reset_cache()

    def special_frame(token_id: int) -> torch.Tensor:
        return torch.full(
            (1, CODEC_NUM_CODEBOOKS, 1),
            token_id,
            dtype=torch.long,
            device=device,
        )

    prompt_parts = []
    if condition_frames is not None:
        if condition_frames.ndim != 2 or condition_frames.shape[0] != 4:
            raise ValueError("condition_frames must have shape [4, T]")
        condition = condition_frames.to(device).unsqueeze(0)
        condition = torch.cat(
            [
                special_frame(AUDIO_BOS_TOKEN_ID),
                condition,
                special_frame(AUDIO_EOS_TOKEN_ID),
            ],
            dim=-1,
        )
        prompt_parts.append(model.embed_codec_frames(condition))

    if midi_prompt_path is not None:
        midi_prompt = _load_midi_prompt_tokens(
            tokenizer=tokenizer,
            midi_prompt_path=midi_prompt_path,
            prompt_start_ms=prompt_start_ms,
            prompt_duration_ms=prompt_duration_ms,
        )
    else:
        midi_prompt = []
    if midi_prompt:
        midi_ids = torch.tensor([midi_prompt], dtype=torch.long, device=device)
        prompt_parts.append(model.embed_midi_tokens(midi_ids))

    prompt_parts.append(
        model.embed_codec_frames(special_frame(AUDIO_BOS_TOKEN_ID))
    )
    if audio_prompt_frames is not None:
        if audio_prompt_frames.ndim != 2 or audio_prompt_frames.shape[0] != 4:
            raise ValueError("audio_prompt_frames must have shape [4, T]")
        prompt_parts.append(
            model.embed_codec_frames(
                audio_prompt_frames.to(device).unsqueeze(0)
            )
        )

    prompt_embeds = torch.cat(prompt_parts, dim=1)
    prompt_len = prompt_embeds.shape[1]
    if prompt_len + max_new_frames > model.model.model_config.max_seq_len:
        raise RuntimeError(
            "Audio generation request exceeds model context: "
            f"prompt_len={prompt_len}, max_new_frames={max_new_frames}, "
            f"max_seq_len={model.model.model_config.max_seq_len}"
        )
    generated_frames = []
    next_frame: torch.Tensor | None = None
    decode_pos = prompt_len

    for frame_idx in range(max_new_frames):
        if frame_idx == 0:
            input_pos = torch.arange(0, prompt_len, device=device)
            hidden = _prefill(model, prompt_embeds, input_pos)
        else:
            assert next_frame is not None
            input_pos = torch.tensor([decode_pos], device=device)
            step_embeds = model.embed_codec_frames(next_frame).contiguous()
            with torch.nn.attention.sdpa_kernel(
                torch.nn.attention.SDPBackend.MATH
            ):
                hidden = _decode_one(
                    model=model,
                    src=step_embeds,
                    input_pos=input_pos.contiguous(),
                )

        frame_hidden = hidden[:, -1:]
        if isinstance(model.codec_head, CausalTransformerCodecHead):
            sampled_slots = []
            prefix = torch.empty((1, 1, 0), dtype=torch.long, device=device)
            for _slot in range(CODEC_BYTE_SLOTS):
                byte_logits = model.codec_head.next_byte_logits(
                    frame_hidden, prefix
                )
                byte_logits = _mask_audio_special_logits(
                    byte_logits, allow_eos=stop_on_eos
                )
                if temp == 0.0:
                    byte = torch.argmax(byte_logits[:, -1], dim=-1)
                else:
                    probs = F.softmax(byte_logits[:, -1] / temp, dim=-1)
                    byte = _sample_from_probs(probs, top_p, min_p)
                sampled_slots.append(byte)
                prefix = torch.cat([prefix, byte[:, None, None]], dim=-1)
            frame_bytes = torch.stack(sampled_slots, dim=-1)
        else:
            byte_logits = model.codec_head(frame_hidden)[:, -1]
            byte_logits = _mask_audio_special_logits(
                byte_logits, allow_eos=stop_on_eos
            )
            if temp == 0.0:
                frame_bytes = torch.argmax(byte_logits, dim=-1)
            else:
                probs = F.softmax(byte_logits / temp, dim=-1)
                frame_bytes = _sample_from_probs(probs, top_p, min_p)

        if stop_on_eos and (frame_bytes == AUDIO_EOS_BYTE_ID).any():
            break

        byte_pairs = frame_bytes.reshape(1, CODEC_NUM_CODEBOOKS, 2)
        frame_codes = (byte_pairs[..., 1] << 8) | byte_pairs[..., 0]
        next_frame = frame_codes.unsqueeze(-1)
        generated_frames.append(frame_codes[0])

        decode_pos += 1

    if not generated_frames:
        return torch.empty(
            (CODEC_NUM_CODEBOOKS, 0), dtype=torch.long, device=device
        )
    return torch.stack(generated_frames, dim=-1)


@torch.inference_mode()
def _generate_midi_tokens(
    model: TransformerAudio,
    tokenizer: TranscriptionTokenizer,
    audio_encoder: FY26Codec | None = None,
    audio_prompt_path: str | None = None,
    audio_offset_ms: float = 0.0,
    prompt_duration_ms: float = CLIP_LEN_MS,
    midi_prompt: list[int] | None = None,
    midi_prompt_prefix: list[int] | None = None,
    max_new_tokens: int = 2048,
    temp: float = 1.0,
    top_p: float | None = None,
    min_p: float | None = None,
    device: str = "cuda",
) -> tuple[list[int], bool]:
    model.eval()
    model.reset_cache()

    midi_bos_id = tokenizer.tok_to_id[tokenizer.bos_tok]
    midi_eos_id = tokenizer.tok_to_id[tokenizer.eos_tok]
    time_tok_id = tokenizer.tok_to_id[tokenizer.time_tok]
    midi_prompt = midi_prompt or []
    midi_prompt_prefix = midi_prompt_prefix or []

    # Grammar-constrained decoding: track the event-head state and mask illegal
    # next tokens (in eager code, outside the compiled _decode_one step). State
    # is seeded by replaying the carried prompt.
    grammar_state = "head"
    # EOS is only valid once the stream has produced at least two time tokens;
    # block it earlier so the model can't end the piece prematurely at a chunk
    # boundary. Seed the count from the carried prompt.
    EOS_MIN_TIME_TOKS = 2
    time_tok_count = midi_prompt.count(time_tok_id)
    grammar_masks, grammar_cats = _get_grammar_masks(tokenizer, device)
    for tid in midi_prompt:
        grammar_state = _advance_grammar_state(
            grammar_state, grammar_cats.get(tid, "other")
        )

    if audio_prompt_path is not None:
        if (
            model.model_config.transcription_encoder.feature_backend
            == "codec_tokens"
        ):
            if audio_encoder is None:
                raise ValueError(
                    "Codec-token transcription requires a codec checkpoint"
                )
            wav = _load_audio_prompt_wav(
                audio_prompt_path=audio_prompt_path,
                audio_offset_ms=audio_offset_ms,
                prompt_duration_ms=prompt_duration_ms,
                sample_rate=CODEC_SAMPLE_RATE,
                stereo=True,
            ).to(device)
            codes = encode_wav(audio_encoder, wav[0]).to(device).unsqueeze(0)
            audio_embeds = model.embed_transcription_input(codes)
        else:
            wav = _load_audio_prompt_wav(
                audio_prompt_path=audio_prompt_path,
                audio_offset_ms=audio_offset_ms,
                prompt_duration_ms=prompt_duration_ms,
                sample_rate=TRANSCRIPTION_SAMPLE_RATE,
            ).to(device)
            audio_embeds = model.embed_audio(wav)
        prompt_tokens = midi_prompt_prefix + [midi_bos_id] + midi_prompt
        prompt_token_tensor = torch.tensor(
            [prompt_tokens], dtype=torch.long, device=device
        )
        prompt_embeds = torch.cat(
            [audio_embeds, model.embed_midi_tokens(prompt_token_tensor)],
            dim=1,
        )
    else:
        prompt_tokens = midi_prompt_prefix + [midi_bos_id] + midi_prompt
        prompt_token_tensor = torch.tensor(
            [prompt_tokens], dtype=torch.long, device=device
        )
        prompt_embeds = model.embed_midi_tokens(prompt_token_tensor)

    midi_tokens = list(midi_prompt)
    prompt_len = prompt_embeds.shape[1]
    next_tok: torch.Tensor | None = None
    decode_pos = prompt_len

    for tok_idx in range(max_new_tokens):
        if tok_idx == 0:
            input_pos = torch.arange(
                0, prompt_len, device=device, dtype=torch.long
            )
            hidden = _prefill(model, prompt_embeds, input_pos)
            midi_logits = model.midi_head(hidden)
        else:
            assert next_tok is not None
            input_pos = torch.tensor(
                [decode_pos], device=device, dtype=torch.long
            )
            step_embeds = model.embed_midi_tokens(
                next_tok.unsqueeze(1)
            ).contiguous()
            with torch.nn.attention.sdpa_kernel(
                torch.nn.attention.SDPBackend.MATH
            ):
                hidden = _decode_one(
                    model=model,
                    src=step_embeds,
                    input_pos=input_pos.clone(),
                )
            midi_logits = model.midi_head(hidden)

        step_logits = midi_logits[:, -1]
        step_logits = step_logits + grammar_masks[grammar_state]
        if time_tok_count < EOS_MIN_TIME_TOKS:
            step_logits[..., midi_eos_id] = -torch.inf

        if temp == 0.0:
            next_tok = torch.argmax(step_logits, dim=-1)
        else:
            probs = F.softmax(step_logits / temp, dim=-1)
            next_tok = _sample_from_probs(probs, top_p, min_p)

        tok_val = int(next_tok[0].item())
        if tok_val == midi_eos_id:
            raise RuntimeError(
                "Encountered MIDI EOS before the next time token "
                f"at audio_offset_ms={audio_offset_ms}, "
                f"decode_tok_idx={tok_idx}"
            )

        midi_tokens.append(tok_val)
        decode_pos += 1
        grammar_state = _advance_grammar_state(
            grammar_state, grammar_cats.get(tok_val, "other")
        )
        if tok_val == time_tok_id:
            time_tok_count += 1
            return midi_tokens, True

    return midi_tokens, False


def _get_complete_midi_records(
    tokens: list,
    tokenizer: TranscriptionTokenizer,
) -> list[tuple[int, list]]:
    records = []
    idx = 0
    while idx < len(tokens):
        tok = tokens[idx]
        if tok == tokenizer.time_tok:
            records.append((idx, [tok]))
            idx += 1
            continue

        if isinstance(tok, tuple) and tok[0] == "piano":
            expected_fields = ("onset", "dur")
        elif tok in {tokenizer.ped_on_tok, tokenizer.ped_off_tok}:
            expected_fields = ("onset",)
        else:
            raise RuntimeError(f"Unexpected MIDI token at index {idx}: {tok}")

        for offset, expected_field in enumerate(expected_fields, start=1):
            if idx + offset >= len(tokens):
                return records
            field_tok = tokens[idx + offset]
            if not (
                isinstance(field_tok, tuple) and field_tok[0] == expected_field
            ):
                raise RuntimeError(
                    f"Expected {expected_field} token after {tok}, got {field_tok}"
                )

        end_idx = idx + len(expected_fields) + 1
        records.append((idx, tokens[idx:end_idx]))
        idx = end_idx

    return records


def _split_chunk_at_time_boundary(
    tokens: list,
    tokenizer: TranscriptionTokenizer,
) -> list[int]:
    tokens = tokenizer.decode(tokens)
    try:
        boundary_idx = tokens.index(tokenizer.time_tok)
    except ValueError as exc:
        raise RuntimeError(
            "Cannot roll over MIDI prompt without a time token"
        ) from exc

    # Keep at most one rollover note per pitch. If the model emits invalid
    # overlapping same-pitch notes across the boundary, prefer the latest
    # starting note to match MidiDict.resolve_overlaps() semantics.
    sustained_by_pitch: dict[tuple[str, int], tuple[int, tuple, int, int]] = {}
    pedal_active = False

    records = _get_complete_midi_records(tokens, tokenizer)
    for idx, record in records:
        tok = record[0]
        if idx >= boundary_idx:
            break
        if isinstance(tok, tuple) and tok[0] == "piano":
            onset_ms = record[1][1]
            dur_ms = record[2][1]

            if onset_ms + dur_ms >= ABS_TIME_STEP_MS:
                key = (tok[0], tok[1])
                prev = sustained_by_pitch.get(key)
                end_ms = onset_ms + dur_ms
                if (
                    prev is None
                    or onset_ms > prev[2]
                    or (onset_ms == prev[2] and end_ms > prev[3])
                ):
                    sustained_by_pitch[key] = (
                        idx,
                        tok,
                        onset_ms,
                        end_ms,
                    )
        elif tok == tokenizer.ped_on_tok:
            pedal_active = True
        elif tok == tokenizer.ped_off_tok:
            pedal_active = False

    next_pitch_onset: dict[tuple[str, int], int] = {}
    for idx, record in records:
        if idx <= boundary_idx:
            continue
        tok = record[0]
        if tok == tokenizer.time_tok:
            break
        if isinstance(tok, tuple) and tok[0] == "piano":
            onset_ms = record[1][1]
            key = (tok[0], tok[1])
            prev_onset_ms = next_pitch_onset.get(key)
            if prev_onset_ms is None or onset_ms < prev_onset_ms:
                next_pitch_onset[key] = onset_ms

    sustained_notes = []
    for _, note_tok, _, end_ms in sorted(
        sustained_by_pitch.values(), key=lambda item: item[0]
    ):
        carry_dur_ms = end_ms - ABS_TIME_STEP_MS
        next_onset_ms = next_pitch_onset.get((note_tok[0], note_tok[1]))
        if next_onset_ms is not None:
            carry_dur_ms = min(carry_dur_ms, next_onset_ms)
        if carry_dur_ms <= 0:
            continue
        sustained_notes.append(note_tok)
        sustained_notes.append(("onset", 0))
        sustained_notes.append(("dur", carry_dur_ms))

    sustained_pedal = []
    if pedal_active:
        sustained_pedal = [tokenizer.ped_on_tok, ("onset", 0)]

    return tokenizer.encode(
        sustained_pedal + sustained_notes + tokens[boundary_idx + 1 :]
    )


def _count_time_tokens(
    tokens: list[int], tokenizer: TranscriptionTokenizer
) -> int:
    time_tok_id = tokenizer.tok_to_id[tokenizer.time_tok]
    return tokens.count(time_tok_id)


def _get_audio_duration_ms(path: str) -> int:
    info = AudioDecoder(path).metadata

    return int(info.duration_seconds_from_header * 1000)


def _codec_frames_to_ms(num_frames: int) -> int:
    return int(round(num_frames * 1000 * CODEC_HOP_SAMPLES / CODEC_SAMPLE_RATE))


def _encode_codec_frames_from_audio(
    audio_encoder: FY26Codec,
    audio_path: str,
    num_frames: int,
    device: str,
    offset_ms: float = 0.0,
) -> torch.Tensor:
    duration_ms = _codec_frames_to_ms(num_frames)
    wav = _load_audio_prompt_wav(
        audio_prompt_path=audio_path,
        audio_offset_ms=offset_ms,
        prompt_duration_ms=duration_ms,
        sample_rate=CODEC_SAMPLE_RATE,
        stereo=True,
    ).to(device)
    codes = encode_wav(audio_encoder, wav[0])
    if codes.shape[-1] < num_frames:
        raise RuntimeError(
            f"Audio at {audio_path} produced {codes.shape[-1]} codec frames, "
            f"expected {num_frames}"
        )

    return codes[:, :num_frames]


def _get_midi_duration_ms(path: str) -> int:
    mid = MidiDict.from_midi(path)
    if len(mid.note_msgs) == 0:
        return 0

    mid.apply_pedal_threshold(DEFAULT_PEDAL_THRESHOLD, DEFAULT_PEDAL_BUFFER)
    if mid.pedal_msgs:
        mid.remove_redundant_pedals()
        mid.resolve_pedal()

    return mid.tick_to_ms(max(msg["data"]["end"] for msg in mid.note_msgs))


@torch.inference_mode()
def transcribe_file(
    model: TransformerAudio,
    tokenizer: TranscriptionTokenizer,
    audio_path: str,
    audio_encoder: FY26Codec | None = None,
    output_path: str | None = None,
    max_new_tokens: int = 2048,
    temp: float = 1.0,
    top_p: float | None = None,
    min_p: float | None = None,
    device: str = "cuda",
    preserve_note_offsets: bool = False,
) -> MidiDict:
    total_duration_ms = _get_audio_duration_ms(audio_path)
    max_seq_len = model.model.model_config.max_seq_len
    MIN_NEW_TOKENS = 100
    time_tok_id = tokenizer.tok_to_id[tokenizer.time_tok]

    chunk_start_ms = 0
    # Request key-release offsets from checkpoints trained with this prefix.
    prompt_prefix = (
        [tokenizer.note_offset_token_id()] if preserve_note_offsets else []
    )

    # `prompt` carries zero or one time token across overlapping windows.
    prompt: list[int] = []
    seq: list[int] = []
    completed_ms = 0

    while completed_ms < total_duration_ms:
        prompt_midi_len = len(prompt)
        prompt_context_len = len(prompt_prefix) + prompt_midi_len
        prompt_time_tok_count = _count_time_tokens(prompt, tokenizer)
        if prompt_time_tok_count not in {0, 1}:
            raise RuntimeError(
                "Expected zero or one time tokens in MIDI prompt at "
                f"chunk_start_ms={chunk_start_ms}, got {prompt_time_tok_count}"
            )

        audio_offset_ms = chunk_start_ms
        chunk_max_new_tokens = min(
            max_new_tokens,
            max_seq_len - TRANSCRIBE_AUDIO_PROMPT_OVERHEAD - prompt_context_len,
        )

        if prompt_time_tok_count == 1 and chunk_max_new_tokens < MIN_NEW_TOKENS:
            print(
                f"WARNING: MIDI context too large ({prompt_midi_len} tokens), "
                "advancing to next chunk "
                f"at chunk_start_ms={chunk_start_ms}"
            )
            prompt = _split_chunk_at_time_boundary(prompt, tokenizer)
            chunk_start_ms += ABS_TIME_STEP_MS
            continue

        if chunk_max_new_tokens <= 0:
            raise RuntimeError(
                "No MIDI decode budget left before the first time token "
                f"at chunk_start_ms={chunk_start_ms}"
            )

        tokens, reached_time_tok = _generate_midi_tokens(
            model=model,
            tokenizer=tokenizer,
            audio_encoder=audio_encoder,
            audio_prompt_path=audio_path,
            audio_offset_ms=audio_offset_ms,
            prompt_duration_ms=CLIP_LEN_MS,
            midi_prompt=prompt,
            midi_prompt_prefix=prompt_prefix,
            max_new_tokens=chunk_max_new_tokens,
            temp=temp,
            top_p=top_p,
            min_p=min_p,
            device=device,
        )

        new_tokens = tokens[prompt_midi_len:]
        seq.extend(new_tokens)

        if not reached_time_tok:
            if prompt_time_tok_count == 0:
                raise RuntimeError(
                    "Failed to reach the first time token within the MIDI "
                    "decode budget; a single 5-second interval must fit "
                    f"at chunk_start_ms={chunk_start_ms}"
                )

            print(
                f"WARNING: Failed to reach next time token at "
                f"chunk_start_ms={chunk_start_ms}, rolling over partial chunk"
            )
            prompt = _split_chunk_at_time_boundary(tokens, tokenizer)
            chunk_start_ms += ABS_TIME_STEP_MS
            continue

        completed_ms += ABS_TIME_STEP_MS
        if prompt_time_tok_count == 0:
            _get_complete_midi_records(tokenizer.decode(tokens), tokenizer)
            prompt = tokens
        else:
            prompt = _split_chunk_at_time_boundary(tokens, tokenizer)
            chunk_start_ms += ABS_TIME_STEP_MS

        print(f"Finished up to {completed_ms}")

    while seq and seq[-1] == time_tok_id:
        seq.pop()

    decoded = [tokenizer.bos_tok] + tokenizer.decode(seq)
    result = tokenizer.detokenize(decoded)

    if output_path is not None:
        result.to_midi().save(output_path)

    return result


def _find_input_files(input_dir: Path, extensions: set[str]) -> list[Path]:
    return sorted(
        path
        for path in input_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in extensions
    )


@torch.inference_mode()
def synthesize_file(
    model: TransformerAudio,
    audio_encoder: FY26Codec,
    midi_path: str,
    output_path: str,
    temp: float = 1.0,
    top_p: float | None = None,
    min_p: float | None = None,
    device: str = "cuda",
    *,
    audio_condition_path: str | None = None,
    audio_condition_offset_ms: float = 0.0,
) -> None:
    total_duration_ms = _get_midi_duration_ms(midi_path)
    if total_duration_ms == 0:
        print("MIDI file has no notes")
        return

    tokenizer = TranscriptionTokenizer(TOKENIZER_CONFIG_PATH)
    tokenizer.assert_vocab_size(model.model.model_config.midi_vocab_size)
    generated_chunks = []
    chunk_start_ms = 0

    # A single fixed audio-condition prefix is reused for every chunk, encoded
    # from AUDIO_CONDITION_LEN_MS of the reference audio starting at the given
    # offset. When omitted, generation is unconditional (empty prefix), matching
    # the conditioning-dropout case in training.
    condition_frames: torch.Tensor | None = None
    if audio_condition_path is not None:
        condition_frames = _encode_codec_frames_from_audio(
            audio_encoder=audio_encoder,
            audio_path=audio_condition_path,
            num_frames=AUDIO_CONDITION_CODEC_FRAMES,
            device=device,
            offset_ms=audio_condition_offset_ms,
        )
        print(
            f"Conditioning on {AUDIO_CONDITION_LEN_MS}ms from "
            f"{audio_condition_path} at offset {audio_condition_offset_ms}ms"
        )

    frames = _generate_audio_frames(
        model=model,
        tokenizer=tokenizer,
        midi_prompt_path=midi_path,
        prompt_start_ms=0.0,
        prompt_duration_ms=CLIP_LEN_MS,
        audio_prompt_frames=None,
        condition_frames=condition_frames,
        max_new_frames=SYNTH_INITIAL_CODEC_FRAMES,
        temp=temp,
        top_p=top_p,
        min_p=min_p,
        stop_on_eos=False,
        device=device,
    )

    generated_chunks.append(frames)
    all_frames = frames
    generated_duration_ms = _codec_frames_to_ms(all_frames.shape[-1])

    while generated_duration_ms < total_duration_ms:
        context_frames = all_frames[:, -SYNTH_CONTEXT_CODEC_FRAMES:]
        chunk_start_ms = max(0, generated_duration_ms - ABS_TIME_STEP_MS)
        frames = _generate_audio_frames(
            model=model,
            tokenizer=tokenizer,
            midi_prompt_path=midi_path,
            prompt_start_ms=chunk_start_ms,
            prompt_duration_ms=CLIP_LEN_MS,
            audio_prompt_frames=context_frames,
            condition_frames=condition_frames,
            max_new_frames=SYNTH_CONTEXT_CODEC_FRAMES,
            temp=temp,
            top_p=top_p,
            min_p=min_p,
            stop_on_eos=False,
            device=device,
        )

        generated_chunks.append(frames)
        all_frames = torch.cat(generated_chunks, dim=-1)
        generated_duration_ms = _codec_frames_to_ms(all_frames.shape[-1])
        print(f"Finished up to {generated_duration_ms}ms")

    wav = decode_wav(audio_encoder, all_frames)
    AudioEncoder(wav.clamp(-1.0, 1.0), sample_rate=CODEC_SAMPLE_RATE).to_file(
        output_path
    )
    print(
        f"Saved {all_frames.shape[-1]} codec frames "
        f"({_codec_frames_to_ms(all_frames.shape[-1]) / 1000:.1f}s) "
        f"to {output_path}"
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Run PianoPoet inference")
    subparsers = parser.add_subparsers(dest="mode", required=True)

    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--model_config_path", type=str, required=True)
    shared.add_argument("--model_checkpoint_path", type=str, required=True)
    shared.add_argument("--output_path", type=str, default=None)
    shared.add_argument("--input_dir", type=str, default=None)
    shared.add_argument("--output_dir", type=str, default=None)
    shared.add_argument("--shard_id", type=int, default=0)
    shared.add_argument("--num_shards", type=int, default=1)
    shared.add_argument("--temp", type=float, default=1.0)
    shared.add_argument("--top_p", type=float, default=None)
    shared.add_argument("--min_p", type=float, default=None)
    shared.add_argument("--device", type=str, default="cuda")
    compile_options = shared.add_mutually_exclusive_group()
    compile_options.add_argument(
        "--compile", action="store_true", help="Compile the CUDA decoder"
    )
    compile_options.add_argument(
        "--no_compile",
        dest="compile",
        action="store_false",
        help=argparse.SUPPRESS,
    )
    shared.set_defaults(compile=False)
    shared.add_argument("--codec_checkpoint_path", type=str, default=None)

    transcribe_parser = subparsers.add_parser("transcribe", parents=[shared])
    transcribe_parser.add_argument("--audio_path", type=str, default=None)
    transcribe_parser.add_argument("--max_new_tokens", type=int, default=2048)
    transcribe_parser.add_argument(
        "--raw-note-offsets",
        action="store_true",
        help="Request key-release times from a checkpoint trained for raw offsets",
    )
    synthesize_parser = subparsers.add_parser("synthesize", parents=[shared])
    synthesize_parser.add_argument("--midi_path", type=str, default=None)
    synthesize_parser.add_argument(
        "--audio_condition",
        type=str,
        default=None,
        help=(
            "Reference audio whose timbre/style conditions every chunk. A "
            f"fixed {AUDIO_CONDITION_LEN_MS}ms window is encoded and prepended "
            "as a prefix to each generation step."
        ),
    )
    synthesize_parser.add_argument(
        "--audio_condition_offset_ms",
        type=float,
        default=0.0,
        help="Offset into --audio_condition where the conditioning window starts.",
    )

    args = parser.parse_args()

    input_path = (
        args.audio_path if args.mode == "transcribe" else args.midi_path
    )
    input_option = (
        "--audio_path" if args.mode == "transcribe" else "--midi_path"
    )
    if (input_path is None) == (args.input_dir is None):
        parser.error(f"provide exactly one of {input_option} or --input_dir")
    if input_path is not None:
        if args.output_path is None or args.output_dir is not None:
            parser.error(f"use {input_option} with --output_path")
        if not Path(input_path).is_file():
            parser.error(f"input file does not exist: {input_path}")
        if args.num_shards != 1 or args.shard_id != 0:
            parser.error("sharding requires --input_dir")
    elif args.output_dir is None or args.output_path is not None:
        parser.error("use --input_dir with --output_dir")
    elif not Path(args.input_dir).is_dir():
        parser.error(f"--input_dir is not a directory: {args.input_dir}")

    if args.num_shards < 1 or not 0 <= args.shard_id < args.num_shards:
        parser.error("--shard_id must satisfy 0 <= shard_id < num_shards")
    if args.mode == "synthesize" and args.codec_checkpoint_path is None:
        parser.error("synthesize requires --codec_checkpoint_path")
    device_type = torch.device(args.device).type
    if device_type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Use --device cpu for CPU inference.")
    if args.compile and device_type != "cuda":
        parser.error("--compile requires a CUDA device")

    return args


def main():
    args = parse_args()
    device_type = torch.device(args.device).type

    model_config = ModelConfig.from_json(args.model_config_path)
    tokenizer = TranscriptionTokenizer(TOKENIZER_CONFIG_PATH)
    tokenizer.assert_vocab_size(model_config.midi_vocab_size)
    checkpoint_path = Path(args.model_checkpoint_path)
    if args.mode == "transcribe" and args.raw_note_offsets:
        metadata_path = checkpoint_path.with_suffix(".transcription.json")
        if metadata_path.is_file():
            metadata = json.loads(metadata_path.read_text())
            if metadata.get("note_offsets") == "pedal-extended":
                raise SystemExit(
                    "--raw-note-offsets requires a checkpoint trained for raw offsets"
                )
    if (
        args.mode == "transcribe"
        and model_config.transcription_encoder.arch
        in {
            "transformer",
            "conformer",
        }
    ):
        assert model_config.transcription_encoder.config is not None
        assert (
            model_config.transcription_encoder.config.ctx
            == TRANSCRIBE_AUDIO_SEQ_LEN
        )

    state_dict = remove_compile_prefix(load_file(args.model_checkpoint_path))
    model = TransformerAudio(model_config)
    model.load_state_dict(state_dict)
    model.to(args.device)
    audio_encoder = None
    needs_codec = args.mode == "synthesize" or (
        args.mode == "transcribe"
        and model_config.transcription_encoder.feature_backend == "codec_tokens"
    )
    if needs_codec:
        if args.codec_checkpoint_path is None:
            raise ValueError(
                "This model requires --codec_checkpoint_path for inference"
            )
        audio_encoder = load_codec(
            args.codec_checkpoint_path,
            device=args.device,
        )

    setup_model_for_generation(
        model,
        max_seq_len=model_config.max_seq_len,
        compile=args.compile,
        device=args.device,
    )

    common_options = dict(
        model=model,
        audio_encoder=audio_encoder,
        temp=args.temp,
        top_p=args.top_p,
        min_p=args.min_p,
        device=args.device,
    )
    if args.mode == "transcribe":
        run_file = partial(
            transcribe_file,
            tokenizer=tokenizer,
            max_new_tokens=args.max_new_tokens,
            preserve_note_offsets=args.raw_note_offsets,
            **common_options,
        )
        input_option = "audio_path"
        extensions, output_extension = AUDIO_EXTENSIONS, ".mid"
    else:
        run_file = partial(
            synthesize_file,
            audio_condition_path=args.audio_condition,
            audio_condition_offset_ms=args.audio_condition_offset_ms,
            **common_options,
        )
        input_option = "midi_path"
        extensions, output_extension = MIDI_EXTENSIONS, ".wav"

    with torch.autocast(
        device_type=device_type,
        dtype=_inference_dtype(args.device),
        enabled=device_type == "cuda",
    ):
        if args.input_dir is None:
            Path(args.output_path).parent.mkdir(parents=True, exist_ok=True)
            run_file(
                **{input_option: getattr(args, input_option)},
                output_path=args.output_path,
            )
            return

        input_dir = Path(args.input_dir)
        output_dir = Path(args.output_dir)
        input_files = _find_input_files(input_dir, extensions)
        if not input_files:
            raise SystemExit(f"No supported input files found in {input_dir}")
        output_files = [
            output_dir
            / path.relative_to(input_dir).with_suffix(output_extension)
            for path in input_files
        ]
        if len(set(output_files)) != len(output_files):
            raise SystemExit("Multiple inputs map to the same output file")
        pairs = list(zip(input_files, output_files))[
            args.shard_id :: args.num_shards
        ]

        print(
            f"[Shard {args.shard_id}/{args.num_shards}] Found {len(pairs)} files"
        )
        failed = 0
        for input_path, output_path in pairs:
            if output_path.exists():
                print(f"Skipping {input_path} (output exists)")
                continue
            output_path.parent.mkdir(parents=True, exist_ok=True)
            try:
                run_file(
                    **{input_option: str(input_path)},
                    output_path=str(output_path),
                )
            except Exception as error:
                failed += 1
                print(f"Failed {input_path}: {error}", file=sys.stderr)
        if failed:
            raise SystemExit(f"Inference failed for {failed} input file(s)")


if __name__ == "__main__":
    main()
