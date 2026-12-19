import os
import shutil
import random
import glob
import orjson
import logging
import hashlib
import functools
import multiprocessing
import base64
import math
import numpy
import torch

from pathlib import Path
from typing import Self
from tqdm import tqdm
from torchcodec.decoders import AudioDecoder, WavDecoder
from mido import second2tick

from pianopoet.audio import (
    CODEC_HOP_SAMPLES,
    CODEC_SAMPLE_RATE,
    TRANSCRIPTION_SAMPLE_RATE,
)
from pianopoet.codec import (
    CODEC_CODEBOOK_SIZE,
    CODEC_NUM_CODEBOOKS,
    codec_runtime_metadata,
    encode_file,
)
from pianopoet.tokenizer import TranscriptionTokenizer
from ariautils.midi import MidiDict

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

TOKENIZER_CONFIG_PATH = (
    Path(__file__).with_name("defaults") / "piano-tokenizer-config.json"
)

ORDER_AUDIO_FIRST = "audio_first"
ORDER_MIDI_FIRST = "midi_first"
ORDER_RANDOM = "random"

DEFAULT_PEDAL_THRESHOLD = 64
DEFAULT_PEDAL_BUFFER = 0


def _resolve_rel_index_path(rel_path: str, index_dir: Path) -> str:
    resolved = (index_dir / rel_path).resolve()
    try:
        resolved.relative_to(index_dir)
    except ValueError as exc:
        raise ValueError(
            f"Indexed path {rel_path} resolves outside index dir {index_dir}"
        ) from exc

    return str(resolved)


def _get_codec_pitch_shift_timing(
    pitch_shift: int,
    clip_len_ms: int,
    max_offset_ms: float,
    codec_hop_samples: int,
) -> tuple[float, int, int, int]:
    # Codec pitch shifting is baked into cached tokens by decoding source audio
    # at a shifted effective sample rate, then interpreting the cached tokens at
    # CODEC_SAMPLE_RATE.
    stretch_factor = 2 ** (pitch_shift / 12)
    effective_sr = int(CODEC_SAMPLE_RATE / stretch_factor)
    clip_frames = int(clip_len_ms * CODEC_SAMPLE_RATE / 1e3)
    max_offset_samples = int(max_offset_ms * effective_sr / 1e3)
    max_offset_steps = max_offset_samples // codec_hop_samples
    tail_pad_frames = clip_frames + (max_offset_steps + 1) * codec_hop_samples

    return stretch_factor, effective_sr, max_offset_steps, tail_pad_frames


def _codec_cache_key(audio_path: str, pitch_shift: int) -> str:
    audio_hash = hashlib.sha256(audio_path.encode()).hexdigest()

    return f"{audio_hash}_ps{pitch_shift}"


def _md5_file(path: str) -> str:
    md5 = hashlib.md5()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            md5.update(chunk)

    return md5.hexdigest()


def _encode_codec_cache_payload(codes: torch.Tensor) -> bytes:
    if codes.ndim != 2 or codes.shape[0] != CODEC_NUM_CODEBOOKS:
        raise ValueError(
            f"Expected cache codes shape [4, T], got {codes.shape}"
        )
    if codes.is_floating_point():
        raise TypeError("Codec cache codes must use an integer dtype")
    if codes.numel() and (
        codes.min() < 0 or codes.max() >= CODEC_CODEBOOK_SIZE
    ):
        raise ValueError("Codec cache codes must be in [0, 65535]")

    # The byte stream is frame-major: q0(t), q1(t), q2(t), q3(t). Flattening is
    # confined to serialization; runtime tensors always use [Q, T].
    frame_major = codes.transpose(0, 1).contiguous().cpu().numpy()
    raw = frame_major.astype("<u2", copy=False).tobytes()
    codes_b64 = base64.b64encode(raw).decode("ascii")

    return orjson.dumps(
        {
            "schema_version": 2,
            "num_frames": int(codes.shape[-1]),
            "codes_b64": codes_b64,
        }
    )


def _decode_codec_cache_payload(
    payload: bytes,
) -> torch.Tensor:
    obj = orjson.loads(payload)
    # Update the hardcoded value if schema changes
    if obj.get("schema_version") != 2:
        raise ValueError(
            "Unsupported codec cache schema: "
            f"{obj.get('schema_version')!r}; expected 2"
        )

    num_frames = obj.get("num_frames")
    if not isinstance(num_frames, int) or num_frames < 0:
        raise ValueError(f"Invalid codec cache num_frames: {num_frames!r}")
    raw = base64.b64decode(obj["codes_b64"].encode("ascii"), validate=True)
    expected_bytes = num_frames * CODEC_NUM_CODEBOOKS * 2
    if len(raw) != expected_bytes:
        raise ValueError(
            f"Unexpected codec cache payload size {len(raw)}; "
            f"expected {expected_bytes}"
        )

    frame_major = numpy.frombuffer(raw, dtype="<u2").reshape(
        num_frames, CODEC_NUM_CODEBOOKS
    )
    codes = torch.from_numpy(frame_major.copy()).transpose(0, 1).contiguous()
    return codes.long()


def _load_codec_cached(
    audio_path: str,
    pitch_shift: int,
    cache_dir: str | None,
) -> torch.Tensor | None:
    if cache_dir is None:
        return None

    cache_path = os.path.join(
        cache_dir, _codec_cache_key(audio_path, pitch_shift) + ".json"
    )
    if not os.path.exists(cache_path):
        return None

    with open(cache_path, "rb") as f:
        return _decode_codec_cache_payload(f.read())


def _save_codec_cached(
    audio_path: str,
    pitch_shift: int,
    codes: torch.Tensor,
    cache_dir: str,
):
    cache_path = os.path.join(
        cache_dir,
        _codec_cache_key(audio_path, pitch_shift) + ".json",
    )
    payload = _encode_codec_cache_payload(codes)
    tmp_path = cache_path + f".tmp.{os.getpid()}"
    with open(tmp_path, "wb") as f:
        f.write(payload)
    os.rename(tmp_path, cache_path)


CODEC_CACHE_META_FILENAME = ".codec_cache_meta.json"


def _codec_cache_meta(
    max_offset_ms: float,
    pitch_shift_range: int,
    codec_md5: str,
) -> dict:
    if not codec_md5:
        raise ValueError("codec_md5 must be provided when building a cache")
    return {
        "schema_version": 2,
        "max_offset_ms": max_offset_ms,
        "pitch_shift_range": pitch_shift_range,
        "codec_md5": codec_md5,
        "codec": codec_runtime_metadata(),
    }


def _save_codec_cache_meta(
    cache_dir: str,
    max_offset_ms: float,
    pitch_shift_range: int,
    codec_md5: str,
):
    meta = _codec_cache_meta(max_offset_ms, pitch_shift_range, codec_md5)
    meta_path = os.path.join(cache_dir, CODEC_CACHE_META_FILENAME)
    tmp_path = meta_path + f".tmp.{os.getpid()}"
    with open(tmp_path, "wb") as f:
        f.write(orjson.dumps(meta))
    os.rename(tmp_path, meta_path)


def _load_codec_cache_meta(
    cache_dir: str,
) -> dict:
    meta_path = os.path.join(cache_dir, CODEC_CACHE_META_FILENAME)
    if not os.path.exists(meta_path):
        raise FileNotFoundError(
            f"Codec cache meta not found at {meta_path}. Run build_codec_cache first."
        )
    with open(meta_path, "rb") as f:
        return orjson.loads(f.read())


def _process_file_mp(
    paths: tuple[str | None, str | None],
    clip_len_ms: int,
    clip_stride_ms: int,
    max_offset_ms: float,
):
    audio_path, midi_path = paths
    assert audio_path is not None or midi_path is not None, (
        "At least one path required"
    )

    duration_ms = None
    audio_metadata = None

    if audio_path is not None:
        try:
            file_info = AudioDecoder(audio_path).metadata
            duration_s = file_info.duration_seconds_from_header
            if duration_s is None:
                raise ValueError(f"Audio duration unavailable: {audio_path}")
            duration_ms = duration_s * 1e3
            audio_metadata = {
                "format": Path(audio_path).suffix.lower().lstrip("."),
                "sample_rate": file_info.sample_rate,
            }
        except Exception as e:
            logger.info(f"Failed to load audio file {audio_path}")
            raise e

    if midi_path is not None:
        try:
            mid = MidiDict.from_midi(midi_path)
            assert len(mid.tempo_msgs) == 1, "Multiple tempo msgs"
            if len(mid.note_msgs) > 0:
                midi_duration_ms = mid.tick_to_ms(
                    mid.note_msgs[-1]["data"]["end"]
                )
                # For paired data, audio EOF is authoritative. The final MIDI
                # note may be followed by valid labeled silence.
                if duration_ms is None:
                    duration_ms = midi_duration_ms
        except Exception as e:
            logger.info(f"Failed to load midi file {midi_path}")
            raise e

    if duration_ms is None:
        return None

    latest_start_ms = math.floor(duration_ms - clip_len_ms - max_offset_ms)
    if latest_start_ms < 0:
        return None

    clip_starts_ms = list(range(0, latest_start_ms + 1, clip_stride_ms))

    return audio_path, midi_path, audio_metadata, clip_starts_ms


def _build_index_from_root(
    root_dir: str,
    clip_len_ms: int,
    clip_stride_ms: int,
    max_offset_ms: float,
    exclude_dirs: list[str] | None = None,
    num_workers: int | None = None,
):
    root_dir = os.path.abspath(os.path.normpath(root_dir))
    excluded_roots = set()
    for d in exclude_dirs or []:
        if not os.path.isabs(d):
            d = os.path.join(root_dir, d)
        excluded_roots.add(os.path.abspath(os.path.normpath(d)))

    def _is_excluded(path: str) -> bool:
        abs_path = os.path.abspath(os.path.normpath(path))
        for ex_root in excluded_roots:
            if os.path.commonpath([abs_path, ex_root]) == ex_root:
                return True
        return False

    audio_paths = []
    for ext in ["wav", "flac", "mp3"]:
        audio_paths.extend(
            glob.glob(os.path.join(root_dir, f"**/*.{ext}"), recursive=True)
        )

    midi_paths = []
    for ext in ["midi", "mid"]:
        midi_paths.extend(
            glob.glob(os.path.join(root_dir, f"**/*.{ext}"), recursive=True)
        )
    if excluded_roots:
        audio_paths = [p for p in audio_paths if not _is_excluded(p)]
        midi_paths = [p for p in midi_paths if not _is_excluded(p)]

    audio_by_stem = {Path(p).stem: p for p in audio_paths}
    midi_by_stem = {Path(p).stem: p for p in midi_paths}

    all_stems = set(audio_by_stem.keys()) | set(midi_by_stem.keys())

    work_items = []
    paired_count = 0
    audio_only_count = 0
    midi_only_count = 0

    for stem in all_stems:
        audio_path = audio_by_stem.get(stem)
        midi_path = midi_by_stem.get(stem)

        if audio_path and midi_path:
            paired_count += 1
        elif audio_path:
            audio_only_count += 1
        else:
            midi_only_count += 1

        work_items.append((audio_path, midi_path))

    logger.info(
        f"Found {paired_count} paired, {audio_only_count} audio-only, {midi_only_count} midi-only files"
    )

    results = []
    with multiprocessing.Pool(processes=num_workers) as pool:
        for result in tqdm(
            pool.imap_unordered(
                functools.partial(
                    _process_file_mp,
                    clip_len_ms=clip_len_ms,
                    clip_stride_ms=clip_stride_ms,
                    max_offset_ms=max_offset_ms,
                ),
                work_items,
            ),
            total=len(work_items),
        ):
            if result is not None:
                results.append(result)

    return results


def _get_wav(
    file_path: str,
    start_ms: float,
    clip_len_ms: int,
    sample_rate: int,
    audio_metadata: dict,
    stretch_factor: float = 1.0,
):
    effective_sr = int(sample_rate / stretch_factor)
    if (
        audio_metadata.get("format") == "wav"
        and audio_metadata.get("sample_rate") == effective_sr
    ):
        decoder = WavDecoder(file_path)
    else:
        decoder = AudioDecoder(file_path, sample_rate=effective_sr)

    start_ms = max(0, start_ms)
    load_len_ms = clip_len_ms * stretch_factor

    wav = decoder.get_samples_played_in_range(
        start_seconds=start_ms / 1e3,
        stop_seconds=(start_ms + load_len_ms) / 1e3,
    ).data

    return wav


def _midi_cache_key(midi_path: str) -> str:
    return hashlib.sha256(midi_path.encode()).hexdigest()


def _load_midi_cached(
    cache_key_path: str, resolved_path: str, cache_dir: str | None
) -> MidiDict:
    if cache_dir is not None:
        cache_path = os.path.join(
            cache_dir, _midi_cache_key(cache_key_path) + ".json"
        )
        if os.path.exists(cache_path):
            with open(cache_path, "rb") as f:
                return MidiDict.from_msg_dict(orjson.loads(f.read()))

    mid = MidiDict.from_midi(resolved_path)

    assert all("value" in msg for msg in mid.pedal_msgs)
    assert len(set([msg["channel"] for msg in mid.note_msgs])) == 1
    if mid.pedal_msgs:
        assert len(set([msg["channel"] for msg in mid.pedal_msgs])) == 1
        assert mid.pedal_resolved is False

    if cache_dir is not None:
        tmp_path = cache_path + f".tmp.{os.getpid()}"
        with open(tmp_path, "wb") as f:
            f.write(orjson.dumps(mid.get_msg_dict()))
        os.rename(tmp_path, cache_path)

    return mid


def _load_midi_cached_star(args: tuple) -> MidiDict:
    return _load_midi_cached(*args)


def _get_midi_seq(
    file_path: str,
    resolved_path: str,
    start_ms: float,
    clip_len_ms: int,
    stretch_factor: float = 1.0,
    pitch_shift: int = 0,
    cache_dir: str | None = None,
    preserve_note_offsets_under_pedal: bool = False,
) -> MidiDict:
    assert math.isclose(
        stretch_factor,
        2 ** (pitch_shift / 12),
        rel_tol=0.0,
        abs_tol=1e-6,
    ), "pitch_shift and stretch_factor must match"
    mid = _load_midi_cached(file_path, resolved_path, cache_dir)

    mid.apply_pedal_threshold(DEFAULT_PEDAL_THRESHOLD, DEFAULT_PEDAL_BUFFER)

    original_tempo = mid.tempo_msgs[0]["data"]
    clip_len_ticks = int(
        second2tick(
            clip_len_ms / 1000,
            ticks_per_beat=mid.ticks_per_beat,
            tempo=original_tempo,
        )
    )
    lower_tick = int(
        second2tick(
            start_ms / 1000,
            ticks_per_beat=mid.ticks_per_beat,
            tempo=original_tempo,
        )
    )

    adjusted_clip_len_ticks = int(clip_len_ticks * stretch_factor)
    lower_tick = max(0, lower_tick)
    upper_tick = lower_tick + adjusted_clip_len_ticks

    mid.note_msgs = [
        {
            **msg,
            "tick": max(0, msg["data"]["start"] - lower_tick),
            "data": {
                **msg["data"],
                "pitch": max(0, min(msg["data"]["pitch"] + pitch_shift, 127)),
                "start": max(0, msg["data"]["start"] - lower_tick),
                "end": min(
                    adjusted_clip_len_ticks, msg["data"]["end"] - lower_tick
                ),
            },
        }
        for msg in mid.note_msgs
        if msg["data"]["start"] < upper_tick and msg["data"]["end"] > lower_tick
    ]

    # Dirty trick -- resolve pedal should remove all the pedal messages that we
    # want. NOTE: This can leave a trailing <T> <PED_OFF> ("onset", 0) tuple
    # when used with AbsTokenizer however TranscriptionTokenizer removes tokens
    # including and after the third <T> (apart from EOS).
    mid.pedal_msgs = [
        {
            **msg,
            "tick": min(
                max(0, msg["tick"] - lower_tick), adjusted_clip_len_ticks
            ),
        }
        for msg in mid.pedal_msgs
    ]

    if mid.note_msgs:
        mid.remove_redundant_pedals()
        if not preserve_note_offsets_under_pedal:
            mid.resolve_pedal()
    else:
        mid.pedal_msgs = []

    # Adjust tempo for pitch shift.
    mid.tempo_msgs = [{"tick": 0, "data": int(original_tempo / stretch_factor)}]
    mid.metadata["clip_len_ms"] = clip_len_ms

    return mid


class TrainingDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        clip_index: list,
        file_index: list,
        clip_len_ms: int,
        sample_rate: int,
        max_offset_ms: float = 0.0,
        pitch_shift_range: int = 0,
        midi_cache_dir: str | None = None,
        codec_cache_dir: str | None = None,
        codec_hop_samples: int = CODEC_HOP_SAMPLES,
        return_wav: bool = False,
        return_codec_tokens: bool = True,
        return_sample_meta: bool = False,
        preamble: dict | None = None,
        index_dir: str | Path | None = None,
        raw_note_offsets: bool = False,
        return_audio_condition: bool = False,
        audio_condition_len_ms: int = 0,
    ):
        super().__init__()
        uses_codec_cache = return_codec_tokens or return_audio_condition
        if return_wav and uses_codec_cache:
            raise ValueError(
                "TrainingDataset should return either wavs or codec tokens, "
                "not both"
            )
        if uses_codec_cache:
            assert sample_rate == CODEC_SAMPLE_RATE
            assert codec_hop_samples == CODEC_HOP_SAMPLES
        else:
            assert sample_rate == TRANSCRIPTION_SAMPLE_RATE

        assert clip_len_ms * sample_rate % 1e3 == 0

        self.preamble = preamble or {}
        self.midi_tokenizer = TranscriptionTokenizer(TOKENIZER_CONFIG_PATH)
        self.clip_index = clip_index
        self.file_index = file_index
        self.clip_len_ms = clip_len_ms
        self.sample_rate = sample_rate
        self.max_offset_ms = max_offset_ms
        self.pitch_shift_range = pitch_shift_range
        self.midi_cache_dir = midi_cache_dir
        self.codec_cache_dir = codec_cache_dir
        self.codec_hop_samples = codec_hop_samples
        self.return_wav = return_wav
        self.return_codec_tokens = return_codec_tokens
        self.uses_codec_cache = uses_codec_cache
        self.return_sample_meta = return_sample_meta
        self.index_dir = Path(index_dir).resolve() if index_dir else None
        self.raw_note_offsets = raw_note_offsets
        self.raw_note_offsets_source = self.preamble.get(
            "raw_note_offsets_source", False
        )
        self.return_audio_condition = return_audio_condition
        self.audio_condition_len_ms = audio_condition_len_ms

    def __len__(self):
        return len(self.clip_index)

    def has_raw_note_offsets(self) -> bool:
        return self.raw_note_offsets_source and any(
            audio_path is not None and midi_path is not None
            for audio_path, midi_path, _, _ in (
                self.file_index[file_idx] for file_idx, _ in self.clip_index
            )
        )

    def _resolve_index_path(self, file_path: str) -> str:
        if self.index_dir is None:
            raise ValueError("index_dir must be configured")

        return _resolve_rel_index_path(file_path, self.index_dir)

    def __getitem__(self, idx: int):  # ty: ignore
        file_idx, base_start_ms = self.clip_index[idx]
        (
            audio_path,
            midi_path,
            order_policy,
            audio_metadata,
        ) = self.file_index[file_idx]
        assert audio_path is not None or midi_path is not None

        # Pitch shifting is implemented by changing the effective audio sample
        # rate, not by transposing cached codec tokens after the fact. For a
        # positive pitch_shift we decode audio at a lower effective_sr and load
        # a longer source span, which yields a clip with the same output frame
        # count but shifted pitch once it is interpreted at self.sample_rate.
        # MIDI is kept aligned to that audio by applying the same pitch shift
        # to note numbers and retiming the clip window with the matching
        # stretch_factor. Codec tokens stay in sync by slicing from a cache
        # built for the same pitch_shift and by sampling offsets in whole codec
        # steps.

        pitch_shift = (
            random.randint(-self.pitch_shift_range, self.pitch_shift_range)
            if midi_path is not None
            else 0
        )

        if self.uses_codec_cache:
            stretch_factor, effective_sr, max_offset_steps, _tail_pad_frames = (
                _get_codec_pitch_shift_timing(
                    pitch_shift=pitch_shift,
                    clip_len_ms=self.clip_len_ms,
                    max_offset_ms=self.max_offset_ms,
                    codec_hop_samples=self.codec_hop_samples,
                )
            )

            # Offsets stay snapped to codec steps so cached token slices and
            # MIDI windows remain aligned.
            offset_steps = random.randint(-max_offset_steps, max_offset_steps)
            base_start_step = int(
                math.floor(
                    base_start_ms * effective_sr / 1e3 / self.codec_hop_samples
                    + 0.5
                )
            )
            start_step = max(0, base_start_step + offset_steps)
            start_ms = start_step * self.codec_hop_samples / effective_sr * 1e3
        else:
            stretch_factor = 2 ** (pitch_shift / 12)
            effective_sr = int(self.sample_rate / stretch_factor)
            offset_ms = random.uniform(-self.max_offset_ms, self.max_offset_ms)
            start_step = 0
            offset_steps = 0
            start_ms = max(0.0, base_start_ms + offset_ms)

        codec_tokens = None
        if audio_path is not None and self.return_codec_tokens:
            codec_tokens = self.get_audio_codec_tokens(
                file_path=audio_path,
                start_step=start_step,
                pitch_shift=pitch_shift,
            )

        # A separate random window from the same file's cached codec tokens
        # (same pitch_shift so the cache entry exists). Dropout is applied
        # downstream in the collate fn.
        cond_codec_tokens = None
        if audio_path is not None and self.return_audio_condition:
            cond_steps = int(
                self.audio_condition_len_ms
                * self.sample_rate
                / 1e3
                / self.codec_hop_samples
            )
            cond_codec_tokens = self.get_audio_condition_tokens(
                file_path=audio_path,
                pitch_shift=pitch_shift,
                cond_steps=cond_steps,
            )

        wav = None
        if audio_path is not None and self.return_wav:
            wav = self.get_wav(
                file_path=audio_path,
                start_ms=start_ms,
                stretch_factor=stretch_factor,
                audio_metadata=audio_metadata,
            )
            wav = wav.mean(0)
            clip_frames = int(self.clip_len_ms * self.sample_rate / 1e3)

            if wav.shape[0] < clip_frames:
                wav = torch.nn.functional.pad(
                    wav,
                    (0, clip_frames - wav.shape[0]),
                    mode="constant",
                    value=0.0,
                )

        sample_meta = None
        if self.return_sample_meta:
            sample_meta = {
                "sample_idx": idx,
                "file_idx": file_idx,
                "audio_path": audio_path,
                "midi_path": midi_path,
                "base_start_ms": base_start_ms,
                "start_ms": start_ms,
                "order_policy": order_policy,
                "has_raw_note_offsets": self.raw_note_offsets_source,
                "pitch_shift": pitch_shift,
                "stretch_factor": stretch_factor,
                "effective_sr": effective_sr,
                "offset_steps": offset_steps,
                "offset_ms": start_ms - base_start_ms,
            }

        mid_seq_enc = None
        if midi_path is not None:
            preserve_note_offsets = (
                self.raw_note_offsets and self.raw_note_offsets_source
            )
            if sample_meta is not None:
                sample_meta["preserve_note_offsets"] = preserve_note_offsets
            mid = self.get_midi_seq(
                file_path=midi_path,
                start_ms=start_ms,
                stretch_factor=stretch_factor,
                pitch_shift=pitch_shift,
                preserve_note_offsets=preserve_note_offsets,
            )
            try:
                mid_seq = self.midi_tokenizer.tokenize(
                    mid,
                    remove_preceding_silence=False,
                    add_dim_tok=False,
                    extend_note_durations_with_pedal=not preserve_note_offsets,
                )
                bos_pos = mid_seq.index(self.midi_tokenizer.bos_tok)
                mid_seq = mid_seq[bos_pos:]
            except Exception:
                if len(mid.note_msgs) == 0:
                    mid_seq = [
                        self.midi_tokenizer.bos_tok,
                        self.midi_tokenizer.eos_tok,
                    ]
                    mid_seq = self.midi_tokenizer.normalize_time_tokens(
                        mid_seq, mid.metadata.get("clip_len_ms")
                    )
                else:
                    raise

            if preserve_note_offsets:
                mid_seq = self.midi_tokenizer.insert_note_offset_token(mid_seq)

            mid_seq_enc = self.midi_tokenizer.encode(mid_seq)

        sample = {
            "codec_tokens": codec_tokens,
            "wav": wav,
            "midi_ids": mid_seq_enc,
            "idx": idx,
            "order_policy": order_policy,
        }
        if self.return_sample_meta:
            sample["sample_meta"] = sample_meta
        if self.return_audio_condition:
            sample["audio_condition"] = cond_codec_tokens

        return sample

    def get_wav(
        self,
        file_path: str,
        start_ms: float,
        audio_metadata: dict,
        stretch_factor: float = 1.0,
    ):
        return _get_wav(
            file_path=self._resolve_index_path(file_path),
            start_ms=start_ms,
            clip_len_ms=self.clip_len_ms,
            sample_rate=self.sample_rate,
            stretch_factor=stretch_factor,
            audio_metadata=audio_metadata,
        )

    def get_audio_codec_tokens(
        self,
        file_path: str,
        start_step: int,
        pitch_shift: int,
    ) -> torch.Tensor | None:
        codes = _load_codec_cached(
            audio_path=file_path,
            pitch_shift=pitch_shift,
            cache_dir=self.codec_cache_dir,
        )
        if codes is None:
            return None

        end_code = start_step + math.ceil(
            int(self.clip_len_ms * self.sample_rate / 1e3)
            / self.codec_hop_samples
        )
        if end_code > codes.shape[-1]:
            logger.warning(
                f"Codec cache slice out of range for {file_path} "
                f"pitch_shift={pitch_shift}: need frames "
                f"[{start_step}:{end_code}] but cache has "
                f"{codes.shape[-1]} frames."
            )
            return None

        return codes[:, start_step:end_code]

    def get_audio_condition_tokens(
        self,
        file_path: str,
        pitch_shift: int,
        cond_steps: int,
    ) -> torch.Tensor | None:
        # Sample a random cond_steps-long window from the full cached codec
        # tokens of the same file. Overlap with the target clip window is
        # allowed; the delimiters and ordering keep the two regions distinct.
        codes = _load_codec_cached(
            audio_path=file_path,
            pitch_shift=pitch_shift,
            cache_dir=self.codec_cache_dir,
        )
        if codes is None or codes.shape[-1] < cond_steps:
            return None

        start_step = random.randint(0, codes.shape[-1] - cond_steps)

        return codes[:, start_step : start_step + cond_steps]

    def get_midi_seq(
        self,
        file_path: str,
        start_ms: float,
        stretch_factor: float = 1.0,
        pitch_shift: int = 0,
        preserve_note_offsets: bool = False,
    ):
        return _get_midi_seq(
            file_path=file_path,
            resolved_path=self._resolve_index_path(file_path),
            start_ms=start_ms,
            clip_len_ms=self.clip_len_ms,
            stretch_factor=stretch_factor,
            pitch_shift=pitch_shift,
            cache_dir=self.midi_cache_dir,
            preserve_note_offsets_under_pedal=preserve_note_offsets,
        )

    @classmethod
    def from_prebuilt_index(
        cls,
        index_path: str,
        sample_rate: int,
        midi_cache_dir: str | None = None,
        codec_cache_dir: str | None = None,
        codec_hop_samples: int = CODEC_HOP_SAMPLES,
        return_wav: bool = False,
        return_codec_tokens: bool = True,
        return_sample_meta: bool = False,
        max_offset_ms: float | None = None,
        pitch_shift_range: int | None = None,
        codec_checkpoint_path: str | None = None,
        require_codec_cache_match: bool = False,
        raw_note_offsets: bool = False,
        return_audio_condition: bool = False,
        audio_condition_len_ms: int = 0,
    ) -> Self:
        assert os.path.isfile(index_path), index_path
        index_dir = Path(index_path).resolve().parent

        with open(index_path, "rb") as f:
            preamble = dict(orjson.loads(f.readline()))
            clip_len_ms = preamble["clip_len_ms"]
            raw_index = orjson.loads(f.readline())

        indexed_max_offset_ms = float(preamble["max_offset_ms"])
        if max_offset_ms is not None and max_offset_ms > indexed_max_offset_ms:
            raise ValueError(
                f"Requested max_offset_ms={max_offset_ms} exceeds the index "
                f"allowance of {indexed_max_offset_ms}"
            )

        clip_index, file_index = cls._load_index(raw_index=raw_index)
        for (
            audio_path,
            midi_path,
            _order_policy,
            _audio_metadata,
        ) in file_index:
            if audio_path is not None:
                resolved = _resolve_rel_index_path(audio_path, index_dir)
                if not os.path.isfile(resolved):
                    raise FileNotFoundError(
                        f"Indexed audio file {audio_path} not found under {index_dir}"
                    )
            if midi_path is not None:
                resolved = _resolve_rel_index_path(midi_path, index_dir)
                if not os.path.isfile(resolved):
                    raise FileNotFoundError(
                        f"Indexed MIDI file {midi_path} not found under {index_dir}"
                    )

        if midi_cache_dir is None:
            index_p = Path(index_path)
            midi_cache_dir = str(
                index_p.parent / f".{index_p.stem}_mididict_cache"
            )
        os.makedirs(midi_cache_dir, exist_ok=True)
        if codec_cache_dir is None:
            index_p = Path(index_path)
            codec_cache_dir = str(
                index_p.parent / f".{index_p.stem}_codec_cache"
            )
        os.makedirs(codec_cache_dir, exist_ok=True)

        meta = None
        meta_path = os.path.join(codec_cache_dir, CODEC_CACHE_META_FILENAME)
        if os.path.exists(meta_path):
            meta = _load_codec_cache_meta(codec_cache_dir)
            if meta.get("schema_version") != 2:
                raise ValueError(
                    f"Unsupported codec cache schema in {meta_path}: "
                    f"{meta.get('schema_version')!r}; rebuild the cache"
                )
            cached_codec_md5 = meta.get("codec_md5")
            if not isinstance(cached_codec_md5, str) or not cached_codec_md5:
                raise ValueError(f"Missing codec_md5 in {meta_path}")

        resolved_pitch_shift_range = (
            pitch_shift_range
            if pitch_shift_range is not None
            else (meta["pitch_shift_range"] if meta is not None else 0)
        )
        resolved_max_offset_ms = (
            max_offset_ms
            if max_offset_ms is not None
            else indexed_max_offset_ms
        )

        if codec_checkpoint_path is not None:
            if meta is None:
                raise ValueError(
                    f"Cannot validate codec checkpoint without {meta_path}"
                )
            checkpoint_md5 = _md5_file(codec_checkpoint_path)
            if checkpoint_md5 != meta["codec_md5"]:
                raise ValueError(
                    "Codec checkpoint does not match cache metadata: "
                    f"checkpoint={checkpoint_md5}, cache={meta['codec_md5']}"
                )

        if require_codec_cache_match and meta is None:
            raise ValueError(
                "require_codec_cache_match=True but codec cache metadata is missing. "
                f"Expected metadata at {meta_path}; run build_codec_cache first."
            )

        if require_codec_cache_match:
            expected_codec_meta = codec_runtime_metadata()
            if meta.get("codec") != expected_codec_meta:
                raise ValueError(
                    "Runtime codec does not match codec cache metadata: "
                    f"runtime={expected_codec_meta}, cache={meta.get('codec')}"
                )
            cached_pitch_shift_range = meta["pitch_shift_range"]
            if resolved_pitch_shift_range > cached_pitch_shift_range:
                raise ValueError(
                    "Requested pitch_shift_range exceeds codec cache metadata: "
                    f"requested={resolved_pitch_shift_range}, "
                    f"cached={cached_pitch_shift_range}"
                )
            cached_max_offset_ms = meta["max_offset_ms"]
            if (
                resolved_max_offset_ms > cached_max_offset_ms
                and not math.isclose(
                    resolved_max_offset_ms,
                    cached_max_offset_ms,
                    rel_tol=0.0,
                    abs_tol=1e-6,
                )
            ):
                raise ValueError(
                    "Requested max_offset_ms exceeds codec cache metadata: "
                    f"requested={resolved_max_offset_ms}, "
                    f"cached={cached_max_offset_ms}"
                )

        audio_paths = {ap for ap, _, _, _ in file_index if ap is not None}
        if (
            require_codec_cache_match
            and audio_paths
            and codec_cache_dir is not None
        ):
            pitch_shifts = range(
                -resolved_pitch_shift_range, resolved_pitch_shift_range + 1
            )
            missing_paths = []
            total = 0
            for ap in audio_paths:
                for ps in pitch_shifts:
                    total += 1
                    cache_path = os.path.join(
                        codec_cache_dir,
                        _codec_cache_key(ap, ps) + ".json",
                    )
                    if not os.path.exists(cache_path):
                        missing_paths.append(cache_path)
            if missing_paths:
                examples = ", ".join(missing_paths[:5])
                raise ValueError(
                    f"{len(missing_paths)}/{total} codec cache entries missing "
                    f"(pitch_shift_range={resolved_pitch_shift_range}). "
                    f"Run build_codec_cache to populate. Examples: {examples}"
                )

        return cls(
            clip_index=clip_index,
            file_index=file_index,
            clip_len_ms=clip_len_ms,
            sample_rate=sample_rate,
            max_offset_ms=resolved_max_offset_ms,
            pitch_shift_range=resolved_pitch_shift_range,
            midi_cache_dir=midi_cache_dir,
            codec_cache_dir=codec_cache_dir,
            codec_hop_samples=codec_hop_samples,
            return_wav=return_wav,
            return_codec_tokens=return_codec_tokens,
            return_sample_meta=return_sample_meta,
            preamble=preamble,
            index_dir=index_dir,
            raw_note_offsets=raw_note_offsets,
            return_audio_condition=return_audio_condition,
            audio_condition_len_ms=audio_condition_len_ms,
        )

    @classmethod
    def _load_index(cls, raw_index: dict):
        file_index = []
        for entry in raw_index["files"]:
            if len(entry) != 4:
                raise ValueError(
                    "Unsupported dataset index format. Rebuild it with "
                    "scripts/prepare_data.py."
                )
            (
                ap,
                mp,
                order_policy,
                audio_metadata,
            ) = entry

            if order_policy not in {
                ORDER_AUDIO_FIRST,
                ORDER_MIDI_FIRST,
                ORDER_RANDOM,
            }:
                raise ValueError(f"Invalid order policy: {order_policy}")
            if ap is None and audio_metadata is not None:
                raise ValueError(
                    f"Invalid audio metadata for {ap}: {audio_metadata}"
                )
            if ap is not None and not isinstance(audio_metadata, dict):
                raise ValueError(f"Missing audio metadata for {ap}")

            file_index.append((ap, mp, order_policy, audio_metadata))

        clip_index = [tuple(entry) for entry in raw_index["clips"]]
        for file_idx, start_ms in clip_index:
            if not 0 <= file_idx < len(file_index):
                raise ValueError(f"Invalid clip file index: {file_idx}")
            if start_ms < 0:
                raise ValueError(f"Invalid clip start: {start_ms}")

        return clip_index, file_index

    @classmethod
    def build_index_to_file(
        cls,
        root_dir: str,
        save_path: str,
        clip_len_ms: int,
        clip_stride_ms: int,
        max_offset_ms: float,
        exclude_dirs: list[str] | None = None,
        build_midi_cache: bool = True,
        audio_first_only_dirs: list[str] | None = None,
        midi_first_only_dirs: list[str] | None = None,
        default_order_policy: str = ORDER_RANDOM,
        num_workers: int | None = None,
        raw_note_offsets_source: bool = False,
    ):
        assert os.path.isdir(root_dir)
        assert not os.path.isfile(save_path)
        assert clip_len_ms > 0
        assert clip_stride_ms > 0
        assert max_offset_ms >= 0
        assert default_order_policy in {
            ORDER_AUDIO_FIRST,
            ORDER_MIDI_FIRST,
            ORDER_RANDOM,
        }
        root_dir = str(Path(root_dir).resolve())
        save_p = Path(save_path).resolve()
        index_dir = save_p.parent
        assert Path(root_dir).resolve() == index_dir, (
            "root_dir must equal save_path.parent so index paths can be stored "
            "relative to the index file"
        )

        def _norm_dir(path: str) -> str:
            assert path, "Directory path must not be empty"
            if not os.path.isabs(path):
                path = os.path.join(root_dir, path)

            return os.path.abspath(os.path.normpath(path))

        def _resolve_policy(path: str | None) -> str:
            if path is None:
                return default_order_policy

            abs_path = _norm_dir(path)
            for policy_root in audio_first_roots:
                if os.path.commonpath([abs_path, policy_root]) == policy_root:
                    return ORDER_AUDIO_FIRST
            for policy_root in midi_first_roots:
                if os.path.commonpath([abs_path, policy_root]) == policy_root:
                    return ORDER_MIDI_FIRST

            return default_order_policy

        audio_first_roots = {
            _norm_dir(d) for d in (audio_first_only_dirs or [])
        }
        midi_first_roots = {_norm_dir(d) for d in (midi_first_only_dirs or [])}

        assert not [
            d
            for d in [
                *audio_first_roots,
                *midi_first_roots,
            ]
            if not os.path.isdir(d)
        ]
        assert not audio_first_roots & midi_first_roots
        excluded_roots = {_norm_dir(d) for d in (exclude_dirs or [])}
        assert not [d for d in excluded_roots if not os.path.isdir(d)]

        preamble = {
            "clip_len_ms": clip_len_ms,
            "max_offset_ms": max_offset_ms,
            "default_order_policy": default_order_policy,
            "audio_first_only_dirs": sorted(audio_first_roots),
            "midi_first_only_dirs": sorted(midi_first_roots),
            "raw_note_offsets_source": raw_note_offsets_source,
            "exclude_dirs": sorted(excluded_roots),
            "num_paired": 0,
            "num_audio_only": 0,
            "num_midi_only": 0,
            "num_audio_first": 0,
            "num_midi_first": 0,
            "num_random_order": 0,
        }
        index_without_policy = _build_index_from_root(
            root_dir=root_dir,
            clip_len_ms=clip_len_ms,
            clip_stride_ms=clip_stride_ms,
            max_offset_ms=max_offset_ms,
            exclude_dirs=sorted(excluded_roots),
            num_workers=num_workers,
        )
        index = []
        for (
            audio_path,
            midi_path,
            audio_metadata,
            clip_starts_ms,
        ) in index_without_policy:
            # Prefer resolving against audio path if present; otherwise MIDI path.
            order_policy = _resolve_policy(audio_path or midi_path)
            index.append(
                (
                    audio_path,
                    midi_path,
                    order_policy,
                    audio_metadata,
                    clip_starts_ms,
                )
            )

            if audio_path is not None and midi_path is not None:
                preamble["num_paired"] += 1
            elif audio_path is not None:
                preamble["num_audio_only"] += 1
            else:
                preamble["num_midi_only"] += 1

            if order_policy == ORDER_AUDIO_FIRST:
                preamble["num_audio_first"] += 1
            elif order_policy == ORDER_MIDI_FIRST:
                preamble["num_midi_first"] += 1
            else:
                preamble["num_random_order"] += 1

        def _to_rel(path: str | None) -> str | None:
            return (
                Path(path).resolve().relative_to(index_dir).as_posix()
                if path is not None
                else None
            )

        files = [
            (_to_rel(ap), _to_rel(mp), op, audio_metadata)
            for ap, mp, op, audio_metadata, _starts in index
        ]
        clips = []
        for file_idx, entry in enumerate(index):
            clips.extend((file_idx, start_ms) for start_ms in entry[-1])

        with open(save_p, "wb") as f:
            f.write(orjson.dumps(preamble) + b"\n")
            f.write(orjson.dumps({"files": files, "clips": clips}) + b"\n")

        cache_dir = str(save_p.parent / f".{save_p.stem}_mididict_cache")

        if build_midi_cache:
            if os.path.isdir(cache_dir):
                shutil.rmtree(cache_dir)
            os.makedirs(cache_dir)

            midi_paths = [
                midi_path
                for _, midi_path, _, _ in files
                if midi_path is not None
            ]
            logger.info(
                f"Building MidiDict cache at {cache_dir} for {len(midi_paths)} files"
            )
            args = [
                (p, _resolve_rel_index_path(p, index_dir), cache_dir)
                for p in midi_paths
            ]
            with multiprocessing.Pool(processes=num_workers) as pool:
                for _ in tqdm(
                    pool.imap_unordered(_load_midi_cached_star, args),
                    total=len(args),
                    desc="Caching MidiDicts",
                ):
                    pass
        else:
            if os.path.isdir(cache_dir):
                logger.warning(
                    f"MidiDict cache already exists at {cache_dir}, skipping warmup. "
                    f"Use build_midi_cache=True to rebuild."
                )

    def build_codec_cache(
        self,
        audio_encoder,
        pitch_shift_range: int,
        codec_md5: str,
        overwrite: bool = False,
        shard_id: int = 0,
        world_size: int = 1,
    ):
        if self.codec_cache_dir is None:
            raise ValueError("codec_cache_dir must be configured")
        if not codec_md5:
            raise ValueError("codec_md5 must be provided when building a cache")

        os.makedirs(self.codec_cache_dir, exist_ok=True)
        expected_meta = _codec_cache_meta(
            self.max_offset_ms,
            pitch_shift_range,
            codec_md5,
        )
        meta_path = os.path.join(
            self.codec_cache_dir, CODEC_CACHE_META_FILENAME
        )
        existing_entries = glob.glob(
            os.path.join(self.codec_cache_dir, "*.json")
        )
        if not overwrite and os.path.exists(meta_path):
            existing_meta = _load_codec_cache_meta(self.codec_cache_dir)
            if existing_meta != expected_meta:
                raise ValueError(
                    "Existing codec cache metadata does not match this build; "
                    "rebuild with overwrite=True"
                )
        elif not overwrite and existing_entries:
            raise ValueError(
                "Codec cache entries exist without metadata; "
                "rebuild with overwrite=True"
            )

        audio_paths = sorted(
            {
                audio_path
                for audio_path, _, _, _ in self.file_index
                if audio_path is not None
            }
        )
        if not audio_paths:
            logger.warning("No audio files found for codec cache build")
            return

        pitch_shifts = list(range(-pitch_shift_range, pitch_shift_range + 1))
        codec_timings = {
            pitch_shift: _get_codec_pitch_shift_timing(
                pitch_shift=pitch_shift,
                clip_len_ms=self.clip_len_ms,
                max_offset_ms=self.max_offset_ms,
                codec_hop_samples=self.codec_hop_samples,
            )
            for pitch_shift in pitch_shifts
        }
        work_items = sorted(
            {
                (audio_path, pitch_shift)
                for audio_path in audio_paths
                for pitch_shift in pitch_shifts
            }
        )
        if not overwrite:
            work_items = [
                item
                for item in work_items
                if not os.path.exists(
                    os.path.join(
                        self.codec_cache_dir, _codec_cache_key(*item) + ".json"
                    )
                )
            ]
        local_work = work_items[shard_id::world_size]

        logger.info(
            f"[shard {shard_id}/{world_size}] processing {len(local_work)} "
            f"of {len(work_items)} codec cache entries"
        )

        with torch.inference_mode():
            for _i, (audio_path, pitch_shift) in enumerate(
                tqdm(local_work, desc="Building cache")
            ):
                cache_path = os.path.join(
                    self.codec_cache_dir,
                    _codec_cache_key(audio_path, pitch_shift) + ".json",
                )
                if not overwrite and os.path.exists(cache_path):
                    continue

                (
                    _stretch_factor,
                    effective_sr,
                    _max_offset_steps,
                    tail_pad_frames,
                ) = codec_timings[pitch_shift]

                codes = encode_file(
                    audio_encoder=audio_encoder,
                    file_path=self._resolve_index_path(audio_path),
                    effective_sr=effective_sr,
                    codec_hop_samples=self.codec_hop_samples,
                    pad_right_frames=tail_pad_frames,
                )

                _save_codec_cached(
                    audio_path=audio_path,
                    pitch_shift=pitch_shift,
                    codes=codes,
                    cache_dir=self.codec_cache_dir,
                )

                if _i % 25 == 0:
                    torch.cuda.empty_cache()

        if shard_id == 0:
            _save_codec_cache_meta(
                cache_dir=self.codec_cache_dir,
                max_offset_ms=self.max_offset_ms,
                pitch_shift_range=pitch_shift_range,
                codec_md5=codec_md5,
            )
            logger.info(f"Saved codec cache meta to {self.codec_cache_dir}")
