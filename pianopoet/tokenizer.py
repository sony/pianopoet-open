from pathlib import Path
from typing import Any

from ariautils.midi import MidiDict
from ariautils.tokenizer import AbsTokenizer


class TranscriptionTokenizer(AbsTokenizer):
    def __init__(
        self,
        config_path: Path | str | None = None,
    ) -> None:
        super().__init__(config_path)

        # A prompt token for checkpoints trained on key-release times.
        self.note_offset_prefix_token = ("prefix", "note_offset", "raw")
        self.add_tokens_to_vocab([self.note_offset_prefix_token])

    def assert_vocab_size(self, midi_vocab_size: int) -> None:
        assert midi_vocab_size == len(self.vocab), (
            f"Model config expects {midi_vocab_size} MIDI tokens, "
            f"but the tokenizer has {len(self.vocab)}"
        )

    def tokenize(
        self,
        midi_dict,
        remove_preceding_silence: bool = True,
        add_dim_tok: bool = True,
        add_eos_tok: bool = True,
        **kwargs: Any,
    ) -> list:
        seq = super().tokenize(
            midi_dict=midi_dict,
            remove_preceding_silence=remove_preceding_silence,
            add_dim_tok=add_dim_tok,
            add_eos_tok=add_eos_tok,
            **kwargs,
        )
        return self.normalize_time_tokens(
            seq, midi_dict.metadata.get("clip_len_ms")
        )

    def normalize_time_tokens(self, seq: list, clip_len_ms: int | None) -> list:
        if clip_len_ms is None:
            return seq

        target_time_tokens = max(
            0, (int(clip_len_ms) - 1) // self.abs_time_step_ms
        )
        time_token_idxs = [
            idx for idx, tok in enumerate(seq) if tok == self.time_tok
        ]

        if len(time_token_idxs) > target_time_tokens:
            first_out_of_range_idx = time_token_idxs[target_time_tokens]
            result = list(seq[:first_out_of_range_idx])
            if self.eos_tok in seq[first_out_of_range_idx:]:
                result.append(self.eos_tok)

            return result

        missing = target_time_tokens - len(time_token_idxs)
        if missing == 0:
            return seq

        seq = list(seq)
        insert_pos = (
            seq.index(self.eos_tok) if self.eos_tok in seq else len(seq)
        )
        seq[insert_pos:insert_pos] = [self.time_tok] * missing

        return seq

    def note_offset_token_id(self) -> int:
        return self.tok_to_id[self.note_offset_prefix_token]

    def insert_note_offset_token(self, seq: list) -> list:
        return [self.note_offset_prefix_token] + list(seq)

    def detokenize(self, tokenized_seq: list, **kwargs: Any):
        tokens = [
            tok for tok in tokenized_seq if tok != self.note_offset_prefix_token
        ]
        if all(
            tok in self.special_tokens or tok in self.prefix_tokens
            for tok in tokens
        ):
            # A silent transcription can contain only boundary tokens.
            return MidiDict(
                meta_msgs=[],
                tempo_msgs=[],
                pedal_msgs=[],
                instrument_msgs=[],
                note_msgs=[],
                ticks_per_beat=500,
                metadata={},
            )
        return super().detokenize(
            [("prefix", "instrument", "piano")] + tokens, **kwargs
        )
