import argparse
import functools
import json
import logging
import math
import os
import random
import accelerate
import torch

from collections import deque
from dataclasses import asdict
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any, Literal, NamedTuple, cast

from accelerate.logging import get_logger
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F
from torch.utils.data import (
    ConcatDataset,
    DataLoader,
    Dataset,
    WeightedRandomSampler,
)
from tqdm import tqdm

from pianopoet.model import (
    AUDIO_BOS_TOKEN_ID,
    AUDIO_EOS_TOKEN_ID,
    CODEC_NUM_CODEBOOKS,
    MASKED_CODEC_TOKEN_ID,
    ModelConfig,
    TransformerAudio,
    codec_frames_to_bytes,
    load_state_dict_with_fallback,
    remove_compile_prefix,
)
from pianopoet.audio import (
    AudioTransform,
    CODEC_HOP_SAMPLES,
    CODEC_SAMPLE_RATE,
    TRANSCRIPTION_SAMPLE_RATE,
)
from pianopoet.data import TOKENIZER_CONFIG_PATH, TrainingDataset
from pianopoet.tokenizer import TranscriptionTokenizer

MAX_SEQ_LEN = 3072
PAD_ID = 2
IGNORE_INDEX = -100

LR = 2e-4
WARMUP_STEPS = 2000
END_RATIO = 0.1
WEIGHT_DECAY = 0.001

TRANSCRIPTION_TASK = "transcription"
SYNTHESIS_TASK = "synthesis"
TaskName = Literal["transcription", "synthesis"]
TranscriptionInputKind = Literal["waveform", "codec_tokens"]

TRANSCRIPTION_AUDIO_SEQ_LEN = 750
TRANSCRIPTION_MIDI_SEQ_LEN = MAX_SEQ_LEN - TRANSCRIPTION_AUDIO_SEQ_LEN
SYNTH_AUDIO_TARGET_LEN_MS = 15_000
SYNTH_AUDIO_CODE_SEQ_LEN = int(
    SYNTH_AUDIO_TARGET_LEN_MS * CODEC_SAMPLE_RATE / 1e3 / CODEC_HOP_SAMPLES
)
SYNTH_AUDIO_CONDITION_LEN_MS = 5_000
SYNTH_AUDIO_CONDITION_CODE_SEQ_LEN = int(
    SYNTH_AUDIO_CONDITION_LEN_MS * CODEC_SAMPLE_RATE / 1e3 / CODEC_HOP_SAMPLES
)
SYNTH_AUDIO_CONDITION_DROPOUT_PROBABILITY = 0.1

_WORKER_AUDIO_TRANSFORM: AudioTransform | None = None


class BestValidationState:
    def __init__(self):
        self.loss = math.inf
        self.epoch: int | None = None

    def state_dict(self):
        return {"loss": self.loss, "epoch": self.epoch}

    def load_state_dict(self, state_dict):
        self.loss = float(state_dict["loss"])
        self.epoch = state_dict["epoch"]


class SynthesisInputs(NamedTuple):
    midi_ids: torch.Tensor
    codec_ids: torch.Tensor
    codec_mask: torch.Tensor
    byte_targets: torch.Tensor
    target_codec_mask: torch.Tensor


def _get_worker_audio_transform():
    global _WORKER_AUDIO_TRANSFORM
    if _WORKER_AUDIO_TRANSFORM is None:
        _WORKER_AUDIO_TRANSFORM = AudioTransform(
            sample_rate=TRANSCRIPTION_SAMPLE_RATE
        )
        _WORKER_AUDIO_TRANSFORM.eval()
    return _WORKER_AUDIO_TRANSFORM


def collate_transcription_batch(
    batch,
    input_kind: TranscriptionInputKind = "waveform",
    aug_prob: float = 0.0,
):
    if input_kind == "codec_tokens":
        if aug_prob > 0.0:
            raise ValueError(
                "Waveform augmentation is unavailable for cached codec tokens"
            )
        audio_inputs = torch.stack(
            [item["codec_tokens"] for item in batch]
        ).long()
        expected_shape = (CODEC_NUM_CODEBOOKS, TRANSCRIPTION_AUDIO_SEQ_LEN)
        if audio_inputs.shape[1:] != expected_shape:
            raise ValueError(
                f"Codec transcription inputs must have shape [B, "
                f"{expected_shape[0]}, {expected_shape[1]}], got "
                f"{tuple(audio_inputs.shape)}"
            )
        do_audio_aug = False
    else:
        audio_inputs = torch.stack([item["wav"] for item in batch])
        do_audio_aug = aug_prob > 0.0 and random.random() < aug_prob
        if do_audio_aug:
            with torch.no_grad():
                audio_inputs = _get_worker_audio_transform().forward_cpu(
                    audio_inputs
                )

    midi_seqs = []
    for item in batch:
        seq = torch.tensor(
            item["midi_ids"][:TRANSCRIPTION_MIDI_SEQ_LEN], dtype=torch.long
        )
        pad_len = TRANSCRIPTION_MIDI_SEQ_LEN - seq.shape[0]
        midi_seqs.append(F.pad(seq, (0, pad_len), value=PAD_ID))

    return audio_inputs, torch.stack(midi_seqs), do_audio_aug


def build_transcription_labels(midi_ids: torch.Tensor) -> torch.Tensor:
    audio_labels = torch.full(
        (midi_ids.shape[0], TRANSCRIPTION_AUDIO_SEQ_LEN),
        IGNORE_INDEX,
        dtype=torch.long,
        device=midi_ids.device,
    )
    midi_labels = midi_ids.where(midi_ids != PAD_ID, IGNORE_INDEX)
    labels = torch.cat([audio_labels, midi_labels], dim=1)[:, 1:]
    assert labels.shape[1] == MAX_SEQ_LEN - 1
    return labels


def collate_synthesis_batch(
    batch,
    audio_condition_dropout_probability: float = SYNTH_AUDIO_CONDITION_DROPOUT_PROBABILITY,
):
    if not 0.0 <= audio_condition_dropout_probability <= 1.0:
        raise ValueError("Audio condition dropout must be between 0 and 1")

    midi_seqs = []
    codec_seqs = []
    condition_seqs = []
    for item in batch:
        codec_tokens = item["codec_tokens"]
        midi_ids = item["midi_ids"]
        condition = item["audio_condition"]
        expected_shape = (CODEC_NUM_CODEBOOKS, SYNTH_AUDIO_CODE_SEQ_LEN)
        if codec_tokens is None or codec_tokens.shape != expected_shape:
            actual_shape = None if codec_tokens is None else codec_tokens.shape
            raise ValueError(
                f"Synthesis codec tokens must have shape {expected_shape}, "
                f"got {actual_shape}"
            )
        if midi_ids is None:
            raise ValueError("Synthesis requires MIDI tokens")

        midi_seqs.append(torch.tensor(midi_ids, dtype=torch.long))
        codec_seqs.append(codec_tokens.long())
        drop_condition = (
            condition is None
            or random.random() < audio_condition_dropout_probability
        )
        if drop_condition:
            condition_seqs.append(None)
            continue

        expected_condition_shape = (
            CODEC_NUM_CODEBOOKS,
            SYNTH_AUDIO_CONDITION_CODE_SEQ_LEN,
        )
        if condition.shape != expected_condition_shape:
            raise ValueError(
                "Synthesis audio condition must have shape "
                f"{expected_condition_shape}, got {condition.shape}"
            )
        condition_seqs.append(condition.long())

    return midi_seqs, torch.stack(codec_seqs), condition_seqs


def _special_codec_frame(token_id: int, device: torch.device) -> torch.Tensor:
    return torch.full(
        (CODEC_NUM_CODEBOOKS, 1),
        token_id,
        dtype=torch.long,
        device=device,
    )


def build_synthesis_inputs(
    midi_ids: list[torch.Tensor],
    codec_ids: torch.Tensor,
    condition_ids: list[torch.Tensor | None],
    device: torch.device,
) -> SynthesisInputs:
    codec_ids = codec_ids.to(device)
    midi_seqs = []
    codec_seqs = []
    codec_masks = []
    target_starts = []

    for midi, codec, condition in zip(
        midi_ids, codec_ids, condition_ids, strict=True
    ):
        midi = midi.to(device)
        target_codec = torch.cat(
            [
                _special_codec_frame(AUDIO_BOS_TOKEN_ID, device),
                codec,
                _special_codec_frame(AUDIO_EOS_TOKEN_ID, device),
            ],
            dim=1,
        )
        if condition is None:
            prefix_codec = torch.empty(
                (CODEC_NUM_CODEBOOKS, 0), dtype=torch.long, device=device
            )
        else:
            prefix_codec = torch.cat(
                [
                    _special_codec_frame(AUDIO_BOS_TOKEN_ID, device),
                    condition.to(device),
                    _special_codec_frame(AUDIO_EOS_TOKEN_ID, device),
                ],
                dim=1,
            )

        prefix_end = prefix_codec.shape[1]
        midi_end = prefix_end + midi.shape[0]
        target_starts.append(midi_end)
        seq_midi = torch.full(
            (MAX_SEQ_LEN,), PAD_ID, dtype=torch.long, device=device
        )
        seq_codec = torch.full(
            (CODEC_NUM_CODEBOOKS, MAX_SEQ_LEN),
            MASKED_CODEC_TOKEN_ID,
            dtype=torch.long,
            device=device,
        )
        seq_codec_mask = torch.zeros(
            MAX_SEQ_LEN, dtype=torch.bool, device=device
        )

        prefix_stop = min(prefix_end, MAX_SEQ_LEN)
        seq_codec[:, :prefix_stop] = prefix_codec[:, :prefix_stop]
        seq_codec_mask[:prefix_stop] = True

        midi_stop = min(midi_end, MAX_SEQ_LEN)
        seq_midi[prefix_stop:midi_stop] = midi[: midi_stop - prefix_stop]

        target_stop = min(midi_end + target_codec.shape[1], MAX_SEQ_LEN)
        if midi_end < target_stop:
            seq_codec[:, midi_end:target_stop] = target_codec[
                :, : target_stop - midi_end
            ]
            seq_codec_mask[midi_end:target_stop] = True

        midi_seqs.append(seq_midi)
        codec_seqs.append(seq_codec)
        codec_masks.append(seq_codec_mask)

    sequence_midi_ids = torch.stack(midi_seqs)
    sequence_codec_ids = torch.stack(codec_seqs)
    sequence_codec_mask = torch.stack(codec_masks)
    input_midi_ids = sequence_midi_ids[:, :-1]
    input_codec_ids = sequence_codec_ids[:, :, :-1]
    input_codec_mask = sequence_codec_mask[:, :-1]
    label_codec_ids = sequence_codec_ids[:, :, 1:]
    label_codec_mask = sequence_codec_mask[:, 1:]

    # Supervision begins after target BOS, excluding any condition prefix.
    positions = torch.arange(input_midi_ids.shape[1], device=device)
    target_mask = (
        positions[None, :]
        >= torch.tensor(target_starts, dtype=torch.long, device=device)[:, None]
    )
    target_codec_mask = label_codec_mask & target_mask
    byte_targets = codec_frames_to_bytes(label_codec_ids, label_codec_mask)
    byte_targets.masked_fill_(~target_codec_mask.unsqueeze(-1), IGNORE_INDEX)

    return SynthesisInputs(
        midi_ids=input_midi_ids,
        codec_ids=input_codec_ids,
        codec_mask=input_codec_mask,
        byte_targets=byte_targets,
        target_codec_mask=target_codec_mask,
    )


def compute_codec_loss_sum(
    codec_logits: torch.Tensor,
    target_codec_mask: torch.Tensor,
    byte_targets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    byte_loss = F.cross_entropy(
        codec_logits.reshape(-1, codec_logits.shape[-1]),
        byte_targets.reshape(-1),
        ignore_index=IGNORE_INDEX,
        reduction="none",
    ).reshape(byte_targets.shape)
    return byte_loss.mean(dim=-1).sum(), target_codec_mask.sum()


class TaskDataset(Dataset):
    def __init__(self, dataset: Any, task: TaskName):
        super().__init__()
        self.dataset = dataset
        self.task = task

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        return self.task, self.dataset[index]


class TrainingObjectiveModel(TransformerAudio):
    def _forward_transcription(
        self,
        audio_inputs: torch.Tensor,
        midi_ids: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _hidden, midi_logits, _codec_logits = super().forward(
            audio_inputs=audio_inputs,
            midi_ids=midi_ids,
            expected_audio_seq_len=TRANSCRIPTION_AUDIO_SEQ_LEN,
            expected_midi_seq_len=TRANSCRIPTION_MIDI_SEQ_LEN,
        )
        labels = build_transcription_labels(midi_ids)
        loss_sum = F.cross_entropy(
            midi_logits.transpose(1, 2),
            labels,
            ignore_index=IGNORE_INDEX,
            reduction="sum",
        )
        token_count = (labels != IGNORE_INDEX).sum()

        return loss_sum, token_count

    def _forward_synthesis(
        self,
        midi_ids: list[torch.Tensor],
        codec_ids: torch.Tensor,
        cond_ids: list[torch.Tensor | None],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inputs = build_synthesis_inputs(
            midi_ids=midi_ids,
            codec_ids=codec_ids,
            condition_ids=cond_ids,
            device=codec_ids.device,
        )
        embeds = self.model.embed_synthesis_tokens(
            midi_ids=inputs.midi_ids,
            codec_ids=inputs.codec_ids,
            codec_mask=inputs.codec_mask,
        )
        self._validate_training_src(embeds)
        hidden = self.model(embeds)
        codec_logits = self.codec_head(hidden, inputs.byte_targets)
        return compute_codec_loss_sum(
            codec_logits=codec_logits,
            target_codec_mask=inputs.target_codec_mask,
            byte_targets=inputs.byte_targets,
        )

    def forward(self, batch: dict):  # ty: ignore[invalid-method-override]
        transcription_batch = batch[TRANSCRIPTION_TASK]
        synthesis_batch = batch[SYNTHESIS_TASK]

        device = next(self.parameters()).device
        zero_loss = torch.zeros((), device=device)
        zero_count = torch.zeros((), dtype=torch.long, device=device)

        transcription_loss_sum = zero_loss
        transcription_token_count = zero_count
        transcription_sample_count = zero_count
        if transcription_batch is not None:
            audio_inputs, midi_ids, _do_audio_aug = transcription_batch
            (
                transcription_loss_sum,
                transcription_token_count,
            ) = self._forward_transcription(audio_inputs, midi_ids)
            transcription_sample_count = torch.tensor(
                audio_inputs.shape[0],
                dtype=torch.long,
                device=device,
            )

        synthesis_loss_sum = zero_loss
        synthesis_token_count = zero_count
        synthesis_sample_count = zero_count
        if synthesis_batch is not None:
            midi_ids, codec_ids, cond_ids = synthesis_batch
            synthesis_loss_sum, synthesis_token_count = self._forward_synthesis(
                midi_ids, codec_ids, cond_ids
            )
            synthesis_sample_count = torch.tensor(
                codec_ids.shape[0],
                dtype=torch.long,
                device=device,
            )

        loss_sum = transcription_loss_sum + synthesis_loss_sum
        token_count = transcription_token_count + synthesis_token_count

        return {
            "loss_sum": loss_sum,
            "token_count": token_count,
            "transcription_loss_sum": transcription_loss_sum.detach(),
            "transcription_token_count": transcription_token_count,
            "transcription_sample_count": transcription_sample_count,
            "synthesis_loss_sum": synthesis_loss_sum.detach(),
            "synthesis_token_count": synthesis_token_count,
            "synthesis_sample_count": synthesis_sample_count,
        }


def setup_logger(project_dir: str):
    logger = logging.getLogger(__name__)
    for h in logger.handlers[:]:
        logger.removeHandler(h)

    logger.propagate = False
    logger.setLevel(logging.DEBUG)
    formatter = logging.Formatter(
        "[%(asctime)s] %(name)s: [%(levelname)s] %(message)s",
    )
    fh = RotatingFileHandler(
        os.path.join(project_dir, "logs.txt"), backupCount=5, maxBytes=1024**3
    )
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(formatter)
    logger.addHandler(fh)

    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    return get_logger(__name__)


def setup_project_dir(project_dir: str | None):
    if not project_dir:
        if not os.path.isdir("./experiments"):
            os.mkdir("./experiments")

        project_dirs = [
            _dir
            for _dir in os.listdir("./experiments")
            if os.path.isdir(os.path.join("experiments", _dir))
        ]

        ind = 0
        while True:
            if str(ind) not in project_dirs:
                break
            ind += 1

        project_dir_abs = os.path.abspath(os.path.join("experiments", str(ind)))
        assert not os.path.isdir(project_dir_abs)
        os.mkdir(project_dir_abs)

    elif os.path.isdir(project_dir):
        assert len(os.listdir(project_dir)) == 0, (
            "Provided project directory is not empty"
        )
        project_dir_abs = os.path.abspath(project_dir)
    elif os.path.isfile(project_dir):
        raise FileExistsError(
            "The provided path points toward an existing file"
        )
    else:
        try:
            os.mkdir(project_dir)
        except Exception as e:
            raise Exception(
                f"Failed to create project directory at {project_dir}"
            ) from e
        project_dir_abs = os.path.abspath(project_dir)

    os.mkdir(os.path.join(project_dir_abs, "checkpoints"))
    return project_dir_abs


def get_optim(
    model: nn.Module,
    num_epochs: int,
    steps_per_epoch: int,
    lr: float = LR,
):
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        weight_decay=WEIGHT_DECAY,
        betas=(0.9, 0.95),
        eps=1e-5,
    )

    warmup_lrs = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=0.000001,
        end_factor=1,
        total_iters=WARMUP_STEPS,
    )
    linear_decay_lrs = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=1,
        end_factor=END_RATIO,
        total_iters=(num_epochs * steps_per_epoch) - WARMUP_STEPS,
    )
    lr_scheduler = torch.optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup_lrs, linear_decay_lrs],
        milestones=[WARMUP_STEPS],
    )

    return optimizer, lr_scheduler


def collate_combined_batch(
    batch,
    transcription_input_kind: TranscriptionInputKind = "waveform",
    transcribe_aug_prob: float = 0.0,
    synth_audio_condition_dropout_probability: float = SYNTH_AUDIO_CONDITION_DROPOUT_PROBABILITY,
):
    transcription_items = []
    synthesis_items = []

    for task, sample in batch:
        if task == TRANSCRIPTION_TASK:
            transcription_items.append(sample)
        elif task == SYNTHESIS_TASK:
            synthesis_items.append(sample)
        else:
            raise ValueError(f"Unknown task: {task}")

    transcription_batch = None
    if transcription_items:
        transcription_batch = collate_transcription_batch(
            transcription_items,
            input_kind=transcription_input_kind,
            aug_prob=transcribe_aug_prob,
        )

    synthesis_batch = None
    if synthesis_items:
        synthesis_batch = collate_synthesis_batch(
            synthesis_items,
            audio_condition_dropout_probability=synth_audio_condition_dropout_probability,
        )

    return {
        TRANSCRIPTION_TASK: transcription_batch,
        SYNTHESIS_TASK: synthesis_batch,
    }


def _assert_paired_datasets(dataset_name: str, datasets: list):
    for dataset in datasets:
        preamble = dataset.preamble
        assert preamble.get("num_audio_only", 0) == 0, (
            f"{dataset_name}: training requires paired audio+midi, "
            "found audio-only entries"
        )
        assert preamble.get("num_midi_only", 0) == 0, (
            f"{dataset_name}: training requires paired audio+midi, "
            "found midi-only entries"
        )


def resolve_active_tasks(
    transcribe_train_index_paths: list[str],
    transcribe_val_index_paths: list[str],
    synth_train_index_paths: list[str],
    synth_val_index_paths: list[str],
    train_task_weights: tuple[float, float] | None = None,
) -> frozenset[TaskName]:
    path_pairs = {
        TRANSCRIPTION_TASK: (
            transcribe_train_index_paths,
            transcribe_val_index_paths,
        ),
        SYNTHESIS_TASK: (synth_train_index_paths, synth_val_index_paths),
    }
    for task, (train_paths, val_paths) in path_pairs.items():
        if bool(train_paths) != bool(val_paths):
            raise ValueError(
                f"{task.capitalize()} train and validation indexes must be "
                "provided together"
            )

    active_tasks = frozenset(
        cast(TaskName, task)
        for task, (train_paths, _val_paths) in path_pairs.items()
        if train_paths
    )
    if not active_tasks:
        raise ValueError(
            "At least one task must have train and validation data"
        )
    if train_task_weights is not None and len(active_tasks) != 2:
        raise ValueError("train_task_weights requires both tasks to be active")
    return active_tasks


def _build_train_sampler(
    datasets: list[TaskDataset],
    task_weights: tuple[float, float] | None,
) -> WeightedRandomSampler | None:
    if task_weights is None:
        return None

    transcription_weight, synthesis_weight = task_weights
    weights_by_task = {
        TRANSCRIPTION_TASK: transcription_weight,
        SYNTHESIS_TASK: synthesis_weight,
    }
    if any(
        not math.isfinite(weight) or weight <= 0
        for weight in weights_by_task.values()
    ):
        raise ValueError(
            "train_task_weights must contain two finite positive values"
        )

    sizes_by_task = {
        task: sum(len(dataset) for dataset in datasets if dataset.task == task)
        for task in weights_by_task
    }
    if any(size == 0 for size in sizes_by_task.values()):
        raise ValueError(
            "Cannot apply train_task_weights to an empty task dataset"
        )

    sample_weights = torch.cat(
        [
            torch.full(
                (len(dataset),),
                weights_by_task[dataset.task] / sizes_by_task[dataset.task],
                dtype=torch.double,
            )
            for dataset in datasets
        ]
    )
    return WeightedRandomSampler(
        cast(Any, sample_weights),
        num_samples=len(sample_weights),
        replacement=True,
    )


def get_dataloaders(
    transcribe_train_index_paths: list[str],
    transcribe_val_index_paths: list[str],
    synth_train_index_paths: list[str],
    synth_val_index_paths: list[str],
    batch_size: int,
    num_workers: int,
    aug_prob: float = 0.0,
    pitch_shift_range: int | None = None,
    max_offset_ms: float | None = None,
    train_task_weights: tuple[float, float] | None = None,
    transcription_input_kind: TranscriptionInputKind = "waveform",
    codec_checkpoint_path: str | None = None,
    raw_note_offsets: bool = False,
):
    resolve_active_tasks(
        transcribe_train_index_paths,
        transcribe_val_index_paths,
        synth_train_index_paths,
        synth_val_index_paths,
        train_task_weights,
    )
    use_codec_tokens = transcription_input_kind == "codec_tokens"
    if transcribe_train_index_paths and use_codec_tokens and aug_prob > 0.0:
        raise ValueError(
            "Waveform augmentation is unavailable for cached codec tokens"
        )
    transcription_sample_rate = (
        CODEC_SAMPLE_RATE if use_codec_tokens else TRANSCRIPTION_SAMPLE_RATE
    )
    transcribe_train_datasets = [
        TrainingDataset.from_prebuilt_index(
            index_path=index_path,
            sample_rate=transcription_sample_rate,
            return_wav=not use_codec_tokens,
            return_codec_tokens=use_codec_tokens,
            require_codec_cache_match=use_codec_tokens,
            codec_checkpoint_path=(
                codec_checkpoint_path if use_codec_tokens else None
            ),
            pitch_shift_range=pitch_shift_range,
            max_offset_ms=max_offset_ms,
            raw_note_offsets=raw_note_offsets,
        )
        for index_path in transcribe_train_index_paths
    ]
    transcribe_val_datasets = [
        TrainingDataset.from_prebuilt_index(
            index_path=index_path,
            sample_rate=transcription_sample_rate,
            return_wav=not use_codec_tokens,
            return_codec_tokens=use_codec_tokens,
            require_codec_cache_match=use_codec_tokens,
            codec_checkpoint_path=(
                codec_checkpoint_path if use_codec_tokens else None
            ),
            pitch_shift_range=0,
            max_offset_ms=0,
            raw_note_offsets=raw_note_offsets,
        )
        for index_path in transcribe_val_index_paths
    ]
    if raw_note_offsets:
        for split, datasets in (
            ("training", transcribe_train_datasets),
            ("validation", transcribe_val_datasets),
        ):
            if not any(dataset.has_raw_note_offsets() for dataset in datasets):
                raise ValueError(
                    f"--raw-note-offsets requires a transcription {split} "
                    "index with paired clips marked with --raw-note-offsets-source"
                )

    synth_train_datasets = [
        TrainingDataset.from_prebuilt_index(
            index_path=index_path,
            sample_rate=CODEC_SAMPLE_RATE,
            require_codec_cache_match=True,
            codec_checkpoint_path=codec_checkpoint_path,
            return_audio_condition=True,
            audio_condition_len_ms=SYNTH_AUDIO_CONDITION_LEN_MS,
        )
        for index_path in synth_train_index_paths
    ]
    synth_val_datasets = [
        TrainingDataset.from_prebuilt_index(
            index_path=index_path,
            sample_rate=CODEC_SAMPLE_RATE,
            require_codec_cache_match=True,
            codec_checkpoint_path=codec_checkpoint_path,
            return_audio_condition=True,
            audio_condition_len_ms=SYNTH_AUDIO_CONDITION_LEN_MS,
        )
        for index_path in synth_val_index_paths
    ]

    dataset_groups = {
        "transcription train": transcribe_train_datasets,
        "transcription val": transcribe_val_datasets,
        "synthesis train": synth_train_datasets,
        "synthesis val": synth_val_datasets,
    }
    for dataset_name, datasets in dataset_groups.items():
        _assert_paired_datasets(dataset_name, datasets)

    clip_lengths = {
        dataset.clip_len_ms
        for datasets in dataset_groups.values()
        for dataset in datasets
    }
    if len(clip_lengths) != 1:
        raise ValueError(
            f"All indexes must use one clip length: {clip_lengths}"
        )

    train_datasets = [
        *[
            TaskDataset(dataset, TRANSCRIPTION_TASK)
            for dataset in transcribe_train_datasets
        ],
        *[
            TaskDataset(dataset, SYNTHESIS_TASK)
            for dataset in synth_train_datasets
        ],
    ]
    val_datasets = [
        *[
            TaskDataset(dataset, TRANSCRIPTION_TASK)
            for dataset in transcribe_val_datasets
        ],
        *[
            TaskDataset(dataset, SYNTHESIS_TASK)
            for dataset in synth_val_datasets
        ],
    ]

    train_collate_fn = functools.partial(
        collate_combined_batch,
        transcription_input_kind=transcription_input_kind,
        transcribe_aug_prob=aug_prob,
        synth_audio_condition_dropout_probability=SYNTH_AUDIO_CONDITION_DROPOUT_PROBABILITY,
    )
    val_collate_fn = functools.partial(
        collate_combined_batch,
        transcription_input_kind=transcription_input_kind,
        synth_audio_condition_dropout_probability=0.0,
    )
    train_dataset = ConcatDataset(train_datasets)
    train_sampler = _build_train_sampler(train_datasets, train_task_weights)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        collate_fn=train_collate_fn,
        in_order=False,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        ConcatDataset(val_datasets),
        batch_size=batch_size,
        num_workers=num_workers,
        collate_fn=val_collate_fn,
        in_order=False,
        shuffle=False,
        pin_memory=True,
        drop_last=True,
    )

    return train_loader, val_loader, dataset_groups


def _apply_audio_augmentation(
    batch: dict, audio_transform: AudioTransform | None
):
    transcription_batch = batch[TRANSCRIPTION_TASK]
    if transcription_batch is None:
        return batch

    audio_inputs, midi_ids, do_audio_aug = transcription_batch
    if not do_audio_aug:
        return batch
    if audio_transform is None:
        raise RuntimeError("Audio augmentation transform was not initialized")

    batch = dict(batch)
    batch[TRANSCRIPTION_TASK] = (
        audio_transform.forward_cuda(audio_inputs),
        midi_ids,
        do_audio_aug,
    )
    return batch


def _reduce_output(accelerator: accelerate.Accelerator, output: dict):
    loss_sums = torch.stack(
        [
            output["loss_sum"].detach(),
            output["transcription_loss_sum"],
            output["synthesis_loss_sum"],
        ]
    )
    counts = torch.stack(
        [
            output["token_count"],
            output["transcription_token_count"],
            output["synthesis_token_count"],
            output["transcription_sample_count"],
            output["synthesis_sample_count"],
        ]
    )

    loss_sums = accelerator.reduce(loss_sums, reduction="sum")
    counts = accelerator.reduce(counts, reduction="sum")
    return loss_sums, counts


def _mean_or_nan(loss_sum: float, token_count: int) -> float:
    if token_count == 0:
        return float("nan")
    return loss_sum / token_count


def _new_epoch_stats():
    return {
        "loss_sum": 0.0,
        "transcription_loss_sum": 0.0,
        "synthesis_loss_sum": 0.0,
        "token_count": 0,
        "transcription_token_count": 0,
        "synthesis_token_count": 0,
        "transcription_sample_count": 0,
        "synthesis_sample_count": 0,
    }


def _update_epoch_stats(stats: dict, loss_sums, counts):
    stats["loss_sum"] += loss_sums[0].item()
    stats["transcription_loss_sum"] += loss_sums[1].item()
    stats["synthesis_loss_sum"] += loss_sums[2].item()
    stats["token_count"] += counts[0].item()
    stats["transcription_token_count"] += counts[1].item()
    stats["synthesis_token_count"] += counts[2].item()
    stats["transcription_sample_count"] += counts[3].item()
    stats["synthesis_sample_count"] += counts[4].item()


def _summarize_epoch(stats: dict):
    return {
        "loss": _mean_or_nan(stats["loss_sum"], stats["token_count"]),
        "transcription_loss": _mean_or_nan(
            stats["transcription_loss_sum"],
            stats["transcription_token_count"],
        ),
        "synthesis_loss": _mean_or_nan(
            stats["synthesis_loss_sum"],
            stats["synthesis_token_count"],
        ),
        "transcription_tokens": stats["transcription_token_count"],
        "synthesis_tokens": stats["synthesis_token_count"],
        "transcription_samples": stats["transcription_sample_count"],
        "synthesis_samples": stats["synthesis_sample_count"],
    }


def _train(
    num_epochs: int,
    accelerator: accelerate.Accelerator,
    model: TrainingObjectiveModel,
    active_tasks: frozenset[TaskName],
    audio_transform: AudioTransform | None,
    train_dataloader: DataLoader,
    val_dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    project_dir: str | None = None,
    steps_per_checkpoint: int | None = None,
    start_epoch: int = 0,
    best_validation: BestValidationState | None = None,
    note_offsets: str | None = None,
):
    LOSS_WINDOW = 50
    logger = get_logger(__name__)

    logger.info(
        f"{sum(p.numel() for p in model.parameters() if p.requires_grad):,} trainable params"
    )

    def make_checkpoint(
        _epoch: int, _step: int, checkpoint_name: str | None = None
    ):
        checkpoint_dir = os.path.join(
            project_dir,
            "checkpoints",
            checkpoint_name or f"epoch{_epoch}_step{_step}",
        )  # ty: ignore
        if accelerator.is_main_process:
            logger.info(f"Saving checkpoint - {checkpoint_dir}")
        accelerator.wait_for_everyone()
        accelerator.save_state(checkpoint_dir)
        if accelerator.is_main_process and note_offsets is not None:
            config_path = Path(checkpoint_dir) / "model.transcription.json"
            config_path.write_text(
                json.dumps({"note_offsets": note_offsets}, indent=2) + "\n"
            )
        accelerator.wait_for_everyone()

    def train_epoch(dataloader: DataLoader, epoch: int):
        model.train()
        loss_history = deque(maxlen=LOSS_WINDOW)
        epoch_stats = _new_epoch_stats()

        pbar: Any
        if accelerator.is_main_process:
            pbar = tqdm(
                dataloader,
                total=len(dataloader),
                leave=False,
                desc=f"Train E{epoch}",
            )
        else:
            pbar = dataloader

        for step, batch in enumerate(pbar, start=1):
            batch = _apply_audio_augmentation(batch, audio_transform)
            output = model(batch)
            loss_sums, counts = _reduce_output(accelerator, output)
            global_token_count = counts[0]
            assert global_token_count > 0

            loss = (
                output["loss_sum"]
                * accelerator.num_processes
                / global_token_count
            )
            accelerator.backward(loss)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            _update_epoch_stats(epoch_stats, loss_sums, counts)
            gathered_loss = (loss_sums[0] / global_token_count).item()

            if accelerator.is_main_process:
                loss_history.append(gathered_loss)
                avg_loss = sum(loss_history) / len(loss_history)
                lr = optimizer.param_groups[-1]["lr"]
                cast(Any, pbar).set_postfix(
                    {"loss": f"{avg_loss:.4f}", "lr": f"{lr:.2e}"}
                )

                log_data = {"loss": gathered_loss, "lr": lr}
                task_positions = {
                    TRANSCRIPTION_TASK: (1, 3),
                    SYNTHESIS_TASK: (2, 4),
                }
                for task in active_tasks:
                    loss_index, sample_index = task_positions[task]
                    task_count = counts[loss_index]
                    log_data[f"{task}_tokens"] = task_count.item()
                    log_data[f"{task}_samples"] = counts[sample_index].item()
                    if task_count.item() > 0:
                        log_data[f"{task}_loss"] = (
                            loss_sums[loss_index] / task_count
                        ).item()
                accelerator.log(
                    log_data,
                    step=step + epoch * len(dataloader),
                )

            if steps_per_checkpoint and step % steps_per_checkpoint == 0:
                make_checkpoint(epoch, step)

        return _summarize_epoch(epoch_stats)

    @torch.no_grad()
    def val_epoch(dataloader: DataLoader, epoch: int):
        model.eval()
        epoch_stats = _new_epoch_stats()

        if accelerator.is_main_process:
            pbar = tqdm(
                dataloader,
                total=len(dataloader),
                leave=False,
                desc=f"Val E{epoch}",
            )
        else:
            pbar = dataloader

        for batch in pbar:
            output = model(batch)
            loss_sums, counts = _reduce_output(accelerator, output)
            _update_epoch_stats(epoch_stats, loss_sums, counts)

        if epoch_stats["token_count"] == 0:
            raise RuntimeError(
                "Validation dataloader produced no target tokens"
            )

        return _summarize_epoch(epoch_stats)

    if best_validation is None:
        best_validation = BestValidationState()

    accelerator.wait_for_everyone()
    for epoch in range(start_epoch, num_epochs):
        train_stats = train_epoch(train_dataloader, epoch)
        val_stats = val_epoch(val_dataloader, epoch)

        summary = [
            f"train_loss={train_stats['loss']:.4f}",
            f"val_loss={val_stats['loss']:.4f}",
        ]
        epoch_log = {
            "epoch": epoch,
            "train_loss": train_stats["loss"],
            "val_loss": val_stats["loss"],
        }
        is_best = (
            math.isfinite(val_stats["loss"])
            and val_stats["loss"] < best_validation.loss
        )
        if is_best:
            best_validation.loss = val_stats["loss"]
            best_validation.epoch = epoch + 1
        epoch_log["best_val_loss"] = best_validation.loss
        for task in sorted(active_tasks):
            train_key = f"train_{task}_loss"
            val_key = f"val_{task}_loss"
            epoch_log[train_key] = train_stats[f"{task}_loss"]
            epoch_log[val_key] = val_stats[f"{task}_loss"]
            summary.extend(
                [
                    f"{train_key}={epoch_log[train_key]:.4f}",
                    f"{val_key}={epoch_log[val_key]:.4f}",
                ]
            )
        logger.info(f"Epoch {epoch}: {', '.join(summary)}")
        end_step = (epoch + 1) * len(train_dataloader)
        accelerator.log(epoch_log, step=end_step)

        if is_best:
            logger.info(
                f"New best validation loss: {best_validation.loss:.4f} "
                f"at epoch {best_validation.epoch}"
            )
            make_checkpoint(epoch + 1, 0, checkpoint_name="best")
        if math.isfinite(train_stats["loss"]) and math.isfinite(
            val_stats["loss"]
        ):
            make_checkpoint(epoch + 1, 0, checkpoint_name="last")
        if (epoch + 1) % 25 == 0:
            make_checkpoint(epoch + 1, 0)


def train(
    model_config_path: str,
    transcribe_train_index_paths: list[str],
    transcribe_val_index_paths: list[str],
    synth_train_index_paths: list[str],
    synth_val_index_paths: list[str],
    batch_size: int,
    num_epochs: int,
    num_workers: int,
    project_dir: str | None,
    steps_per_checkpoint: int | None,
    lr: float = LR,
    aug_prob: float = 0.0,
    pitch_shift_range: int | None = None,
    max_offset_ms: float | None = None,
    checkpoint_path: str | None = None,
    checkpoint_include_prefix: str | None = None,
    checkpoint_strip_prefix: str | None = None,
    checkpoint_key_prefix: str | None = None,
    resume_from_checkpoint: str | None = None,
    freeze_encoder: bool = False,
    train_task_weights: tuple[float, float] | None = None,
    codec_checkpoint_path: str | None = None,
    raw_note_offsets: bool = False,
):
    if not math.isfinite(lr) or lr <= 0:
        raise ValueError("--lr must be a finite positive value")
    if checkpoint_path is not None and resume_from_checkpoint is not None:
        raise ValueError(
            "--checkpoint_path initializes model weights; "
            "--resume_from_checkpoint restores full training state. "
            "Use only one."
        )
    active_tasks = resolve_active_tasks(
        transcribe_train_index_paths,
        transcribe_val_index_paths,
        synth_train_index_paths,
        synth_val_index_paths,
        train_task_weights,
    )
    use_transcription = TRANSCRIPTION_TASK in active_tasks
    use_synthesis = SYNTHESIS_TASK in active_tasks
    if not use_transcription and (
        aug_prob > 0.0
        or pitch_shift_range is not None
        or max_offset_ms is not None
        or freeze_encoder
        or raw_note_offsets
    ):
        raise ValueError(
            "Transcription augmentation and encoder options require "
            "transcription datasets"
        )

    note_offsets = None
    if use_transcription:
        note_offsets = "raw" if raw_note_offsets else "pedal-extended"

    accelerator = accelerate.Accelerator(
        project_dir=project_dir,
        log_with="wandb",
        kwargs_handlers=[
            accelerate.DistributedDataParallelKwargs(
                find_unused_parameters=True
            )
        ],
    )
    best_validation = BestValidationState()
    accelerator.register_for_checkpointing(best_validation)

    if accelerator.is_main_process:
        project_dir = setup_project_dir(project_dir)
        logger = setup_logger(project_dir)
    else:
        logger = get_logger(__name__)

    project_dir_list = [project_dir]
    accelerate.utils.broadcast_object_list(project_dir_list)
    project_dir = project_dir_list[0]
    assert project_dir is not None

    logger.info(f"Project directory: {project_dir}")
    logger.info(
        f"Training config: epochs={num_epochs}, batch_size={batch_size}, "
        f"num_workers={num_workers}, lr={lr}, tasks={sorted(active_tasks)}"
    )

    model_config = ModelConfig.from_json(model_config_path)
    tokenizer = TranscriptionTokenizer(TOKENIZER_CONFIG_PATH)
    tokenizer.assert_vocab_size(model_config.midi_vocab_size)

    assert model_config.max_seq_len == MAX_SEQ_LEN
    assert model_config.codec_byte_vocab_size == 258
    encoder_config = model_config.transcription_encoder
    encoder_arch = encoder_config.arch
    if use_transcription and encoder_config.feature_backend == "none":
        raise ValueError("Transcription training requires an input backend")
    if use_transcription and encoder_arch in {"transformer", "conformer"}:
        assert model_config.transcription_encoder.config is not None
        assert (
            model_config.transcription_encoder.config.ctx
            == TRANSCRIPTION_AUDIO_SEQ_LEN
        )
    elif use_transcription and freeze_encoder:
        raise ValueError(
            "--freeze_encoder is only supported when "
            "transcription_encoder.arch is transformer or conformer"
        )

    logger.info(f"Loaded model_config: {model_config_path}")
    logger.info(
        "Transcription audio sample rate: "
        f"{TRANSCRIPTION_SAMPLE_RATE} Hz; codec/cache sample rate: "
        f"{CODEC_SAMPLE_RATE} Hz"
    )

    model = TrainingObjectiveModel(model_config=model_config)
    if checkpoint_path is not None:
        state_dict = remove_compile_prefix(load_file(filename=checkpoint_path))
        load_state_dict_with_fallback(
            module=model,
            state_dict=state_dict,
            logger=logger,
            checkpoint_path=checkpoint_path,
            checkpoint_include_prefix=checkpoint_include_prefix,
            checkpoint_strip_prefix=checkpoint_strip_prefix,
            checkpoint_key_prefix=checkpoint_key_prefix,
            allowed_shape_mismatches=(
                "transcription_encoder.conv1.weight",
                "transcription_encoder.encoder.conv1.weight",
                "transcription_encoder.encoder.positional_embedding",
            ),
        )

    if freeze_encoder:
        transcription_encoder = model.transcription_encoder
        assert transcription_encoder is not None
        encoder = getattr(transcription_encoder, "encoder")
        assert isinstance(encoder, nn.Module)
        for param in encoder.parameters():
            param.requires_grad = False
        logger.info("Froze audio encoder parameters")

    audio_transform = None
    if use_transcription and aug_prob > 0.0:
        audio_transform = AudioTransform(
            sample_rate=TRANSCRIPTION_SAMPLE_RATE
        ).to(accelerator.device)
        audio_transform.eval()

    train_dataloader, val_dataloader, dataset_groups = get_dataloaders(
        transcribe_train_index_paths=transcribe_train_index_paths,
        transcribe_val_index_paths=transcribe_val_index_paths,
        synth_train_index_paths=synth_train_index_paths,
        synth_val_index_paths=synth_val_index_paths,
        batch_size=batch_size,
        num_workers=num_workers,
        aug_prob=aug_prob,
        pitch_shift_range=pitch_shift_range,
        max_offset_ms=max_offset_ms,
        train_task_weights=train_task_weights,
        codec_checkpoint_path=codec_checkpoint_path,
        raw_note_offsets=raw_note_offsets,
        transcription_input_kind=(
            "codec_tokens"
            if encoder_config.feature_backend == "codec_tokens"
            else "waveform"
        ),
    )

    for datasets in dataset_groups.values():
        for dataset in datasets:
            assert (
                len(dataset.midi_tokenizer.vocab)
                == model_config.midi_vocab_size
            )

    dataset_sizes = {
        name: sum(len(dataset) for dataset in datasets)
        for name, datasets in dataset_groups.items()
    }
    synth_train_datasets = dataset_groups["synthesis train"]
    if use_transcription:
        logger.info(
            "Loaded transcription indexes: "
            f"train={transcribe_train_index_paths}, "
            f"val={transcribe_val_index_paths}"
        )
    if use_synthesis:
        logger.info(
            "Loaded synthesis indexes: "
            f"train={synth_train_index_paths}, val={synth_val_index_paths}"
        )
    logger.info(f"Dataset sizes: {dataset_sizes}")
    if len(active_tasks) == 1:
        logger.info(f"Training task: {next(iter(active_tasks))}")
    elif train_task_weights is None:
        logger.info("Training task sampling: proportional to dataset sizes")
    else:
        transcription_weight, synthesis_weight = train_task_weights
        total_weight = transcription_weight + synthesis_weight
        logger.info(
            "Training task sampling weights: "
            f"transcription={transcription_weight}, "
            f"synthesis={synthesis_weight} "
            f"(expected proportions "
            f"{transcription_weight / total_weight:.2%}/"
            f"{synthesis_weight / total_weight:.2%})"
        )
    if use_transcription:
        logger.info(
            "Transcription augmentation: "
            f"aug_prob={aug_prob}, pitch_shift_range={pitch_shift_range}, "
            f"max_offset_ms={max_offset_ms}"
        )
    if use_synthesis:
        logger.info(
            "Synthesis cache augmentation: "
            f"pitch_shift_ranges="
            f"{[d.pitch_shift_range for d in synth_train_datasets]}, "
            f"max_offsets_ms={[d.max_offset_ms for d in synth_train_datasets]}"
        )
    if use_synthesis:
        logger.info(
            "Synthesis loss averages eight byte CEs per codec frame; training "
            "averages over all MIDI and codec target positions"
        )

    accelerator.init_trackers(
        project_name="pianopoet-train",
        config={
            "active_tasks": sorted(active_tasks),
            "batch_size": batch_size,
            "num_epochs": num_epochs,
            "lr": lr,
            "warmup_steps": WARMUP_STEPS,
            "end_ratio": END_RATIO,
            "weight_decay": WEIGHT_DECAY,
            "aug_prob": aug_prob,
            "pitch_shift_range": pitch_shift_range,
            "max_offset_ms": max_offset_ms,
            "note_offsets": note_offsets,
            "audio_condition_len_ms": SYNTH_AUDIO_CONDITION_LEN_MS,
            "audio_condition_dropout_probability": SYNTH_AUDIO_CONDITION_DROPOUT_PROBABILITY,
            "d_model": model_config.d_model,
            "n_heads": model_config.n_heads,
            "n_kv_heads": model_config.n_kv_heads,
            "n_layers": model_config.n_layers,
            "ff_mult": model_config.ff_mult,
            "midi_vocab_size": model_config.midi_vocab_size,
            "transcription_encoder": asdict(model_config.transcription_encoder),
            "codec_head": asdict(model_config.codec_head),
            "max_seq_len": MAX_SEQ_LEN,
            "dataset_sizes": dataset_sizes,
            "transcribe_train_index_paths": transcribe_train_index_paths,
            "transcribe_val_index_paths": transcribe_val_index_paths,
            "synth_train_index_paths": synth_train_index_paths,
            "synth_val_index_paths": synth_val_index_paths,
            "checkpoint_path": checkpoint_path,
            "checkpoint_include_prefix": checkpoint_include_prefix,
            "checkpoint_strip_prefix": checkpoint_strip_prefix,
            "checkpoint_key_prefix": checkpoint_key_prefix,
            "resume_from_checkpoint": resume_from_checkpoint,
            "freeze_encoder": freeze_encoder,
            "train_task_weights": train_task_weights,
            "model_config_path": model_config_path,
        },
        init_kwargs={
            "wandb": {
                "name": os.environ.get("WANDB_NAME", "train-run"),
                "tags": sorted(active_tasks),
            }
        },
    )

    # AcceleratedScheduler advances from the unsharded loader step count.
    scheduler_steps_per_epoch = len(train_dataloader)
    optimizer, scheduler = get_optim(
        model=model,
        num_epochs=num_epochs,
        steps_per_epoch=scheduler_steps_per_epoch,
        lr=lr,
    )

    (
        train_dataloader,
        val_dataloader,
        model,
        optimizer,
        scheduler,
    ) = accelerator.prepare(
        train_dataloader,
        val_dataloader,
        model,
        optimizer,
        scheduler,
    )

    start_epoch = 0
    if resume_from_checkpoint is not None:
        logger.info(
            f"Loading full Accelerate checkpoint from {resume_from_checkpoint}"
        )
        accelerator.load_state(resume_from_checkpoint)
        start_epoch = (
            scheduler.state_dict()["last_epoch"] // scheduler_steps_per_epoch
        )
        logger.info(f"Resuming training from epoch {start_epoch}")

    _train(
        num_epochs=num_epochs,
        accelerator=accelerator,
        model=model,
        active_tasks=active_tasks,
        audio_transform=audio_transform,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        optimizer=optimizer,
        scheduler=scheduler,
        project_dir=project_dir,
        steps_per_checkpoint=steps_per_checkpoint,
        start_epoch=start_epoch,
        best_validation=best_validation,
        note_offsets=note_offsets,
    )
    accelerator.end_training()


def parse_args():
    parser = argparse.ArgumentParser(description="Train the audio model")
    parser.add_argument("--model_config_path", type=str, required=True)
    parser.add_argument(
        "--transcribe_train_index_path", type=str, nargs="+", default=[]
    )
    parser.add_argument(
        "--transcribe_val_index_path", type=str, nargs="+", default=[]
    )
    parser.add_argument(
        "--synth_train_index_path", type=str, nargs="+", default=[]
    )
    parser.add_argument(
        "--synth_val_index_path", type=str, nargs="+", default=[]
    )
    parser.add_argument("--checkpoint_path", type=str, required=False)
    parser.add_argument("--checkpoint_include_prefix", type=str, required=False)
    parser.add_argument("--checkpoint_strip_prefix", type=str, required=False)
    parser.add_argument("--checkpoint_key_prefix", type=str, required=False)
    parser.add_argument("--resume_from_checkpoint", type=str, required=False)
    parser.add_argument("--codec_checkpoint_path", type=str, required=False)
    parser.add_argument(
        "--raw-note-offsets",
        action="store_true",
        help="Train on key-release times for eligible transcription clips",
    )
    parser.add_argument("--freeze_encoder", action="store_true")
    parser.add_argument("--batch_size", type=int, required=True)
    parser.add_argument("--num_epochs", type=int, required=True)
    parser.add_argument("--steps_per_checkpoint", type=int, default=None)
    parser.add_argument("--num_workers", type=int, default=1)
    parser.add_argument("--project_dir", type=str, default=None)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--aug_prob", type=float, default=0.0)
    parser.add_argument("--pitch_shift_range", type=int, default=None)
    parser.add_argument("--max_offset_ms", type=float, default=None)
    parser.add_argument(
        "--train_task_weights",
        type=float,
        nargs=2,
        metavar=("TRANSCRIPTION", "SYNTHESIS"),
        default=None,
        help=(
            "Relative aggregate sampling weights for transcription and "
            "synthesis training examples (for example, '1 4' gives expected "
            "proportions of 20%% transcription and 80%% synthesis). If "
            "omitted, sample in proportion to dataset sizes."
        ),
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(
        model_config_path=args.model_config_path,
        transcribe_train_index_paths=args.transcribe_train_index_path,
        transcribe_val_index_paths=args.transcribe_val_index_path,
        synth_train_index_paths=args.synth_train_index_path,
        synth_val_index_paths=args.synth_val_index_path,
        batch_size=args.batch_size,
        num_epochs=args.num_epochs,
        num_workers=args.num_workers,
        project_dir=args.project_dir,
        steps_per_checkpoint=args.steps_per_checkpoint,
        lr=args.lr,
        aug_prob=args.aug_prob,
        pitch_shift_range=args.pitch_shift_range,
        max_offset_ms=args.max_offset_ms,
        checkpoint_path=args.checkpoint_path,
        checkpoint_include_prefix=args.checkpoint_include_prefix,
        checkpoint_strip_prefix=args.checkpoint_strip_prefix,
        checkpoint_key_prefix=args.checkpoint_key_prefix,
        resume_from_checkpoint=args.resume_from_checkpoint,
        codec_checkpoint_path=args.codec_checkpoint_path,
        freeze_encoder=args.freeze_encoder,
        raw_note_offsets=args.raw_note_offsets,
        train_task_weights=(
            tuple(args.train_task_weights)
            if args.train_task_weights is not None
            else None
        ),
    )
