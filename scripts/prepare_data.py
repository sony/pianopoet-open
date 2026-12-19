import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="Build a PianoPoet index from a directory of audio and MIDI.",
        epilog=(
            "Audio and MIDI with the same filename stem are paired. "
            "For MAESTRO, run separately on each official split directory, "
            "for example: prepare_data.py maestro/train --raw-note-offsets-source."
        ),
    )
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument(
        "--index-path",
        type=Path,
        help="Output file inside dataset_dir (default: dataset_dir/index.data)",
    )
    parser.add_argument(
        "--raw-note-offsets-source",
        action="store_true",
        help="Mark a corpus with true key-release times and separate pedal events",
    )
    parser.add_argument("--clip-len-ms", type=int, default=15000)
    parser.add_argument("--clip-stride-ms", type=int, default=10000)
    parser.add_argument("--max-offset-ms", type=float, default=5000)
    parser.add_argument("--num-workers", type=int, default=8)
    args = parser.parse_args()

    dataset = args.dataset_dir.resolve()
    index = (
        args.index_path.resolve() if args.index_path else dataset / "index.data"
    )
    if not dataset.is_dir():
        parser.error(f"dataset directory does not exist: {dataset}")
    if index.parent != dataset:
        parser.error("--index-path must be inside dataset_dir")
    if index.exists():
        parser.error(f"index already exists: {index}")
    if min(args.clip_len_ms, args.clip_stride_ms, args.num_workers) < 1:
        parser.error(
            "clip length, clip stride, and worker count must be positive"
        )
    if args.max_offset_ms < 0:
        parser.error("--max-offset-ms must be nonnegative")

    from pianopoet.data import ORDER_AUDIO_FIRST, TrainingDataset

    TrainingDataset.build_index_to_file(
        root_dir=str(dataset),
        save_path=str(index),
        clip_len_ms=args.clip_len_ms,
        clip_stride_ms=args.clip_stride_ms,
        max_offset_ms=args.max_offset_ms,
        default_order_policy=ORDER_AUDIO_FIRST,
        raw_note_offsets_source=args.raw_note_offsets_source,
        num_workers=args.num_workers,
    )


if __name__ == "__main__":
    main()
