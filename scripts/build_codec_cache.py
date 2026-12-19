import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="Build the codec cache for a PianoPoet dataset index."
    )
    parser.add_argument("index_path", type=Path)
    parser.add_argument("--codec-checkpoint", required=True, type=Path)
    parser.add_argument("--pitch-shift-range", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Regenerate existing entries with the supplied codec checkpoint",
    )
    args = parser.parse_args()

    if not args.index_path.is_file():
        parser.error(f"index does not exist: {args.index_path}")
    if not args.codec_checkpoint.is_file():
        parser.error(
            f"codec checkpoint does not exist: {args.codec_checkpoint}"
        )
    if args.pitch_shift_range < 0:
        parser.error("--pitch-shift-range must be nonnegative")

    from pianopoet.audio import CODEC_SAMPLE_RATE
    from pianopoet.codec import load_codec
    from pianopoet.data import TrainingDataset, _md5_file

    checkpoint = str(args.codec_checkpoint)
    dataset = TrainingDataset.from_prebuilt_index(
        index_path=str(args.index_path.resolve()),
        sample_rate=CODEC_SAMPLE_RATE,
    )
    codec = load_codec(checkpoint, device=args.device)
    dataset.build_codec_cache(
        audio_encoder=codec,
        pitch_shift_range=args.pitch_shift_range,
        codec_md5=_md5_file(checkpoint),
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
