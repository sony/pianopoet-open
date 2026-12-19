import glob
import argparse
import numpy as np
import json
import os
import multiprocessing as mp
import subprocess
import sys
from pathlib import Path
import mido
import mir_eval

from tqdm.auto import tqdm
from pianopoet.data import (
    DEFAULT_PEDAL_BUFFER,
    DEFAULT_PEDAL_THRESHOLD,
    _get_midi_seq,
)
from ariautils.midi import MidiDict, get_duration_ms


DIAGNOSTICS_WINDOW_SECONDS = 20.0
DIAGNOSTICS_HOP_SECONDS = None


def log(*args, **kwargs):
    print(*args, file=sys.stderr, **kwargs)


def json_default(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(
        f"Object of type {type(obj).__name__} is not JSON serializable"
    )


def dumps_json(record):
    return json.dumps(record, default=json_default, indent=2)


def midi_to_intervals_and_pitches(midi_file_path):
    mid_dict = MidiDict.from_midi(midi_file_path)
    if mid_dict.note_msgs:
        mid_dict.apply_pedal_threshold(
            DEFAULT_PEDAL_THRESHOLD, DEFAULT_PEDAL_BUFFER
        )
        mid_dict.remove_redundant_pedals()
        mid_dict.resolve_pedal()

    intervals, pitches, velocities = [], [], []
    for note_msg in mid_dict.note_msgs:
        pitch = note_msg["data"]["pitch"]
        onset_s = (
            get_duration_ms(
                start_tick=0,
                end_tick=note_msg["data"]["start"],
                tempo_msgs=mid_dict.tempo_msgs,
                ticks_per_beat=mid_dict.ticks_per_beat,
            )
            * 1e-3
        )
        offset_s = min(
            get_duration_ms(
                start_tick=0,
                end_tick=note_msg["data"]["end"],
                tempo_msgs=mid_dict.tempo_msgs,
                ticks_per_beat=mid_dict.ticks_per_beat,
            )
            * 1e-3,
            onset_s + 5,
        )
        velocity = note_msg["data"]["velocity"]

        if onset_s >= offset_s:
            log("Skipping duration zero note")
            continue

        intervals.append([onset_s, offset_s])
        pitches.append(pitch)
        velocities.append(velocity)

    return (
        np.asarray(intervals, dtype=float).reshape(-1, 2),
        np.asarray(pitches, dtype=int),
        np.asarray(velocities, dtype=int),
    )


def midi_to_hz(note, shift=0):
    """
    Convert MIDI to HZ.

    Shift, if != 0, is subtracted from the MIDI note.
        Use "2" for the hFT augmented model transcriptions, else pitches won't match.
    """
    # the one used in hFT transformer
    return 440.0 * (2.0 ** (note.astype(int) - shift - 69) / 12)


def get_matched_files(est_dir: str, ref_dir: str):
    # We assume that the files have the same path relative to their directory

    res = []
    est_paths = glob.glob(os.path.join(est_dir, "**/*.mid"), recursive=True)
    if len(est_paths) == 0:
        est_paths = glob.glob(
            os.path.join(est_dir, "**/*.midi"), recursive=True
        )
    log(f"found {len(est_paths)} est files")

    for est_path in est_paths:
        est_rel_path = os.path.relpath(est_path, est_dir)
        ref_path = os.path.join(
            ref_dir, os.path.splitext(est_rel_path)[0] + ".mid"
        )
        if os.path.isfile(ref_path):
            res.append((est_path, ref_path))
        else:
            ref_path = os.path.join(
                ref_dir, os.path.splitext(est_rel_path)[0] + ".midi"
            )
            if os.path.isfile(ref_path):
                res.append((est_path, ref_path))

    log(f"found {len(res)} matched est-ref pairs")

    return res


def get_matched_files_direct(est_dir: str, ref_dir: str):
    # Match by basename, ignoring MIDI extensions and the _transcribed suffix.
    def get_filenames(paths):
        normalized_files = {}
        for path in paths:
            basename = os.path.basename(path)
            name, ext = os.path.splitext(basename)

            name = name[:-12] if name.endswith("_transcribed") else name

            if ext in [".mid", ".midi"]:
                normalized_files[name] = path
        return normalized_files

    est_files = glob.glob(os.path.join(est_dir, "**/*.*"), recursive=True)
    ref_files = glob.glob(os.path.join(ref_dir, "**/*.*"), recursive=True)

    est_file_map = get_filenames(est_files)
    ref_file_map = get_filenames(ref_files)

    matched_files = []
    for filename, ref_path in ref_file_map.items():
        if filename in est_file_map:
            matched_files.append((est_file_map[filename], ref_path))

    log(f"found {len(est_file_map)} MIDI files in estimation directory")
    log(f"found {len(ref_file_map)} MIDI files in reference directory")
    log(f"found {len(matched_files)} matched MIDI file pairs")

    return matched_files


def get_avg_scores(scores):
    totals = {}
    counts = {}
    for d in scores:
        for key, value in d.items():
            if key == "f_name":
                continue
            totals[key] = totals.get(key, 0) + value
            counts[key] = counts.get(key, 0) + 1
    averages = {f"{key}_avg": totals[key] / counts[key] for key in totals}
    return averages


def prf(p, r, f):
    return {"p": p, "r": r, "f": f}


def compact_scores(scores):
    return {
        "onset_pitch": prf(
            scores["Precision_no_offset"],
            scores["Recall_no_offset"],
            scores["F-measure_no_offset"],
        ),
        "onset_pitch_offset": prf(
            scores["Precision"],
            scores["Recall"],
            scores["F-measure"],
        ),
        "onset_pitch_offset_velocity": prf(
            scores["Precision_vel"],
            scores["Recall_vel"],
            scores["F1_vel"],
        ),
    }


def compact_average_scores(avg_scores):
    return {
        "onset_pitch": prf(
            avg_scores["Precision_no_offset_avg"],
            avg_scores["Recall_no_offset_avg"],
            avg_scores["F-measure_no_offset_avg"],
        ),
        "onset_pitch_offset": prf(
            avg_scores["Precision_avg"],
            avg_scores["Recall_avg"],
            avg_scores["F-measure_avg"],
        ),
        "onset_pitch_offset_velocity": prf(
            avg_scores["Precision_vel_avg"],
            avg_scores["Recall_vel_avg"],
            avg_scores["F1_vel_avg"],
        ),
    }


def compact_diag_scores(diag_scores):
    return {
        layer_name: prf(
            values["precision"],
            values["recall"],
            values["f1"],
        )
        for layer_name, values in diag_scores.items()
    }


def compact_interval(region):
    layers = region["layers"]
    return {
        "start": region["start"],
        "end": region["end"],
        "impact_f": {
            layer_name: values["f1_gain_if_region_errors_removed"]
            for layer_name, values in layers.items()
        },
        "local_f": {
            layer_name: values["f1"] for layer_name, values in layers.items()
        },
        "errors": {
            layer_name: {
                "fp": values["fp"],
                "fn": values["fn"],
            }
            for layer_name, values in layers.items()
        },
    }


def compact_global_interval(diag, region):
    interval = compact_interval(region)
    interval["f_name"] = diag["est_file"]
    interval["ref_file"] = diag["ref_file"]
    interval["file_scores"] = compact_diag_scores(diag["scores"])
    interval["score_drops"] = diag["score_drops"]
    return interval


def crop_midi_segment(input_path, output_path, start_s, end_s):
    clip_len_ms = int(round((end_s - start_s) * 1000))
    mid_dict = _get_midi_seq(
        file_path=str(input_path),
        resolved_path=str(input_path),
        start_ms=float(start_s * 1000),
        clip_len_ms=clip_len_ms,
    )
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    mid_dict.to_midi().save(output_path)
    return {
        "path": str(output_path),
        "notes": len(mid_dict.note_msgs),
        "start_seconds": start_s,
        "end_seconds": end_s,
    }


def tempo_events_from_mido(mid):
    events = [(0, 500000)]
    for track in mid.tracks:
        tick = 0
        for msg in track:
            tick += msg.time
            if msg.type == "set_tempo":
                events.append((tick, msg.tempo))
    return sorted(events, key=lambda x: x[0])


def seconds_to_tick_raw(mid, seconds):
    target = float(seconds)
    tempo_events = tempo_events_from_mido(mid)
    elapsed = 0.0
    last_tick = tempo_events[0][0]
    tempo = tempo_events[0][1]

    for tick, next_tempo in tempo_events[1:]:
        segment_seconds = mido.tick2second(
            tick - last_tick, mid.ticks_per_beat, tempo
        )
        if elapsed + segment_seconds >= target:
            return last_tick + int(
                round(
                    mido.second2tick(
                        target - elapsed, mid.ticks_per_beat, tempo
                    )
                )
            )
        elapsed += segment_seconds
        last_tick = tick
        tempo = next_tempo

    return last_tick + int(
        round(mido.second2tick(target - elapsed, mid.ticks_per_beat, tempo))
    )


def absolute_track_events(track):
    tick = 0
    events = []
    for msg in track:
        tick += msg.time
        events.append((tick, msg))
    return events


def raw_context_messages(events, start_tick):
    latest = {}
    for tick, msg in events:
        if tick > start_tick:
            break
        key = None
        if msg.type in {"set_tempo", "time_signature", "key_signature"}:
            key = (msg.type,)
        elif msg.type == "program_change":
            key = (msg.type, msg.channel)
        elif msg.type == "control_change":
            key = (msg.type, msg.channel, msg.control)
        if key is not None:
            latest[key] = msg
    return [msg.copy(time=0) for msg in latest.values()]


def raw_active_notes(events, start_tick):
    active = {}
    for tick, msg in events:
        if tick > start_tick:
            break
        if msg.type == "note_on" and msg.velocity > 0:
            active[(msg.channel, msg.note)] = msg.velocity
        elif msg.type == "note_off" or (
            msg.type == "note_on" and msg.velocity == 0
        ):
            active.pop((msg.channel, msg.note), None)
    return active


def crop_raw_midi_segment(input_path, output_path, start_s, end_s):
    mid = mido.MidiFile(input_path)
    start_tick = seconds_to_tick_raw(mid, start_s)
    end_tick = seconds_to_tick_raw(mid, end_s)
    segment_ticks = max(0, end_tick - start_tick)

    out = mido.MidiFile(type=mid.type)
    out.ticks_per_beat = mid.ticks_per_beat
    total_messages = 0

    for track in mid.tracks:
        events = absolute_track_events(track)
        out_events = []
        out_events.extend(
            (0, msg) for msg in raw_context_messages(events, start_tick)
        )

        active = raw_active_notes(events, start_tick)
        for (channel, note), velocity in active.items():
            out_events.append(
                (
                    0,
                    mido.Message(
                        "note_on",
                        channel=channel,
                        note=note,
                        velocity=velocity,
                        time=0,
                    ),
                )
            )

        for tick, msg in events:
            if start_tick <= tick < end_tick and msg.type != "end_of_track":
                out_events.append((tick - start_tick, msg.copy(time=0)))
                if msg.type == "note_on" and msg.velocity > 0:
                    active[(msg.channel, msg.note)] = msg.velocity
                elif msg.type == "note_off" or (
                    msg.type == "note_on" and msg.velocity == 0
                ):
                    active.pop((msg.channel, msg.note), None)

        for channel, note in active:
            out_events.append(
                (
                    segment_ticks,
                    mido.Message(
                        "note_on",
                        channel=channel,
                        note=note,
                        velocity=0,
                        time=0,
                    ),
                )
            )

        out_events.sort(key=lambda x: x[0])
        out_track = mido.MidiTrack()
        last_tick = 0
        for tick, msg in out_events:
            msg = msg.copy(time=max(0, tick - last_tick))
            out_track.append(msg)
            last_tick = tick
            total_messages += 1
        out_track.append(mido.MetaMessage("end_of_track", time=0))
        out.tracks.append(out_track)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    out.save(output_path)
    return {
        "path": str(output_path),
        "messages": total_messages,
        "start_seconds": start_s,
        "end_seconds": end_s,
        "start_tick": start_tick,
        "end_tick": end_tick,
    }


def find_audio_for_ref(ref_file, ref_dir, audio_root_dir):
    ref_path = Path(ref_file).resolve()
    ref_root = Path(ref_dir).resolve()
    audio_root = Path(audio_root_dir).resolve()
    try:
        rel = ref_path.relative_to(ref_root)
    except ValueError:
        rel = Path(ref_path.name)

    candidates = []
    for ext in (".wav", ".flac", ".mp3", ".ogg", ".m4a"):
        candidates.append(audio_root / rel.with_suffix(ext))
        candidates.append(audio_root / rel.name.replace(ref_path.suffix, ext))

    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def crop_audio_segment(input_path, output_path, start_s, end_s):
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        str(start_s),
        "-to",
        str(end_s),
        "-i",
        str(input_path),
        "-acodec",
        "pcm_s16le",
        str(output_path),
    ]
    subprocess.run(cmd, check=True)
    return {
        "path": str(output_path),
        "source": str(input_path),
        "start_seconds": start_s,
        "end_seconds": end_s,
    }


def safe_segment_name(rank, interval):
    stem = Path(interval["f_name"]).stem
    safe_stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in stem)
    return f"{rank:03d}_{int(interval['start']):06d}_{int(interval['end']):06d}_{safe_stem}"


def write_diagnostic_segments(
    segment_dir,
    intervals,
    ref_dir=None,
    audio_root_dir=None,
):
    segment_dir = Path(segment_dir)
    segment_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for rank, interval in enumerate(intervals, start=1):
        name = safe_segment_name(rank, interval)
        est_path = segment_dir / f"{name}.est.mid"
        ref_path = segment_dir / f"{name}.ref.mid"
        raw_ref_path = segment_dir / f"{name}.ref.raw.mid"
        audio_path = segment_dir / f"{name}.ref.audio.wav"
        est_info = crop_midi_segment(
            interval["f_name"],
            est_path,
            interval["start"],
            interval["end"],
        )
        ref_info = crop_midi_segment(
            interval["ref_file"],
            ref_path,
            interval["start"],
            interval["end"],
        )
        raw_ref_info = crop_raw_midi_segment(
            interval["ref_file"],
            raw_ref_path,
            interval["start"],
            interval["end"],
        )
        audio_info = None
        if audio_root_dir is not None:
            source_audio_path = find_audio_for_ref(
                interval["ref_file"], ref_dir, audio_root_dir
            )
            if source_audio_path is None:
                log(f"No reference audio found for {interval['ref_file']}")
            else:
                audio_info = crop_audio_segment(
                    source_audio_path,
                    audio_path,
                    interval["start"],
                    interval["end"],
                )
        manifest.append(
            {
                "rank": rank,
                "start": interval["start"],
                "end": interval["end"],
                "source_est_file": interval["f_name"],
                "source_ref_file": interval["ref_file"],
                "est_segment": est_info,
                "ref_segment": ref_info,
                "raw_ref_segment": raw_ref_info,
                "ref_audio_segment": audio_info,
                "impact_f": interval["impact_f"],
                "local_f": interval["local_f"],
                "errors": interval["errors"],
            }
        )

    manifest_path = segment_dir / "manifest.json"
    manifest_path.write_text(dumps_json({"segments": manifest}) + "\n")
    return str(manifest_path)


def _score_est_ref_pair(
    pair_data: tuple[
        str,
        str,
        int,
        int | None,
    ],
):
    (
        est_file,
        ref_file,
        est_shift,
        diagnostics_top_k_regions,
    ) = pair_data
    ref_intervals, ref_pitches, ref_velocities = midi_to_intervals_and_pitches(
        ref_file
    )
    est_intervals, est_pitches, est_velocities = midi_to_intervals_and_pitches(
        est_file
    )
    ref_pitches_hz = midi_to_hz(ref_pitches)
    est_pitches_hz = midi_to_hz(est_pitches, est_shift)

    scores = mir_eval.transcription.evaluate(
        ref_intervals,
        ref_pitches_hz,
        est_intervals,
        est_pitches_hz,
    )

    prec_vel, recall_vel, f1_vel, _ = (
        mir_eval.transcription_velocity.precision_recall_f1_overlap(
            ref_intervals=ref_intervals,
            ref_pitches=ref_pitches_hz,
            ref_velocities=ref_velocities,
            est_intervals=est_intervals,
            est_pitches=est_pitches_hz,
            est_velocities=est_velocities,
        )
    )

    scores["Precision_vel"] = prec_vel
    scores["Recall_vel"] = recall_vel
    scores["F1_vel"] = f1_vel
    scores["f_name"] = est_file

    diag = None
    if diagnostics_top_k_regions is not None:
        if not hasattr(mir_eval, "transcription_diagnostics"):
            raise RuntimeError(
                "mir_eval.transcription_diagnostics is not available. "
                "This option requires a mir_eval build with transcription diagnostics."
            )
        diag = mir_eval.transcription_diagnostics.diagnose(
            ref_intervals,
            ref_pitches_hz,
            est_intervals,
            est_pitches_hz,
            ref_velocities=ref_velocities,
            est_velocities=est_velocities,
            file_id=est_file,
            window_seconds=DIAGNOSTICS_WINDOW_SECONDS,
            hop_seconds=DIAGNOSTICS_HOP_SECONDS,
            top_k_regions=diagnostics_top_k_regions,
        )
        diag["ref_file"] = ref_file
        diag["est_file"] = est_file

    return {"scores": scores, "diagnostics": diag}


def evaluate_mir_eval(
    est_dir,
    ref_dir,
    output_stats_file=None,
    est_shift=0,
    num_workers: int | None = None,
    diagnostics_top_k_regions: int | None = None,
    diagnostic_segment_dir: str | None = None,
    diagnostic_audio_root_dir: str | None = None,
):
    """
    Evaluate the estimated pitches against the reference pitches using mir_eval.
    """

    est_ref_pairs = get_matched_files(est_dir, ref_dir)
    if len(est_ref_pairs) == 0:
        log("Failed to find files, trying direct search")
        est_ref_pairs = get_matched_files_direct(est_dir, ref_dir)

    if len(est_ref_pairs) == 0:
        raise ValueError("No matching reference and estimated MIDI files")

    if num_workers is None:
        num_workers = max(1, (os.cpu_count() or 1) - 1)
    num_workers = max(1, min(num_workers, len(est_ref_pairs)))

    pair_data = [
        (
            est_file,
            ref_file,
            est_shift,
            diagnostics_top_k_regions,
        )
        for est_file, ref_file in est_ref_pairs
    ]
    if num_workers == 1:
        worker_res = [_score_est_ref_pair(x) for x in tqdm(pair_data)]
    else:
        with mp.Pool(processes=num_workers) as pool:
            worker_res = list(
                tqdm(
                    pool.imap_unordered(_score_est_ref_pair, pair_data),
                    total=len(pair_data),
                )
            )

    res = [x["scores"] for x in worker_res]
    diagnostics_res = [
        x["diagnostics"] for x in worker_res if x["diagnostics"] is not None
    ]
    avg_scores = get_avg_scores(res)
    res.sort(key=lambda x: x["F-measure"])

    def write_results(f):
        output = {
            "average_scores": compact_average_scores(avg_scores),
            "file_scores": [
                {
                    "f_name": s["f_name"],
                    "scores": compact_scores(s),
                }
                for s in res
            ],
        }
        if diagnostics_top_k_regions is not None:
            intervals = []
            for diag in diagnostics_res:
                intervals.extend(
                    compact_global_interval(diag, region)
                    for region in diag["worst_regions"]
                )
            intervals.sort(
                key=lambda x: x["impact_f"]["onset_pitch_offset_velocity"],
                reverse=True,
            )
            intervals = intervals[:diagnostics_top_k_regions]
            manifest_path = None
            if diagnostic_segment_dir is not None:
                manifest_path = write_diagnostic_segments(
                    diagnostic_segment_dir,
                    intervals,
                    ref_dir=ref_dir,
                    audio_root_dir=diagnostic_audio_root_dir,
                )
            output["worst_intervals"] = {
                "top_k": diagnostics_top_k_regions,
                "window_seconds": DIAGNOSTICS_WINDOW_SECONDS,
                "segment_manifest": manifest_path,
                "intervals": intervals,
            }
        f.write(dumps_json(output))
        f.write("\n")

    if output_stats_file is not None:
        with open(output_stats_file, "w") as f:
            write_results(f)
    else:
        write_results(sys.stdout)


def evaluate_single(est_file, ref_file):
    ref_intervals, ref_pitches, ref_velocities = midi_to_intervals_and_pitches(
        ref_file
    )
    est_intervals, est_pitches, est_velocities = midi_to_intervals_and_pitches(
        est_file
    )
    ref_pitches_hz = midi_to_hz(ref_pitches)
    est_pitches_hz = midi_to_hz(est_pitches)

    return mir_eval.transcription.evaluate(
        ref_intervals,
        ref_pitches_hz,
        est_intervals,
        est_pitches_hz,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Score MIDI transcriptions")
    parser.add_argument(
        "--est-dir",
        required=True,
        help="Directory containing estimated MIDI files",
    )
    parser.add_argument(
        "--ref-dir",
        required=True,
        help="Directory containing reference MIDI files",
    )
    parser.add_argument(
        "--output-stats-file",
        default=None,
        type=str,
        help="Path to the file to save the evaluation stats",
    )
    parser.add_argument(
        "--num-workers",
        default=None,
        type=int,
        help="Number of worker processes for MIR eval (default: cpu_count - 1).",
    )
    parser.add_argument(
        "--diagnostics-top-k-regions",
        default=None,
        type=int,
        help=(
            "Also emit compact diagnostics with this many top problematic "
            f"{int(DIAGNOSTICS_WINDOW_SECONDS)}-second intervals overall. "
            "Omit for normal metrics only."
        ),
    )
    parser.add_argument(
        "--diagnostic-segment-dir",
        default=None,
        type=str,
        help=(
            "Directory to save estimated/reference MIDI crops for the selected "
            "worst diagnostic intervals. Implies --diagnostics-top-k-regions 25 "
            "if no top-k value is provided."
        ),
    )
    parser.add_argument(
        "--diagnostic-audio-root-dir",
        default=None,
        type=str,
        help=(
            "Root directory for reference audio files. When provided with "
            "--diagnostic-segment-dir, saves matching audio crops for the "
            "selected worst intervals."
        ),
    )

    args = parser.parse_args()
    diagnostics_top_k_regions = args.diagnostics_top_k_regions
    if (
        args.diagnostic_segment_dir is not None
        and diagnostics_top_k_regions is None
    ):
        diagnostics_top_k_regions = 25
    evaluate_mir_eval(
        args.est_dir,
        args.ref_dir,
        args.output_stats_file,
        num_workers=args.num_workers,
        diagnostics_top_k_regions=diagnostics_top_k_regions,
        diagnostic_segment_dir=args.diagnostic_segment_dir,
        diagnostic_audio_root_dir=args.diagnostic_audio_root_dir,
    )
