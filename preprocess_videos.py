#!/usr/bin/env python3

import argparse
import csv
import glob
import os
import shutil
import subprocess
import sys
import tempfile


LABEL_TYPES = ("arousal", "valence", "topic")
PARTITION_CODE = {"train": 2, "devel": 3, "test": 1}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Download video audio, transcribe with WhisperX, "
                    "and produce MUSE-compatible output files."
    )
    parser.add_argument("inputs", nargs="+",
                        help="YouTube URL(s) or local video/audio file path(s) to process.")
    parser.add_argument("--model", default="medium",
                        help="WhisperX model size (default: medium).")
    parser.add_argument("--language", default="en",
                        help="Transcription language code (default: en).")
    parser.add_argument("--batch_size", type=int, default=16,
                        help="WhisperX batch size (default: 16).")
    parser.add_argument("--partition", default="train",
                        choices=["train", "devel", "test"],
                        help="Dataset partition for all videos in this run (default: train).")
    parser.add_argument("--start_id", type=int, default=10000,
                        help="Starting sample ID (default: 10000) to avoid MUSE collisions.")
    parser.add_argument("--output_dir", default="data/processed_tasks/youtube",
                        help="Output directory (default: data/processed_tasks/youtube).")
    parser.add_argument("--keep_audio", action="store_true",
                        help="Keep downloaded audio files after processing.")
    parser.add_argument("--partition_csv",
                        default="data/processed_tasks/metadata/partition.csv",
                        help="Path to partition.csv to append sample IDs to "
                             "(default: data/processed_tasks/metadata/partition.csv).")
    return parser.parse_args()


def detect_device_and_compute():
    try:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        device = "cpu"
    compute_type = "float16" if device == "cuda" else "int8"
    print(f"device={device}, compute_type={compute_type}")
    return device, compute_type


def get_next_sample_id(output_dir, start_id):
    pattern = os.path.join(output_dir, "label_segments", "arousal", "*.csv")
    ids = []
    for path in glob.glob(pattern):
        stem = os.path.basename(path).split(".")[0]
        try:
            sid = int(stem)
            if sid >= start_id:
                ids.append(sid)
        except ValueError:
            pass
    return max(ids) + 1 if ids else start_id


def sample_id_already_exists(sample_id, output_dir):
    for lt in LABEL_TYPES:
        if not os.path.isfile(os.path.join(output_dir, "label_segments", lt, f"{sample_id}.csv")):
            return False
    trans_dir = os.path.join(output_dir, "transcription_segments", str(sample_id))
    if not os.path.isdir(trans_dir):
        return False
    return any(f.endswith(".csv") for f in os.listdir(trans_dir))


def prepare_audio(input_str, tmp_dir):
    if os.path.exists(input_str):
        print(f"[input] local file: {input_str}")
        return input_str  # whisperx.load_audio uses ffmpeg internally
    return download_audio(input_str, tmp_dir)


def download_audio(url, tmp_dir):
    cmd = [
        "yt-dlp",
        "--format", "bestaudio",
        "--no-playlist",
        "--output", os.path.join(tmp_dir, "%(id)s.%(ext)s"),
        url,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"[download] yt-dlp failed for {url}\n{result.stderr}")
        return None
    files = glob.glob(os.path.join(tmp_dir, "*"))
    if not files:
        print(f"[download] no file found after download for {url}")
        return None
    return files[0]


def transcribe_audio(audio_path, model, device, language, batch_size, align_cache):
    try:
        import whisperx
        print(f"transcribing {os.path.basename(audio_path)}...")
        audio = whisperx.load_audio(audio_path)
        result = model.transcribe(audio, batch_size=batch_size, language=language)

        lang = result["language"]
        if lang not in align_cache:
            align_cache[lang] = whisperx.load_align_model(language_code=lang, device=device)
        model_a, metadata = align_cache[lang]
        return whisperx.align(
            result["segments"], model_a, metadata, audio, device,
            return_char_alignments=False,
        )
    except Exception as e:
        print(f"transcription failed: {e}")
        return None


def filter_and_build_segments(whisperx_segments, min_words):
    segments = []
    for seg in whisperx_segments:
        words = [
            w for w in seg.get("words", [])
            if w.get("start") is not None and w.get("end") is not None
        ]
        if sum(1 for w in words if w["word"].isalpha()) < min_words:
            continue

        if seg.get("start") is not None and seg.get("end") is not None:
            seg_start = int(round(seg["start"] * 1000))
            seg_end = int(round(seg["end"] * 1000))
        elif words:
            seg_start = int(round(words[0]["start"] * 1000))
            seg_end = int(round(words[-1]["end"] * 1000))
        else:
            continue

        segments.append({
            "start_ms": seg_start,
            "end_ms": seg_end,
            "words": [
                {
                    "start_ms": int(round(w["start"] * 1000)),
                    "end_ms": int(round(w["end"] * 1000)),
                    "word": w["word"],
                }
                for w in words
            ],
        })
    return segments


def write_transcription_csvs(output_dir, sample_id, segments):
    for n, seg in enumerate(segments, start=1):
        path = os.path.join(output_dir, "transcription_segments", str(sample_id), f"{sample_id}_{n}.csv")
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["start", "end", "segment_id", "word"])
            for w in seg["words"]:
                writer.writerow([w["start_ms"], w["end_ms"], n, w["word"]])


def write_label_csvs(output_dir, sample_id, segments):
    handles = {
        lt: open(os.path.join(output_dir, "label_segments", lt, f"{sample_id}.csv"), "w", newline="")
        for lt in LABEL_TYPES
    }
    writers = {lt: csv.writer(h) for lt, h in handles.items()}
    try:
        for w in writers.values():
            w.writerow(["start", "end", "segment_id", "class_id"])
        for n, seg in enumerate(segments, start=1):
            row = [seg["start_ms"], seg["end_ms"], n, 0]
            for w in writers.values():
                w.writerow(row)
    finally:
        for h in handles.values():
            h.close()


def append_to_partition_csv(sample_ids, partition, partition_csv_path, start_id=0):
    # get_data() hardcodes all_data['devel'], so we need at least one devel entry
    # in the YouTube split or it'll KeyError. Steal the last ID for this if needed.
    existing_ids = set()
    rows = []
    if os.path.isfile(partition_csv_path):
        with open(partition_csv_path, "r", newline="") as f:
            for row in csv.DictReader(f):
                rows.append(row)
                try:
                    existing_ids.add(int(row["Id"]))
                except (ValueError, KeyError):
                    pass

    new_ids = [sid for sid in sample_ids if sid not in existing_ids]
    if not new_ids:
        print("nothing to append (all IDs already present)")
        return

    has_devel = any(
        int(r["Id"]) >= start_id and r.get("Proposal") == "devel"
        for r in rows
        if r.get("Id", "").lstrip("-").isdigit()
    )

    devel_ids = []
    if partition == "train" and not has_devel:
        devel_ids = [new_ids.pop()]
        print(f"assigning {devel_ids[0]} to 'devel' (no devel entry existed yet)")

    with open(partition_csv_path, "a", newline="") as f:
        writer = csv.writer(f)
        for sid in new_ids:
            writer.writerow([sid, PARTITION_CODE[partition], partition])
        for sid in devel_ids:
            writer.writerow([sid, PARTITION_CODE["devel"], "devel"])

    print(f"wrote {len(new_ids)} train + {len(devel_ids)} devel entries to {partition_csv_path}")


def process_video(url, sample_id, args, model, device, align_cache):
    print(f"\n[video] {sample_id}: {url}")
    tmp_dir = tempfile.mkdtemp(prefix="yt_preprocess_")
    try:
        audio_path = prepare_audio(url, tmp_dir)
        if audio_path is None:
            return False

        result = transcribe_audio(audio_path, model, device, args.language, args.batch_size, align_cache)
        if result is None:
            return False

        segments = filter_and_build_segments(result["segments"], min_words=3)
        if not segments:
            print(f"[video] no valid segments for {sample_id}, skipping")
            return False

        print(f"[video] {len(segments)} segment(s)")
        os.makedirs(os.path.join(args.output_dir, "transcription_segments", str(sample_id)), exist_ok=True)
        for lt in LABEL_TYPES:
            os.makedirs(os.path.join(args.output_dir, "label_segments", lt), exist_ok=True)

        write_transcription_csvs(args.output_dir, sample_id, segments)
        write_label_csvs(args.output_dir, sample_id, segments)
        return True

    except Exception as e:
        print(f"[video] ERROR: {e}")
        return False
    finally:
        if args.keep_audio:
            print(f"[video] temp files kept in {tmp_dir}")
        else:
            shutil.rmtree(tmp_dir, ignore_errors=True)


def main():
    args = parse_args()
    if not args.inputs:
        sys.exit(0)

    device, compute_type = detect_device_and_compute()

    import whisperx
    print(f"[main] loading model '{args.model}'...")
    model = whisperx.load_model(args.model, device, compute_type=compute_type)
    align_cache = {}

    sample_id = get_next_sample_id(args.output_dir, args.start_id)
    print(f"[main] starting at sample_id={sample_id}, {len(args.inputs)} input(s)")

    successful_ids = []
    skipped = failed = 0

    for url in args.inputs:
        if sample_id_already_exists(sample_id, args.output_dir):
            print(f"[video] {sample_id} already done, skipping")
            skipped += 1
        else:
            if process_video(url, sample_id, args, model, device, align_cache):
                successful_ids.append(sample_id)
            else:
                failed += 1
        sample_id += 1

    if successful_ids:
        append_to_partition_csv(
            successful_ids, args.partition,
            args.partition_csv,
            start_id=args.start_id,
        )

    print(f"\n[main] {len(successful_ids)} ok, {skipped} skipped, {failed} failed")
    if successful_ids:
        print(f"[main] new IDs: {successful_ids}")
        print("[main] delete data/saved_data.pickle before running get_data() again")


if __name__ == "__main__":
    main()
