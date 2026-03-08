# preprocess_videos

Takes YouTube URLs (or local video/audio files), transcribes them with WhisperX, and dumps CSVs
in the format the MUSE-style `get_data()` loader expects.

## Setup

WhisperX needs torch >= 2.0, which conflicts with the torch 1.7 pin in the main project. Run this
in its own venv:

```bash
python3.12 -m venv preprocess_videos
source preprocess_videos/bin/activate
pip install -r requirements.txt
```

You also need ffmpeg on your PATH:

```bash
sudo apt install ffmpeg        # Debian/Ubuntu
conda install -c conda-forge ffmpeg  # Conda
```

CUDA is used automatically if available, falling back to CPU with int8 quantization.

## Usage

```bash
# one video
python preprocess_videos.py "https://www.youtube.com/watch?v=XXXX"

# batch
python preprocess_videos.py "URL1" "URL2" "URL3"

# local file works too
python preprocess_videos.py /path/to/video.mp4

# bigger model if you have the VRAM
python preprocess_videos.py "URL" --model large-v2

# point at a different project
python preprocess_videos.py "URL" \
  --output_dir /path/to/project/data/processed_tasks/videos \
  --partition_csv /path/to/project/data/processed_tasks/metadata/partition.csv
```

Re-running is safe — any sample ID whose output files already exist gets skipped.

## Arguments

| Argument | Default | Notes |
|---|---|---|
| `inputs` | *(required)* | YouTube URLs or local file paths, one or more |
| `--model` | `medium` | WhisperX model: `tiny`, `base`, `small`, `medium`, `large-v2` |
| `--language` | `en` | Transcription language code |
| `--batch_size` | `16` | WhisperX batch size |
| `--partition` | `train` | `train`, `devel`, or `test` |
| `--start_id` | `10000` | First sample ID — keeps clear of existing MUSE IDs |
| `--output_dir` | `data/processed_tasks/youtube` | Where to write output. **Prefer pointing this at `data/processed_tasks/c2_muse_topic/` instead of a separate folder — using a different directory can cause problems with the loader.** |
| `--partition_csv` | `data/processed_tasks/metadata/partition.csv` | Appended with new IDs after each run |
| `--keep_audio` | off | Don't delete the temp audio file |

## Output

```
<output_dir>/
├── transcription_segments/
│   └── {sample_id}/
│       ├── {sample_id}_1.csv   # start, end, segment_id, word (timestamps in ms)
│       ├── {sample_id}_2.csv
│       └── ...
└── label_segments/
    ├── arousal/
    │   └── {sample_id}.csv     # start, end, segment_id, class_id
    ├── valence/
    │   └── {sample_id}.csv
    └── topic/
        └── {sample_id}.csv
```

Each video maps to one `sample_id`. IDs start at `--start_id` and increment per video.

**Label values are all 0.** There's no ground-truth source for YouTube data, so arousal,
valence, and topic are placeholder zeros. The files exist to satisfy the loader, not to carry
real signal.

If there are no existing devel-partition entries for YouTube samples and you're adding train data,
one ID will automatically be assigned to devel — `get_data()` will crash with a KeyError otherwise.

## Using the output

```python
from src.get_data import get_data

data, labels, _, _ = get_data(
    data_set="MUSE",
    get_test_data=False,
    task_data_path="data/processed_tasks/videos",
    transcription_path="data/processed_tasks/videos/transcription_segments",
)
```

If `data/saved_data.pickle` exists from a previous run, delete it first or the loader will
ignore your new data:

```bash
rm -f data/saved_data.pickle data/saved_data_labels.pickle
```
