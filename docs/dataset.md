# CaptainCook4D inputs

From the repository root, fetch the official annotation and downloader repositories. This fetches metadata and downloader code.

```bash
mkdir -p data/raw/captaincook4d
git clone https://github.com/CaptainCook4D/annotations.git data/raw/captaincook4d/annotations
git clone https://github.com/CaptainCook4D/downloader.git data/raw/captaincook4d/downloader
python scripts/inspect_dataset.py --config configs/pilot.yaml
python scripts/prepare_dataset.py --config configs/pilot.yaml
```

The adapter joins `annotation_json/complete_step_annotations.json` (a recording-ID mapping with `person_id`, `activity_name`, and `steps`), `annotation_json/error_annotations.json` (a list with `is_error` and detailed per-step errors), `metadata/video_information.csv` (including `duration(sec)`), and one `data_splits/*_data_split_*.json` file with `train`, `val`, and `test` ID lists. Recipe vocabularies use the provided activity-to-step and step-to-description files. The original records and SHA-256 input hashes are saved in each manifest. [Official annotation files](https://github.com/CaptainCook4D/annotations)

The downloader indexes URLs by recording ID and stream key, including `gopro_360p`, `gopro_4k`, and `hololens_sync_pv_video`. GoPro 360p is the default and missing streams are reported. Set `camera: hololens` explicitly for the synchronized HoloLens 360p stream. Set `local_video_root` to the output directory passed to the official downloader to reuse existing media. Read-only external files retain their original location. [Official downloader](https://github.com/CaptainCook4D/downloader)

Select `recording_ids`, `recipes`, `split`, `recording_type`, `max_recordings`, and `seed` in YAML. Names are compared case-insensitively. Stratification cycles through shuffled recipe × execution-type groups. An explicit ID still has to meet the other filters. For a known ID without a split restriction use `--split all --recording-ids ACTUAL_ID`. Keep test sets fixed and use validation for piloting or choosing any setting.

Durations come from official metadata. A local video’s filesystem byte count is verified at inspection and checked again when opened. Remote figures are estimates using duration × configured bitrate. The downloader checks actual byte counts when the server exposes them, and enforces disk space and a cache byte limit on every download. One recording is staged at a time. After all pairs for a recording have durable success or invalid-response rows, the runner can release its managed cache copy. Failures keep that copy for diagnosis. Retained files count against capacity. Separate caches must have separate allocations if runs share a disk.

CaptainCook4D is published under Apache 2.0. The annotation repository marks its own license as MIT. Review the dataset terms and follow your institutional data-handling requirements before redistributing videos, manifests, or derivatives. [Dataset license and consent](https://github.com/CaptainCook4D/annotations#license--consent)
