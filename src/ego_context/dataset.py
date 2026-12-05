"""Read official CaptainCook4D releases and build immutable evaluation questions."""

import csv
import hashlib
import json
import math
import random
import re
import string
from collections import Counter, defaultdict
from itertools import cycle
from pathlib import Path

from .config import digest

BACKGROUND = "background"
AMBIGUOUS = "ambiguous"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def read_captaincook(settings):
    root = Path(settings["annotations"])
    split_file = settings["split_file"]
    if Path(split_file).name != split_file:
        raise ValueError("dataset.split_file must be a filename in data_splits")
    sources = {
        "annotations": root / "annotation_json/complete_step_annotations.json",
        "errors": root / "annotation_json/error_annotations.json",
        "splits": root / "data_splits" / split_file,
        "metadata": root / "metadata/video_information.csv",
        "activity_steps": root / "annotation_json/activity_idx_step_idx.json",
        "step_labels": root / "annotation_json/step_idx_description.json",
        "links": Path(settings["links"]),
    }
    annotations = read_json(sources["annotations"])
    errors = {item["recording_id"]: item for item in read_json(sources["errors"])}
    links = read_json(sources["links"])
    activity_steps = read_json(sources["activity_steps"])
    step_labels = read_json(sources["step_labels"])
    splits = {}
    for split, ids in read_json(sources["splits"]).items():
        for recording_id in ids:
            if recording_id in splits and splits[recording_id] != split:
                raise ValueError(f"{recording_id} appears in multiple splits of {split_file}")
            splits[recording_id] = split
    with sources["metadata"].open(encoding="utf-8-sig", newline="") as metadata:
        videos = {row["recording_id"]: row for row in csv.DictReader(metadata)}
    key = (
        "hololens_sync_pv_video"
        if settings["camera"] == "hololens"
        else f"gopro_{settings['resolution']}"
    )
    result = []
    for recording_id, annotation in sorted(annotations.items()):
        if recording_id != annotation["recording_id"] or not re.fullmatch(
            r"[0-9]+_[0-9]+", recording_id
        ):
            raise ValueError(f"Invalid official recording ID {recording_id}")
        info = videos[recording_id]
        duration = float(info["duration(sec)"])
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError(f"Invalid duration for {recording_id}")
        errors_row = errors.get(recording_id)
        # The released error file contains only error recordings. Its explicit flag wins.
        is_error = (
            errors_row["is_error"]
            if errors_row is not None
            else any(step["has_errors"] for step in annotation["steps"])
        )
        url = links.get(recording_id, {}).get(key)
        suffix = "4K" if key == "gopro_4k" else "360p"
        stream_folder = (
            Path("hololens/sync/pv")
            if settings["camera"] == "hololens"
            else Path("gopro") / f"resolution_{settings['resolution']}"
        )
        relative_video = stream_folder / f"{recording_id}_{suffix}.mp4"
        local_root = settings.get("local_video_root")
        local_path = Path(local_root) / "captain_cook_4d" / relative_video if local_root else None
        local_path = local_path if local_path and local_path.is_file() else None
        estimate = round(duration * settings["estimate_mbps"] * 1_000_000 / 8)
        result.append(
            {
                "recording_id": recording_id,
                "participant_id": annotation["person_id"],
                "recipe": annotation["activity_name"],
                "split": splits.get(recording_id),
                "duration": duration,
                "recording_type": "erroneous" if is_error else "correct",
                "camera": settings["camera"],
                "resolution": settings["resolution"],
                "video_url": url,
                "local_path": str(local_path) if local_path else None,
                "verified_bytes": local_path.stat().st_size if local_path else None,
                "estimated_bytes": None if local_path else estimate,
                "metadata": info,
                "annotation": annotation,
                "error_annotation": errors_row,
                "taxonomy": {
                    step_id: step_labels[str(step_id)].strip()
                    for step_id in sorted(set(activity_steps[str(annotation["activity_id"])]))
                },
            }
        )
    return result, {
        name: {"filename": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        for name, path in sources.items()
    }


def synthetic_recordings():
    labels = ("Wash vegetables", "Slice vegetables", "Heat pan", "Mix vegetables", "Plate food")
    return [
        {
            "recording_id": f"synthetic_{index}",
            "participant_id": f"fixture_{index}",
            "recipe": "Synthetic fixture",
            "split": "val",
            "duration": 12.0,
            "recording_type": "correct" if index == 0 else "erroneous",
            "camera": "synthetic",
            "resolution": "synthetic",
            "video_url": None,
            "local_path": None,
            "verified_bytes": None,
            "estimated_bytes": None,
            "annotation": {
                "steps": [
                    {
                        "step_id": step,
                        "description": label,
                        "start_time": 1.0 + step * 2,
                        "end_time": 2.5 + step * 2,
                        "has_errors": bool(index and step == 2),
                    }
                    for step, label in enumerate(labels)
                ]
            },
            "metadata": {},
            "error_annotation": None,
        }
        for index in range(2)
    ]


def select_recordings(recordings, settings):
    selected = []
    unavailable = []
    ids = set(settings.get("recording_ids", []))
    unknown = ids - {row["recording_id"] for row in recordings}
    if unknown:
        raise ValueError(f"Unknown recording IDs: {sorted(unknown)}")
    recipes = {name.casefold() for name in settings.get("recipes", [])}
    for row in recordings:
        if ids and row["recording_id"] not in ids:
            continue
        if recipes and row["recipe"].casefold() not in recipes:
            continue
        if settings["split"] != "all" and row["split"] != settings["split"]:
            continue
        if (
            settings["recording_type"] != "all"
            and row["recording_type"] != settings["recording_type"]
        ):
            continue
        if settings["name"] != "synthetic" and not (row["local_path"] or row["video_url"]):
            unavailable.append(row["recording_id"])
            continue
        selected.append(row)
    rng = random.Random(settings["seed"])
    rng.shuffle(selected)
    if settings["stratified"]:
        buckets = defaultdict(list)
        for row in selected:
            buckets[row["recipe"], row["recording_type"]].append(row)
        selected = []
        for key in cycle(buckets.keys()) if buckets else ():
            if buckets[key]:
                selected.append(buckets[key].pop())
            if not any(buckets.values()):
                break
    return selected[: settings["max_recordings"]], unavailable


def normalize_label(label: str):
    return " ".join(re.findall(r"\w+", label.casefold()))


def label_inventory(recordings):
    inventory = defaultdict(dict)
    for recording in recordings:
        if "taxonomy" in recording:
            inventory[recording["recipe"]].update(recording["taxonomy"])
            continue
        for step in recording["annotation"]["steps"]:
            desc = step["description"].strip()
            if normalize_label(desc):
                inventory[recording["recipe"]].setdefault(step["step_id"], desc)
    return inventory


def valid_steps(recording):
    steps = []
    for index, raw in enumerate(recording["annotation"]["steps"]):
        start, end = float(raw["start_time"]), float(raw["end_time"])
        if 0 <= start < end <= recording["duration"] and raw["description"].strip():
            steps.append({**raw, "start_time": start, "end_time": end, "index": index})
    return sorted(steps, key=lambda step: (step["start_time"], step["end_time"], step["index"]))


def choices_for(target, step_id, recipe_labels, inventory, rng):
    seen = {normalize_label(target)}
    options = [target]
    for pool in (recipe_labels, inventory):
        pool = list(pool)
        rng.shuffle(pool)
        for candidate_id, candidate in pool:
            normalized = normalize_label(candidate)
            if candidate_id != step_id and normalized not in seen:
                seen.add(normalized)
                options.append(candidate)
                if len(options) == 4:
                    rng.shuffle(options)
                    return dict(zip(string.ascii_uppercase, options))
    return {}


def grounding_group(steps, i):
    """Pick a contiguous 3–5-step group with a unique target strictly inside."""
    target = steps[i]
    for width in (3, 4, 5):
        for start_index in range(max(0, i - width + 2), min(i, len(steps) - width + 1)):
            group = steps[start_index : start_index + width]
            start = min(step["start_time"] for step in group)
            end = max(step["end_time"] for step in group)
            if not start < target["start_time"] < target["end_time"] < end:
                continue
            target_label = normalize_label(target["description"])
            occurrences = [
                step
                for step in steps
                if step["start_time"] < end
                and step["end_time"] > start
                and (
                    step["step_id"] == target["step_id"]
                    or normalize_label(step["description"]) == target_label
                )
            ]
            if len(occurrences) == 1:
                return group, start, end
    return None


def load_prompts(config):
    evaluation = config["evaluation"]
    prompt_dir = evaluation.get("prompt_dir")
    root = Path(prompt_dir) if prompt_dir else Path(__file__).parent / "prompts"
    prompts = {}
    for task in config["experiment"]["tasks"]:
        filename = f"{task}.txt"
        if task == "step_grounding" and evaluation.get("grounding_protocol") == "composite":
            filename = "step_grounding_composite.txt"
        prompts[task] = (root / filename).read_text(encoding="utf-8").strip()
    return prompts


def manifest_protocol(config, prompts):
    storage_keys = {
        "cache",
        "cache_max_gb",
        "min_free_disk_gb",
        "delete_after_processing",
        "download_attempts",
        "estimate_mbps",
    }
    return digest(
        {
            "dataset": {
                key: value for key, value in config["dataset"].items() if key not in storage_keys
            },
            "tasks": sorted(set(config["experiment"]["tasks"])),
            "evaluation": {
                key: config["evaluation"][key]
                for key in (
                    "recognition_mode", "prediction_interval", "max_samples_per_recording",
                    "grounding_protocol",
                )
                if key in config["evaluation"]
            },
            "prompts": prompts,
        }
    )


def composite_grounding_samples(steps, seed, recording_id):
    """Choose a seeded group width and target for each eligible start position."""
    for start in range(len(steps) - 2):
        rng = random.Random(digest([seed, recording_id, steps[start]["index"]]))
        width = rng.randint(3, min(5, len(steps) - start))
        group = steps[start : start + width]
        target = rng.randrange(width)
        segments = [[step["start_time"], step["end_time"]] for step in group]
        durations = [end - begin for begin, end in segments]
        step = group[target]
        yield {
            "source_index": steps[start]["index"],
            "step_id": step["step_id"],
            "label": step["description"].strip(),
            "step_has_errors": step["has_errors"],
            "truth_interval": segments[target],
            "window": [segments[0][0], max(end for _, end in segments)],
            "segments": segments,
            "clip_duration": sum(durations),
            "truth_clip_interval": [sum(durations[:target]), sum(durations[:target + 1])],
            "target_number": target + 1,
            "step_list": [item["description"].strip() for item in group],
        }


def build_manifest(config, prompts):
    settings, evaluation = config["dataset"], config["evaluation"]
    synthetic = settings["name"] == "synthetic"
    recordings, sources = (synthetic_recordings(), {}) if synthetic else read_captaincook(settings)
    selected, unavailable = select_recordings(recordings, settings)
    # A fixed recipe taxonomy defines the task vocabulary. No condition uses label frequencies.
    inventory = label_inventory(recordings)
    all_labels = sorted({item for pool in inventory.values() for item in pool.items()})
    samples, excluded = [], Counter()
    for row in selected:
        steps = valid_steps(row)
        excluded["invalid_or_missing_step_interval"] += len(row["annotation"]["steps"]) - len(steps)
        recipe_labels = inventory[row["recipe"]]
        vocabulary = sorted(
            set(recipe_labels.values()) | {step["description"].strip() for step in steps}
        )
        for task in config["experiment"]["tasks"]:
            recording_samples = []
            if task == "continuous_annotation":
                interval = evaluation["prediction_interval"]
                for tick in range(1, math.ceil(row["duration"] / interval) + 1):
                    timestamp = tick * interval
                    if timestamp >= row["duration"]:
                        break
                    active = {
                        step["description"].strip()
                        for step in steps
                        if step["start_time"] <= timestamp < step["end_time"]
                    }
                    label = (
                        next(iter(active))
                        if len(active) == 1
                        else (AMBIGUOUS if active else BACKGROUND)
                    )
                    recording_samples.append(
                        {
                            "source_index": tick,
                            "prediction_time": timestamp,
                            "label": label,
                            "options": vocabulary + [BACKGROUND, AMBIGUOUS],
                        }
                    )
            elif task == "step_grounding" and evaluation.get("grounding_protocol") == "composite":
                recording_samples.extend(
                    composite_grounding_samples(steps, settings["seed"], row["recording_id"])
                )
            else:
                for index, step in enumerate(steps):
                    label = step["description"].strip()
                    start, end = step["start_time"], step["end_time"]
                    sample = {
                        "source_index": step["index"],
                        "step_id": step["step_id"],
                        "label": label,
                        "step_has_errors": step["has_errors"],
                        "truth_interval": [start, end],
                        "window": [start, end],
                    }
                    if task == "step_recognition":
                        mode = evaluation["recognition_mode"]
                        sample["mode"] = mode
                        if mode == "multiple_choice":
                            rng = random.Random(
                                digest([settings["seed"], row["recording_id"], step["index"]])
                            )
                            options = choices_for(
                                label, step["step_id"], recipe_labels.items(), all_labels, rng
                            )
                            if not options:
                                excluded["insufficient_unique_choices"] += 1
                                continue
                            sample.update(
                                choices=options,
                                answer=next(key for key in options if options[key] == label),
                            )
                        elif mode == "closed_set":
                            sample["options"] = vocabulary
                    else:
                        group = grounding_group(steps, index)
                        if group is None:
                            excluded["no_unambiguous_grounding_window"] += 1
                            continue
                        surrounding, left, right = group
                        sample["window"] = [left, right]
                        sample["step_list"] = [item["description"].strip() for item in surrounding]
                    recording_samples.append(sample)
            limit = evaluation["max_samples_per_recording"]
            if limit is not None and len(recording_samples) > limit:
                excluded[f"{task}_sample_cap"] += len(recording_samples) - limit
                recording_samples = recording_samples[:limit]
            for sample in recording_samples:
                sample["recording_id"] = row["recording_id"]
                sample["task"] = task
                sample["question"] = question(sample, prompts)
                identity = [task, row["recording_id"], sample["source_index"]]
                if "segments" in sample:
                    identity.extend([sample["segments"], sample["target_number"]])
                sample["id"] = digest(identity)[:24]
                samples.append(sample)
    return {
        "schema_version": 1,
        "protocol_sha256": manifest_protocol(config, prompts),
        "synthetic": synthetic,
        "sources": sources,
        "recordings": selected,
        "samples": samples,
        "excluded": dict(excluded),
        "missing_requested_stream": unavailable,
        "available_recordings": len(recordings),
        "available_recipes": sorted(inventory),
    }


def question(sample, prompts):
    task = sample["task"]
    template = prompts[task]
    if task == "step_grounding":
        steps = "\n".join(f"{i}. {step}" for i, step in enumerate(sample["step_list"], 1))
        duration = sample["window"][1] - sample["window"][0]
        return template.format(
            target=sample["label"],
            target_number=sample.get("target_number"),
            steps=steps,
            duration=f'{sample.get("clip_duration", duration):.6f}',
        )
    if task == "continuous_annotation":
        return template.format(time=sample["prediction_time"], options="\n".join(sample["options"]))
    if sample["mode"] == "multiple_choice":
        choices = "\n".join(f"{key}. {label}" for key, label in sample["choices"].items())
        return f"{template}\n{choices}\nReply with one choice letter (A, B, C or D)."
    if sample["mode"] == "closed_set":
        return (
            f"{template}\n"
            + "\n".join(sample["options"])
            + "\nReply with one listed step verbatim."
        )
    return f"{template}\nReply with a short description of the action."


def inspection(manifest):
    rows = manifest["recordings"]
    return {
        "synthetic": manifest["synthetic"],
        "available_recordings": manifest["available_recordings"],
        "selected_recordings": len(rows),
        "recording_ids": [row["recording_id"] for row in rows],
        "selected_duration_seconds": sum(row["duration"] for row in rows),
        "available_recipes": manifest["available_recipes"],
        "selected_recipes": sorted({row["recipe"] for row in rows}),
        "recording_types": dict(Counter(row["recording_type"] for row in rows)),
        "step_annotations": sum(len(row["annotation"]["steps"]) for row in rows),
        "samples_by_task": dict(Counter(sample["task"] for sample in manifest["samples"])),
        "verified_local_bytes": sum(row["verified_bytes"] or 0 for row in rows),
        "estimated_remote_bytes": sum(row["estimated_bytes"] or 0 for row in rows),
        "missing_requested_stream": manifest["missing_requested_stream"],
        "excluded": manifest["excluded"],
    }
