"""Load YAML presets and expand reproducible experimental conditions."""

import hashlib
import itertools
import json
import math
import os
import re
from pathlib import Path

import yaml

TASKS = ("step_recognition", "step_grounding", "continuous_annotation")
SAMPLERS = ("uniform", "random", "recency", "motion")
MODEL_IDS = {
    "mock": "mock",
    "qwen25vl": "Qwen/Qwen2.5-VL-7B-Instruct",
    "qwen3vl": "Qwen/Qwen3-VL-8B-Instruct",
    "qwen25vl_3b": "Qwen/Qwen2.5-VL-3B-Instruct",
    "qwen3vl_4b": "Qwen/Qwen3-VL-4B-Instruct",
}


def digest(value):
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def merge(base, override):
    result = dict(base)
    for key, value in override.items():
        current = base.get(key)
        result[key] = (
            merge(current, value)
            if isinstance(current, dict) and isinstance(value, dict)
            else value
        )
    return result


def load_config(path: Path, parents=()):
    path = path.resolve()
    if path in parents:
        raise ValueError(f"Circular configuration inheritance at {path}")
    try:
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as error:
        raise ValueError(f"Invalid YAML in {path}: {error}") from error
    if not isinstance(config, dict):
        raise TypeError(f"{path} must contain a YAML mapping")
    parent = config.pop("extends", None)
    if parent:
        return merge(load_config(path.parent / parent, (*parents, path)), config)
    return config


def resolve_paths(config):
    dataset = config["dataset"]
    for section, keys in (
        (dataset, ("annotations", "links", "cache", "local_video_root")),
        (config["outputs"], ("root",)),
        (config["evaluation"], ("prompt_dir",)),
        *((model, ("cache_dir",)) for model in config["models"]),
    ):
        for key in keys:
            if section.get(key):
                section[key] = str(Path(os.path.expandvars(section[key])).expanduser().resolve())


def positive(value, label, integer=False, zero=False):
    allowed = (int,) if integer else (int, float)
    if (
        type(value) not in allowed
        or not math.isfinite(value)
        or value < 0
        or (value == 0 and not zero)
    ):
        raise ValueError(f"{label} must be {'nonnegative' if zero else 'positive'}")
    return value


def validate(config):
    experiment = config["experiment"]
    dataset = config["dataset"]
    evaluation = config["evaluation"]
    sampling = config["sampling"]
    if evaluation.get("grounding_protocol", "contiguous") not in ("contiguous", "composite"):
        raise ValueError("grounding_protocol must be contiguous or composite")
    if type(evaluation.get("grounding_frame_timestamps", True)) is not bool:
        raise ValueError("grounding_frame_timestamps must be a boolean")
    if type(evaluation.get("require_clip_coverage", False)) is not bool:
        raise ValueError("require_clip_coverage must be a boolean")
    if not re.fullmatch(r"[A-Za-z0-9_-]+", experiment["name"]):
        raise ValueError("experiment.name must contain letters, numbers, underscores or hyphens")
    if not experiment["tasks"] or set(experiment["tasks"]) - set(TASKS):
        raise ValueError(f"experiment.tasks must select from {TASKS}")
    if dataset["name"] not in {"captaincook4d", "synthetic"}:
        raise ValueError("Unknown dataset")
    if dataset["split"] not in {"train", "val", "test", "all"}:
        raise ValueError("Unknown split")
    if (
        dataset["camera"] not in {"gopro", "hololens"}
        or dataset["resolution"] not in {"360p", "4k"}
        or (dataset["camera"] == "hololens" and dataset["resolution"] != "360p")
    ):
        raise ValueError("Select GoPro 360p/4k or synchronized HoloLens 360p")
    if dataset["recording_type"] not in {"all", "correct", "erroneous"}:
        raise ValueError("Unknown recording_type")
    for key in ("cache_max_gb", "estimate_mbps"):
        positive(dataset[key], f"dataset.{key}")
    positive(dataset["min_free_disk_gb"], "dataset.min_free_disk_gb", zero=True)
    positive(dataset["download_attempts"], "dataset.download_attempts", integer=True)
    if dataset["max_recordings"] is not None:
        positive(dataset["max_recordings"], "dataset.max_recordings", integer=True)
    if evaluation["max_samples_per_recording"] is not None:
        positive(evaluation["max_samples_per_recording"], "max_samples_per_recording", integer=True)
    if evaluation["recognition_mode"] not in {"multiple_choice", "closed_set", "open_ended"}:
        raise ValueError("Unknown recognition_mode")
    for key in ("batch_size", "max_new_tokens", "bootstrap_draws"):
        positive(evaluation[key], f"evaluation.{key}", integer=True, zero=key == "bootstrap_draws")
    positive(evaluation["prediction_interval"], "evaluation.prediction_interval")
    if evaluation["cluster_by"] not in {"recording_id", "participant_id"}:
        raise ValueError("cluster_by requires recording_id or participant_id")
    for key in ("candidate_fps", "recency_bias"):
        positive(sampling[key], f"sampling.{key}")
    if sampling["recency_bias"] < 1:
        raise ValueError("sampling.recency_bias must be at least 1")
    for model in config["models"]:
        if model["name"] not in MODEL_IDS:
            raise ValueError(f"Unknown model {model['name']}")
        if dataset["name"] == "synthetic" and MODEL_IDS[model["name"]] != "mock":
            raise ValueError("Synthetic fixtures require the mock model")
        if dataset["name"] != "synthetic" and model["name"] == "mock":
            raise ValueError("The mock model is restricted to synthetic fixtures")
        if model.get("precision", "bf16") not in {"bf16", "fp16", "fp32"}:
            raise ValueError("Unsupported precision")
        if model.get("quantization") not in {None, "4bit"}:
            raise ValueError("quantization must be null or 4bit")
        if model.get("quantization") and not model.get("device", "cuda:0").startswith("cuda"):
            raise ValueError("4bit quantization requires CUDA")
        positive(model.get("image_max_pixels", 100352), "image_max_pixels", integer=True)
        if model.get("image_max_pixels", 100352) < 3136:
            raise ValueError("image_max_pixels must be at least 3136")
        positive(model.get("min_free_disk_gb", 22), "model.min_free_disk_gb", zero=True)
    if not config["models"]:
        raise ValueError("Select at least one model")
    for model in config["models"]:
        if model.get("do_sample", False) is not False:
            raise ValueError("This framework uses deterministic decoding")
    return conditions(config)


def conditions(config):
    experiment, sampling, evaluation = (
        config["experiment"],
        config["sampling"],
        config["evaluation"],
    )
    models = {model.get("alias", model["name"]): model for model in config["models"]}
    if len(models) != len(config["models"]):
        raise ValueError("Model aliases must be unique")
    axes = {
        "task": experiment["tasks"],
        "model": list(models),
        "method": sampling["methods"],
        "frames": sampling["frame_counts"],
    }
    generated = [dict(zip(axes, row)) for row in itertools.product(*axes.values())]
    explicit = experiment.get("conditions")
    candidates = generated if explicit is None else explicit
    expanded = {}
    for row in candidates:
        task, model, method, frames = (row[key] for key in axes)
        if task not in experiment["tasks"] or model not in models or method not in SAMPLERS:
            raise ValueError(f"Unknown task, model or sampler in {row}")
        positive(frames, "frames", integer=True)
        contexts = evaluation["context_seconds"] if task == "continuous_annotation" else [None]
        seeds = evaluation["random_seeds"] if method == "random" else [experiment["seed"]]
        for context, seed in itertools.product(contexts, seeds):
            condition = {
                **row,
                "context_seconds": row.get("context_seconds", context),
                "seed": row.get("seed", seed),
            }
            positive(condition["seed"], "seed", integer=True, zero=True)
            if task == "continuous_annotation":
                positive(condition["context_seconds"], "context_seconds")
            elif condition["context_seconds"] is not None:
                raise ValueError("context_seconds is only valid for continuous annotation")
            if any(
                all(condition.get(k) == v for k, v in rule.items())
                for rule in experiment.get("exclude", [])
            ):
                continue
            condition["model_config"] = models[model]
            condition["id"] = f"{model}_{method}_{frames}_{digest(condition)[:16]}"
            expanded[condition["id"]] = condition
    if not expanded:
        raise ValueError("No experimental conditions selected")
    return list(expanded.values())
