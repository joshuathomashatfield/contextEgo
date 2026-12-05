"""Parse model responses and score using explicit task coordinates."""

import json
import re

from .dataset import normalize_label

CHOICE = re.compile(r"\b([ABCD])\b")
CODE_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
TIME_NUMBER = re.compile(r"(?<![\w.])[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")


def parse_choice(text: str, choices: dict):
    match = CHOICE.search(text)
    return match.group(1) if match and match.group(1) in choices else None


def parse_object(text: str):
    text = text.strip()
    match = CODE_FENCE.fullmatch(text)
    try:
        value = json.loads(match.group(1) if match else text)
    except (ValueError, RecursionError):
        return None
    return value if isinstance(value, dict) else None


def parse_interval(text: str, duration: float):
    value = parse_object(text)
    if value is None:
        return None
    start, end = value.get("start_time"), value.get("end_time")
    if type(start) not in (int, float) or type(end) not in (int, float):
        return None
    if not 0 <= start < end <= duration:
        return None
    return [float(start), float(end)]


def parse_numeric_interval(text: str, duration: float):
    # Accept dash-separated ranges as well as comma-separated or labeled times.
    text = re.sub(r"(?<=\d)(?:[-–—]|\s+[-–—]\s+)(?=\d)", ", ", text)
    values = TIME_NUMBER.findall(text)
    if len(values) == 2:
        start, end = map(float, values)
        if 0 <= start < end <= duration:
            return [start, end]
    return None


def clip_relative(interval, origin):
    return [value - origin for value in interval]


def temporal_iou(a, b):
    if not a or not b or a[0] >= a[1] or b[0] >= b[1]:
        return 0.0
    intersection = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    union = max(a[1], b[1]) - min(a[0], b[0])
    return intersection / union


def score(sample, text: str | None):
    task = sample["task"]
    prediction = None
    result = {"ground_truth": sample["label"]}
    if task == "step_grounding":
        origin, end = sample["window"]
        if "truth_clip_interval" in sample:
            truth = sample["truth_clip_interval"]
            duration = sample["clip_duration"]
            parser = parse_numeric_interval
        else:
            truth = clip_relative(sample["truth_interval"], origin)
            duration = end - origin
            parser = parse_interval
        prediction = parser(text, round(duration, 6)) if text is not None else None
        result.update(
            ground_truth=truth,
            tiou=temporal_iou(truth, prediction),
            start_abs_error=abs(prediction[0] - truth[0]) if prediction else None,
            end_abs_error=abs(prediction[1] - truth[1]) if prediction else None,
        )
    elif sample.get("mode") == "multiple_choice":
        choice = parse_choice(text, sample["choices"]) if text is not None else None
        prediction = sample["choices"].get(choice)
        result.update(
            ground_truth_choice=sample["answer"],
            predicted_choice=choice,
            correct=choice == sample["answer"],
        )
    elif sample.get("mode") == "open_ended":
        prediction = (text.strip() or None) if text else None
    else:
        if task == "continuous_annotation" and text is not None:
            obj = parse_object(text)
            text = obj.get("predicted_step") if obj else None
        label = normalize_label(text) if isinstance(text, str) else ""
        vocabulary = {normalize_label(option): option for option in sample["options"]}
        prediction = vocabulary.get(label)
        result["unsupported_step"] = bool(label and prediction is None)
        result["correct"] = prediction is not None and normalize_label(
            prediction
        ) == normalize_label(sample["label"])
    return {**result, "prediction": prediction, "valid": prediction is not None}
