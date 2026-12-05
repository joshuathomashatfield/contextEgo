"""Extra analysis for a finished (or merged) run directory, one or several models.

Adds what the standard report cannot give for the HoloLens validation split:

* 95% intervals from a bootstrap over recordings. The repository bootstraps over
  participants, and the validation split has only two, so its intervals are blank.
  Recordings by the same person are correlated: read these intervals as "across
  recordings of these participants", not across people.
* Paired differences on the same questions: each condition against the same model's
  uniform sampling at 8 frames (--reference), and each model against --reference-model
  at the same sampler and frame count.
* Grounding scored leniently: times written as quoted numbers ("63.1") are accepted.
  Answers outside the clip or with start >= end still score 0. The strict score (the
  repository's protocol) is reported next to it, with the share of answers it rejected.
* Grounding diagnostics: median predicted span length, share of exactly 2-second spans
  (the width of the original prompt's example), and how often the predicted span's
  midpoint lies inside the true step.
* A "predict the whole clip" grounding baseline. Its mean tIoU equals the chance rate of
  a random point landing inside the true step.

Random-sampling seeds are averaged per question. Results go to RUN_DIR/extra_analysis/.

    python scripts/extra_analysis.py outputs/qwen_model_comparison/merged
"""

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)
MODEL_ORDER = ["qwen25vl_3b", "qwen25vl", "qwen3vl_4b", "qwen3vl"]
SAMPLER_ORDER = ["uniform", "random", "recency", "motion"]


def tiou(a, b):
    if a is None or b is None or a[0] >= a[1] or b[0] >= b[1]:
        return 0.0
    inter = max(0.0, min(a[1], b[1]) - max(a[0], b[0]))
    return inter / (max(a[1], b[1]) - min(a[0], b[0]))


def read_times(text):
    """start and end as floats from a JSON answer, quoted or not; no range check."""
    if not isinstance(text, str):
        return None
    text = text.strip()
    match = FENCE.fullmatch(text)
    try:
        value = json.loads(match.group(1) if match else text)
    except (ValueError, RecursionError):
        return None
    if not isinstance(value, dict):
        return None
    start, end = value.get("start_time"), value.get("end_time")
    if isinstance(start, bool) or isinstance(end, bool):
        return None
    try:
        start, end = float(start), float(end)
    except (TypeError, ValueError):
        return None
    return (start, end) if np.isfinite(start) and np.isfinite(end) else None


def lenient_interval(text, duration):
    """Like the repository parser, but numbers written as strings are accepted."""
    times = read_times(text)
    if times is None or not 0 <= times[0] < times[1] <= duration:
        return None
    return times


def bootstrap(frame, value, resamples, seed):
    """Mean of `value` and a 95% interval from resampling recordings."""
    groups = frame.groupby("recording_id")[value].agg(["sum", "count"])
    sums, counts = groups["sum"].to_numpy(), groups["count"].to_numpy()
    mean = sums.sum() / counts.sum()
    if len(groups) < 3:
        return mean, np.nan, np.nan
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(groups), size=(resamples, len(groups)))
    stats = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    low, high = np.percentile(stats, [2.5, 97.5])
    return mean, low, high


def load(run_dir):
    manifest = json.loads((run_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
    samples = {sample["id"]: sample for sample in manifest["samples"]}
    records = []
    for line in (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["task"] not in ("step_recognition", "step_grounding"):
            continue
        record = {
            "sample_id": row["sample_id"],
            "recording_id": row["recording_id"],
            "participant_id": row.get("participant_id"),
            "task": row["task"],
            "condition_id": row["condition_id"],
            "model": row["model"],
            "label": f"{row['sampling_method']}_{row['requested_frame_count']}",
            "status": row["status"],
        }
        if row["task"] == "step_grounding":
            sample = samples[row["sample_id"]]
            origin, end = sample["window"]
            duration = round(sample.get("clip_duration", end - origin), 6)
            truth = sample.get("truth_clip_interval")
            if truth is None:
                truth = [value - origin for value in sample["truth_interval"]]
            answered = row["status"] in ("success", "invalid_response")
            strict = float(row.get("tiou") or 0.0) if row["status"] == "success" else 0.0
            if row["status"] == "success":
                lenient = strict
            elif row["status"] == "invalid_response":
                lenient = tiou(truth, lenient_interval(row.get("raw_response"), duration))
            else:
                lenient = 0.0
            times = read_times(row.get("raw_response")) if answered else None
            middle = None if times is None else (times[0] + times[1]) / 2
            record.update(
                strict_tiou=strict,
                lenient_tiou=lenient,
                strict_r05=float(strict >= 0.5),
                lenient_r05=float(lenient >= 0.5),
                rejected=float(row["status"] == "invalid_response"),
                midpoint_in_step=float(middle is not None and truth[0] <= middle <= truth[1]),
                span_s=np.nan if times is None else times[1] - times[0],
                clip_tiou=tiou(truth, [0.0, duration]),
                middle_third_tiou=tiou(truth, [duration / 3, 2 * duration / 3]),
            )
        else:
            record["correct"] = float(row["status"] == "success" and bool(row.get("correct")))
        records.append(record)
    return pd.DataFrame(records)


def per_question(frame, columns):
    """Average random seeds (and any repeated condition) per question."""
    keys = ["model", "label", "sample_id", "recording_id"]
    return frame.groupby(keys, as_index=False)[columns].mean()


def paired(part, other, metric, resamples, seed, prefix):
    if other.empty:
        return {}
    joined = part.merge(
        other[["sample_id", metric]], on="sample_id", suffixes=("", "_ref"), how="inner"
    )
    joined = joined.assign(delta=joined[metric] - joined[f"{metric}_ref"])
    delta, low, high = bootstrap(joined, "delta", resamples, seed)
    return {
        prefix: delta,
        f"{prefix}_ci_low": low,
        f"{prefix}_ci_high": high,
        f"{prefix}_clear": bool(low > 0 or high < 0),
    }


def table(frame, metric, args):
    models = frame["model"].unique()
    rows = []
    for (model, label), part in frame.groupby(["model", "label"], sort=False):
        mean, low, high = bootstrap(part, metric, args.resamples, args.seed)
        row = {
            "model": model,
            "condition": label,
            "questions": len(part),
            metric: mean,
            "ci_low": low,
            "ci_high": high,
        }
        if label != args.reference:
            same_model = frame[(frame["model"] == model) & (frame["label"] == args.reference)]
            row.update(
                paired(part, same_model, metric, args.resamples, args.seed, "vs_sampler_ref")
            )
        if len(models) > 1 and model != args.reference_model:
            same_condition = frame[
                (frame["model"] == args.reference_model) & (frame["label"] == label)
            ]
            row.update(
                paired(part, same_condition, metric, args.resamples, args.seed, "vs_model_ref")
            )
        rows.append(row)
    return order(pd.DataFrame(rows))


def order(frame):
    model_rank = {name: i for i, name in enumerate(MODEL_ORDER)}
    sampler_rank = {name: i for i, name in enumerate(SAMPLER_ORDER)}
    parts = frame["condition"].str.rsplit("_", n=1)
    frame = frame.assign(
        _model=frame["model"].map(model_rank).fillna(len(MODEL_ORDER)),
        _sampler=parts.str[0].map(sampler_rank).fillna(len(SAMPLER_ORDER)),
        _frames=parts.str[1].astype(int),
    )
    frame = frame.sort_values(["_model", "model", "_sampler", "_frames"])
    return frame.drop(columns=["_model", "_sampler", "_frames"]).reset_index(drop=True)


def show(title, frame, columns):
    print(title)
    present = [column for column in columns if column in frame and frame[column].notna().any()]
    print(frame[present].round(3).to_string(index=False), "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--resamples", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--reference", default="uniform_8", help="Sampler_frames to compare to")
    parser.add_argument(
        "--exclude-coverage-failures", action="store_true",
        help="Exclude each flagged question from every condition and save separate tables",
    )
    parser.add_argument(
        "--reference-model", default="qwen25vl", help="Model the others are compared to"
    )
    args = parser.parse_args(argv)
    run_dir = args.run_dir.resolve()
    data = load(run_dir)
    # Sanity check: strict numbers must reproduce the repository's summary.csv.
    summary = pd.read_csv(run_dir / "summary.csv").set_index("id")
    worst = 0.0
    for condition_id, part in data.groupby("condition_id"):
        if part["task"].iat[0] == "step_recognition":
            column, mine = "accuracy_mean", part["correct"].mean()
        else:
            column, mine = "tiou_mean", part["strict_tiou"].mean()
        worst = max(worst, abs(mine - summary.loc[condition_id, column]))
    if worst > 1e-9:
        sys.exit(f"Strict scores differ from summary.csv by up to {worst:.3g}; stopping")

    if args.exclude_coverage_failures:
        config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
        if not config["evaluation"].get("require_clip_coverage"):
            sys.exit("Coverage exclusions require a run with require_clip_coverage enabled")
        excluded = data.loc[
            data["status"].eq("clip_coverage_failed"), ["sample_id", "recording_id", "task"]
        ].drop_duplicates()
        data = data[~data["sample_id"].isin(excluded["sample_id"])]
        if data.empty:
            sys.exit("No predictions remain after coverage exclusions")
        out = run_dir / "extra_analysis_covered"
        out.mkdir(exist_ok=True)
        excluded.to_csv(out / "excluded_questions.csv", index=False)
        print(f"Excluded {len(excluded)} coverage-failed questions from every condition.")
    else:
        out = run_dir / "extra_analysis"
        out.mkdir(exist_ok=True)
    pd.set_option("display.width", 250)
    models = sorted(data["model"].unique(), key=lambda m: (m not in MODEL_ORDER, m))
    print(
        f"{data['recording_id'].nunique()} recordings from {data['participant_id'].nunique()} "
        f"participants; models: {', '.join(models)}. Intervals resample recordings "
        f"({args.resamples} draws). vs_sampler_ref = minus the same model's {args.reference}; "
        + (
            f"vs_model_ref = minus {args.reference_model} at the same condition."
            if len(models) > 1
            else ""
        )
        + "\n"
    )

    deltas = [
        f"{prefix}{suffix}"
        for prefix in ("vs_sampler_ref", "vs_model_ref")
        for suffix in ("", "_ci_low", "_ci_high", "_clear")
    ]
    recognition = data[data["task"] == "step_recognition"]
    if len(recognition):
        result = table(per_question(recognition, ["correct"]), "correct", args)
        result.to_csv(out / "recognition.csv", index=False)
        show(
            "STEP RECOGNITION: accuracy (random = mean of seeds)",
            result,
            ["model", "condition", "questions", "correct", "ci_low", "ci_high", *deltas],
        )

    grounding = data[data["task"] == "step_grounding"]
    if len(grounding):
        columns = ["strict_tiou", "lenient_tiou", "strict_r05", "lenient_r05", "rejected"]
        columns += ["midpoint_in_step"]
        questions = per_question(grounding, columns)
        result = table(questions, "lenient_tiou", args)
        extra = questions.groupby(["model", "label"])[columns].mean().drop(columns="lenient_tiou")
        spans = grounding.groupby(["model", "label"])["span_s"].agg(
            median_span_s="median", share_2s_spans=lambda s: (s.dropna().round(2) == 2.0).mean()
        )
        result = result.join(extra.join(spans), on=["model", "condition"])
        result.to_csv(out / "grounding.csv", index=False)
        show(
            "STEP GROUNDING: lenient tIoU with CI; strict tIoU, R@0.5, rejected share, "
            "midpoint inside true step, predicted span length",
            result,
            [
                "model", "condition", "rejected", "strict_tiou", "lenient_tiou", "ci_low",
                "ci_high", "strict_r05", "lenient_r05", "midpoint_in_step", "median_span_s",
                "share_2s_spans", *deltas,
            ],
        )  # fmt: skip

        clip = grounding.drop_duplicates("sample_id")
        baselines = []
        for label, metric in (
            ("predict the whole clip", "clip_tiou"),
            ("predict the middle third", "middle_third_tiou"),
        ):
            mean, low, high = bootstrap(clip, metric, args.resamples, args.seed)
            baselines.append(
                {
                    "baseline": label,
                    "questions": len(clip),
                    "tiou": mean,
                    "ci_low": low,
                    "ci_high": high,
                    "recall_iou_0.3": (clip[metric] >= 0.3).mean(),
                    "recall_iou_0.5": (clip[metric] >= 0.5).mean(),
                    "midpoint_chance": mean if metric == "clip_tiou" else np.nan,
                }
            )
        baseline = pd.DataFrame(baselines)
        baseline.to_csv(out / "grounding_baseline.csv", index=False)
        show("GROUNDING BASELINE (no model)", baseline, list(baseline.columns))

    print(f"Tables written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
