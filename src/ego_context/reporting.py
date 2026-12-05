"""Summaries, clustered comparisons, and figures derived from saved predictions."""

import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from filelock import FileLock

from .checkpoint import atomic_json, atomic_text, load_locked_inputs, read_predictions
from .dataset import inspection
from .runner import plan_pairs
from .scoring import score

TIMINGS = (
    "sampling_ms",
    "decoding_ms",
    "preprocessing_ms",
    "inference_ms",
    "end_to_end_ms",
    "peak_gpu_memory_mb",
    "actual_frame_count",
    "candidate_frames_examined",
    "visual_tokens",
    "input_tokens",
    "generated_tokens",
)
MISSING = "<missing/invalid>"


def describe(values, prefix):
    values = np.asarray(values, dtype=float)
    if not len(values):
        return {}
    return {
        f"{prefix}_{name}": float(value)
        for name, value in {
            "mean": values.mean(),
            "std": values.std(ddof=1) if len(values) > 1 else 0,
            "median": np.median(values),
            "iqr": np.subtract(*np.percentile(values, [75, 25])),
        }.items()
    }


def efficiency(rows):
    result = {}
    for key in TIMINGS:
        result.update(describe([row[key] for row in rows if row.get(key) is not None], key))
    return result


def cluster_stats(rows, values, evaluation):
    if evaluation["cluster_by"] == "participant_id" and any(
        row["participant_id"] is None for row in rows
    ):
        return {"cluster_count": None, "ci_low": None, "ci_high": None}
    groups = {}
    for row, value in zip(rows, values, strict=True):
        cluster = row[evaluation["cluster_by"]]
        groups.setdefault(cluster, []).append(float(value))
    count = len(groups)
    result = {"cluster_count": count, "ci_low": None, "ci_high": None}
    draws = evaluation["bootstrap_draws"]
    if count < 3 or not draws:
        return result
    sums = np.array([sum(group) for group in groups.values()])
    sizes = np.array([len(group) for group in groups.values()])
    rng = np.random.default_rng(evaluation["bootstrap_seed"])
    chunks = []
    for start in range(0, draws, 128):
        selected = rng.integers(0, count, size=(min(128, draws - start), count))
        chunks.extend(sums[selected].sum(axis=1) / sizes[selected].sum(axis=1))
    low, high = np.percentile(chunks, [2.5, 97.5])
    return {"cluster_count": count, "ci_low": float(low), "ci_high": float(high)}


def per_class(rows):
    table = pd.crosstab(
        pd.Series([row["ground_truth"] for row in rows], name="truth"),
        pd.Series([row["prediction"] or MISSING for row in rows], name="prediction"),
    )
    result = []
    for label in table.index:
        truth_count = int(table.loc[label].sum())
        predicted_count = int(table[label].sum()) if label in table.columns else 0
        matches = int(table.at[label, label]) if predicted_count else 0
        result.append(
            {
                "label": label,
                "samples": truth_count,
                "accuracy": matches / truth_count,
                "f1": 2 * matches / (truth_count + predicted_count),
            }
        )
    return result


def transitions(rows):
    recordings = {}
    for row in rows:
        recordings.setdefault(row["recording_id"], []).append(row)
    delays, missed = [], 0
    for recording in recordings.values():
        ordered = sorted(recording, key=lambda row: row["prediction_time"])
        for i, (label, group) in enumerate(
            itertools.groupby(ordered, key=lambda row: row["ground_truth"])
        ):
            episode = list(group)
            if i == 0 or label in {"background", "ambiguous"}:
                continue
            detection = next((row for row in episode if row["prediction"] == label), None)
            if detection:
                delays.append(detection["prediction_time"] - episode[0]["prediction_time"])
            else:
                missed += 1
    return {
        "missed_step_episodes": missed,
        "detected_step_episodes": len(delays),
        "unsupported_steps": sum(bool(row.get("unsupported_step")) for row in rows),
        **describe(delays, "transition_delay_seconds"),
    }


def summarize(rows, condition, evaluation, execution_type):
    row = {
        key: condition[key]
        for key in ("id", "model", "task", "method", "frames", "context_seconds", "seed")
    }
    valid = [item for item in rows if item["valid"]]
    row.update(
        recording_type=execution_type,
        samples=len(rows),
        recordings=len({item["recording_id"] for item in rows}),
        valid=len(valid),
        invalid_rate=1 - len(valid) / len(rows),
        parse_failure_rate=sum(item["status"] == "invalid_response" for item in rows) / len(rows),
        **{
            status: sum(item["status"] == status for item in rows)
            for status in (
                "download_failed",
                "decode_failed",
                "clip_coverage_failed",
                "inference_failed",
                "missing",
                "invalid_response",
            )
        },
        **efficiency(rows),
    )
    if "tiou" in rows[0]:
        values = [item["tiou"] for item in rows]
        row.update(describe(values, "tiou"))
        for threshold in (0.3, 0.5, 0.7):
            row[f"recall_iou_{threshold}"] = sum(value >= threshold for value in values) / len(rows)
        for name in ("start_abs_error", "end_abs_error"):
            row.update(describe([item[name] for item in valid], name))
    elif "correct" in rows[0]:
        values = [item["correct"] for item in rows]
        row.update(describe(values, "accuracy"))
        row["accuracy_valid"] = (
            sum(item["correct"] for item in valid) / len(valid) if valid else None
        )
        classes = per_class(rows)
        row["macro_f1"] = float(np.mean([item["f1"] for item in classes]))
        row["weighted_f1"] = sum(item["samples"] * item["f1"] for item in classes) / len(rows)
    else:
        values = None
    if values is not None:
        row.update(cluster_stats(rows, values, evaluation))
    if condition["task"] == "continuous_annotation":
        row.update(transitions(rows))
    return row


def paired(grouped, conditions, evaluation):
    result = []
    for a, b in itertools.combinations(conditions, 2):
        if a["task"] != b["task"]:
            continue
        left = {row["sample_id"]: row for row in grouped[a["id"]]}
        right = {row["sample_id"]: row for row in grouped[b["id"]]}
        ids = sorted(left.keys() & right.keys())
        if not ids:
            continue
        metric = "tiou" if a["task"] == "step_grounding" else "correct"
        if metric not in left[ids[0]]:
            continue
        values = [float(right[sample][metric]) - float(left[sample][metric]) for sample in ids]
        result.append(
            {
                "condition_a": a["id"],
                "condition_b": b["id"],
                "task": a["task"],
                "metric": metric,
                "matched_samples": len(ids),
                **describe(values, "delta_b_minus_a"),
                **cluster_stats([left[sample] for sample in ids], values, evaluation),
            }
        )
    return result


def write_csv(path, rows):
    atomic_text(path, pd.DataFrame(rows).to_csv(index=False))


def labels_for_plot(data):
    def label(row):
        context = "" if pd.isna(row.context_seconds) else f", {row.context_seconds:g}s"
        seed = f", seed {row.seed}" if row.method == "random" else ""
        return f"{row.model} / {row.method}{context}{seed}"

    return data.assign(series=data.apply(label, axis=1))


def figures(directory, summary, grouped, synthetic):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder = directory / "figures"
    folder.mkdir(exist_ok=True)
    data = labels_for_plot(pd.DataFrame(summary))
    plots = []

    def save(fig, name):
        if synthetic:
            fig.suptitle("Synthetic software fixture", fontsize=9)
        fig.tight_layout()
        path = folder / f"{name}.png"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        plots.append(path.relative_to(directory).as_posix())

    def chart(name, frame, x, y, xlabel, ylabel, connect=True):
        if y not in frame or x not in frame:
            return
        frame = frame.dropna(subset=[x, y])
        if frame.empty:
            return
        fig, ax = plt.subplots(figsize=(7, 4))
        for (_, series), values in frame.groupby(["task", "series"]):
            values = values.sort_values(x)
            label = f"{values.task.iloc[0].replace('_', ' ')} · {series}"
            ax.plot(
                values[x], values[y], marker="o", linestyle="-" if connect else "none", label=label
            )
            if y in {"accuracy_mean", "tiou_mean"} and "ci_low" in values:
                intervals = values.dropna(subset=["ci_low", "ci_high"])
                if not intervals.empty:
                    ax.vlines(intervals[x], intervals.ci_low, intervals.ci_high, alpha=0.65)
        ax.set(xlabel=xlabel, ylabel=ylabel)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=7)
        save(fig, name)

    recognition = data[data.task == "step_recognition"]
    grounding = data[data.task == "step_grounding"]
    continuous = data[data.task == "continuous_annotation"].copy()
    chart(
        "accuracy_vs_frames", recognition, "frames", "accuracy_mean", "Requested frames", "Accuracy"
    )
    chart(
        "tiou_vs_frames", grounding, "frames", "tiou_mean", "Requested frames", "Mean temporal IoU"
    )
    chart(
        "inference_latency_vs_frames",
        data,
        "frames",
        "inference_ms_mean",
        "Requested frames",
        "Batch inference latency (ms)",
    )
    chart(
        "end_to_end_latency_vs_frames",
        data,
        "frames",
        "end_to_end_ms_mean",
        "Requested frames",
        "End-to-end latency (ms)",
    )
    chart(
        "gpu_memory_vs_frames",
        data,
        "frames",
        "peak_gpu_memory_mb_mean",
        "Requested frames",
        "Peak allocated GPU memory (MB)",
    )
    chart(
        "accuracy_vs_latency",
        recognition,
        "end_to_end_ms_mean",
        "accuracy_mean",
        "End-to-end latency (ms)",
        "Accuracy",
        connect=False,
    )
    if not continuous.empty:
        continuous["series"] = continuous.apply(
            lambda row: f"{row.model} / {row.method} / {row.frames} frames / seed {row.seed}",
            axis=1,
        )
    chart(
        "accuracy_vs_context",
        continuous,
        "context_seconds",
        "accuracy_mean",
        "Historical context (seconds)",
        "Accuracy",
    )
    method_plot = pd.concat([recognition, grounding])
    for task, values in method_plot.groupby("task"):
        performance = "tiou_mean" if task == "step_grounding" else "accuracy_mean"
        if values.method.nunique() < 2 or performance not in values:
            continue
        values = values.assign(
            series=values.apply(
                lambda row: f"{row.model} / {row.frames} frames / seed {row.seed}", axis=1
            )
        )
        chart(
            f"sampling_methods_{task}",
            values,
            "method",
            performance,
            "Sampler",
            "Mean temporal IoU" if task == "step_grounding" else "Accuracy",
            connect=False,
        )

    for condition_id, rows in grouped.items():
        if not rows or rows[0]["task"] != "step_recognition" or "correct" not in rows[0]:
            continue
        table = pd.crosstab(
            pd.Series([row["ground_truth"] for row in rows], name="truth"),
            pd.Series([row["prediction"] or MISSING for row in rows], name="prediction"),
        )
        write_csv(folder / f"confusion_{condition_id}.csv", table.reset_index().to_dict("records"))
        # The CSV retains full labels; numbers keep figures legible on larger vocabularies.
        fig, ax = plt.subplots(figsize=(7, 5))
        image = ax.imshow(table.values, aspect="auto", cmap="Blues")
        ax.set(
            xlabel="Predicted label index (CSV columns)",
            ylabel="Ground-truth label index (CSV rows)",
        )
        fig.colorbar(image, ax=ax, label="Samples")
        save(fig, f"confusion_{condition_id}")
    return plots


def expected_rows(manifest, conditions, saved):
    grouped = {condition["id"]: [] for condition in conditions}
    plan = plan_pairs(manifest, conditions)
    for recording in manifest["recordings"]:
        for sample, condition in plan.get(recording["recording_id"], []):
            row = saved.get((sample["id"], condition["id"]))
            if row is None:
                row = {
                    key: recording[key]
                    for key in (
                        "recording_id",
                        "participant_id",
                        "recipe",
                        "recording_type",
                        "split",
                        "camera",
                    )
                }
                row.update(
                    sample_id=sample["id"],
                    condition_id=condition["id"],
                    task=sample["task"],
                    model=condition["model"],
                    sampling_method=condition["method"],
                    requested_frame_count=condition["frames"],
                    mode=sample.get("mode"),
                    context_seconds=condition["context_seconds"],
                    seed=condition["seed"],
                    synthetic=manifest["synthetic"],
                    prediction_time=sample.get("prediction_time"),
                    status="missing",
                    **score(sample, None),
                )
            grouped[condition["id"]].append(row)
    return grouped


def format_cell(value):
    if value is None:
        return "—"
    return f"{value:.4g}" if isinstance(value, float) else str(value).replace("|", "\\|")


def report_text(manifest, metadata, summary, plots):
    subset = inspection(manifest)
    title = (
        "Synthetic software fixture"
        if manifest["synthetic"]
        else "CaptainCook4D methodological replication"
    )
    lines = [
        f"# {title}",
        "",
        "This run measures how frame budget and selection affect procedural recognition and grounding.",
        "",
        (
            f"Selected recordings **{subset['selected_recordings']}**, unique questions **{len(manifest['samples'])}**, "
            f"condition–sample pairs **{sum(row['samples'] for row in summary)}**."
        ),
        "",
        (
            "Inputs and model revisions are recorded in `config.yaml`, `dataset_manifest.json`, "
            "`conditions.json` and `run_metadata.json`."
        ),
        "",
    ]
    if manifest["synthetic"]:
        lines += [
            "Synthetic results validate the software. They provide no visual recognition evidence.",
            "",
        ]
    for alias, model in metadata["models"].items():
        lines.append(
            f"- {alias} uses `{model['model_id']}` at `{model['revision']}` "
            f"with precision {model.get('precision', 'fixture')} and quantization "
            f"{model.get('quantization') or 'disabled'}."
        )
    lines += [
        "",
        "## Observed results",
        "",
        "| Condition | Task | N | Valid | Accuracy | Mean tIoU | Infer ms |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        cells = (
            row["id"],
            row["task"],
            row["samples"],
            row["valid"],
            row.get("accuracy_mean"),
            row.get("tiou_mean"),
            row.get("inference_ms_mean"),
        )
        lines.append("| " + " | ".join(map(format_cell, cells)) + " |")
    lines += ["", "## Reliability and limitations", ""]
    lines.append(
        f"Question exclusions {manifest['excluded']}. Recordings without the selected stream "
        f"{len(manifest['missing_requested_stream'])}."
    )
    lines.append(
        f"Missing predictions {sum(row['missing'] for row in summary)}. Failed or invalid records "
        f"{sum(row['samples'] - row['valid'] - row['missing'] for row in summary)}. "
        "See `failures.jsonl` and `metrics.csv`."
    )
    lines += [
        "",
        (
            "Accuracy and tIoU include failed and missing rows as incorrect or zero. Boundary errors use "
            "valid intervals. Open-ended mode saves descriptions without assigning classification accuracy. "
            "Confidence intervals resample whole clusters and are suppressed below three clusters."
        ),
        "",
        "## Published reference",
        "",
        (
            "EgoProceVQA Table 2 reports Qwen2.5-VL-7B KSR accuracy of 44.3% and 51.2%, and KSG mean tIoU "
            "of 0.20 and 0.18, at 8 and 16 frames respectively. The published multi-domain benchmark and "
            "this reconstructed cooking subset differ in clips, questions, and parsing. "
            "[EgoProceVQA Table 2](https://arxiv.org/html/2607.13792v1#S4.T2)"
        ),
    ]
    if plots:
        lines += ["", "## Figures", "", *(f"- [{Path(plot).stem}]({plot})" for plot in plots)]
    return "\n".join(lines) + "\n"


def analyze(run_dir: Path):
    with FileLock(run_dir / ".run.lock", timeout=0):
        config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
        manifest, conditions, metadata = load_locked_inputs(run_dir, config)
        saved = read_predictions(run_dir / "predictions.jsonl")
        grouped = expected_rows(manifest, conditions, saved)
        if not any(grouped.values()):
            raise ValueError("There are no planned samples to report")
        summary, strata = [], []
        evaluation = config["evaluation"]
        for condition in conditions:
            rows = grouped[condition["id"]]
            if not rows:
                continue
            summary.append(summarize(rows, condition, evaluation, "all"))
            for kind in sorted({row["recording_type"] for row in rows}):
                strata.append(
                    summarize(
                        [row for row in rows if row["recording_type"] == kind],
                        condition,
                        evaluation,
                        kind,
                    )
                )
        write_csv(run_dir / "metrics.csv", [row for rows in grouped.values() for row in rows])
        write_csv(run_dir / "summary.csv", summary)
        write_csv(run_dir / "by_recording_type.csv", strata)
        class_rows = [
            {"condition_id": condition_id, **item}
            for condition_id, rows in grouped.items()
            if rows and "correct" in rows[0]
            for item in per_class(rows)
        ]
        if class_rows:
            write_csv(run_dir / "per_class.csv", class_rows)
        comparisons = paired(grouped, conditions, evaluation)
        if comparisons:
            write_csv(run_dir / "paired_comparisons.csv", comparisons)
        atomic_json(
            run_dir / "summary.json",
            {
                "synthetic": manifest["synthetic"],
                "conditions": summary,
                "recording_types": strata,
                "paired": comparisons,
            },
        )
        plots = (
            figures(run_dir, summary, grouped, manifest["synthetic"])
            if config["outputs"]["generate_plots"]
            else []
        )
        atomic_text(run_dir / "report.md", report_text(manifest, metadata, summary, plots))
    return summary
