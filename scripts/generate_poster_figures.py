"""Render poster figures from the published Qwen comparison CSVs."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import pandas as pd


REPORT = Path(__file__).resolve().parents[1] / "reports" / "qwen-model-comparison"
MODELS = {
    "qwen25vl_3b": ("Qwen2.5-VL-3B", "#0072B2"),
    "qwen25vl": ("Qwen2.5-VL-7B", "#B84A00"),
    "qwen3vl_4b": ("Qwen3-VL-4B", "#007D62"),
    "qwen3vl": ("Qwen3-VL-8B", "#933C78"),
}
INK = "#192533"
MUTED = "#485767"
GRID = "#E1E7ED"


def uniform_16(frame):
    """Select the same model order in both figures and reject duplicate rows."""
    return (
        frame.loc[frame["condition"].eq("uniform_16")]
        .set_index("model", verify_integrity=True)
        .loc[list(MODELS)]
    )


def heading(fig, title, subtitle):
    fig.text(0.045, 0.95, title, fontsize=24, weight="bold", va="top")
    fig.text(0.045, 0.87, subtitle, fontsize=12, color=MUTED, va="top")


def style_axis(ax, *, labels=True):
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, linewidth=0.9)
    ax.spines[["left", "top", "right"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="both", length=0, pad=8)
    ax.set_yticks(range(len(MODELS)), [label for label, _ in MODELS.values()])
    ax.tick_params(axis="y", labelleft=labels)
    ax.set_ylim(len(MODELS) - 0.48, -0.52)
    if labels:
        for tick, (_, color) in zip(ax.get_yticklabels(), MODELS.values()):
            tick.set_color(color)
            tick.set_fontweight("bold")


def grounding_figure(grounding, baselines):
    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    fig.subplots_adjust(left=0.205, right=0.95, bottom=0.22, top=0.72)
    heading(
        fig,
        "How well do models localize procedural steps?",
        f"16 uniformly sampled frames  •  {grounding['questions'].iloc[0]} validation questions per model",
    )
    style_axis(ax)

    handles = [
        Line2D([], [], marker="o", linestyle="none", color=INK, label="Strict scoring"),
        Line2D([], [], marker="o", linestyle="none", color=INK, markerfacecolor="white",
               markeredgewidth=1.6, label="Lenient scoring"),
    ]
    for baseline, label, linestyle in (
        ("predict the whole clip", "Whole clip", "--"),
        ("predict the middle third", "Middle third", ":"),
    ):
        score = baselines.loc[baseline, "tiou"]
        ax.axvline(score, color=MUTED, linestyle=linestyle, linewidth=1.7)
        handles.append(Line2D([], [], color=MUTED, linestyle=linestyle, linewidth=1.7,
                              label=f"{label} ({score:.3f})"))

    for position, (model, (_, color)) in enumerate(MODELS.items()):
        strict, lenient = grounding.loc[model, ["strict_tiou", "lenient_tiou"]]
        ax.plot([strict, lenient], [position - 0.12, position + 0.12],
                color=color, alpha=0.45, linewidth=1.6)
        ax.scatter(strict, position - 0.12, color=color, s=58, zorder=3)
        ax.scatter(lenient, position + 0.12, facecolors="white", edgecolors=color,
                   linewidths=1.8, s=58, zorder=3)

    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.04, 0.82),
               ncol=4, frameon=False)
    max_score = max(
        grounding[["strict_tiou", "lenient_tiou"]].max().max(),
        baselines["tiou"].max(),
    )
    right = max(0.39, max_score * 1.1)
    ax.set_xlim(-0.035 * right, right)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, steps=[1, 2, 2.5, 5, 10]))
    ax.set_xlabel("Mean temporal IoU", labelpad=10)
    fig.text(0.045, 0.055,
             "Lenient scoring accepts quoted numeric timestamps and uses the same clip-relative bounds.",
             color=MUTED, fontsize=11)
    return fig


def frame_budget_figure(recognition, grounding):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 6.2), sharey=True)
    fig.subplots_adjust(left=0.205, right=0.95, bottom=0.22, top=0.68, wspace=0.25)
    heading(
        fig,
        "What changes when the frame budget doubles?",
        "Paired change from 8 to 16 uniformly sampled frames on the same validation questions",
    )
    panels = (
        (recognition, 100, "Step recognition", "Accuracy change (percentage points)"),
        (grounding, 1, "Temporal grounding · lenient", "Mean temporal IoU change"),
    )
    columns = ["vs_sampler_ref", "vs_sampler_ref_ci_low", "vs_sampler_ref_ci_high"]
    for index, (ax, (frame, scale, title, xlabel)) in enumerate(zip(axes, panels)):
        style_axis(ax, labels=index == 0)
        ax.axvline(0, color=MUTED, linestyle="--", linewidth=1.4)
        for position, (model, (_, color)) in enumerate(MODELS.items()):
            change, low, high = frame.loc[model, columns].astype(float) * scale
            ax.hlines(position, low, high, color=color, linewidth=2)
            ax.vlines([low, high], position - 0.09, position + 0.09, color=color, linewidth=1.5)
            ax.scatter(change, position, color=color, s=58, zorder=3)
        ax.margins(x=0.12)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.set_title(title, loc="left", fontsize=14, weight="bold", pad=12)
        ax.set_xlabel(xlabel, labelpad=10)

    handles = [
        Line2D([], [], marker="o", linestyle="none", color=INK, label="Paired estimate"),
        Line2D([], [], linewidth=2, color=INK, label="95% recording-bootstrap CI"),
        Line2D([], [], linestyle="--", color=MUTED, label="No change"),
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.04, 0.82),
               ncol=3, frameon=False)
    fig.text(0.045, 0.055,
             f"Recognition uses {recognition['questions'].iloc[0]} questions per model. "
             f"Grounding uses {grounding['questions'].iloc[0]} questions per model.",
             color=MUTED, fontsize=11)
    return fig


def sampler_figure(frame, *, metric, title, ylabel):
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.12, right=0.95, bottom=0.12, top=0.74, hspace=0.38)
    heading(fig, title, f"{frame['questions'].iloc[0]} validation questions per model and sampler")
    samplers = ["Uniform", "Random", "Recency", "Motion"]
    budgets = ((8, -0.13, "o"), (16, 0.13, "D"))
    for ax, (model, (label, color)) in zip(axes.flat, MODELS.items()):
        scores = frame.loc[frame["model"].eq(model)].set_index("condition", verify_integrity=True)
        for budget, offset, marker in budgets:
            rows = scores.loc[[f"{sampler.lower()}_{budget}" for sampler in samplers]]
            for index, (value, low, high) in enumerate(
                rows[[metric, "ci_low", "ci_high"]].itertuples(index=False, name=None)
            ):
                x = index + offset
                ax.vlines(x, low, high, color=color, linewidth=1.5)
                ax.scatter(x, value, marker=marker, s=48, facecolors=color if budget == 16 else "white",
                           edgecolors=color, linewidths=1.5, zorder=3)
        ax.set_title(label, color=color, weight="bold", loc="left")
        ax.set_xticks(range(len(samplers)), samplers)
        ax.tick_params(axis="x", labelbottom=True)
        style_panel(ax)
    fig.supylabel(ylabel, x=0.035)
    handles = [
        Line2D([], [], marker="o", linestyle="none", color=INK, markerfacecolor="white", label="8 frames"),
        Line2D([], [], marker="D", linestyle="none", color=INK, label="16 frames"),
        Line2D([], [], linewidth=1.5, color=INK, label="95% recording-bootstrap CI"),
    ]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.04, 0.83), ncol=3, frameon=False)
    fig.text(0.045, 0.045, "Random sampling scores are averaged across seeds for each question.",
             color=MUTED, fontsize=11)
    return fig


def style_panel(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", linewidth=0.9, color=GRID)
    ax.spines[["left", "top", "right"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(length=0, pad=6)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))


def model_legend(fig, *, position=0.83):
    handles = [Line2D([], [], color=color, marker="o", label=label) for label, color in MODELS.values()]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.04, position), ncol=4, frameon=False)


def runtime_figure(uniform):
    fig, axes = plt.subplots(3, 2, figsize=(11.5, 9.4), sharex=True)
    fig.subplots_adjust(left=0.14, right=0.95, bottom=0.12, top=0.74, hspace=0.50, wspace=0.24)
    heading(fig, "Runtime and memory by frame budget", "Uniform sampling at 8 and 16 frames")
    metrics = [
        ("inference_ms_median", "Inference (s)", 1000),
        ("end_to_end_ms_median", "End-to-end (s)", 1000),
        ("peak_gpu_memory_mb_mean", "Peak GPU memory (GB)", 1000),
    ]
    for column, (task, title) in enumerate(
        [("step_recognition", "Step recognition"), ("step_grounding", "Temporal grounding")]
    ):
        axes[0, column].set_title(title, loc="left", weight="bold", pad=12)
        for row, (metric, label, divisor) in enumerate(metrics):
            ax = axes[row, column]
            for model, (_, color) in MODELS.items():
                values = uniform.loc[(task, model), metric].reindex([8, 16])
                ax.plot([8, 16], values / divisor, color=color, marker="o", linewidth=1.9)
            ax.set_xticks([8, 16])
            ax.set_xlim(6.5, 17.5)
            ax.set_ylim(bottom=0)
            style_panel(ax)
            if column == 0:
                ax.set_ylabel(label)
    for left, right in axes:
        upper = max(left.get_ylim()[1], right.get_ylim()[1])
        left.set_ylim(0, upper)
        right.set_ylim(0, upper)
    model_legend(fig)
    fig.supxlabel("Requested frames", y=0.065, fontsize=11)
    fig.text(0.045, 0.026, "Latency is the median per condition. Peak memory is averaged per condition.",
             color=MUTED, fontsize=11)
    return fig


def tradeoff_figure(uniform):
    fig, ax = plt.subplots(figsize=(11.5, 6.2))
    fig.subplots_adjust(left=0.12, right=0.95, bottom=0.22, top=0.68)
    heading(fig, "Recognition accuracy and latency", "Uniform sampling on the validation split")
    for model, (_, color) in MODELS.items():
        scores = uniform.loc[("step_recognition", model)].reindex([8, 16])
        latency = scores["end_to_end_ms_median"] / 1000
        accuracy = scores["accuracy_mean"] * 100
        ax.plot(latency, accuracy, color=color, linewidth=1.7)
        ax.scatter(latency.iloc[0], accuracy.iloc[0], facecolor="white", edgecolor=color,
                   linewidth=1.7, s=68, zorder=3)
        ax.scatter(latency.iloc[1], accuracy.iloc[1], facecolor=color, marker="D", s=58, zorder=3)
    style_panel(ax)
    ax.set_xlabel("Median end-to-end latency (s)", labelpad=10)
    ax.set_ylabel("Recognition accuracy (%)", labelpad=10)
    ax.margins(x=0.12, y=0.18)
    model_legend(fig)
    fig.text(0.045, 0.055, "Open circle = 8 frames. Filled diamond = 16 frames. Lines connect the same model.",
             color=MUTED, fontsize=11)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis-dir", type=Path, default=REPORT / "extra_analysis",
                        help="Round 2 analysis tables generated with uniform_8 as reference")
    parser.add_argument("--out", type=Path, default=REPORT / "figures")
    parser.add_argument("--summary", type=Path, default=REPORT / "summary.csv")
    args = parser.parse_args()
    recognition = pd.read_csv(args.analysis_dir / "recognition.csv")
    grounding = pd.read_csv(args.analysis_dir / "grounding.csv")
    baselines = pd.read_csv(args.analysis_dir / "grounding_baseline.csv").set_index("baseline")
    summary = pd.read_csv(args.summary)
    uniform = summary.loc[summary["method"].eq("uniform")].set_index(
        ["task", "model", "frames"], verify_integrity=True
    ).sort_index()
    args.out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 11,
                         "text.color": INK, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "svg.fonttype": "none", "svg.hashsalt": "qwen-poster"}):
        figures = {
            "poster_grounding_baselines": grounding_figure(uniform_16(grounding), baselines),
            "poster_frame_budget": frame_budget_figure(uniform_16(recognition), uniform_16(grounding)),
            "poster_recognition_samplers": sampler_figure(
                recognition, metric="correct", title="Frame sampling and step recognition", ylabel="Accuracy"
            ),
            "poster_grounding_samplers": sampler_figure(
                grounding, metric="lenient_tiou", title="Frame sampling and temporal grounding",
                ylabel="Mean temporal IoU (lenient)",
            ),
            "poster_runtime": runtime_figure(uniform),
            "poster_recognition_tradeoff": tradeoff_figure(uniform),
        }
        for stem, figure in figures.items():
            figure.savefig(args.out / f"{stem}.png", dpi=300)
            figure.savefig(args.out / f"{stem}.svg", metadata={"Date": None})
            plt.close(figure)


if __name__ == "__main__":
    main()
