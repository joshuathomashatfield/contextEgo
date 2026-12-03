# Experiment presets

| Preset | Scope |
|---|---|
| `smoke_test.yaml` | One synthetic recording, mock, KSR, four uniform frames |
| `smoke_matrix.yaml` | Synthetic KSR, KSG and continuous annotation with all four samplers, two budgets, two random seeds and two historical context lengths |
| `gpu_smoke.yaml` | One validation recording, at most two questions per primary task, four frames |
| `pilot.yaml` | Five validation recordings, KSR, uniform and motion at 4, 8 and 16 frames |
| `paper_baseline.yaml` | Up to 25 official test recordings, KSR and KSG at uniform 8 and 16 frames |
| `frame_budget.yaml` | Validation budget sweep at 1, 4, 8, 16 and 32 uniform frames |
| `sampling_methods.yaml` | Four samplers at 8 and 16 frames on validation, with three random seeds |
| `context_window.yaml` | Continuous validation queries at a fixed eight-frame budget with 5, 15, 30 and 60 seconds of history |
| `full_evaluation.yaml` | Full eligible test split under the sampling-method grid |

Reserve test presets for protocols fixed using validation. Add `120` to `evaluation.context_seconds` for the longer online condition. For Qwen3-VL, add a model entry named `qwen3vl` or replace the primary model entry. For a cross-model comparison on limited storage, plan separate runs or provision room for both snapshots. The runner keeps one model resident in memory and loads models as needed for recording-first execution. Use the same manifest inputs and settings across these runs.

Inspect `summary.csv`, `by_recording_type.csv`, `paired_comparisons.csv`, `figures/`, and `report.md` after a run. Where time permits, report runtime and actual visual frames alongside performance. Optionally export grouped bootstrap results by recording or participant through `evaluation.cluster_by`.
