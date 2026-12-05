# Experiment presets

| Preset | Scope |
|---|---|
| `smoke_test.yaml` | One synthetic recording, mock, KSR, four uniform frames |
| `smoke_matrix.yaml` | Synthetic KSR, KSG and continuous annotation with all four samplers, two budgets, two random seeds and two historical context lengths |
| `gpu_smoke.yaml` | One validation recording, at most two questions per primary task, four frames |
| `gpu_smoke_qwen_models.yaml` | One HoloLens validation recording, 16 uniform frames, and both tasks for all four pinned 4-bit Round 2 checkpoints |
| `pilot.yaml` | Five validation recordings, KSR, uniform and motion at 4, 8 and 16 frames |
| `paper_baseline.yaml` | Up to 25 official test recordings, KSR and composite-clip KSG at uniform 8 and 16 frames, four pinned Qwen checkpoints in unquantized BF16 (16 conditions) |
| `paper_reference_small.yaml` | Up to five official test recordings and eight conditions using only the two Qwen checkpoints evaluated in the paper |
| `frame_budget.yaml` | Validation budget sweep at 1, 4, 8, 16 and 32 uniform frames |
| `sampling_methods.yaml` | Up to five validation recordings, same four models and tasks as the paper baseline, four samplers at 8 and 16 frames with three seeds for random sampling (96 conditions) |
| `context_window.yaml` | Continuous validation queries at a fixed eight-frame budget with 5, 15, 30 and 60 seconds of history |
| `full_evaluation.yaml` | Full eligible test split under the sampling-method grid |

Reserve test presets for protocols fixed using validation. The four-model presets include Qwen2.5-VL-7B-Instruct and Qwen3-VL-8B-Instruct for comparison with [EgoProceVQA Table 2](https://arxiv.org/html/2607.13792v1#S4.T2), plus the 3B and 4B checkpoints to check whether sampling trends hold for smaller models. On limited storage, use automatic cache rotation or resume the same run folder with `--only-model`.

Preview a small paper-baseline validation run with:

```bash
python scripts/run_experiment.py --config configs/paper_baseline.yaml --split val --max-recordings 2 --dry-run
```

Review the validation manifest for ambiguous recognition choices and verify composite grounding boundaries against the listed annotation segments. The preset uses the model and processor from the same pinned snapshot. Use `python scripts/extra_analysis.py RUN_DIR` to score the whole-clip and middle-third grounding controls on the run's questions.

Before starting the Round 2 shards, run the HoloLens smoke preset on both machines. Start with one model to limit disk use.

```bash
python scripts/run_experiment.py --config configs/gpu_smoke_qwen_models.yaml \
  --only-model qwen25vl --allow-model-download
```

For the small paper comparison, preview `paper_reference_small.yaml` with `--split val --max-recordings 2 --dry-run`. The preset defaults to test for the frozen evaluation. It uses unquantized BF16, so check GPU memory independently of the 4-bit smoke run.

## Round 2 shards

Use the same checkout and dataset metadata on both machines. Run one shard from the repo root with the project environment active. These are two contributors processing 57 validation recordings from two dataset participants.

| Contributor | Recordings | Per model | Complete shard |
|---|---:|---:|---:|
| Josh | 29 | 8,760 | 35,040 |
| Praveen | 28 | 8,712 | 34,848 |
| Merged | 57 | 17,472 | 69,888 |

### Start one shard with automatic cache rotation

Run your own block once to create the shard folder. Rotation starts with an available checkpoint from the saved plan. After each full model pass, it releases that exact pinned snapshot from the local cache and moves to the next model. The final checkpoint stays cached. It also releases eligible cache entries from previously completed passes on resume. Run this with exclusive use of the model cache on your machine. Other runs from this repo respect its lock.

```bash
# Josh
ROLE=josh
LOG="outputs/qwen_run_${ROLE}.log"
mkdir -p outputs
CUDA_VISIBLE_DEVICES=0 nohup python scripts/run_experiment.py \
  --config configs/shards/qwen_model_comparison_joshuathomashatfield.yaml \
  --rotate-model-cache --allow-model-download > "$LOG" 2>&1 &
```

```bash
# Praveen
ROLE=praveen
LOG="outputs/qwen_run_${ROLE}.log"
mkdir -p outputs
CUDA_VISIBLE_DEVICES=0 nohup python scripts/run_experiment.py \
  --config configs/shards/qwen_model_comparison_praveenarvind.yaml \
  --rotate-model-cache --allow-model-download > "$LOG" 2>&1 &
```

### Resume an interrupted shard

Set `ROLE` again if you open a new terminal. Use the printed run directory or capture it from your log. Resume uses the saved download permission and skips prediction rows that were already saved.

```bash
LOG="outputs/qwen_run_${ROLE}.log"
RUN=$(sed -n 's/^Run directory //p' "$LOG" | head -n 1)
cat "$RUN/checkpoint.json"
CUDA_VISIBLE_DEVICES=0 nohup python scripts/run_experiment.py \
  --resume "$RUN" --rotate-model-cache >> "$LOG" 2>&1 &
tail -c 400 "$LOG"
```

For manual control, use `--only-model MODEL` instead of `--rotate-model-cache`. Finish the current model's smoke and full-shard passes before freeing its weights. Use `hf cache scan -v` and `hf cache delete --disable-tui`. Both modes need at least 22 GB free before each missing download. The [PDF](experiment_design.pdf) lists the pinned revisions and manual cache selection steps. Separate passes may fetch videos again if they were cleared from the cache.

### Package and merge

Each contributor runs this after their checkpoint says `complete` and the prediction count matches the table. Use the `ROLE` and `RUN` from the previous section. Share the resulting archive with the person merging.

```bash
cat "$RUN/checkpoint.json"
wc -l "$RUN/predictions.jsonl"
BOX="$PWD/outputs/round2_exchange"
mkdir -p "$BOX"
tar -czf "$BOX/$ROLE.tar.gz" -C "$RUN" \
  config.yaml conditions.json dataset_manifest.json prompts.json \
  run_metadata.json predictions.jsonl checkpoint.json
```

The merger places `josh.tar.gz` and `praveen.tar.gz` in `outputs/round2_exchange/` and runs:

```bash
BOX="$PWD/outputs/round2_exchange"
MERGED=outputs/qwen_model_comparison/merged
mkdir -p "$BOX/josh" "$BOX/praveen"
tar -xzf "$BOX/josh.tar.gz" -C "$BOX/josh"
tar -xzf "$BOX/praveen.tar.gz" -C "$BOX/praveen"
python scripts/merge_shards.py "$BOX/josh" "$BOX/praveen" \
  --plan configs/shards/qwen_model_comparison_plan.json --out "$MERGED" --quiet
python scripts/extra_analysis.py "$MERGED"
```

Expect **69,888 predictions across 96 conditions**. The merge recomputes metrics from the prediction rows. Read `$MERGED/report.md`, `summary.csv`, and `extra_analysis/`. Use a fresh `--out` directory for a repeat merge.

### Coverage checks and reruns

Current presets flag annotated clips whose source video ends too early. Use fresh shard folders on the same updated revision for both contributors when switching from a run that had coverage checks disabled. An existing run resumes with its saved evaluation settings. Keep the original run as a pilot.

For a guarded merged run, the regular report counts coverage failures in the planned denominator. A separate sensitivity analysis excludes any flagged question from every model and sampler.

```bash
python scripts/extra_analysis.py "$MERGED" --exclude-coverage-failures
```

The sensitivity tables and the excluded question list go to `extra_analysis_covered/`. Review both reports to see how much the missing footage changes the results.
