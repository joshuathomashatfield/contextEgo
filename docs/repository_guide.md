# Repository guide

| Change | Location |
|---|---|
| Dataset subset, split, camera, storage | `dataset` mappings in `configs/` and official joins in `src/ego_context/dataset.py` |
| Frame budgets or sampler parameters | `sampling` mappings in `configs/` |
| Add a sampler | Add a selector in `video.py`, register it in `SAMPLERS`, and define whether it needs pixel access. Add its name to config validation |
| Model prompts | `src/ego_context/prompts/`. Set `evaluation.prompt_dir` for custom text files |
| Add a VLM | Implement the `VLM` protocol in `models.py`, register the constructor in `MODELS`, and add the identifier to `config.py` |
| Change a metric | Per-answer parsing and scoring live in `scoring.py`. Aggregation and clustering live in `reporting.py` |
| Change figures | Edit `figures()` in `reporting.py`, then run `scripts/analyze_results.py` |
| Resume | Run `scripts/run_experiment.py --resume RUN_DIR`. The runner verifies the saved config, manifest and conditions and skips durable pairs |
| Legacy feature-based context experiments | See the [PCW workflow](pcw_workflow.md) for the retained `pcw` CLI |

Commands assume the repository root as the working directory. Paths in YAML resolve from that directory after environment variable and home expansion. Prompts and defaults are recorded with run setup.

`experiment.conditions` accepts explicit rows with `task`, `model` (name or alias), `method`, and `frames`. A row can also specify `seed` and, for continuous evaluation, `context_seconds`. Otherwise the runner expands axes from config. `experiment.exclude` takes mappings of condition fields to exact values. Specify distinct aliases if comparing the same model at different precision or quantization.
