# ego-context-vlm

How do visual frame sampling strategies and budgets affect vision-language model performance on egocentric procedural tasks? This framework evaluates Key Step Recognition (KSR), Key Step Grounding (KSG), and an optional causal continuous annotation task. It supports uniform, seeded random, recency-biased, and frame-difference motion sampling with Qwen2.5-VL-7B-Instruct, Qwen3-VL-8B-Instruct, or a CPU mock.

This is a **methodological replication** of the EgoProceVQA clip tasks using official CaptainCook4D annotations. The original question set is unavailable in the inspected resources. ProVideLLM motivates the context-window ablation. The [reproduction comparison](docs/paper_reproduction.md) records the differences and published reference values. [EgoProceVQA](https://arxiv.org/abs/2607.13792) · [CaptainCook4D](https://arxiv.org/abs/2312.14556) · [ProVideLLM](https://arxiv.org/abs/2504.13915)

```mermaid
flowchart LR
    A[Official annotations and split] --> M[Frozen questions and conditions]
    V[Local video or bounded cache] --> S[Timestamped frame samplers]
    M --> S
    S --> Q[Local VLM or CPU mock]
    Q --> P[Durable predictions and failures]
    M --> R[Scoring and clustered comparisons]
    P --> R
    R --> F[CSV, figures and report]
```

## CPU quick start

Use Python 3.10 or newer. Install a compatible PyTorch build first if selecting a specific CPU or CUDA implementation. [PyTorch installation selector](https://pytorch.org/get-started/locally/)

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
python -m pytest -q
python scripts/run_experiment.py --config configs/smoke_test.yaml
python scripts/run_experiment.py --config configs/smoke_matrix.yaml
```

In PowerShell, activate with `.\.venv\Scripts\Activate.ps1` from the repository root. The mock runs use generated RGB fixtures and require neither model weights nor dataset downloads. Their scores are software checks.

## First real experiment

Follow [Jetstream2 setup](docs/jetstream_setup.md) to check disk and CUDA, install GPU dependencies, and run a one-recording GPU smoke test. Follow the [dataset instructions](docs/dataset.md) to fetch official metadata. Then inspect the five-recording validation pilot before starting it.

```bash
python scripts/inspect_dataset.py --config configs/pilot.yaml
python scripts/prepare_dataset.py --config configs/pilot.yaml
python scripts/run_experiment.py --config configs/pilot.yaml --dry-run
python scripts/run_experiment.py --config configs/pilot.yaml --manifest outputs/pilot_manifest.json --device cuda:0 --allow-model-download
```

The final command may download the weights if missing and fetch selected videos. Later runs can use the same model cache without the download flag. To reuse existing recordings, set `dataset.local_video_root` to the official downloader's output directory.

A custom preset can inherit the pilot or a base preset in the same directory.

```yaml
extends: base.yaml
experiment:
  name: small_validation
  tasks: [step_recognition, step_grounding]
dataset:
  split: val
  max_recordings: 3
sampling:
  methods: [uniform, random]
  frame_counts: [4, 8]
```

See the [experiment presets](docs/vlm_experiments.md), [evaluation protocol](docs/vlm_methodology.md), and [troubleshooting guide](docs/troubleshooting.md). Fix the protocol on validation before running the test split.

## Layout and outputs

| Path | Contents |
|---|---|
| `src/ego_context/` | Official metadata adapter, sample generation, sampling, Qwen adapters, runner and reporting |
| `src/ego_context/prompts/` | Editable recognition, grounding and continuous prompts |
| `configs/` and `scripts/` | YAML presets and command-line wrappers |
| `tests/` | CPU fixtures and pipeline, parsing, decoding, cache and recovery checks |
| `docs/` | Source comparison, setup, methodology, and extension guide |
| `src/pcw/` | Existing feature-based [PCW workflow](docs/pcw_workflow.md) |

Each run writes a unique directory under `outputs/EXPERIMENT/`. It contains the effective configuration, question manifest, conditions, model revisions, append-only predictions and failures, checkpoint, experiment log, per-sample metrics, aggregated and paired comparisons, and a Markdown report with figures where data support them. These files are derived dataset material and are excluded from Git.

```bash
python scripts/run_experiment.py --resume outputs/EXPERIMENT/PRINTED_RUN_DIRECTORY
python scripts/analyze_results.py --run-dir outputs/EXPERIMENT/PRINTED_RUN_DIRECTORY
```

Add a sampler in `video.py` or implement the VLM protocol in `models.py`; register the new implementation and config name as described in the [repository guide](docs/repository_guide.md). The recognition options are reconstructed. Grounding preserves temporal gaps and uses strict JSON with clip-relative seconds. Open-ended outputs have no semantic scorer, and semantic-novelty sampling is outside the current presets. See the [methodology](docs/vlm_methodology.md) for exclusions and interpretation.
