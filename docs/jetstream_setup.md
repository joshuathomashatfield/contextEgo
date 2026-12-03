# Jetstream2 setup

On your local machine, review and commit the source files, then push to your GitHub repository. On Jetstream, substitute your GitHub clone URL.

```bash
git clone YOUR_GITHUB_CLONE_URL ego-context-vlm
cd ego-context-vlm
df -h .
du -sh ~/.cache/huggingface 2>/dev/null || true
nvidia-smi
bash scripts/setup_jetstream.sh
source .venv/bin/activate
```

Use the GPU driver information above and the official selector to choose the compatible Linux/Pip build of PyTorch and torchvision. Run that command inside the activated environment, then install this repository and check CUDA. [PyTorch installation selector](https://pytorch.org/get-started/locally/)

```bash
python -m pip install -e '.[dev,gpu]'
python scripts/check_environment.py
python -m pytest -q
python scripts/run_experiment.py --config configs/smoke_test.yaml
```

If the root disk is tight, point `HF_HOME` and `dataset.cache` at an already mounted volume with enough free space. The defaults work in a home directory with a checked free-space budget. Qwen weights are large even when runtime 4-bit loading lowers VRAM use. Retain only the revisions you need and inspect the cache with `du -sh "$HF_HOME"`. The framework checks free space before a missing model snapshot is fetched.

```bash
export HF_HOME="$PWD/.model_cache/huggingface"
mkdir -p "$HF_HOME" data/raw/captaincook4d
df -h "$HF_HOME"
git clone https://github.com/CaptainCook4D/annotations.git data/raw/captaincook4d/annotations
git clone https://github.com/CaptainCook4D/downloader.git data/raw/captaincook4d/downloader
python scripts/inspect_dataset.py --config configs/pilot.yaml
python scripts/run_experiment.py --config configs/gpu_smoke.yaml --dry-run
python scripts/run_experiment.py --config configs/gpu_smoke.yaml --device cuda:0 --allow-model-download
```

The GPU smoke run uses up to two recognition and two grounding questions from one validation recording. For a first experiment, preview then run the pilot after reviewing storage, counts, and runtimes.

```bash
python scripts/run_experiment.py --config configs/pilot.yaml --dry-run
python scripts/run_experiment.py --config configs/pilot.yaml --device cuda:0
```

Connect with `ssh USER@INSTANCE_IP` and start `tmux new -s ego-vlm` before long runs. Detach with `Ctrl-b d` and reattach with `tmux attach -t ego-vlm`. Resume after an interruption by passing the printed run directory.

```bash
python scripts/run_experiment.py --resume outputs/pilot/PRINTED_RUN_DIRECTORY
python scripts/analyze_results.py --run-dir outputs/pilot/PRINTED_RUN_DIRECTORY
```

From your local machine, copy the run with `scp -r USER@INSTANCE_IP:~/ego-context-vlm/outputs/pilot/PRINTED_RUN_DIRECTORY .`. Protect it as derived dataset material. The setup script creates a virtual environment and reports disk and GPU state. The model/video fetch happens only when you run a real experiment. [Qwen2.5 model card](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) · [Qwen3 model card](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)
