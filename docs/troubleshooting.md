# Troubleshooting

- **No recordings selected.** Check the official metadata paths, configured split file, camera and filters with `inspect_dataset.py`. One official recording lacks a GoPro 360p link. Inspect the synchronized HoloLens selection if you need that camera.
- **Cache or free disk limit reached.** Inspect the configured filesystem and other allocations with `df -h` and `du -sh`. The runner keeps pending videos and aborts on a storage limit so the run can resume after space is freed. A new cache configuration requires a new run.
- **GPU or CUDA unavailable.** Compare `nvidia-smi` and `check_environment.py`. Install a compatible CUDA-enabled PyTorch build inside the virtual environment.
- **CUDA out of memory.** Use the validation split to test smaller input resolution, frame budgets or batch size. Quantization is an explicit condition and requires `pip install -e '.[gpu,quantization]'`. Run a new configuration instead of changing settings on resume.
- **Weights missing.** Pass `--allow-model-download` for the first real run, and check the selected HF cache. If a download was interrupted, rerun with `--resume` and that run's original download permission applies.
- **Download or inference failure.** Read `experiment.log` and `failures.jsonl`. Recoverable network transfers retry automatically. Saved permanent failures count in the denominator and are preserved on resume. Start a new run for a repaired environment or different experimental parameters.
- **Interrupted output.** Use `--resume` to truncate a partial last JSONL record. The canonical log rebuilds the failure index. `analyze_results.py` shows unfinished pairs as missing in a partial run.
