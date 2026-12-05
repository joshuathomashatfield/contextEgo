"""The four-Qwen-model preset, the grounding prompt without example times, and a
multi-model split + merge where each machine keeps the prompts at a different path."""

import shutil
from pathlib import Path

import pandas as pd
import yaml

from ego_context import config as config_module
from ego_context import models as models_module
from ego_context.cli import main as cli
from ego_context.config import MODEL_IDS, load_config, resolve_paths, validate

ROOT = Path(__file__).resolve().parents[1]


def test_qwen_presets_validate():
    for name, expected in (("qwen_models", 96), ("gpu_smoke_qwen_models", 8)):
        config = load_config(ROOT / f"configs/{name}.yaml")
        resolve_paths(config)
        conditions = validate(config)
        assert len(conditions) == expected
        assert {c["model"] for c in conditions} == {
            "qwen25vl_3b",
            "qwen25vl",
            "qwen3vl_4b",
            "qwen3vl",
        }
        assert all(c["model_config"]["quantization"] == "4bit" for c in conditions)
    assert MODEL_IDS["qwen25vl_3b"] == "Qwen/Qwen2.5-VL-3B-Instruct"
    assert MODEL_IDS["qwen3vl_4b"] == "Qwen/Qwen3-VL-4B-Instruct"
    assert set(models_module.MODELS) >= {"qwen25vl_3b", "qwen3vl_4b"}


def test_new_grounding_prompt_has_no_example_times():
    folder = ROOT / "configs/prompts/grounding_no_example"
    original = ROOT / "src/ego_context/prompts"
    new = (folder / "step_grounding.txt").read_text(encoding="utf-8")
    assert "1.5" not in new and "3.5" not in new and "{{" not in new
    for task in ("step_recognition", "continuous_annotation"):
        assert (folder / f"{task}.txt").read_bytes() == (original / f"{task}.txt").read_bytes()
    text = new.format(target="Chop onion", steps="- Chop onion", duration="60.000000")
    assert "Chop onion" in text and "60.000000" in text
    # The repository renders it for real in the two-model test below.


def test_two_models_split_merge_and_extra_analysis(monkeypatch, tmp_path):
    monkeypatch.setitem(config_module.MODEL_IDS, "mock2", "mock")
    monkeypatch.setitem(models_module.MODELS, "mock2", models_module.MODELS["mock"])
    prompts_a = tmp_path / "machine_a/prompts"
    prompts_b = tmp_path / "machine_b/somewhere/else/prompts"
    for folder in (prompts_a, prompts_b):
        shutil.copytree(ROOT / "configs/prompts/grounding_no_example", folder)
    base = {
        "extends": str(ROOT / "configs/smoke_matrix.yaml"),
        "experiment": {"name": "two_models"},
        "models": [
            {"name": "mock", "device": "cpu"},
            {"name": "mock2", "device": "cpu"},
        ],
        "evaluation": {"prompt_dir": str(prompts_a)},
        "outputs": {"root": str(tmp_path / "outputs"), "generate_plots": False},
    }
    experiment = tmp_path / "experiment.yaml"
    experiment.write_text(yaml.safe_dump(base), encoding="utf-8")

    import importlib.util

    def script(name):
        spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    root = tmp_path / "outputs/two_models"

    def run(*argv):
        before = set(root.glob("synthetic_run_*")) if root.exists() else set()
        assert cli(["run", *argv]) == 0
        (created,) = set(root.glob("synthetic_run_*")) - before
        return created

    single = run("--config", str(experiment))
    shards_dir = tmp_path / "shards"
    assert (
        script("split_shards").main(["--config", str(experiment), "--out-dir", str(shards_dir)])
        == 0
    )
    first, second = sorted(shards_dir.glob("two_models_shard*.yaml"))
    # Machine B keeps the same prompts at a different absolute path.
    shard_b = yaml.safe_load(second.read_text(encoding="utf-8"))
    shard_b["evaluation"] = {"prompt_dir": str(prompts_b)}
    second.write_text(yaml.safe_dump(shard_b), encoding="utf-8")
    shards = [run("--config", str(first)), run("--config", str(second))]

    merged = tmp_path / "merged"
    plan = shards_dir / "two_models_plan.json"
    assert (
        script("merge_shards").main([*map(str, shards), "--plan", str(plan), "--out", str(merged)])
        == 0
    )
    expected = pd.read_csv(single / "summary.csv")
    actual = pd.read_csv(merged / "summary.csv")
    keep = [c for c in expected.columns if "_ms" not in c and "peak_gpu" not in c]
    pd.testing.assert_frame_equal(actual[keep], expected[keep])

    assert (
        script("extra_analysis").main(
            [
                str(merged),
                "--reference",
                "uniform_1",
                "--reference-model",
                "mock",
                "--resamples",
                "200",
            ]
        )
        == 0
    )
    recognition = pd.read_csv(merged / "extra_analysis/recognition.csv")
    assert set(recognition["model"]) == {"mock", "mock2"}
    assert recognition.loc[recognition["model"] == "mock2", "vs_model_ref"].notna().all()
    grounding = pd.read_csv(merged / "extra_analysis/grounding.csv")
    assert {"midpoint_in_step", "median_span_s", "share_2s_spans"} <= set(grounding.columns)
