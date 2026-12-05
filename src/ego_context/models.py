"""Mock and open-weight Qwen adapters using ordered image inputs."""

import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Protocol

import numpy as np

from .config import MODEL_IDS
from .model_cache import model_cache_path


@dataclass(frozen=True)
class Request:
    task: str
    frames: list[np.ndarray]
    timestamps: list[float]
    prompt: str
    include_frame_timestamps: bool = True


@dataclass(frozen=True)
class Response:
    text: str
    preprocessing_ms: float
    inference_ms: float
    processed_frames: int
    input_tokens: int | None = None
    generated_tokens: int | None = None
    visual_tokens: int | None = None
    peak_gpu_memory_mb: float | None = None


class VLM(Protocol):
    metadata: dict

    def generate(self, requests: list[Request]) -> list[Response]: ...


class Mock:
    def __init__(self):
        self.metadata = {"model_id": "mock", "revision": "fixture-v1"}

    def generate(self, requests):
        result = []
        for request in requests:
            start = perf_counter()
            if request.task == "step_grounding":
                text = '{"start_time": 1.0, "end_time": 2.5}'
            elif request.task == "continuous_annotation":
                text = '{"predicted_step": "background"}'
            else:
                text = "A"
            result.append(Response(text, 0.0, (perf_counter() - start) * 1000, len(request.frames)))
        return result


class Qwen:
    def __init__(self, model, evaluation):
        start = perf_counter()
        import torch
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import LocalEntryNotFoundError
        from transformers import (
            AutoProcessor,
            BitsAndBytesConfig,
            Qwen2_5_VLForConditionalGeneration,
            Qwen3VLForConditionalGeneration,
        )

        self.torch = torch
        self.device = torch.device(model.get("device", "cuda:0"))
        self.cuda = self.device.type == "cuda"
        if self.cuda:
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA unavailable. Check the driver and PyTorch build.")
            if self.device.index is not None and self.device.index >= torch.cuda.device_count():
                raise RuntimeError(f"CUDA device {self.device} is unavailable")
        precision = model.get("precision", "bf16")
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[precision]
        if precision == "bf16" and self.cuda:
            with torch.cuda.device(self.device):
                if not torch.cuda.is_bf16_supported():
                    raise RuntimeError("Selected GPU does not support BF16. Configure FP16.")
        model_id = MODEL_IDS[model["name"]]
        revision = model.get("revision") or "main"
        cache = model_cache_path(model)
        cache.mkdir(parents=True, exist_ok=True)
        # Download the code, tokenizer and safetensors only. Resolve the exact revision once.
        patterns = ["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"]
        try:
            snapshot = snapshot_download(
                model_id,
                revision=revision,
                cache_dir=cache,
                allow_patterns=patterns,
                local_files_only=True,
            )
            if not (Path(snapshot) / "config.json").is_file() or not list(
                Path(snapshot).glob("*.safetensors")
            ):
                raise LocalEntryNotFoundError("Incomplete cached snapshot")
            import json

            index = Path(snapshot) / "model.safetensors.index.json"
            if index.is_file() and not all(
                (Path(snapshot) / shard).is_file()
                for shard in set(
                    json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()
                )
            ):
                raise LocalEntryNotFoundError("Incomplete cached weight shards")
        except LocalEntryNotFoundError:
            if not model.get("allow_download", False):
                raise RuntimeError(
                    "Model snapshot missing. Use --allow-model-download or populate the cache."
                )
            if shutil.disk_usage(cache).free < model.get("min_free_disk_gb", 22) * 1_000_000_000:
                raise OSError(f"Insufficient free disk for model download in {cache}")
            snapshot = snapshot_download(
                model_id,
                revision=revision,
                cache_dir=cache,
                allow_patterns=patterns,
                token=os.getenv("HF_TOKEN"),
            )
        self.processor = AutoProcessor.from_pretrained(
            snapshot, local_files_only=True, max_pixels=model.get("image_max_pixels", 100352)
        )
        self.processor.tokenizer.padding_side = "left"
        loader = {
            "qwen25vl": Qwen2_5_VLForConditionalGeneration,
            "qwen3vl": Qwen3VLForConditionalGeneration,
            "qwen25vl_3b": Qwen2_5_VLForConditionalGeneration,
            "qwen3vl_4b": Qwen3VLForConditionalGeneration,
        }[model["name"]]
        arguments = {"dtype": dtype, "device_map": {"": str(self.device)}, "local_files_only": True}
        if model.get("attention"):
            arguments["attn_implementation"] = model["attention"]
        if model.get("quantization") == "4bit":
            arguments["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype
            )
        self.model = loader.from_pretrained(snapshot, **arguments).eval()
        self.max_tokens = model.get("max_new_tokens", evaluation["max_new_tokens"])
        self.metadata = {
            "model_id": model_id,
            "revision": Path(snapshot).name,
            "device": str(self.device),
            "precision": precision,
            "quantization": model.get("quantization"),
            "attention": self.model.config._attn_implementation,
            "image_max_pixels": model.get("image_max_pixels", 100352),
            "gpu": torch.cuda.get_device_name(self.device) if self.cuda else None,
            "cuda": torch.version.cuda,
            "load_ms": (perf_counter() - start) * 1000,
            "max_new_tokens": self.max_tokens,
            "do_sample": False,
        }

    def generate(self, requests):
        from PIL import Image

        torch = self.torch
        if self.cuda:
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
        start = perf_counter()
        prompts, images = [], []
        for request in requests:
            grounding = request.task == "step_grounding" and request.include_frame_timestamps
            content = []
            for frame, timestamp in zip(request.frames, request.timestamps, strict=True):
                if grounding:
                    content.append({"type": "text", "text": f"Clip time {timestamp:.6f} seconds"})
                content.append({"type": "image"})
                images.append(Image.fromarray(frame))
            content.append({"type": "text", "text": request.prompt})
            prompts.append(
                self.processor.apply_chat_template(
                    [{"role": "user", "content": content}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
        inputs = self.processor(text=prompts, images=images, padding=True, return_tensors="pt")
        expected_frames = sum(len(request.frames) for request in requests)
        if len(inputs["image_grid_thw"]) != expected_frames:
            raise RuntimeError("Processor changed the number of selected images")
        inputs = inputs.to(self.device)
        visual_counts = (inputs.input_ids == self.model.config.image_token_id).sum(dim=1).tolist()
        input_counts = inputs.attention_mask.sum(dim=1).tolist()
        if self.cuda:
            torch.cuda.synchronize(self.device)
        preprocessed = perf_counter()
        with torch.inference_mode():
            generated = self.model.generate(
                **inputs, max_new_tokens=self.max_tokens, do_sample=False
            )
        if self.cuda:
            torch.cuda.synchronize(self.device)
        elapsed = (perf_counter() - preprocessed) * 1000
        peak = torch.cuda.max_memory_allocated(self.device) / 1_000_000 if self.cuda else None
        continuations = generated[:, inputs.input_ids.shape[1] :]
        texts = self.processor.batch_decode(
            continuations, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        pad = self.processor.tokenizer.pad_token_id
        eos = self.model.generation_config.eos_token_id
        stops = set(eos if isinstance(eos, list) else [eos])
        results = []
        for i, request in enumerate(requests):
            tokens = continuations[i].tolist()
            stop = next((j + 1 for j, token in enumerate(tokens) if token in stops), None)
            count = stop if stop is not None else sum(token != pad for token in tokens)
            results.append(
                Response(
                    texts[i],
                    (preprocessed - start) * 1000,
                    elapsed,
                    len(request.frames),
                    input_counts[i],
                    count,
                    visual_counts[i],
                    peak,
                )
            )
        return results


MODELS = {
    "mock": lambda *_: Mock(),
    "qwen25vl": Qwen,
    "qwen3vl": Qwen,
    "qwen25vl_3b": Qwen,
    "qwen3vl_4b": Qwen,
}
