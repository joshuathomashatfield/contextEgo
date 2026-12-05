# Grounding prompt without example times

Identical to `src/ego_context/prompts/` except `step_grounding.txt`.

The original grounding prompt ends with the example `{"start_time": 1.5, "end_time": 3.5}`.
On the HoloLens validation split, Qwen2.5-VL-7B (4-bit) copied that example's 2-second
width in 75% of its answers (median predicted span 2.0 s; median true step 30.6 s), which
caps tIoU near 0.07 regardless of where the span is placed. It also wrote the times as
quoted strings in many answers, which the strict scorer rejects.

This version gives no example numbers and asks for plain numbers. Select it with
`evaluation.prompt_dir: configs/prompts/grounding_no_example` (see `configs/qwen_models.yaml`).
