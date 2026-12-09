# CaptainCook4D methodological replication

This run measures how frame budget and selection affect procedural recognition and grounding.

Selected recordings **57**, unique questions **1456**, condition–sample pairs **69888**.

This report summarizes the full four-model merge of Josh’s and Praveen’s evaluation runs. The source code revisions were `d7dac8c4b7356ac556314a0e008762c4543344c7` and `d24f8b3d5fbbaf8e3903dce3a2637de3e9872817`, respectively. See the [experiment documentation](../../docs/vlm_experiments.md#package-and-merge) for the evaluation setup.

The aggregate tables include the [condition summary](summary.csv), [JSON summary](summary.json), [recording-type breakdown](by_recording_type.csv), [paired comparisons](paired_comparisons.csv), and [per-class metrics](per_class.csv). Additional analyses cover [recognition](extra_analysis/recognition.csv), [grounding](extra_analysis/grounding.csv), and the [grounding baseline](extra_analysis/grounding_baseline.csv).

- qwen25vl uses `Qwen/Qwen2.5-VL-7B-Instruct` at `cc594898137f460bfe9f0759e9844b3ce807cfb5` with precision bf16 and quantization 4bit.
- qwen25vl_3b uses `Qwen/Qwen2.5-VL-3B-Instruct` at `66285546d2b821cf421d4f5eb2576359d3770cd3` with precision bf16 and quantization 4bit.
- qwen3vl uses `Qwen/Qwen3-VL-8B-Instruct` at `0c351dd01ed87e9c1b53cbc748cba10e6187ff3b` with precision bf16 and quantization 4bit.
- qwen3vl_4b uses `Qwen/Qwen3-VL-4B-Instruct` at `ebb281ec70b05090aa6165b016eac8ec08e71b17` with precision bf16 and quantization 4bit.

## Observed results

| Condition | Task | N | Valid | Accuracy | Mean tIoU | Infer ms |
|---|---|---:|---:|---:|---:|---:|
| qwen25vl_3b_uniform_8_fb117e5c3881471c | step_recognition | 795 | 779 | 0.6654 | — | 459.6 |
| qwen25vl_3b_uniform_16_3ed12d48b7bdae49 | step_recognition | 795 | 779 | 0.7057 | — | 803.8 |
| qwen25vl_3b_random_8_4bcf0ee0138f4630 | step_recognition | 795 | 779 | 0.6566 | — | 466.6 |
| qwen25vl_3b_random_8_7512bd92d8f07855 | step_recognition | 795 | 779 | 0.6566 | — | 469.8 |
| qwen25vl_3b_random_8_aef105aa37266a69 | step_recognition | 795 | 779 | 0.6654 | — | 467.8 |
| qwen25vl_3b_random_16_d5965e6957835456 | step_recognition | 795 | 779 | 0.683 | — | 791.6 |
| qwen25vl_3b_random_16_36a36c4539238dbb | step_recognition | 795 | 779 | 0.6969 | — | 794.3 |
| qwen25vl_3b_random_16_d9e6e8c8aeed6f0e | step_recognition | 795 | 779 | 0.6855 | — | 809.7 |
| qwen25vl_3b_recency_8_42e8c0b62f88f0bf | step_recognition | 795 | 779 | 0.6214 | — | 479.5 |
| qwen25vl_3b_recency_16_305a385ce84599be | step_recognition | 795 | 779 | 0.6679 | — | 811.9 |
| qwen25vl_3b_motion_8_4d37c8e69d8c6baf | step_recognition | 795 | 779 | 0.5384 | — | 467.5 |
| qwen25vl_3b_motion_16_5d0f496a832f3984 | step_recognition | 795 | 779 | 0.6428 | — | 811.5 |
| qwen25vl_uniform_8_a446bca5c8b8ce21 | step_recognition | 795 | 779 | 0.6717 | — | 523.2 |
| qwen25vl_uniform_16_f0bed656244df991 | step_recognition | 795 | 779 | 0.6667 | — | 883.7 |
| qwen25vl_random_8_2a6cacbbffddb82f | step_recognition | 795 | 779 | 0.6805 | — | 506.2 |
| qwen25vl_random_8_cfa94a27fdacc1e5 | step_recognition | 795 | 779 | 0.6969 | — | 517 |
| qwen25vl_random_8_d58804a81ae034a0 | step_recognition | 795 | 779 | 0.6994 | — | 513.6 |
| qwen25vl_random_16_05ac6abce02cf991 | step_recognition | 795 | 779 | 0.6642 | — | 889.4 |
| qwen25vl_random_16_1d7a9c516a7c4877 | step_recognition | 795 | 779 | 0.6667 | — | 898.3 |
| qwen25vl_random_16_e7f198c9fa406759 | step_recognition | 795 | 779 | 0.6717 | — | 900.1 |
| qwen25vl_recency_8_7fa59e5274a7fd71 | step_recognition | 795 | 779 | 0.6063 | — | 505.9 |
| qwen25vl_recency_16_5c2cf9cf309e25f3 | step_recognition | 795 | 779 | 0.5887 | — | 885.3 |
| qwen25vl_motion_8_401e2096064892fa | step_recognition | 795 | 779 | 0.5761 | — | 518.5 |
| qwen25vl_motion_16_056f22089d5f9304 | step_recognition | 795 | 779 | 0.6075 | — | 918.7 |
| qwen3vl_4b_uniform_8_0fb55f41a3c109cd | step_recognition | 795 | 778 | 0.7522 | — | 427 |
| qwen3vl_4b_uniform_16_8bd21c9062d01bc5 | step_recognition | 795 | 777 | 0.7975 | — | 760.7 |
| qwen3vl_4b_random_8_c7a7f4a282225c77 | step_recognition | 795 | 776 | 0.7585 | — | 438.8 |
| qwen3vl_4b_random_8_37be3c6e4f182d29 | step_recognition | 795 | 776 | 0.7535 | — | 425.6 |
| qwen3vl_4b_random_8_3a36780e73b18d5d | step_recognition | 795 | 777 | 0.7409 | — | 447.9 |
| qwen3vl_4b_random_16_fea92d965efd58df | step_recognition | 795 | 775 | 0.7836 | — | 749.9 |
| qwen3vl_4b_random_16_3186f8bd3242e14b | step_recognition | 795 | 774 | 0.7748 | — | 757.4 |
| qwen3vl_4b_random_16_1146f770bd4f781e | step_recognition | 795 | 775 | 0.7849 | — | 735.5 |
| qwen3vl_4b_recency_8_2d15edd3b7373aa4 | step_recognition | 795 | 777 | 0.7245 | — | 439.1 |
| qwen3vl_4b_recency_16_c447a7fb0bf319bd | step_recognition | 795 | 776 | 0.7673 | — | 756.4 |
| qwen3vl_4b_motion_8_b4d19ff1a001c535 | step_recognition | 795 | 776 | 0.6428 | — | 441 |
| qwen3vl_4b_motion_16_d277d1945559c863 | step_recognition | 795 | 776 | 0.7409 | — | 754.7 |
| qwen3vl_uniform_8_451468905d7b4a73 | step_recognition | 795 | 779 | 0.7597 | — | 636.6 |
| qwen3vl_uniform_16_3a9533c27da6a2c6 | step_recognition | 795 | 778 | 0.7962 | — | 1112 |
| qwen3vl_random_8_c432520aa56bfda9 | step_recognition | 795 | 779 | 0.7509 | — | 662.8 |
| qwen3vl_random_8_f3784dcdd6e1f4f5 | step_recognition | 795 | 778 | 0.7447 | — | 666.7 |
| qwen3vl_random_8_35581c781c0b020f | step_recognition | 795 | 779 | 0.7572 | — | 665.8 |
| qwen3vl_random_16_865eacf986e6be31 | step_recognition | 795 | 779 | 0.7811 | — | 1104 |
| qwen3vl_random_16_0703104bd92b0ce2 | step_recognition | 795 | 779 | 0.7912 | — | 1108 |
| qwen3vl_random_16_3ed698f1ddb5f7ef | step_recognition | 795 | 778 | 0.7899 | — | 1105 |
| qwen3vl_recency_8_00d451d9dcb58c33 | step_recognition | 795 | 779 | 0.722 | — | 670.2 |
| qwen3vl_recency_16_e4cf88e25fec5d0d | step_recognition | 795 | 779 | 0.7736 | — | 1091 |
| qwen3vl_motion_8_4c1ec6578a74c963 | step_recognition | 795 | 779 | 0.6528 | — | 659.5 |
| qwen3vl_motion_16_e366e1587d1a3ed5 | step_recognition | 795 | 778 | 0.7597 | — | 1123 |
| qwen25vl_3b_uniform_8_e275298f76ea4ae9 | step_grounding | 661 | 0 | — | 0 | 1874 |
| qwen25vl_3b_uniform_16_f5281ab50855dadc | step_grounding | 661 | 0 | — | 0 | 2224 |
| qwen25vl_3b_random_8_5e2b1aa412be27bb | step_grounding | 661 | 0 | — | 0 | 1926 |
| qwen25vl_3b_random_8_922fb22494616250 | step_grounding | 661 | 1 | — | 8.784e-05 | 1925 |
| qwen25vl_3b_random_8_904d7dd7bdbada1f | step_grounding | 661 | 0 | — | 0 | 1922 |
| qwen25vl_3b_random_16_eb76d8588b1cf2d5 | step_grounding | 661 | 0 | — | 0 | 2215 |
| qwen25vl_3b_random_16_51078d7678ae1e59 | step_grounding | 661 | 0 | — | 0 | 2176 |
| qwen25vl_3b_random_16_a0bc4a11e11afef6 | step_grounding | 661 | 1 | — | 0 | 2201 |
| qwen25vl_3b_recency_8_c63e74502698937d | step_grounding | 661 | 0 | — | 0 | 1914 |
| qwen25vl_3b_recency_16_ebfafb3641fd7ae6 | step_grounding | 661 | 0 | — | 0 | 2270 |
| qwen25vl_3b_motion_8_f2383de7308b261e | step_grounding | 661 | 0 | — | 0 | 1871 |
| qwen25vl_3b_motion_16_3837459978471fc2 | step_grounding | 661 | 0 | — | 0 | 2148 |
| qwen25vl_uniform_8_ceb850e613735c01 | step_grounding | 661 | 570 | — | 0.06803 | 2012 |
| qwen25vl_uniform_16_a7c936c216e8be05 | step_grounding | 661 | 567 | — | 0.06917 | 2417 |
| qwen25vl_random_8_c08626e14df5b377 | step_grounding | 661 | 640 | — | 0.06949 | 2030 |
| qwen25vl_random_8_9323679405a623fc | step_grounding | 661 | 643 | — | 0.06844 | 2014 |
| qwen25vl_random_8_4e1e34cc972148fb | step_grounding | 661 | 640 | — | 0.07108 | 2043 |
| qwen25vl_random_16_0ee094f1ec4c9858 | step_grounding | 661 | 636 | — | 0.07036 | 2406 |
| qwen25vl_random_16_f185394598d254c0 | step_grounding | 661 | 641 | — | 0.07233 | 2413 |
| qwen25vl_random_16_f49bbe49fbf87b71 | step_grounding | 661 | 641 | — | 0.0666 | 2413 |
| qwen25vl_recency_8_3821f4f39b3b49db | step_grounding | 661 | 563 | — | 0.03659 | 2057 |
| qwen25vl_recency_16_fe1b0169780d4434 | step_grounding | 661 | 539 | — | 0.05649 | 2409 |
| qwen25vl_motion_8_698d223d6e13795a | step_grounding | 661 | 633 | — | 0.03356 | 2040 |
| qwen25vl_motion_16_ee8537aa971b672f | step_grounding | 661 | 629 | — | 0.03444 | 2462 |
| qwen3vl_4b_uniform_8_4a39e87586d2ff1b | step_grounding | 661 | 638 | — | 0.2231 | 2316 |
| qwen3vl_4b_uniform_16_61124b7217e796f1 | step_grounding | 661 | 643 | — | 0.2603 | 2637 |
| qwen3vl_4b_random_8_f4e1afe2f98bf44e | step_grounding | 661 | 634 | — | 0.1609 | 2328 |
| qwen3vl_4b_random_8_48b249890aecf232 | step_grounding | 661 | 629 | — | 0.1731 | 2317 |
| qwen3vl_4b_random_8_35105b964e8a4b83 | step_grounding | 661 | 634 | — | 0.1556 | 2333 |
| qwen3vl_4b_random_16_ca265fb56b1534d6 | step_grounding | 661 | 636 | — | 0.1977 | 2641 |
| qwen3vl_4b_random_16_7fd62ae36abdd0bf | step_grounding | 661 | 636 | — | 0.1991 | 2654 |
| qwen3vl_4b_random_16_7089caa687625363 | step_grounding | 661 | 644 | — | 0.2102 | 2634 |
| qwen3vl_4b_recency_8_b23c9d8cfa71f581 | step_grounding | 661 | 629 | — | 0.1775 | 2297 |
| qwen3vl_4b_recency_16_32700ce6300c0184 | step_grounding | 661 | 639 | — | 0.2065 | 2635 |
| qwen3vl_4b_motion_8_e38fd630004780da | step_grounding | 661 | 615 | — | 0.09365 | 2321 |
| qwen3vl_4b_motion_16_f59a52f05b1934ca | step_grounding | 661 | 628 | — | 0.1001 | 2664 |
| qwen3vl_uniform_8_7e5756bc5afaaf06 | step_grounding | 661 | 623 | — | 0.2417 | 2516 |
| qwen3vl_uniform_16_aa193e6476f9b7ea | step_grounding | 661 | 635 | — | 0.3105 | 2973 |
| qwen3vl_random_8_f430a1741d039cde | step_grounding | 661 | 637 | — | 0.198 | 2512 |
| qwen3vl_random_8_b48c6cb6a3684054 | step_grounding | 661 | 636 | — | 0.2041 | 2515 |
| qwen3vl_random_8_e2d742979ea564d3 | step_grounding | 661 | 641 | — | 0.1957 | 2506 |
| qwen3vl_random_16_592ad2dcad96380b | step_grounding | 661 | 636 | — | 0.2456 | 2960 |
| qwen3vl_random_16_f15f5d1830bf4efb | step_grounding | 661 | 639 | — | 0.2596 | 2968 |
| qwen3vl_random_16_fc8c9c87f2c3c0b5 | step_grounding | 661 | 645 | — | 0.2485 | 2973 |
| qwen3vl_recency_8_9c52168b4d5e1ee3 | step_grounding | 661 | 637 | — | 0.1729 | 2521 |
| qwen3vl_recency_16_ca39070fe91be39a | step_grounding | 661 | 640 | — | 0.254 | 2998 |
| qwen3vl_motion_8_a2d95f6ed11d2f73 | step_grounding | 661 | 631 | — | 0.1203 | 2529 |
| qwen3vl_motion_16_9860906fd5faa523 | step_grounding | 661 | 637 | — | 0.1521 | 2994 |

## Lenient temporal grounding

Strict scoring requires JSON numeric values for `start_time` and `end_time`. Lenient scoring also accepts numeric strings, such as `"12.5"`, in those fields. Both require a JSON object and enforce the same clip-relative bounds, `0 <= start_time < end_time <= clip_duration`. Each score uses all 661 validation questions per condition, with unrecoverable responses and footage failures scored as zero.

The table compares all four models at 16 uniform frames. Recall is the share of questions with temporal IoU of at least 0.5.

| Model | Strict mean tIoU | Lenient mean tIoU | Strict recall | Lenient recall |
|---|---:|---:|---:|---:|
| Qwen2.5-VL-3B | 0.000 | 0.114 | 0.0% | 3.2% |
| Qwen2.5-VL-7B | 0.069 | 0.069 | 2.3% | 2.3% |
| Qwen3-VL-4B | 0.260 | 0.260 | 18.2% | 18.2% |
| Qwen3-VL-8B | 0.311 | 0.311 | 24.7% | 24.7% |

For Qwen2.5-VL-3B, 646 of 661 responses in this condition were rejected by strict scoring and 15 questions were flagged for clip coverage. The 3B model's lenient mean tIoU has a recording-bootstrap 95% confidence interval of 0.101–0.128. It remains below the whole-clip (0.285) and middle-third (0.352) mean tIoU baselines on the same questions. Use the strict score for performance under the requested response format and the lenient score to assess sensitivity to that format.

Use the [full grounding table](extra_analysis/grounding.csv) to compare all samplers and frame budgets. It includes `strict_tiou`, `lenient_tiou`, `strict_r05`, `lenient_r05`, the strict rejection rate, and confidence intervals for lenient mean tIoU. Random seeds are averaged per question. Baseline recall and intervals are available in the [grounding baseline table](extra_analysis/grounding_baseline.csv).

## Reliability and limitations

Question exclusions {'invalid_or_missing_step_interval': 40, 'no_unambiguous_grounding_window': 134}. Recordings without the selected stream 0.
Missing predictions 0. Failed or invalid records 9949. See `failures.jsonl` and `metrics.csv`.

Accuracy and tIoU include failed and missing rows as incorrect or zero. Boundary errors use valid intervals. Open-ended mode saves descriptions without assigning classification accuracy. Confidence intervals resample whole clusters and are suppressed below three clusters.

## Published reference

EgoProceVQA Table 2 reports Qwen2.5-VL-7B KSR accuracy of 44.3% and 51.2%, and KSG mean tIoU of 0.20 and 0.18, at 8 and 16 frames respectively. The published multi-domain benchmark and this reconstructed cooking subset differ in clips, questions, and parsing. [EgoProceVQA Table 2](https://arxiv.org/html/2607.13792v1#S4.T2)

## Figures

- **Poster grounding comparison** [SVG](figures/poster_grounding_baselines.svg) · [300 dpi PNG](figures/poster_grounding_baselines.png)
- **Poster frame-budget comparison** [SVG](figures/poster_frame_budget.svg) · [300 dpi PNG](figures/poster_frame_budget.png)
- **Sampling methods for step recognition** [SVG](figures/poster_recognition_samplers.svg) · [300 dpi PNG](figures/poster_recognition_samplers.png)
- **Sampling methods for temporal grounding** [SVG](figures/poster_grounding_samplers.svg) · [300 dpi PNG](figures/poster_grounding_samplers.png)
- **Runtime and GPU memory at 8 and 16 uniform frames** [SVG](figures/poster_runtime.svg) · [300 dpi PNG](figures/poster_runtime.png)
- **Recognition accuracy and end-to-end latency under uniform sampling** [SVG](figures/poster_recognition_tradeoff.svg) · [300 dpi PNG](figures/poster_recognition_tradeoff.png)

Regenerate the figures from the checked-in results tables with `python scripts/generate_poster_figures.py`.
