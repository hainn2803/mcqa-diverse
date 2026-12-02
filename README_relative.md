# Four-object relative MCQA v4

All splits use the same 12 objects, 8 colors, and A–Z labels. Full rendered prompts are assigned to a fixed, implicit train/cal/test partition by SHA-256 before pair acceptance (50/25/25). Both prompts of each pair must belong to that split. No partition by color combination, object combination, mapping or Q transition. The generator checks prompt overlap across all banks and filters clean model predictions as before.

Q is the position of the queried object in the context. The original internal token-distance class IDs are retained (one-to-one with statement positions under the fixed layout). Q controlled (train/cal/test) swaps exactly two full statements, including the queried statement, with query, mapping, options, labels, clean AP and AT unchanged. This is downstream-controlled, not strict controlled over O1–O4. There is no separate position-focused bank or training flag. Object controlled and sensitive patch two tokens; object invariance patches only the anchor token. Q/AP/AT sensitive and invariance retain their earlier rules. Diagnostic banks for Q and AP are retained as supplementary tests.

Use a fresh dataset and output directories. v3 data and handles cannot be used with v4 evaluators because the dataset schema and checkpoint signatures changed.

```sh
python mcqa_relative_dataset.py --output data_relative_4objects_v4_seed0 --seed 0 --split-seed 0 --max-candidates 500000
python mcqa_relative_sdas.py --dataset data_relative_4objects_v4_seed0 --output results_relative_4objects_v4_sdas_seed0 --variables Q --layers 8 --dim 128 --epochs 20 --seed 0
```

For the remaining handles, use the same SDAS settings and output folder, with `--variables` and `--layers` as needed. For IF/GDAS use a complete v4 SDAS configuration, for example O1–O4 L2, Q L8, AP L11, AT L26; use the existing config JSON format. GDAS automatically uses controlled training/calibration for every target.

```sh
python mcqa_relative_if.py --dataset data_relative_4objects_v4_seed0 --sdas-root results_relative_4objects_v4_sdas_seed0 --output results_relative_4objects_v4_if_seed0 --config if_config.json --seed 0 --batch-size 16
python mcqa_relative_gdas.py --dataset data_relative_4objects_v4_seed0 --sdas-root results_relative_4objects_v4_sdas_seed0 --sdas-if-root results_relative_4objects_v4_if_seed0 --output results_relative_4objects_v4_gdas_222222_seed0 --config if_config.json --weights 222222 --batch-size 16
```

Tests: `python test_prompt_splits.py`, `python test_mcqa_relative.py`, `python test_mcqa_relative_if.py`, `python test_mcqa_relative_gdas.py`. CPU toy tests only; Llama GPU clean filtering and actual IIA are not yet tested.
